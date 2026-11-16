"""Local seafloor-sediment samples (DECK41 + NGDC grain-size) → bottom.

The offline, *public-domain*, **global** sediment backend (commercial-clean).
It reads up to two normalized CSVs from the cache:

* ``grainsize.csv`` — NGDC Seafloor Sediment Grain-Size DB (graphic mean ϕ).
  ``install.sh --data sediment`` downloads and normalizes this one
  (:func:`download_sediment_db`).
* ``deck41.csv``    — DECK41 surficial descriptions (dominant lithology text).
  Optional, and no installer step produces it: drop it in by hand
  (``latitude, longitude, lithology``; the reader also accepts the header
  aliases in ``_LAT_COLS``/``_LON_COLS``/``_LITH_COLS``, e.g. ``lat, lon,
  description``) to widen coverage where grain-size samples are sparse.

A nearest-neighbour lookup (great-circle, via a unit-sphere KD-tree) returns the
closest sample. The two files hold **separate** trees, compared rather than
merged: a grain-size sample is preferred over a lithology description at
comparable range, where its precision is the only thing separating them, and
the nearer sample wins once they are far enough apart to be describing
different seabed. Because these are sparse point samples (not a continuous
map), the nearest sample can be far offshore — a ``max_distance_km`` guard
raises when no sample is close enough.
"""

import csv
import dataclasses
import io
import tarfile
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from uacpy._log import log_message
from uacpy.core.exceptions import (ConfigurationError, DataFetchError,
                                   FallbackWarning)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.data import _cache
from uacpy.core.geo import as_coordinate, normalize_lon, EARTH_RADIUS_KM
from uacpy.data._geo import checked_max_distance, checked_offset
from uacpy.data._http import (
    http_get, checked_format, checked_member_size, open_member,
    reading_archive,
)
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy.core.environment import BoundaryProperties
from uacpy.core.sediment import (DEFAULT_GRAIN_SIZE_ENVIRONMENT,
                                 DEFAULT_GRAIN_SIZE_MODEL,
                                 _grain_size_to_geoacoustics)
from uacpy.data._provenance_notice import provenance_notice
from uacpy.data.sediment import (SeabedSample,
                                 range_dependent_bottom_along,
                                 water_sound_speed_at)

from uacpy.data._offset_policy import SAMPLE_OFFSET_WARN_KM

__all__ = ['download_sediment_db', 'fetch_sediment_sample', 'fetch_bottom_grainsize',
           'bottom_from_samples']

#: Farthest sample (km) searched without a caller's ``max_distance_km``: past
#: it no sample answers, so ``bottom_sources='auto'`` falls through to the
#: Diesing map and the pelagic model rather than taking a sample from
#: another sea. uacpy guidance (a search budget), not a physical bound.
SAMPLE_SEARCH_RADIUS_KM = 250.0

# NCEI Seafloor Sediment Grain-Size Database (G00127, public domain): a ~3 MB
# tarball of TSV tables. We join the per-sample lat/lon with the graphic mean ϕ
# of the grain-size distribution to build the normalized grainsize.csv.
GRAINSIZE_TARBALL_URL = (
    'https://www.ngdc.noaa.gov/mgg/geology/data/g00127/g00127.tar.gz')
# Class limits are clipped to this range, which gives the open-ended catch-all
# classes (the archive codes their open end as -99 / 99 ϕ) a finite extent to
# interpolate a percentile over. uacpy guidance: the limits are a choice, not
# a published range.
_PHI_CLAMP = (-5.0, 13.0)
# The mean grain size the grain-size relations were fitted on: Folk & Ward's
# graphic mean (ϕ16 + ϕ50 + ϕ84)/3 off the cumulative weight-percent curve,
# and (ϕ25 + ϕ50 + ϕ75)/3 "when the 84th percentile would have involved undue
# extrapolation" (Hamilton & Bachman 1982, §I.A; Hamilton 1970 uses the same
# graphic mean).
_GRAPHIC_MEAN_PERCENTILES = (16.0, 50.0, 84.0)
_GRAPHIC_MEAN_FALLBACK_PERCENTILES = (25.0, 50.0, 75.0)

# DECK41 dominant-lithology terms → representative grain size (ϕ). 'sand',
# 'silt' and 'clay' take APL-UW TR 9407 Table 2's medium sand (1.5), medium
# silt (5.5) and clay (9.0) rows; 'mud' the midpoint of Folk's mud aggregate
# (7.5, ``mars._grade_midpoint_phi``). The oozes' values are uacpy guidance:
# no source cited here gives a grain size for them.
_DECK41_LITHOLOGY_TO_PHI = {
    'sand': 1.5, 'silt': 5.5, 'clay': 9.0, 'mud': 7.5,
    'ooze': 7.5, 'calcareous ooze': 7.5, 'siliceous ooze': 8.5,
    'diatom ooze': 9.0, 'radiolarian ooze': 8.0, 'foraminiferal ooze': 6.5,
    # Three terms have no phi either grain-size relation can evaluate, so each
    # carries a sentinel through the phi index and fetch_sediment_sample
    # translates it to a material preset instead:
    #  - 'rock' is not loose sediment at all, and takes 'limestone' — the same
    #    route the EMODnet substrate path uses for hard substrata
    #    (seabed.py _FOLK5_TO_BOTTOM class 5);
    #  - 'gravel' and 'gravel and coarser' are coarser than the fits: both
    #    models stop at -1 phi (2 mm), gravel's fine end, and answer anything
    #    coarser with their -1 phi value (GRAIN_SIZE_MODEL_RANGES). They take
    #    the 'gravel' preset, whose geoacoustics are JKPS Table 1.3's. The two
    #    terms share it because the coarse classes are not separable here
    #    either: TR 9407 Table 2 carries one "Cobble, Gravel, Pebble" row.
    # A lithology word carries no measurement, which is why substituting a
    # sourced preset for it loses nothing; the sample providers answer the same
    # situation differently for a reason
    # (:func:`uacpy.core.sediment.grain_size_to_geoacoustics` states the rule).
    'rock': -99.0, 'gravel': -98.0, 'gravel and coarser': -98.0,
}

# Candidate column names (lower-cased) for the tolerant CSV reader.
_LAT_COLS = ('latitude', 'lat', 'y')
_LON_COLS = ('longitude', 'lon', 'long', 'x')
_PHI_COLS = ('phi', 'mean_phi', 'mean', 'mean_grain_size', 'grain_size_phi')
_LITH_COLS = ('lithology', 'dominant_lithology', 'dominant', 'description')


def _tar_rows(tf, suffix, url):
    """All TSV rows from the member of ``tf`` whose name ends with
    ``suffix``; ``url`` is the address the archive came from."""
    try:
        member = next(m for m in tf.getmembers()
                      if Path(m.name).name.endswith(suffix))
    except StopIteration as exc:
        raise DataFetchError(
            f"NCEI grain-size archive did not contain a *{suffix} member.",
            remediation="Retry; the upstream archive layout may have changed.",
        ) from exc
    checked_member_size(member.size, member.name)
    stream = io.TextIOWrapper(
        open_member(tf, member, name='NCEI grain-size', url=url),
        encoding='latin-1')
    return list(csv.DictReader(stream, delimiter='\t'))


def _sample_key(row):
    """The G00127 sample identity: ``(mggid, cruise, sample, device_code)``.

    The key of the archive's sample table: one ``mggid`` and sample label
    recur across cruises and sampling devices, each a different sample at its
    own position.
    """
    return (row['mggid'], row['cruise'], row['sample'], row['device_code'])


def _graphic_mean_phi(classes):
    """Graphic mean ϕ of one grain-size distribution (``nan`` when empty).

    ``classes`` holds ``(lower_phi, upper_phi, weight_percent)`` rows. Each
    class's weight is spread evenly over its ϕ extent (limits clipped to
    :data:`_PHI_CLAMP`), so the cumulative weight-percent curve is linear
    between class limits and overlapping classes add up. The mean is
    (ϕ16 + ϕ50 + ϕ84)/3, or (ϕ25 + ϕ50 + ϕ75)/3 when ϕ84 lies in an
    open-ended fine class — past the finest measured class limit, where
    reaching it would mean extrapolating (Hamilton & Bachman 1982, §I.A). A
    percentile that still lies in an open-ended class is read over its
    clipped extent (uacpy guidance, as :data:`_PHI_CLAMP`).
    """
    lo_c, hi_c = _PHI_CLAMP
    lower, upper, weight = (np.array(column, dtype=float)
                            for column in zip(*classes))
    open_fine = upper > hi_c
    lower, upper = np.clip(lower, lo_c, hi_c), np.clip(upper, lo_c, hi_c)
    keep = (weight > 0.0) & (upper >= lower)
    if not keep.any():
        return np.nan
    lower, upper, weight = lower[keep], upper[keep], weight[keep]
    open_fine = open_fine[keep]
    edges = np.unique(np.concatenate([lower, upper]))
    width = upper - lower
    # Share of each class coarser than each edge; a zero-width class (both
    # limits clipped to one end) is all coarser from its limit on.
    share = np.where(
        width[:, None] > 0.0,
        (edges - lower[:, None]) / np.where(width > 0.0, width, 1.0)[:, None],
        edges >= lower[:, None])
    cumulative = 100.0 * (weight @ np.clip(share, 0.0, 1.0)) / weight.sum()

    def percentile(p):
        # The smallest ϕ whose cumulative weight reaches p.
        k = min(int(np.searchsorted(cumulative, p, side='left')),
                len(edges) - 1)
        if k == 0:
            return float(edges[0])
        c0, c1 = cumulative[k - 1], cumulative[k]
        return float(edges[k - 1]
                     + (edges[k] - edges[k - 1]) * (p - c0) / (c1 - c0))

    percentiles = _GRAPHIC_MEAN_PERCENTILES
    if open_fine.any() and percentile(84.0) > lower[open_fine].min():
        percentiles = _GRAPHIC_MEAN_FALLBACK_PERCENTILES
    return sum(percentile(p) for p in percentiles) / 3.0


def download_sediment_db(cache_dir=None, *, url: Optional[str] = None,
                         timeout=180.0, verbose=False):
    """Download + normalize the NCEI grain-size database into ``grainsize.csv``.

    Fetches the public-domain G00127 tarball, joins each sample's lat/lon with
    the graphic mean ϕ of its surficial grain-size distribution, and writes
    ``<cache>/sediment/grainsize.csv`` (``latitude, longitude, mean_phi``) —
    the file the local sediment backend reads. Returns the written path.

    A sample is the archive's ``(mggid, cruise, sample, device_code)``; its
    surficial distribution is the shallowest interval's, one subcore and one
    replicate (split) of it, the lowest numbered. The mean is Folk & Ward's
    graphic mean (ϕ16 + ϕ50 + ϕ84)/3, the statistic the grain-size relations
    were fitted on, with Hamilton & Bachman's (ϕ25 + ϕ50 + ϕ75)/3 when ϕ84
    lies in an open-ended fine class (Hamilton & Bachman 1982, §I.A); see
    :func:`_graphic_mean_phi`.

    ``cache_dir`` defaults to the offline cache's ``sediment`` directory.

    ``url`` fetches that address instead of :data:`GRAINSIZE_TARBALL_URL` — a mirror,
    or a copy staged on an http server of your own. What is written and
    how it is read are the same whatever address served it.

    Parameters
    ----------
    cache_dir : str or Path, optional
        Directory to write into; ``None`` is the dataset's own directory under
        the cache root (:func:`dataset_root`).
    url : str, optional
        The one address to fetch; ``None`` is :data:`GRAINSIZE_TARBALL_URL`.
    timeout : float, optional
        Network timeout in seconds. Default 180.
    verbose : bool or str, optional
        Logging gate passed through to ``log_message``.
    """
    dest = _cache.prepare_download(
        'sediment', "downloading NCEI grain-size DB (G00127, ~3 MB)",
        cache_dir=cache_dir, verbose=verbose)
    address = url or GRAINSIZE_TARBALL_URL
    blob = checked_format(
        http_get(address, timeout=timeout, verbose=verbose,
                 source='sediment'),
        'archive', url=address)
    with reading_archive('NCEI grain-size', address):
        tf = tarfile.open(fileobj=io.BytesIO(blob))
        samples = _tar_rows(tf, 'sample.txt', address)
        distributions = _tar_rows(tf, 'phi.txt', address)

    loc = {}
    for r in samples:
        try:
            loc[_sample_key(r)] = (float(r['lat']), float(r['lon']))
        except (KeyError, ValueError):
            continue

    surficial = {}     # sample key -> [(interval, subcore, replicate), classes]
    for r in distributions:
        try:
            key = _sample_key(r)
            # Blank interval / subcore / replicate numbers mean "not split".
            split = tuple(int(r.get(name) or 0)
                          for name in ('interval', 'subcore', 'replicate'))
            row = (float(r['lower_phi_limit']), float(r['upper_phi_limit']),
                   float(r['weight_percent']))
        except (KeyError, ValueError):
            continue
        held = surficial.get(key)
        if held is None or split < held[0]:
            # Surficial sediment only: a shallower interval (then a lower
            # subcore or replicate number) restarts the distribution.
            surficial[key] = held = [split, []]
        if split == held[0]:
            held[1].append(row)

    out = dest / 'grainsize.csv'
    n = 0
    with _cache.atomic_write(out) as part:
        with open(part, 'w', newline='') as fh:
            writer = csv.writer(fh)
            writer.writerow(['latitude', 'longitude', 'mean_phi'])
            for key, (_split, classes) in surficial.items():
                phi = _graphic_mean_phi(classes) if key in loc else np.nan
                if np.isfinite(phi):
                    lat, lon = loc[key]
                    writer.writerow([lat, lon, round(phi, 3)])
                    n += 1
        # Inside the staging block, so a header-only file is discarded rather
        # than left in the cache for the reader to accept.
        if n == 0:
            raise DataFetchError(
                "NCEI grain-size DB parsed to zero usable samples.",
                remediation="Retry; the upstream tarball layout may have changed.",
            )
    _cache.invalidate_grids()
    log_message('sediment', f"grain-size DB normalized: {n} samples → {out}",
                verbose=verbose)
    return out


def _pick(header, candidates):
    lut = {h.lower().strip(): h for h in header}
    for c in candidates:
        if c in lut:
            return lut[c]
    return None


def _unit_vectors(lat, lon):
    """``(lat, lon)`` degrees → unit vectors on the sphere, the KD-tree's space.

    The tree indexes 3-D points rather than the raw degree pair for two reasons:
    a degree-space tree has a false seam at ±180° (and would depend on which
    longitude convention each CSV used), and a degree of longitude is not a
    degree of distance away from the equator. Chord length between unit vectors
    is ``2·sin(θ/2)`` in the central angle θ, which increases monotonically over
    ``θ ∈ [0, π]`` — so nearest-in-chord is exactly nearest-in-great-circle, and
    the chord the query returns converts back to an arc length in
    :func:`fetch_sediment_sample`.
    """
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo),
                            np.cos(la) * np.sin(lo),
                            np.sin(la)])


def _read_csv(path, value_cols, transform):
    """Return ``(lats, lons, phis)`` from a normalized sediment CSV.

    ``transform`` maps a raw cell (ϕ string or lithology text) to a float ϕ, or
    ``None`` to skip the row. A row that is empty, short, or carries an
    unreadable value is skipped; a row whose coordinates are not numbers raises
    :class:`DataFetchError` naming the line — these files are hand-writable
    (``deck41.csv``), so a typo has to be reported rather than swallowed.

    Both raises are :class:`DataFetchError` because that is the data layer's
    exception whatever the reason: the caller asks *can I get a sediment value
    here?* and acts the same way on every no. Neither file is an argument
    of the call — ``./install.sh`` writes ``grainsize.csv`` and
    ``deck41.csv`` is dropped in by hand — so neither unreadable file is a
    ``ConfigurationError``; ``gebco_local`` types the identical failure (a
    cached dataset missing an expected variable) the same way. Both files are
    read as UTF-8.
    """
    lats, lons, phis = [], [], []
    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return lats, lons, phis
        lat_c = _pick(header, _LAT_COLS)
        lon_c = _pick(header, _LON_COLS)
        val_c = _pick(header, value_cols)
        if lat_c is None or lon_c is None or val_c is None:
            raise DataFetchError(
                f"Sediment file {path.name} is missing expected columns "
                f"(need lat, lon and one of {value_cols}); got {header}.",
                remediation="Re-run ./install.sh --data sediment to refresh it.",
            )
        idx = {h: i for i, h in enumerate(header)}
        li, oi, vi = idx[lat_c], idx[lon_c], idx[val_c]
        for line_no, row in enumerate(reader, start=2):     # 1 is the header
            if not row or len(row) <= max(li, oi, vi):
                continue
            phi = transform(row[vi])
            if phi is None:
                continue
            # Parse both coordinates before appending either: appending as they
            # convert leaves lats one longer than lons when the second cell is
            # malformed, and the three lists then reach np.asarray/cKDTree at
            # different lengths — an untyped "operands could not be broadcast"
            # far from the row that caused it.
            try:
                lat = float(row[li])
                lon = normalize_lon(float(row[oi]))
            except ValueError as exc:
                raise DataFetchError(
                    f"Sediment file {path.name} line {line_no} has a "
                    f"non-numeric coordinate ({lat_c}={row[li]!r}, "
                    f"{lon_c}={row[oi]!r}).",
                    remediation="Fix or delete that row; for grainsize.csv, "
                                "re-run ./install.sh --data sediment to "
                                "regenerate it.",
                ) from exc
            lats.append(lat)
            lons.append(lon)
            phis.append(phi)
    return lats, lons, phis


def _phi_from_float(cell):
    try:
        return float(cell)
    except ValueError:
        return None


def _phi_from_lithology(cell):
    return _DECK41_LITHOLOGY_TO_PHI.get(cell.lower().strip())


def _index(path, value_cols, transform):
    """``(tree, phis, lats, lons)`` for one CSV, or ``None`` if it has no rows."""
    if not path.exists():
        return None
    # Any parser failure leaves as a typed error, so the bottom chains fall
    # through to their next source instead of aborting.
    with _cache.reading('sediment', path):
        try:
            lats, lons, phis = _read_csv(path, value_cols, transform)
        except UnicodeDecodeError as exc:
            raise DataFetchError(
                f"Sediment file {path.name} is not UTF-8 text ({exc}).",
                remediation=f"Save {path} as UTF-8 text.",
            ) from exc
    if not phis:
        return None
    return _sample_index(lats, lons, phis)


def _sample_index(lats, lons, phis):
    """``(tree, phis, lats, lons)``: the nearest-neighbour index of samples
    at ``(lats, lons)`` carrying ``phis``, which :func:`_nearest` queries."""
    lats, lons = np.array(lats, dtype=float), np.array(lons, dtype=float)
    return cKDTree(_unit_vectors(lats, lons)), np.array(phis), lats, lons


@_cache.per_root_memo
def _samples():
    """Build (or reuse) the nearest-neighbour indices of ϕ samples.

    Returns ``(grainsize_index, lithology_index)``, either of which may be
    ``None``. The two files stay in **separate** KD-trees because they are not
    peers: ``grainsize.csv`` carries a measured mean ϕ, ``deck41.csv`` a
    lithology word mapped to a class-representative ϕ. Concatenated into one
    tree, a marginally nearer lithology class wins on distance alone and the
    measured sample beside it is never returned — the opposite of the
    preference this module documents.

    Built through :func:`uacpy.data._cache.per_root_memo`, so threads racing a cold
    memo build the trees once between them rather than once each.
    """
    return _build_samples()


def _build_samples():
    """Read both sample files into their nearest-neighbour indices."""
    _cache.require('sediment')                       # raises if not installed
    dataset = _cache.dataset_root('sediment')
    # The directory alone is no installed dataset: a download that failed
    # after creating it leaves it empty, and that is "not installed" to the
    # source chains, as an absent directory is.
    if not any((dataset / name).exists()
               for name in ('grainsize.csv', 'deck41.csv')):
        _cache.require('sediment', 'grainsize.csv')
    result = (_index(dataset / 'grainsize.csv', _PHI_COLS, _phi_from_float),
              _index(dataset / 'deck41.csv', _LITH_COLS, _phi_from_lithology))
    if not any(result):
        raise DataFetchError(
            "No usable sediment samples found in the local cache.",
            remediation="Re-run ./install.sh --data sediment.",
        )
    return result


def _nearest(index, lat, lon):
    """``(distance_km, phi, sample_lat, sample_lon)`` from one index."""
    tree, phis, samp_lats, samp_lons = index
    chord, idx = tree.query(_unit_vectors(np.array([lat]), np.array([lon]))[0])
    # chord length on the unit sphere → great-circle distance.
    dist_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0, 1))
    return (float(dist_km), float(phis[idx]),
            float(samp_lats[idx]), float(samp_lons[idx]))


#: Any stored phi at or below this is a lithology-class sentinel, not a
#: grain size (the three terms mapped to -99.0 / -98.0 above).
_PHI_CLASS_SENTINEL_MAX = -90.0

#: Material preset each sentinel stands for. Anything else past the threshold
#: is not a grain size under any reading and takes the hard-substrate route.
_PHI_CLASS_SENTINEL_MATERIAL = {-99.0: 'limestone', -98.0: 'gravel'}

#: Separation (km) within which a grain-size sample and a lithology
#: description are treated as describing the same patch of seabed, so the
#: quantitative one wins on precision alone. uacpy guidance: both numbers here
#: are a judgement, deliberately round, and nothing published pins them —
#: Jensen, Kuperman, Porter & Schmidt §1.6 require "information on the
#: variation of all of these parameters with geographical position" but give
#: no distance over which a seabed stays the same.
_SAME_SEABED_KM = 5.0

#: How much farther than the nearest lithology description a grain-size sample
#: may sit and still be preferred, once both are past :data:`_SAME_SEABED_KM`:
#: a measured mean ϕ is preferred to a class-derived one up to this factor,
#: and past it the nearer description answers. uacpy guidance (see above).
_QUANTITATIVE_REACH_FACTOR = 3.0


def _prefers_grain_size(grainsize, lithology) -> bool:
    """Whether the quantitative sample beats the lithology class here.

    Both arguments are :func:`_nearest` hits already known to be in reach, or
    ``None``. Preference is *distance-aware*, not absolute: an unconditional
    preference hands back a measurement 138.7 km away over a class 1.4 km away
    (a 101x hop) whenever a transect strays off the grain-size coverage, which
    is a larger error than merging the two trees and taking the nearest hit of
    either makes.
    """
    if lithology is None:
        return True
    return grainsize[0] <= max(_SAME_SEABED_KM,
                               _QUANTITATIVE_REACH_FACTOR * lithology[0])


def fetch_sediment_sample(point, *, max_distance_km=None):
    """Nearest local sediment sample to ``point``.

    Returns a :class:`~uacpy.data.SeabedSample` — the sample's own
    coordinates travel with it as ``sample_point``, and ``provenance`` is the
    :class:`~uacpy.data.DataProvenance` of the index the sample came from
    (``'grainsize'`` or ``'deck41'``) with the sample as its ``data_point``,
    so ``offset_km`` measures the hop. A grain-size sample carries
    ``grain_size_phi`` and ``material=None``. A DECK41 lithology the
    grain-size relations cannot evaluate carries ``grain_size_phi=None`` and
    a material preset instead: 'rock'
    takes ``'limestone'``, the same preset the EMODnet substrate route uses for
    hard substrata, and 'gravel' / 'gravel and coarser' take ``'gravel'``,
    being coarser than either relation is fitted over.

    The two files hold separate indices and are compared, not merged: a
    quantitative grain-size sample is preferred over a lithology description
    at *comparable* range (see :func:`_prefers_grain_size` and the constants
    above it), and the nearer sample wins once they are far enough apart to be
    describing different seabed. One merged tree would let a marginally
    nearer class beat a better sample; preferring the sample unconditionally
    would let one a hundred times farther away beat a class next door.

    A sample farther than :data:`SAMPLE_OFFSET_WARN_KM` is returned with a
    ``ProvenanceWarning`` (the offset rule: sparse point data, no nearby
    ground truth); ``DataFetchError`` refuses one farther than
    ``max_distance_km``, or than :data:`SAMPLE_SEARCH_RADIUS_KM` without one.

    Parameters
    ----------
    point : (lat, lon)
        Site coordinates in decimal degrees.
    max_distance_km : float, optional
        Farthest sample accepted (km); ``None`` (default) searches
        :data:`SAMPLE_SEARCH_RADIUS_KM` and warns past
        :data:`SAMPLE_OFFSET_WARN_KM`.
    """
    limit = checked_max_distance(max_distance_km, 'fetch_sediment_sample')
    radius = SAMPLE_SEARCH_RADIUS_KM if limit is None else limit
    lat, lon = as_coordinate(point)
    hits = [_nearest(index, lat, lon) if index is not None else None
            for index in _samples()]
    grainsize, lithology = [
        h if h is not None and h[0] <= radius else None
        for h in hits
    ]
    if grainsize is not None and _prefers_grain_size(grainsize, lithology):
        hit, dataset = grainsize, 'grainsize'
    else:
        hit, dataset = lithology, 'deck41'
    if hit is None:
        raise DataFetchError(
            f"Nearest sediment sample is "
            f"{min(h[0] for h in hits if h is not None):.0f} km "
            f"away (> {radius:.0f} km, the "
            f"{'max_distance_km' if limit is not None else 'search radius'}).",
            remediation="Raise max_distance_km, or supply a bottom directly.",
        )
    dist_km, phi, samp_lat, samp_lon = hit
    # Cite the index the sample came from: a DECK41 lithology description is
    # cited as DECK41, not under the NCEI grain-size database's name, licence
    # and DOI (10.7289/V5G44N6W).
    prov = checked_offset(
        DataProvenance(source=SOURCES[dataset], data_point=(samp_lat, samp_lon),
                       requested_point=(lat, lon), point_kind='sample'),
        who='fetch_sediment_sample', warn_km=SAMPLE_OFFSET_WARN_KM,
        max_distance_km=limit)
    if phi <= _PHI_CLASS_SENTINEL_MAX:
        # A lithology-class sentinel: no grain size the relations can evaluate
        # exists; the material preset carries the geoacoustics instead.
        return SeabedSample(
            grain_size_phi=None,
            material=_PHI_CLASS_SENTINEL_MATERIAL.get(phi, 'limestone'),
            folk_class=None, folk_class_scheme=None,
            sample_point=(samp_lat, samp_lon), distance_km=dist_km,
            provenance=prov)
    return SeabedSample(grain_size_phi=phi, material=None, folk_class=None,
                        folk_class_scheme=None,
                        sample_point=(samp_lat, samp_lon),
                        distance_km=dist_km, provenance=prov)


def fetch_bottom_grainsize(point, *, roughness=0.0, water_sound_speed=None,
                       water_density=None,
                       model=DEFAULT_GRAIN_SIZE_MODEL, hamilton_fit=None,
                       max_distance_km=None):
    """Model-ready bottom from the nearest local sediment sample.

    The NCEI grain-size / DECK41 sample-database provider
    (``bottom_sources='grainsize'`` in ``fetch_environment``). The cached
    EMODnet substrate map is :func:`uacpy.data.emodnet_local.fetch_bottom_emodnet_local`,
    a different dataset.

    ``water_sound_speed`` (m/s) scales the grain-size velocity ratio to the
    in-situ near-seabed water; ``None`` uses the package's one water (1500 m/s).
    ``water_density`` (g/cm³) is the near-seabed water the density ratio is
    carried against; ``None`` uses the package's one water (1.027).
    ``model`` picks the grain-size relations (``'hamilton'`` or
    ``'apl-uw'``); a DECK41 sample whose lithology those relations cannot
    evaluate — rock, and gravel and coarser — routes through its material
    preset, its shear kept as every preset's is, and ignores it. ``max_distance_km`` is as in
    :func:`fetch_sediment_sample`.
    """
    from uacpy.core.sediment import _canonical_grain_size_selection
    model, hamilton_fit = _canonical_grain_size_selection(
        model, hamilton_fit, who='fetch_bottom_grainsize')
    sample = fetch_sediment_sample(point, max_distance_km=max_distance_km)
    if sample.material is not None:
        # Hard substrata route through the material preset (~3000 m/s
        # limestone), exactly as the EMODnet substrate path does — a
        # grain-size relation cannot describe rock — and so does gravel,
        # which is coarser than either relation is fitted over. The preset
        # keeps its shear, as every preset does (``env.without_shear()``
        # gives the fluid run); the grain-size branch below is fluid, the
        # grain-size relations giving no shear speed.
        bottom = BoundaryProperties.from_preset(sample.material,
                                                roughness=roughness)
    else:
        bottom = BoundaryProperties.from_grain_size(
            sample.grain_size_phi, roughness=roughness, model=model,
            hamilton_fit=hamilton_fit,
            water_sound_speed=water_sound_speed, water_density=water_density)
    # Point samples are sparse, so the nearest one can be far from the
    # requested position; the sample's own record says where it came from,
    # so ``citations(env)`` reports the hop and ``prov.offset_km`` measures it.
    return dataclasses.replace(bottom, data_sources=(sample.provenance,))


def _checked_samples(lats, lons, phis, who):
    """``(lats, lons, phis)`` as equal-length 1-D float arrays of finite
    samples, longitudes in [-180, 180)."""
    columns = [np.asarray(v, dtype=float) for v in (lats, lons, phis)]
    shapes = [c.shape for c in columns]
    if any(c.ndim != 1 for c in columns) or len(set(shapes)) != 1 \
            or columns[0].size == 0:
        raise ConfigurationError(
            f"{who}: lats, lons and phis must be 1-D arrays of one length "
            f"(one entry per sample); got shapes {shapes}.",
            remediation="Pass one latitude, longitude and mean grain size "
                        "(ϕ) per sample, at least one sample.")
    lats, lons, phis = columns
    for name, values in (('lats', lats), ('lons', lons), ('phis', phis)):
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise ConfigurationError(
                f"{who}: {name}[{int(bad[0])}] is {float(values[bad[0]])}; "
                f"{bad.size} of the {values.size} samples are not finite.",
                remediation="Drop the samples without a position or a grain "
                            "size before passing them.")
    if np.any(np.abs(lats) > 90.0):
        index = int(np.flatnonzero(np.abs(lats) > 90.0)[0])
        raise ConfigurationError(
            f"{who}: lats[{index}] = {lats[index]:g} is outside "
            f"[-90, 90].",
            remediation="Pass latitudes in decimal degrees; check that "
                        "latitude and longitude are not swapped.")
    return lats, (lons + 180.0) % 360.0 - 180.0, phis


def _report_sample_substitutions(phis, who, *, model, hamilton_fit,
                                 water_sound_speed):
    """One ``FallbackWarning``, under ``who``, naming the samples whose
    grain size lies outside the data the relations come from: the array
    report of :func:`~uacpy.data.grain_size_to_geoacoustics` over every
    sample's ϕ, so a survey of any size reports once. Its counts are of
    samples. The report is taken from the conversion's non-warning twin, so
    no process-global ``warnings.catch_warnings`` window is opened."""
    _result, report = _grain_size_to_geoacoustics(
        np.asarray(phis, dtype=float), model=model,
        hamilton_fit=hamilton_fit or DEFAULT_GRAIN_SIZE_ENVIRONMENT,
        water_sound_speed=water_sound_speed, water_density=None, who=who)
    if report:
        warnings.warn(f"{who}: of the samples, {report}.", FallbackWarning,
                      skip_file_prefixes=USER_FRAME_SKIP)


def bottom_from_samples(lats, lons, phis, start, end, *, n_points='auto',
                        max_points=None, max_distance_km=None,
                        model=DEFAULT_GRAIN_SIZE_MODEL, hamilton_fit=None,
                        water_sound_speed=None, water_density=None,
                        roughness=0.0):
    """A range-dependent bottom along the geodesic ``start`` → ``end`` from
    seabed samples of your own (cores, grabs, a survey's mean grain sizes).

    Each transect waypoint takes the grain size of its nearest sample — the
    great-circle nearest, through the unit-sphere KD-tree
    :func:`fetch_sediment_sample` uses — converted to a fluid half-space by
    :func:`~uacpy.data.grain_size_to_geoacoustics`, once per distinct
    sample; the samples whose ϕ lies outside the relations' data are named in
    one ``FallbackWarning`` under this function's name, counted in samples.
    The waypoints are those of
    :func:`~uacpy.data.sediment.range_dependent_bottom_along`, which builds
    the :class:`~uacpy.core.environment.Bottom`: with ``n_points='auto'``
    the transect is probed at ``max_points`` waypoints and each run of
    waypoints that took the same sample becomes the columns at its edges, so
    a change of nearest sample lands within one probe step of where it
    happens. Each column carries its sample's ``grain_size_phi`` and no
    ``data_sources`` (the samples are yours, not a catalogued dataset).

    Parameters
    ----------
    lats, lons : array_like
        The samples' positions (decimal degrees), one entry per sample.
    phis : array_like
        The samples' mean grain sizes on the Wentworth ϕ scale.
    start, end : (lat, lon)
        The transect's endpoints, ranges measured from ``start``.
    n_points : int or 'auto', optional
        Waypoints sampled along the transect; ``'auto'`` (default) probes
        ``max_points`` and keeps the edges of each run of one sample.
    max_points : int, optional
        The probe count of ``'auto'``; ``None`` (default) is 1000 (uacpy
        guidance). An explicit ``n_points`` above an explicit
        ``max_points`` is refused.
    max_distance_km : float, optional
        Farthest sample (km) a waypoint takes. A waypoint with no sample
        that close is a gap, filled from the nearest covered waypoint with a
        ``FallbackWarning``; no covered waypoint at all raises. ``None``
        (default) sets no limit: every waypoint takes its nearest sample,
        and one ``ProvenanceWarning`` counts the waypoints whose sample is
        farther than ``SAMPLE_OFFSET_WARN_KM`` (10 km); a limit you set is
        the distance you accept, and gives no such warning.
    model : {'hamilton', 'apl-uw'}, optional
        The grain-size relations (see
        :func:`~uacpy.data.grain_size_to_geoacoustics`).
    hamilton_fit : str, optional
        Which Hamilton & Bachman fit ``'hamilton'`` evaluates; ``None`` takes
        the continental-terrace default.
    water_sound_speed : float or callable, optional
        The near-seabed water speed (m/s) the velocity ratios scale by, or a
        ``(lat, lon) -> m/s`` callable evaluated at each waypoint. ``None``
        uses the package's one water (1500 m/s).
    water_density : float or callable, optional
        The near-seabed water density (g/cm³) the density ratios are carried
        against, or a ``(lat, lon) -> g/cm³`` callable evaluated at each
        waypoint, as every other grain-size converter takes it (a deck's
        site water: ``env.water_density`` of a
        ``fetch_environment(with_absorption=True)``). ``None`` uses the
        package's one water (1.027 g/cm³).
    roughness : float, optional
        RMS interface roughness (m) of every column. Default 0.

    Returns
    -------
    Bottom
        Range-dependent, one fluid half-space column per kept waypoint.

    Raises
    ------
    ConfigurationError
        Samples that are not one finite latitude, longitude and ϕ each, or
        a ``model`` / ``hamilton_fit`` / ``n_points`` / ``max_distance_km``
        the conversion or the transect refuses.
    DataFetchError
        No waypoint has a sample within ``max_distance_km``; the refusal names
        the distance that would reach the nearest one.

    Examples
    --------
    Three grabs along a 79 km track, five columns, each waypoint within
    25 km of a grab:

    >>> import uacpy
    >>> bottom = uacpy.data.bottom_from_samples(
    ...     lats=[45.00, 45.01, 45.00], lons=[-6.00, -5.60, -5.10],
    ...     phis=[1.5, 3.0, 7.5], start=(45.0, -6.0), end=(45.0, -5.0),
    ...     n_points=5, max_distance_km=25.0)
    >>> [column.halfspace.grain_size_phi for column in bottom.columns]
    [1.5, 3.0, 3.0, 7.5, 7.5]
    """
    who = 'bottom_from_samples'
    from uacpy.core.sediment import _canonical_grain_size_selection
    model, hamilton_fit = _canonical_grain_size_selection(
        model, hamilton_fit, who=who)
    samples = _checked_samples(lats, lons, phis, who)
    index = _sample_index(*samples)
    limit = checked_max_distance(max_distance_km, who)
    _report_sample_substitutions(
        samples[2], who, model=model, hamilton_fit=hamilton_fit,
        water_sound_speed=(None if callable(water_sound_speed)
                           else water_sound_speed))
    offsets, misses, converted = [], [], {}

    def nearest_sample_bottom(lat, lon):
        dist_km, phi, _sample_lat, _sample_lon = _nearest(index, lat, lon)
        if limit is not None and dist_km > limit:
            misses.append(dist_km)
            raise DataFetchError(
                f"{who}: the nearest sample to ({lat:.4f}, {lon:.4f}) is "
                f"{dist_km:.1f} km away, past max_distance_km={limit:g}.")
        offsets.append(dist_km)
        speed = water_sound_speed_at(water_sound_speed, lat, lon)
        rho_w = (water_density(lat, lon) if callable(water_density)
                 else water_density)
        if (phi, speed, rho_w) not in converted:
            # Reported once for every sample above, under this function's
            # name, so each sample converts through the twin that returns
            # its report rather than warning it again per ϕ; the half-space
            # is the one BoundaryProperties.from_grain_size builds.
            g, _report = _grain_size_to_geoacoustics(
                phi, model=model,
                hamilton_fit=hamilton_fit or DEFAULT_GRAIN_SIZE_ENVIRONMENT,
                water_sound_speed=speed, water_density=rho_w, who=who)
            converted[phi, speed, rho_w] = BoundaryProperties(
                acoustic_type='half-space', grain_size_phi=float(phi),
                sound_speed=g['sound_speed'], density=g['density'],
                attenuation=g['attenuation'], roughness=roughness)
        return converted[phi, speed, rho_w]

    try:
        bottom = range_dependent_bottom_along(
            nearest_sample_bottom, start, end, n_points, source_label=who,
            max_points=max_points)
    except DataFetchError as exc:
        if offsets or not misses:
            raise
        raise DataFetchError(
            f"{who}: no transect waypoint has a sample within "
            f"max_distance_km={limit:g}; the closest any waypoint comes to a "
            f"sample is {min(misses):.1f} km.",
            remediation=(f"Pass max_distance_km={np.ceil(min(misses)):g} or "
                         f"more, or leave it unset to give every waypoint "
                         f"its nearest sample.")) from exc
    far = [d for d in offsets if d > SAMPLE_OFFSET_WARN_KM]
    if limit is None and far:
        provenance_notice(
            f"{who}: {len(far)} of {len(offsets)} transect waypoints take a "
            f"sample farther than {SAMPLE_OFFSET_WARN_KM:g} km, up to "
            f"{max(far):.1f} km away. The seabed there is that sample's, not "
            f"one measured there; pass max_distance_km= to leave such "
            f"waypoints as gaps filled from the nearest covered waypoint.")
    return bottom
