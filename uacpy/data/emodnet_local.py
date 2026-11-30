"""Offline EMODnet seabed substrate (European seas + Caribbean) → ``BoundaryProperties``.

The offline, attribution-clean (**CC-BY**) European seabed backend — the local
counterpart of the live :mod:`uacpy.data.seabed` WFS fetch, parallel to the
global grain-size DB (:mod:`uacpy.data.sediment_db`). ``install.sh --data
emodnet`` downloads the harmonised EMODnet Geology seabed-substrate polygons
(Folk 5-class, 1:1M) once from the public WFS and stores them as a compact WKB
index in the cache; this module then does **offline point-in-polygon** lookups
(shapely STRtree) and maps the Folk class to a bottom with the very same
relations used by the live backend.

Coverage is European seas + Caribbean only (like the live source): a point outside the
mapped polygons raises ``DataFetchError`` so a caller's 'auto' bottom can fall
through to the global grain-size DB.
"""

import contextlib
import json
import os
import shutil
import time
from typing import Optional, Union

import numpy as np

from uacpy._log import log_message
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.core.environment import BoundaryProperties
from uacpy.data import _cache
from uacpy.core.geo import Coordinate, as_coordinate, normalize_lon
from uacpy.data._geo import checked_max_distance, checked_offset
from uacpy.data._http import http_get, unavailable_status
from uacpy.data.sediment import SeabedSample
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy.data.seabed import (
    EMODNET_WFS_URL, EMODNET_LAYER, _bottom_from_substrate,
)
from uacpy.core.sediment import DEFAULT_GRAIN_SIZE_MODEL

__all__ = ['download_emodnet_db', 'fetch_emodnet_substrate_local',
           'fetch_bottom_emodnet_local']

INDEX_FILE = 'seabed_substrate.npz'
_PAGE = 5000                        # WFS GetFeature page size (startIndex/count)
# The layer has no primary key, so GeoServer needs an explicit sort to page.
_SORT_BY = 'objectid'
#: The directory, beside the index, holding the pages of a download that has
#: not written its index yet: one file per completed page and the manifest
#: naming the query they answer. A later call resumes from it.
_STAGING_DIR = INDEX_FILE + '.pages'
_MANIFEST = 'download.json'
#: Waits (s) before each further round of requests for a page the server
#: answered "unavailable" (429 / 5xx) to through a whole ``http_get`` retry
#: ladder. The whole layer is 14 pages of 17-27 MB that the server takes
#: about ten minutes to produce, so an outage of a minute or two on one page
#: is waited out: three further rounds, 105 s of waits beside the four
#: ladders' 18.5 s each, about three minutes in all (uacpy guidance). Past
#: that the download raises, and the next call resumes from the staged pages.
_PAGE_ROUND_WAITS = (15.0, 30.0, 60.0)


def _shapely():
    """Import shapely lazily, raising a typed install hint if it is absent."""
    try:
        import shapely
        return shapely
    except ImportError as exc:                                  # pragma: no cover
        raise ConfigurationError(
            "The offline EMODnet seabed backend needs 'shapely'.",
            remediation="shapely ships with the default uacpy install; reinstall "
                        "with `pip install -e .`, or `pip install shapely`.",
        ) from exc


def download_emodnet_db(cache_dir=None, *, base_url: str = EMODNET_WFS_URL,
                        timeout=300.0, verbose=False):
    """Download the EMODnet seabed-substrate polygons into a local WKB index.

    Pages through the public EMODnet Geology WFS (Folk 5-class, 1:1M, EPSG:4326),
    keeps each polygon's geometry + ``folk_5cl`` code, and writes
    ``<cache>/emodnet/seabed_substrate.npz`` — the file the offline backend
    reads. Returns the written path.

    The index is three plain arrays, so it loads with ``allow_pickle=False``:
    ``codes`` (int32, one Folk class per polygon), ``wkb`` (uint8, every
    polygon's WKB concatenated) and ``offsets`` (int64, ``n + 1`` cut points
    into ``wkb``). WKB is the compact serialisation shapely reads, so the
    polygons need no other encoding.

    ``cache_dir`` defaults to the offline cache's ``emodnet`` directory.

    Paging follows the server's own count: pages continue until the
    ``numberMatched`` (or GeoServer ``totalFeatures``) the first page reports
    is reached, so a server that caps a page below the requested size still
    yields every polygon; without a reported count, pages continue until an
    empty one. Paging that ends short of the reported count raises
    ``DataFetchError`` and writes nothing, since a partial index would be read
    as the whole of Europe from then on.

    The download is resumable. Each completed page is kept in a staging
    directory beside the index (``seabed_substrate.npz.pages``) until the
    index is written, then removed with it. A page the server answers
    "unavailable" to (HTTP 429 / 5xx) through every retry, or answers with
    something other than a feature collection (an error object, markup,
    JSON cut short), is asked for again after 15, 30 and 60 s; past that the
    call raises ``DataFetchError``, the index is not written, and the next
    call starts from the first page not yet staged. With no page staged, an
    answer that does not begin as JSON raises at once: the address is taken
    for a wrong endpoint. Pages staged for another endpoint, layer or page
    size, or under another server count, are discarded rather than reused. One
    download runs into a cache directory at a time: a second one started
    while it runs raises ``DataFetchError`` (where the platform has
    ``flock``).

    ``base_url`` is the WFS endpoint every page is requested from (default
    :data:`uacpy.data.seabed.EMODNET_WFS_URL`), the same keyword the live
    fetchers in :mod:`uacpy.data.seabed` take, so a mirror of the service
    builds the same index.

    Parameters
    ----------
    cache_dir : str or Path, optional
        Directory to write into; ``None`` is the dataset's own directory under
        the cache root (:func:`dataset_root`).
    base_url : str, optional
        The WFS endpoint every page is requested from. Default the EMODnet
        Geology server.
    timeout : float, optional
        Network timeout in seconds. Default 300.
    verbose : bool or str, optional
        Logging gate passed through to ``log_message``.
    """
    shapely = _shapely()
    dest = _cache.prepare_download(
        'emodnet', "downloading EMODnet seabed substrate (Folk 5cl, 1:1M)",
        cache_dir=cache_dir, verbose=verbose, log_tag='seabed')
    with _one_download_into(dest):
        out = _download_index(shapely, dest, base_url=base_url,
                              timeout=timeout, verbose=verbose)
    _cache.invalidate_grids()          # the next read picks up the new index
    return out


@contextlib.contextmanager
def _one_download_into(dest):
    """Hold the cache directory ``dest`` for one download.

    Two downloads into one directory share its staging area: each would
    resume from the other's pages and remove them under it. An advisory
    ``flock`` on the directory's own descriptor refuses the second
    (``DataFetchError``) while the first runs, in this process or another;
    it is released with the descriptor, so a killed download leaves nothing
    to clear. Where the platform or the filesystem offers no ``flock``
    (Windows, some network mounts) the download proceeds unguarded.
    """
    try:
        import fcntl
        fd = os.open(dest, os.O_RDONLY)
    except (ImportError, OSError):
        yield
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DataFetchError(
                f"Another EMODnet download into {dest} is running; two "
                f"would resume from and remove each other's staged pages.",
                remediation="Wait for it to finish, or pass another "
                            "cache_dir=.",
            ) from None
        except OSError:                    # a filesystem without flock
            pass
        yield
    finally:
        os.close(fd)                       # closing drops the lock


def _download_index(shapely, dest, *, base_url, timeout, verbose):
    """:func:`download_emodnet_db` once ``dest`` is held: page through the
    WFS, staging each page, and write the index."""
    staging = dest / _STAGING_DIR
    query = {'base_url': base_url, 'layer': EMODNET_LAYER,
             'sort_by': _SORT_BY, 'page_size': _PAGE}
    pages, start, matched = _staged_pages(staging, query)
    resumed = bool(pages)
    if resumed:
        log_message('seabed', f"EMODnet seabed: resuming at polygon {start} "
                    f"from the pages staged in {staging}", verbose=verbose)
    while matched is None or start < matched:
        fc = _fetch_page(base_url, start, staged=bool(pages),
                         timeout=timeout, verbose=verbose)
        reported = _number_matched(fc)
        if resumed and None not in (reported, matched) and reported != matched:
            # The layer is not the one the staged pages were cut from: its
            # polygons have moved to other start indices. A page that
            # reports no count ("unknown") says nothing either way.
            _discard(staging)
            pages, start, matched, resumed = [], 0, None, False
            continue
        resumed = False
        if start == 0:
            # The first page's count is the layer's as it stands: a count
            # staged earlier with no page under it is not carried over.
            _begin_staging(staging, query, reported)
            matched = reported
        elif matched is None:
            matched = reported
        feats = fc['features']
        if not feats:
            break
        page = _page_arrays(shapely, feats)
        _stage_page(staging, start, page, len(feats))
        pages.append(page)
        start += len(feats)
        log_message('seabed', f"EMODnet seabed: {start} polygons fetched",
                    verbose=verbose)

    if matched is not None and start != matched:
        _discard(staging)
        raise DataFetchError(
            f"EMODnet WFS paging ended at {start} of the {matched} polygons "
            f"the server reports; a partial index is not written.",
            remediation="Retry; if it repeats, the WFS paging or the layer "
                        "has changed.",
        )
    codes = np.concatenate([page[0] for page in pages] or [_NO_CODES])
    if not codes.size:
        _discard(staging)
        raise DataFetchError(
            "EMODnet WFS returned no seabed polygons.",
            remediation="Retry; the upstream WFS layout may have changed.",
        )
    lengths = np.concatenate([page[2] for page in pages])
    out = dest / INDEX_FILE
    with _cache.atomic_write(out) as part:
        # A file object, not the path: np.savez_compressed appends '.npz' to a
        # name that lacks it, and the staging name does not end in '.npz'.
        with open(part, 'wb') as fh:
            np.savez_compressed(
                fh,
                codes=codes,
                wkb=np.concatenate([page[1] for page in pages]),
                offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(
                    np.int64),
            )
    _discard(staging)
    log_message('seabed', f"EMODnet seabed substrate: {codes.size} polygons → {out}",
                verbose=verbose)
    return out


_NO_CODES = np.empty(0, dtype=np.int32)


def _fetch_page(base_url, start, *, staged, timeout, verbose):
    """The feature collection of the polygons from ``start`` on.

    One :func:`~uacpy.data._http.http_get`, repeated after each of
    :data:`_PAGE_ROUND_WAITS` while the page does not arrive: the server
    answers that it is unavailable, or answers status 200 with something
    other than a feature collection (:func:`_feature_page`). A page that has
    not arrived by the last round is a ``DataFetchError`` and leaves the
    pages staged before it in place; any other failure propagates as
    ``http_get`` raised it.

    ``staged`` says whether any page is held, from this call or an earlier
    one. With none, an answer that does not begin as JSON is a
    ``DataFetchError`` at once: an address that speaks no JSON is a wrong
    endpoint rather than an outage, and there is no page to wait for.
    """
    url = (f"{base_url}?service=WFS&version=2.0.0&request=GetFeature"
           f"&typeNames={EMODNET_LAYER}&outputFormat=application/json"
           f"&srsName=EPSG:4326&sortBy={_SORT_BY}&count={_PAGE}"
           f"&startIndex={start}")
    for wait in (*_PAGE_ROUND_WAITS, None):
        try:
            body = http_get(url, timeout=timeout, verbose=verbose,
                            source='seabed')
        except DataFetchError as exc:
            status = unavailable_status(exc)
            if status is None:
                raise
            cause = exc
            why = f"the server stayed unavailable (HTTP {status})"
            note = f"EMODnet WFS unavailable (HTTP {status})"
        else:
            page, arrived = _feature_page(body)
            if arrived is None:
                return page
            if not staged and not _begins_as_json(body):
                raise DataFetchError(
                    f"EMODnet WFS: {url} answered something other than "
                    f"JSON ({arrived}); no index is written.",
                    remediation="Check base_url=: a WFS endpoint answers "
                                "this request with a GeoJSON feature "
                                "collection. If the address is right, the "
                                "service is serving a page in its place; "
                                "call download_emodnet_db() again later.",
                )
            cause = None
            why = (f"the server answered something other than polygons "
                   f"({arrived})")
            note = "EMODnet WFS answered something other than polygons"
        if wait is None:
            raise DataFetchError(
                f"EMODnet WFS: {why} for the page of polygons from {start} "
                f"on, through {len(_PAGE_ROUND_WAITS) + 1} rounds of "
                f"requests; no index is written, and the pages fetched so "
                f"far are kept.",
                remediation="Call download_emodnet_db() again later: it "
                            "resumes from the pages already fetched.",
            ) from cause
        log_message('seabed', f"{note}; asking again for polygons from "
                    f"{start} on in {wait:.0f} s", verbose=verbose,
                    level='warning')
        time.sleep(wait)


def _begins_as_json(body):
    """Whether ``body`` starts, after a byte-order mark and white space,
    as a JSON object or array does."""
    head = body[:64]
    if isinstance(head, bytes):
        head = head.decode('utf-8', 'replace')
    return head.lstrip('\ufeff \t\r\n')[:1] in ('{', '[')


def _feature_page(body):
    """``(page, None)`` for a WFS ``body`` that is a feature collection,
    else ``(None, what arrived in its place)``.

    A feature collection is a JSON object with a list under ``features``;
    an empty list is the page past the last polygon. Markup served with
    status 200 (an OGC exception report, a maintenance or login page), a
    body cut short and a JSON error object are none of them that page: read
    as an empty one, each would end the paging short of the layer.
    """
    arrived = f"{len(body)} bytes beginning {body[:80]!r}"
    try:
        page = json.loads(body)
    except ValueError as exc:
        return None, f"{arrived}, which does not parse as JSON: {exc}"
    if not (isinstance(page, dict)
            and isinstance(page.get('features'), list)):
        return None, f"{arrived}, JSON with no list of features"
    return page, None


def _page_arrays(shapely, feats):
    """One page's polygons as ``(codes, wkb, lengths)``: the Folk class of
    each polygon that carries one (int32), their WKB concatenated (uint8)
    and each one's byte length (int64)."""
    codes, wkb = [], []
    for ft in feats:
        try:
            code = int(ft['properties']['folk_5cl'])
        except (KeyError, TypeError, ValueError):
            continue
        codes.append(code)
        wkb.append(shapely.to_wkb(shapely.geometry.shape(ft['geometry'])))
    return (np.asarray(codes, dtype=np.int32),
            np.frombuffer(b''.join(wkb), dtype=np.uint8),
            np.asarray([len(b) for b in wkb], dtype=np.int64))


def _page_file(staging, start):
    """The staged file of the page whose first polygon is ``start``."""
    return staging / f'page-{start:09d}.npz'


def _discard(staging):
    """Remove the staging area and everything in it. One that cannot be
    removed raises ``DataFetchError`` rather than being left: its pages
    would be taken for a download to resume."""
    try:
        if staging.is_symlink() or staging.is_file():
            staging.unlink()
        elif staging.is_dir():
            shutil.rmtree(staging)
    except OSError as exc:
        raise DataFetchError(
            f"The EMODnet download staging area {staging} could not be "
            f"removed ({type(exc).__name__}: {exc}).",
            remediation="Delete it by hand, then call download_emodnet_db() "
                        "again; an index already written beside it is "
                        "complete.",
        ) from exc


def _begin_staging(staging, query, matched):
    """Start an empty staging area for ``query``, whose first page reports
    ``matched`` polygons in all (``None``: no count).

    A real directory replaces whatever stood at the name: page files are
    looked up there by name on a later call, so a link pre-placed at it must
    not decide where they are written."""
    _discard(staging)
    staging.mkdir()
    with _cache.atomic_write(staging / _MANIFEST) as part:
        part.write_text(json.dumps({'query': query, 'matched': matched}))


def _stage_page(staging, start, page, n_features):
    """Keep one completed page: its arrays, and the number of features the
    server returned for it (the step to the next page's start index, which
    counts the features without a Folk class too)."""
    codes, wkb, lengths = page
    with _cache.atomic_write(_page_file(staging, start)) as part:
        with open(part, 'wb') as fh:
            np.savez(fh, codes=codes, wkb=wkb, lengths=lengths,
                     features=np.int64(n_features))


def _staged_pages(staging, query):
    """``(pages, start, matched)`` of the download a previous call left in
    ``staging``: its completed pages in order, the start index of the first
    page still to fetch, and the polygon count its first page reported.

    ``([], 0, None)``, after discarding the staging area, when there is none
    to resume: :func:`_read_staged_pages` found none, or the staging area is
    a link (the pages are written where it stands, so a link there is never
    followed)."""
    staged = (None if staging.is_symlink()
              else _read_staged_pages(staging, query))
    if staged is None:
        _discard(staging)
        return [], 0, None
    return staged


def _read_staged_pages(staging, query):
    """The ``(pages, start, matched)`` of :func:`_staged_pages` as the files
    in ``staging`` give it, or ``None`` when they are not a download to
    resume: no manifest, a manifest for another ``query`` (endpoint, layer,
    sort key, page size), or a page file that cannot be read or advances
    nothing."""
    try:
        manifest = json.loads((staging / _MANIFEST).read_text())
        if manifest['query'] != query:
            return None
        pages, start = [], 0
        while _page_file(staging, start).is_file():
            path = _page_file(staging, start)
            with _cache.reading('emodnet', path), \
                    np.load(path, allow_pickle=False) as z:
                pages.append((np.asarray(z['codes'], dtype=np.int32),
                              np.asarray(z['wkb'], dtype=np.uint8),
                              np.asarray(z['lengths'], dtype=np.int64)))
                step = int(z['features'])
            if step <= 0:
                return None
            start += step
        return pages, start, manifest['matched']
    except (OSError, ValueError, KeyError, TypeError, DataFetchError):
        return None


def _number_matched(fc):
    """The feature count a WFS GeoJSON page reports for the whole query
    (``numberMatched``, else GeoServer's ``totalFeatures``), or ``None`` when
    it reports none or ``'unknown'``."""
    for key in ('numberMatched', 'totalFeatures'):
        value = fc.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _build_index():
    """Read the cached polygons into an ``(STRtree, Folk-code array)`` pair."""
    shapely = _shapely()
    path = _cache.require('emodnet', INDEX_FILE)
    with _cache.reading('emodnet', path):
        # allow_pickle=False is passed rather than left to numpy's default:
        # this file is read straight out of the cache directory, and under
        # allow_pickle an object array in it would execute on load.
        with np.load(path, allow_pickle=False) as z:
            blob, offsets = z['wkb'], z['offsets']
            codes = np.asarray(z['codes'], dtype=int)
            # Slicing the blob is a view; only the per-polygon tobytes() copies,
            # so the 203 MB index is never held twice over.
            wkb = [blob[a:b].tobytes()
                   for a, b in zip(offsets[:-1], offsets[1:])]
        geoms = shapely.from_wkb(np.asarray(wkb, dtype=object))
    return (shapely.STRtree(geoms), codes)


@_cache.per_root_memo
def _index():
    """Build (or reuse) the STRtree + Folk-code array from the local index.

    Built through :func:`uacpy.data._cache.per_root_memo`: the polygons cost ~620 MB
    to load, so threads racing a cold memo build one copy between them rather
    than one each.
    """
    return _build_index()


def fetch_emodnet_substrate_local(point: Coordinate, *,
                                  max_distance_km: Optional[float] = None
                                  ) -> SeabedSample:
    """Offline EMODnet seabed-substrate record at a ``(lat, lon)`` point.

    Returns a :class:`~uacpy.data.SeabedSample`: the ``folk_5cl`` code as
    ``folk_class`` (scheme ``'folk5'``) and the ``'emodnet'`` provenance
    with the requested point as its data point (the polygon contains it).
    Raises ``DataFetchError`` outside the mapped polygons (European seas + Caribbean).

    Parameters
    ----------
    point : (lat, lon)
        Site coordinates in decimal degrees.
    max_distance_km : float, optional
        The offset rule's refusal distance (km). The polygon read contains
        ``point``, so the offset is 0 km and every limit passes.
    """
    limit = checked_max_distance(max_distance_km, 'fetch_emodnet_substrate_local')
    shapely = _shapely()
    lat, lon = as_coordinate(point)
    tree, codes = _index()
    hits = tree.query(shapely.Point(normalize_lon(lon), lat), predicate='intersects')
    if len(hits) == 0:
        raise DataFetchError(
            f"EMODnet has no seabed substrate at {lat:.3f}, {lon:.3f} "
            "(coverage is European seas + Caribbean only).",
            remediation="Outside that coverage, use bottom_sources='grainsize' "
                        "(global) or pass an explicit grain size (ϕ) / class via bottom=.",
        )
    # STRtree.query returns matches in no guaranteed order (it varies across
    # shapely versions), so a point on a shared polygon boundary must resolve
    # by a deterministic rule: the lowest polygon index wins.
    return SeabedSample(
        grain_size_phi=None, material=None,
        folk_class=int(codes[hits.min()]), folk_class_scheme='folk5',
        sample_point=None, distance_km=None,
        provenance=checked_offset(
            DataProvenance(source=SOURCES['emodnet'], data_point=(lat, lon),
                           requested_point=(lat, lon)),
            who='fetch_emodnet_substrate_local', warn_km=0.0,
            max_distance_km=limit))


def fetch_bottom_emodnet_local(point: Coordinate, *, roughness: float = 0.0,
                               water_sound_speed: Optional[float] = None,
                               water_density: Optional[float] = None,
                               model: str = DEFAULT_GRAIN_SIZE_MODEL,
                               hamilton_fit: Optional[str] = None,
                               verbose: Union[bool, str] = False,
                               max_distance_km: Optional[float] = None,
                               ) -> BoundaryProperties:
    """Model-ready bottom from the offline EMODnet polygon at ``(lat, lon)``.

    The cached twin of the live
    :func:`uacpy.data.seabed.fetch_bottom_emodnet` (EMODnet WFS);
    ``fetch_environment`` tries it first for ``bottom_sources='emodnet'``.
    The NCEI grain-size sample provider is
    :func:`uacpy.data.sediment_db.fetch_bottom_grainsize`, a different dataset.

    ``water_sound_speed`` (m/s)
    scales the grain-size velocity ratio to the in-situ near-seabed water;
    ``None`` uses the package's one water (1500 m/s). ``water_density``
    (g/cm³) is the near-seabed water the density ratio is carried against;
    ``None`` uses the package's one water (1.027). ``model`` picks the grain-size relations
    (``'hamilton'`` or ``'apl-uw'``).
    ``max_distance_km`` is as in :func:`fetch_emodnet_substrate_local`.
    """
    from uacpy.core.sediment import _canonical_grain_size_selection
    model, hamilton_fit = _canonical_grain_size_selection(
        model, hamilton_fit, who='fetch_bottom_emodnet_local')
    lat, lon = as_coordinate(point)
    sub = fetch_emodnet_substrate_local(point, max_distance_km=max_distance_km)
    return _bottom_from_substrate(
        sub, lat, lon, f"EMODnet (offline) folk_5cl={sub.folk_class}",
        verbose=verbose, roughness=roughness,
        water_sound_speed=water_sound_speed, water_density=water_density,
        model=model, hamilton_fit=hamilton_fit)
