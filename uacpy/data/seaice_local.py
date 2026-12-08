"""Offline NSIDC sea-ice concentration monthly climatology.

``install.sh --data seaice`` builds a **monthly climatology** of sea-ice
concentration from the NSIDC **Sea Ice Index** (G02135, NOAA@NSIDC, public
domain): for each calendar month and hemisphere it averages the monthly
concentration grids over a recent reference period, and caches the 12 grids per
pole. This module then returns the climatological ice concentration at a point
and month — the local, offline analogue of WOA23 (also a monthly climatology),
not a per-date observation.

Sea ice matters acoustically at high latitudes: it replaces the wind-roughened
free surface with an ice cover (different scattering, suppressed wind noise).
:func:`sea_ice_surface` turns a fetched concentration into the elastic
``BoundaryProperties`` an ice canopy presents to the water column, and
:func:`fetch_sea_ice_surface` does the fetch-and-convert in one call (used by
``fetch_environment(surface_sources='seaice')``).

The grids are NSIDC polar-stereographic GeoTIFFs (North EPSG:3411, South
EPSG:3412, 25 km); reading them needs ``tifffile`` and the lon/lat → polar
reprojection needs ``pyproj`` (both default uacpy dependencies).
"""

import dataclasses
import datetime as _dt
import functools
import io
import warnings
from typing import Optional

import numpy as np

from uacpy._log import log_message
from uacpy.core._export import ExportRecord, read_only
from uacpy.core._plotting import plotter
from uacpy.core.environment import BoundaryProperties
from uacpy.core.exceptions import (
    ConfigurationError, DataFetchError, IOWarning,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.data import _cache
from uacpy.core.geo import (
    Coordinate, as_coordinate, normalize_lon, great_circle_km,
)
from uacpy.data._geo import (
    AlongTrack, along_track_waypoints, require_month, ring_offsets,
    run_boundary_indices, auto_budget, checked_max_points, checked_n_points,
    checked_explicit_n_points, checked_max_distance, checked_offset,
)
from uacpy.data._http import http_get
from uacpy.core.geo import parse_date
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy.data._provenance_notice import (one_provenance_notice,
                                           provenance_fallback)

__all__ = ['download_seaice_db', 'fetch_sea_ice_concentration',
           'fetch_sea_ice_concentration_transect', 'SeaIceGrid', 'fetch_sea_ice_grid',
           'sea_ice_pixel', 'sea_ice_surface', 'fetch_sea_ice_surface',
           'fetch_sea_ice_surface_transect', 'SEA_ICE_TYPICAL_ROUGHNESS',
           'climatology_period']

# Sea-ice canopy as a homogeneous elastic surface. Canonical Arctic pack-ice
# values from Jensen, Kuperman, Porter & Schmidt, *Computational Ocean
# Acoustics* (the ice cover modelled as a homogeneous elastic medium): cp 3500
# m/s, cs 1800 m/s, αp 0.4 dB/λ, αs 1.0 dB/λ ("realistic attenuations of
# 0.4 dB/λ for compressional waves and 1.0 dB/λ for shear waves"). Typical
# ranges (Etter, *Underwater Acoustic Modeling*): cp 1300-3900, cs 1400-1900
# m/s. COA §4.10.4 gives the speeds (Figs. 4.22, 4.24 captions) and the
# attenuations (with Fig. 4.23) to a 4 m thick plate and states no density;
# the 0.9 g/cm³ is the 900 kg/m³ COA §8.5.7 gives for the same 4 m,
# 3500 / 1800 m/s ice plate. sea_ice_surface
# builds them into an elastic half-space, the plate's thick-ice limit (its
# docstring states where that holds).
SEA_ICE_COMPRESSIONAL_SPEED = 3500.0       # m/s
SEA_ICE_SHEAR_SPEED = 1800.0               # m/s
SEA_ICE_DENSITY = 0.9                      # g/cm³
SEA_ICE_COMPRESSIONAL_ATTENUATION = 0.4    # dB/wavelength
SEA_ICE_SHEAR_ATTENUATION = 1.0            # dB/wavelength
# NSIDC's ice-edge definition for its extent statistics: ≥15 % concentration
# counts as ice-covered (NSIDC Sea Ice Index, G02135, user guide). Taking it
# as the switch between open water and a full elastic canopy is uacpy
# guidance, not an acoustic criterion: Etter §2.4.2 separates pack ice, the
# marginal ice zone and open ocean with no concentration bound.
SEA_ICE_EDGE_CONCENTRATION = 0.15

INDEX_FILE = 'seaice_climatology.npz'
_BASE_URL = 'https://noaadata.apps.nsidc.org/NOAA/G02135'
_MONTHS = ['01_Jan', '02_Feb', '03_Mar', '04_Apr', '05_May', '06_Jun',
           '07_Jul', '08_Aug', '09_Sep', '10_Oct', '11_Nov', '12_Dec']
# Fixed NSIDC Sea Ice Polar Stereographic grids, 25 km pixels. ``x0``/``y0`` are
# the outer corner of cell (0, 0) in projected metres — x0 the western edge and
# y0 the *northern* (maximum-y) edge, so rows count southward as y decreases.
# ``shape`` is the (rows, columns) of the cached grids, 448 x 304 (N) and
# 332 x 316 (S) (the NSIDC Polar Stereographic grid definitions: 304 x 448
# cells north and 316 x 332 south); under these origins the
# pole projects to (0, 0) and lands mid-grid, at cell (234, 154) and (174, 158).
# Both origins are whole multiples of the 25 km pixel, so the pole sits exactly
# on a cell *corner* and _rowcol's floor() picks the cell south-east of it.
_GRID = {
    'N': {'epsg': 'EPSG:3411', 'x0': -3850000.0, 'y0': 5850000.0, 'px': 25000.0,
          'shape': (448, 304)},
    'S': {'epsg': 'EPSG:3412', 'x0': -3950000.0, 'y0': 4350000.0, 'px': 25000.0,
          'shape': (332, 316)},
}
# The unobserved cap near the pole; uacpy guidance fills it as full cover.
_POLE_HOLE = 2510
# Codes <= 1000 are concentration in tenths of a percent (1000 = 100 %, hence
# the /1000 in _to_fraction); higher codes are flags, not data.
_MAX_CONC = 1000
_HEMI_DIR = {'N': 'north', 'S': 'south'}


def _monthly_url(hemi, year, month, base_url=_BASE_URL):
    return (f"{base_url}/{_HEMI_DIR[hemi]}/monthly/geotiff/{_MONTHS[month - 1]}/"
            f"{hemi}_{year}{month:02d}_concentration_v4.0.tif")


def _to_fraction(arr):
    """NSIDC coded concentration → fraction 0-1 (land/coast → NaN)."""
    f = np.full(arr.shape, np.nan, dtype=np.float32)
    valid = arr <= _MAX_CONC
    f[valid] = arr[valid].astype(np.float32) / 1000.0
    f[arr == _POLE_HOLE] = 1.0
    return f


def download_seaice_db(cache_dir=None, *, years=None, base_url: str = _BASE_URL,
                       timeout=120.0, verbose=False):
    """Build the monthly sea-ice climatology from NSIDC grids and cache it.

    Averages the monthly concentration GeoTIFFs over ``years`` per hemisphere
    and month into ``seaice_climatology.npz``: one ``(12, H, W)`` float32 array
    under ``'N'`` and ``'S'``. A month missing from a year is skipped.

    Parameters
    ----------
    cache_dir : str or path-like, optional
        Directory to write into. Default is None: ``dataset_root('seaice')``.
    years : iterable of int, optional
        Calendar years to average. Default is None: the five most recent
        complete years (uacpy guidance).
    base_url : str, optional
        The root the per-month paths hang off, in NSIDC's own layout (a
        mirror). Default is ``'https://noaadata.apps.nsidc.org/NOAA/G02135'``.
    timeout : float, optional
        Network timeout of each grid request, s. Default is 120.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.

    Returns
    -------
    pathlib.Path
        The climatology file written.

    Raises
    ------
    DataFetchError
        No grid of a hemisphere's first year answers (the server is taken as
        down); a month with no grid at all.

    Warns
    -----
    IOWarning
        A month averaged over fewer years than asked; a grid skipped.

    See Also
    --------
    fetch_sea_ice_concentration : Reads it.
    dataset_root : Where it is written.

    Examples
    --------
    >>> import uacpy
    >>> path = uacpy.data.download_seaice_db()  # doctest: +SKIP
    >>> uacpy.data.dataset_root('seaice').name
    'seaice'
    """
    import tifffile
    if years is None:
        end = _dt.date.today().year - 1
        years = range(end - 4, end + 1)
    years = list(years)
    # The banner names the year span, so the reference period is resolved
    # before the directory is announced.
    dest = _cache.prepare_download(
        'seaice', f"building NSIDC sea-ice climatology over {years[0]}-"
        f"{years[-1]} (~{len(years) * 24} monthly grids)",
        cache_dir=cache_dir, verbose=verbose)

    climo = {}
    for hemi in ('N', 'S'):
        stacks = [[] for _ in range(12)]
        for iy, year in enumerate(years):
            for m in range(1, 13):
                try:
                    blob = http_get(_monthly_url(hemi, year, m, base_url),
                                    timeout=timeout, verbose=False,
                                    source='seaice')
                    arr = tifffile.imread(io.BytesIO(blob))
                except Exception:               # noqa: BLE001 — skip missing
                    continue
                stacks[m - 1].append(_to_fraction(arr))
            # An entire year sweep with nothing fetched (12 of 12 failures)
            # is the unreachable-server signature; the remaining years would
            # spend ~4 retries per grid reaching the same place, so the
            # build stops here and says so.
            if iy == 0 and not any(stacks):
                raise DataFetchError(
                    f"No NSIDC sea-ice grids for hemisphere {hemi} in the "
                    f"whole {year} sweep (12 of 12 fetches failed); "
                    f"stopping before the remaining {len(years) - 1} "
                    f"year(s).",
                    remediation="Retry when noaadata.apps.nsidc.org "
                                "answers, or pass a `years` range that "
                                "starts on an available year.",
                )
        # The download loop above skips a grid it cannot fetch or decode, so a
        # month can be averaged over fewer years than were asked for. Only a
        # month with nothing at all raises; a partial month is a valid but
        # thinner climatology, and staying silent about it would present a
        # one-year mean as the multi-year mean the caller requested.
        short = [(m + 1, len(stacks[m])) for m in range(12)
                 if 0 < len(stacks[m]) < len(years)]
        if short:
            detail = ', '.join(f"{m}: {n}/{len(years)}" for m, n in short)
            warnings.warn(
                f"download_seaice_db: hemisphere {hemi} averaged "
                f"{len(short)} of 12 months over fewer years than requested "
                f"({detail}) — grids that could not be fetched or decoded "
                f"were skipped. The climatology is usable but thinner than "
                f"{years[0]}-{years[-1]} implies.",
                IOWarning, skip_file_prefixes=USER_FRAME_SKIP)
        months = []
        for m in range(12):
            if not stacks[m]:
                raise DataFetchError(
                    f"No NSIDC sea-ice grids found for hemisphere {hemi}, "
                    f"month {m + 1} over {years}.",
                    remediation="Retry, or pass a different `years` range.",
                )
            # Land and coast cells are NaN in every monthly grid (the
            # pole hole is not: it is filled at 1.0, see _to_fraction), so
            # their climatology is NaN. The mean over the observed years is
            # np.nanmean's sum / count, divided only where a year observed
            # the cell: np.nanmean itself warns "Mean of empty slice" there,
            # and silencing that would take a warnings.catch_warnings window,
            # which edits the process-global filter list for every thread.
            stack = np.stack(stacks[m])
            missing = np.isnan(stack)
            total = np.where(missing, 0.0, stack).sum(axis=0)
            count = (~missing).sum(axis=0)
            months.append(np.divide(total, count,
                                    out=np.full(total.shape, np.nan),
                                    where=count > 0))
        climo[hemi] = np.stack(months).astype(np.float32)    # (12, H, W)
        log_message('seaice', f"hemisphere {hemi}: {climo[hemi].shape}",
                    verbose=verbose)

    out = dest / INDEX_FILE
    with _cache.atomic_write(out) as part:
        # A file object, not the path: np.savez_compressed appends '.npz' to a
        # name that lacks it, and the staging name does not end in '.npz'.
        with open(part, 'wb') as fh:
            # ``years`` records the reference period. The default is derived
            # from date.today() at BUILD time, so without it the vintage of a
            # cache differs per build and cannot be recovered from the file.
            np.savez_compressed(fh, years=np.asarray(years, dtype=np.int32),
                                **climo)
    _cache.invalidate_grids()
    log_message('seaice', f"sea-ice climatology cached → {out}", verbose=verbose)
    return out


def _pyproj_transformer(epsg, *, backend='sea-ice'):
    """EPSG:4326 → ``epsg`` transformer; ``backend`` names the caller in the
    missing-pyproj error. Also serves :mod:`uacpy.data.diesing_local`'s
    Wagner IV projection."""
    try:
        from pyproj import Transformer
    except ImportError as exc:                                  # pragma: no cover
        raise ConfigurationError(
            f"The offline {backend} backend needs 'pyproj'.",
            remediation="pyproj ships with the default uacpy install; reinstall "
                        "with `pip install -e .`, or `pip install pyproj`.",
        ) from exc
    return Transformer.from_crs("EPSG:4326", epsg, always_xy=True)


def _build_model():
    """Read the cached climatology and pair it with the two projections."""
    path = _cache.require('seaice', INDEX_FILE)
    with _cache.reading('seaice', path):
        # allow_pickle=False is passed rather than left to numpy's default:
        # this file is read straight out of the cache directory, and under
        # allow_pickle an object array in it would execute on load.
        with np.load(path, allow_pickle=False) as z:
            climo = {h: z[h] for h in ('N', 'S')}
            # The years averaged, which download_seaice_db writes: the
            # climatology's reference period.
            years = [int(y) for y in z['years']]
    result = {'tf': {h: _pyproj_transformer(_GRID[h]['epsg']) for h in ('N', 'S')}}
    result.update(climo)
    result['years'] = years
    return result


def climatology_period():
    """Reference period of the installed climatology: a string such as
    ``'2019-2023 (climatology)'`` for the provenance ``data_date``."""
    years = _model()['years']
    return f"{min(years)}-{max(years)} (climatology)"


@_cache.per_root_memo
def _model():
    """Load (or reuse) the sea-ice climatology and its projections.

    Built through :func:`uacpy.data._cache.per_root_memo`, so threads racing a cold
    memo load the file once between them rather than once each.
    """
    return _build_model()


def _rowcol(model, hemi, lat, lon):
    """``(row, col)`` of a point in hemisphere ``hemi``, or ``None`` if outside.

    ``x0``/``y0`` are the outer corner of the corner cell, so the cell containing
    the point is floor(), not round() (which would bias it half a cell).
    """
    g = _GRID[hemi]
    x, y = model['tf'][hemi].transform(normalize_lon(lon), lat)
    col = int(np.floor((x - g['x0']) / g['px']))
    row = int(np.floor((g['y0'] - y) / g['px']))
    _, height, width = model[hemi].shape
    if not (0 <= row < height and 0 <= col < width):
        return None
    return row, col


# How far the search for an observed cell may wander, in grid cells (25 km each).
# NSIDC withholds a concentration at its coastline class (code 2530) because of
# land spillover in the passive-microwave footprint, not because the cell is dry,
# and `_to_fraction` cannot keep that class apart from true land (2540) once the
# climatology is averaged — both are NaN. So an unobserved cell with an observed
# ocean neighbour is treated as ocean and takes that neighbour's value, while a
# cell with no observed neighbour stays unobserved and raises. Same construct and
# the same reasoning as `sound_speed._WET_CELL_SEARCH_RINGS` (uacpy guidance);
# kept small so an inland request still fails rather than silently sampling a
# distant sea.
_OBSERVED_CELL_SEARCH_RINGS = 2


def _observed_at(grid, row, col, rank=None):
    """``(concentration, cell)`` at ``(row, col)`` or its nearest observed
    neighbour.

    ``cell`` is the ``(row, col)`` the value actually came from, so the caller
    can tell a substitution from a direct hit. ``rank(row, col)`` orders the
    candidate cells — the projected distance from the requested point, from
    :func:`_concentration`. Returns ``(NaN, None)`` when no
    cell within :data:`_OBSERVED_CELL_SEARCH_RINGS` carries a value, which is
    the signature of genuine land.
    """
    value = grid[row, col]
    if np.isfinite(value):
        return float(value), (row, col)
    height, width = grid.shape
    cells = [(row + dr, col + dc)
             for radius in range(1, _OBSERVED_CELL_SEARCH_RINGS + 1)
             for dr, dc in ring_offsets(radius)
             if 0 <= row + dr < height and 0 <= col + dc < width]
    # Nearest to the REQUEST point when the caller says where that is; ring
    # order otherwise (its ties break in file order).
    if rank is not None:
        cells.sort(key=lambda rc: rank(*rc))
    for r, c in cells:
        candidate = grid[r, c]
        if np.isfinite(candidate):
            return float(candidate), (r, c)
    return float('nan'), None


def _cell_center(model, hemi, row, col):
    """``(lat, lon)`` of the centre of grid cell ``(row, col)``.

    ``x0``/``y0`` anchor the outer corner of cell (0, 0), so the centre sits
    half a pixel inside it; rows count southward as y decreases.
    """
    g = _GRID[hemi]
    x = g['x0'] + (col + 0.5) * g['px']
    y = g['y0'] - (row + 0.5) * g['px']
    lon, lat = model['tf'][hemi].transform(x, y, direction='INVERSE')
    return float(lat), float(lon)


def _cell_half_diagonal_km(model, hemi, row, col):
    """Ground distance (km) from the centre of cell ``(row, col)`` to its
    farthest corner: the farthest a point inside the cell stands from the
    centre. The 25 km cell is 25 km on the ground only at the projection's
    true-scale latitude (70°), so the corners are unprojected rather than
    taking half of hypot(25, 25)."""
    g = _GRID[hemi]
    lat_c, lon_c = _cell_center(model, hemi, row, col)
    corners = [model['tf'][hemi].transform(g['x0'] + (col + dc) * g['px'],
                                           g['y0'] - (row + dr) * g['px'],
                                           direction='INVERSE')
               for dr in (0, 1) for dc in (0, 1)]
    return max(float(great_circle_km(lat_c, lon_c, la, lo))
               for lo, la in corners)


def _concentration(lat, lon, month):
    """``(concentration, (lat, lon) of the cell read, half-diagonal km of
    the point's own cell)`` at a point: the cell holding it, or its nearest
    observed neighbour; ``(0.0, None, None)`` outside the polar grids, where
    no cell is read."""
    m = _model()
    hemi = 'N' if lat >= 0 else 'S'
    rc = _rowcol(m, hemi, lat, lon)
    if rc is None:
        return 0.0, None, None                  # outside the polar grid → ice-free
    # Squared projected distance from the requested point to a cell centre,
    # so the substitute is the observed cell nearest the REQUEST, not the
    # first in ring order.
    g = _GRID[hemi]
    x, y = m['tf'][hemi].transform(normalize_lon(lon), lat)

    def rank(r, c):
        return ((g['x0'] + (c + 0.5) * g['px'] - x) ** 2
                + (g['y0'] - (r + 0.5) * g['px'] - y) ** 2)

    value, cell = _observed_at(m[hemi][month - 1], *rc, rank=rank)
    # The cell the value came from is the data point: a substitute for an
    # unobserved cell (up to _OBSERVED_CELL_SEARCH_RINGS cells, 50 km) stands
    # past the own cell's half-diagonal, which the offset rule reports.
    if cell is None:
        return value, None, None
    return (value, _cell_center(m, hemi, *cell),
            _cell_half_diagonal_km(m, hemi, *rc))


def _sea_ice_reading(point, date, month, who):
    """``(concentration, 'seaice' DataProvenance with the cell read, the
    offset (km) past which the cell read is not the point's own)`` at a
    point, before the offset rule; raises DataFetchError at an inland point."""
    lat, lon = as_coordinate(point)
    if date is not None and month is not None:
        raise ConfigurationError(
            f"{who}: pass either date= or month=, not both.")
    if date is not None:
        month = parse_date(date).month
    if month is None:
        raise ConfigurationError(
            f"{who}: a date= or month= (1-12) is required.")
    conc, cell, own_km = _concentration(lat, lon, require_month(month, who))
    if not np.isfinite(conc):
        raise DataFetchError(
            f"NSIDC sea ice has no ocean value at {lat:.3f}, {lon:.3f}, nor "
            f"within {_OBSERVED_CELL_SEARCH_RINGS} grid cells of it — the point "
            f"is inland.",
            remediation="Pick an offshore point.",
        )
    return (float(conc),
            dataclasses.replace(_provenance((lat, lon)), data_point=cell,
                                point_kind='cell'),
            0.0 if own_km is None else own_km)


def _sea_ice_at(point: Coordinate, *, date=None, month: Optional[int] = None,
               max_distance_km: Optional[float] = None,
               who: str = 'fetch_sea_ice_concentration'):
    """``(concentration, the 'seaice' DataProvenance of the cell read)``,
    through the offset rule: a warning when an unobserved cell took its
    nearest observed neighbour's value, a refusal past ``max_distance_km``.
    Raises as :func:`fetch_sea_ice_concentration` does."""
    conc, prov, warn_km = _sea_ice_reading(point, date, month, who)
    return conc, checked_offset(prov, who=who, warn_km=warn_km,
                                max_distance_km=max_distance_km)


def fetch_sea_ice_concentration(point: Coordinate, *, date=None,
                                month: Optional[int] = None,
                                max_distance_km: Optional[float] = None) -> float:
    """Fetch the climatological sea-ice concentration at one point, 0 to 1.

    Outside the polar grids 0.0 (ice-free). A cell NSIDC leaves unobserved
    (coastal spillover) takes its nearest observed neighbour's value. Raw: no
    provenance (:func:`fetch_sea_ice_surface` records it).

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    date : str or datetime.date, optional
        A date whose month selects the climatology; not with ``month``.
        Default is None.
    month : int, optional
        The month, 1 to 12; not with ``date``. Default is None.
    max_distance_km : float, optional
        Refuse the cell read farther than this, km. Default is None: no limit
        beyond the warning.

    Returns
    -------
    float
        The concentration, 0 to 1.

    Raises
    ------
    ConfigurationError
        Without a code: both ``date`` and ``month``, or neither; a month not an
        integer 1 to 12; a ``max_distance_km`` not None or positive; the
        ``seaice`` cache not installed (``MissingCacheError``, ``./install.sh
        --data seaice``).
    DataFetchError
        No observed cell near the point (inland); the neighbour farther than
        ``max_distance_km``.

    Warns
    -----
    ProvenanceWarning
        The value is a neighbouring cell's, with its distance.

    See Also
    --------
    fetch_sea_ice_surface : The concentration as a top boundary.
    fetch_sea_ice_grid : A whole hemisphere.

    Examples
    --------
    >>> import uacpy
    >>> c = uacpy.data.fetch_sea_ice_concentration(
    ...     (80.0, 0.0), month=3)  # doctest: +SKIP
    >>> uacpy.data.SOURCES['seaice'].commercial_use
    True
    """
    return _sea_ice_at(point, date=date, month=month,
                      max_distance_km=checked_max_distance(
                          max_distance_km, 'fetch_sea_ice_concentration'))[0]


#: Representative RMS roughness (m) of the underside of Arctic pack ice, for
#: callers who want the canopy scattering rather than the smooth plate. uacpy
#: guidance: the ice cover is "characterized by significant roughness as well
#: as many discrete features such as ridges with keels" (Computational Ocean
#: Acoustics §4.10.4), so no single number describes it, and this one is a
#: starting point to vary, not a measured or published value. Site estimates
#: of the under-ice roughness (standard deviation of the ice depth) are charted
#: in Etter §5.4.4.2, Fig. 5.11 (from Buck 1985).
SEA_ICE_TYPICAL_ROUGHNESS = 1.0


def sea_ice_surface(
    concentration: float, *,
    threshold: float = SEA_ICE_EDGE_CONCENTRATION,
    roughness: float = 0.0,
) -> Optional[BoundaryProperties]:
    """Return the elastic top boundary an ice concentration presents.

    At or above ``threshold``, a homogeneous pack-ice half-space: 3500 m/s,
    shear 1800 m/s, 0.4 and 1.0 dB/λ, 0.9 g/cm³. Below it, or for a NaN
    concentration, open water.

    Parameters
    ----------
    concentration : float
        Ice concentration, 0 to 1.
    threshold : float, optional
        Lowest concentration taken as ice cover, a fraction 0 to 1 (NSIDC's
        ice edge, uacpy guidance). Default is 0.15.
    roughness : float, optional
        RMS roughness of the ice underside, m;
        :data:`~uacpy.data.SEA_ICE_TYPICAL_ROUGHNESS` scatters. Default is 0.0.

    Returns
    -------
    BoundaryProperties or None
        The ice half-space, or None: keep the free-surface default.

    Raises
    ------
    ConfigurationError
        Without a code: ``threshold`` not a fraction in [0, 1] (15 is refused,
        not rescaled).

    See Also
    --------
    fetch_sea_ice_surface : From a fetched concentration.
    SEA_ICE_TYPICAL_ROUGHNESS : A starting roughness.

    Examples
    --------
    >>> import uacpy
    >>> uacpy.data.sea_ice_surface(0.8).shear_speed
    1800.0
    >>> uacpy.data.sea_ice_surface(0.1) is None
    True
    """
    if not (np.isfinite(threshold) and 0.0 <= threshold <= 1.0):
        raise ConfigurationError(
            f"sea_ice_surface: threshold={threshold!r} is not a concentration "
            f"fraction in [0, 1].",
            remediation="Pass the lowest ice concentration taken as ice "
                        "cover as a fraction, e.g. 0.15 for 15 %.")
    if not np.isfinite(concentration) or concentration < threshold:
        return None
    return BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=SEA_ICE_COMPRESSIONAL_SPEED,
        shear_speed=SEA_ICE_SHEAR_SPEED,
        density=SEA_ICE_DENSITY,
        attenuation=SEA_ICE_COMPRESSIONAL_ATTENUATION,
        shear_attenuation=SEA_ICE_SHEAR_ATTENUATION,
        roughness=float(roughness),
    )


def fetch_sea_ice_surface(
    point: Coordinate, *, date=None, month: Optional[int] = None,
    threshold: float = SEA_ICE_EDGE_CONCENTRATION,
    roughness: float = 0.0,
    max_distance_km: Optional[float] = None,
) -> Optional[BoundaryProperties]:
    """Fetch the climatological ice cover at one point as a top boundary.

    :func:`fetch_sea_ice_concentration` then :func:`sea_ice_surface`; what
    ``fetch_environment(surface_sources='seaice')`` uses.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    date : str or datetime.date, optional
        A date whose month selects the climatology; not with ``month``.
        Default is None.
    month : int, optional
        The month, 1 to 12; not with ``date``. Default is None.
    threshold : float, optional
        Lowest concentration taken as ice cover, a fraction 0 to 1 (NSIDC's
        ice edge, uacpy guidance). Default is 0.15.
    roughness : float, optional
        RMS roughness of the ice underside, m. Default is 0.0.
    max_distance_km : float, optional
        As on :func:`fetch_sea_ice_concentration`. Default is None.

    Returns
    -------
    BoundaryProperties or None
        The elastic ice half-space of :func:`sea_ice_surface` where the
        concentration is at least ``threshold``; None for open water.

    Raises
    ------
    ConfigurationError
        Without a code: both ``date`` and ``month``, or neither; a month not an
        integer 1 to 12; a ``threshold`` not a fraction; the ``seaice`` cache
        not installed (``MissingCacheError``, ``./install.sh --data seaice``).
    DataFetchError
        An inland point; the cell farther than ``max_distance_km``.

    Warns
    -----
    ProvenanceWarning
        The value is a neighbouring cell's.

    See Also
    --------
    sea_ice_surface : The conversion.
    fetch_sea_ice_surface_transect : Along a great circle.

    Examples
    --------
    >>> import uacpy
    >>> ice = uacpy.data.fetch_sea_ice_surface(
    ...     (80.0, 0.0), month=3)  # doctest: +SKIP
    >>> uacpy.data.sea_ice_surface(0.05) is None
    True
    """
    conc, prov = _sea_ice_at(point, date=date, month=month,
                            max_distance_km=checked_max_distance(
                                max_distance_km, 'fetch_sea_ice_surface'),
                            who='fetch_sea_ice_surface')
    surface = sea_ice_surface(conc, threshold=threshold, roughness=roughness)
    if surface is not None:
        surface.data_sources = (prov,)
    return surface


def _provenance(requested_point=None):
    """The ``seaice`` provenance record: the installed climatology's
    reference period and, for a point fetch, the requested point."""
    try:
        period = climatology_period()
    except (ConfigurationError, DataFetchError):
        period = None              # no readable cache: the vintage is unstated
    return DataProvenance(source=SOURCES['seaice'], data_date=period,
                          requested_point=requested_point)


@dataclasses.dataclass(frozen=True, eq=False)
class SeaIceGrid(ExportRecord):
    """Sea-ice concentration on an NSIDC polar-stereographic grid.

    What :func:`fetch_sea_ice_grid` returns. The coordinates follow from
    ``hemi``'s fixed 25 km grid; ``np.asarray(grid)`` is the concentration.

    Parameters
    ----------
    concentration : ndarray
        Concentration, 0 to 1, NaN on land or coast; shape 448 x 304 north,
        332 x 316 south, row 0 the northernmost.
    hemi : {'N', 'S'}
        The hemisphere whose grid it is.
    month : int
        The calendar month of the climatology, 1 to 12.
    provenance : DataProvenance, optional
        The climatology's record (its period in ``data_date``), which
        :func:`fetch_sea_ice_grid` always sets. Default is None: data of your
        own, no credit drawn.

    Raises
    ------
    ConfigurationError
        Without a code: ``hemi`` not ``'N'`` or ``'S'``; ``month`` not 1 to
        12; a concentration not that hemisphere's grid shape.

    See Also
    --------
    fetch_sea_ice_grid : What builds it.
    uacpy.plot.plot_sea_ice_map : Its figure.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> grid = uacpy.data.SeaIceGrid(concentration=np.zeros((448, 304)),
    ...                              hemi='N', month=3)
    >>> grid.crs, grid.x.shape
    ('EPSG:3411', (304,))
    """

    concentration: np.ndarray
    hemi: str
    month: int
    provenance: Optional[DataProvenance] = None

    _ARRAY_FIELDS = ('concentration',)
    _XARRAY_FIELDS = {'concentration': 'concentration'}

    #: The plotter that draws this record (``.plot()``).
    _plotter = 'plot_sea_ice_map'

    def __post_init__(self):
        if self.hemi not in _GRID:
            raise ConfigurationError(
                f"SeaIceGrid: hemi={self.hemi!r} is not a hemisphere of the "
                f"NSIDC grid; pass one of {tuple(_GRID)}.")
        object.__setattr__(self, 'month', require_month(self.month,
                                                        'SeaIceGrid'))
        concentration = np.asarray(self.concentration)
        shape = _GRID[self.hemi]['shape']
        if concentration.shape != shape:
            other = [h for h, g in _GRID.items()
                     if g['shape'] == concentration.shape]
            raise ConfigurationError(
                f"SeaIceGrid: the hemi={self.hemi!r} NSIDC grid is "
                f"{shape[0]} x {shape[1]} cells; got an array of shape "
                f"{concentration.shape}"
                + (f", the hemi={other[0]!r} grid." if other else "."),
                remediation=(f"Pass hemi={other[0]!r}." if other else
                             "Pass the concentration on that hemisphere's "
                             "grid, as fetch_sea_ice_grid(month, hemi=...) "
                             "returns it."))
        object.__setattr__(self, 'concentration', concentration)
        super().__post_init__()

    def __array__(self, dtype=None, copy=None):
        """The concentration array, so numpy functions take the record."""
        return np.array(self.concentration, dtype=dtype, copy=copy)

    @property
    def crs(self) -> str:
        """The grid's projection, NSIDC Sea Ice Polar Stereographic.

        ``'EPSG:3411'`` north, ``'EPSG:3412'`` south.
        """
        return _GRID[self.hemi]['epsg']

    @property
    def x(self) -> np.ndarray:
        """Projected easting of each column's cell centres, m.

        Shape ``(columns,)``.
        """
        g = _GRID[self.hemi]
        return read_only(g['x0'] + (np.arange(g['shape'][1]) + 0.5) * g['px'])

    @property
    def y(self) -> np.ndarray:
        """Projected northing of each row's cell centres, m, shape ``(rows,)``.

        Decreasing: row 0 is the northernmost.
        """
        g = _GRID[self.hemi]
        return read_only(g['y0'] - (np.arange(g['shape'][0]) + 0.5) * g['px'])

    @functools.cached_property
    def _cell_lat_lon(self):
        """``(lats, lons)`` of every cell centre, unprojected once."""
        xx, yy = np.meshgrid(self.x, self.y)
        lon, lat = _pyproj_transformer(self.crs).transform(
            xx, yy, direction='INVERSE')
        return read_only(lat), read_only(lon)

    @property
    def lats(self) -> np.ndarray:
        """Latitude of each cell centre, decimal degrees.

        The concentration's shape.
        """
        return self._cell_lat_lon[0]

    @property
    def lons(self) -> np.ndarray:
        """Longitude of each cell centre, decimal degrees, -180 to 180.

        The concentration's shape.
        """
        return self._cell_lat_lon[1]

    def plot(self, ax=None, **kwargs):
        """Draw the grid as a polar map.

        With :func:`uacpy.plot.plot_sea_ice_map`: its hemisphere places the
        graticule, transect and zoom; its credit names ``provenance``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw into. Default is None: a new figure.
        **kwargs
            Keywords of :func:`~uacpy.plot.plot_sea_ice_map`, such as
            ``transect=``, ``source_point=``, ``contours=``.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            The axes drawn in.
        """
        return plotter('plot_carrier')(self, ax=ax, **kwargs)

    def _payload(self):
        return {'concentration': (self.concentration, ('y', 'x'), '')}

    def _coords(self):
        return {'y': (self.y, 'm'), 'x': (self.x, 'm'),
                'lat': (self.lats, 'degrees_north', ('y', 'x')),
                'lon': (self.lons, 'degrees_east', ('y', 'x'))}


def fetch_sea_ice_grid(month: int, *, hemi: str = 'N') -> SeaIceGrid:
    """Fetch a whole hemisphere's monthly sea-ice climatology, for mapping.

    On the 25 km NSIDC polar-stereographic grid (north EPSG:3411, south
    EPSG:3412). The record holds its own read-only copy: ``np.array(grid)`` is
    a writeable copy, which leaves the climatology untouched.

    Parameters
    ----------
    month : int
        The month, 1 to 12.
    hemi : {'N', 'S'}, optional
        Hemisphere. Default is ``'N'``.

    Returns
    -------
    SeaIceGrid
        Concentration 0 to 1, NaN on land, with the climatology's provenance.

    Raises
    ------
    ConfigurationError
        Without a code: a month not an integer 1 to 12; ``hemi`` not ``'N'`` or
        ``'S'``; the ``seaice`` cache not installed (``MissingCacheError``,
        ``./install.sh --data seaice``).

    See Also
    --------
    SeaIceGrid : The record returned.
    sea_ice_pixel : A point's cell on the grid.

    Examples
    --------
    >>> import uacpy
    >>> grid = uacpy.data.fetch_sea_ice_grid(3)  # doctest: +SKIP
    >>> uacpy.data.dataset_root('seaice').name
    'seaice'
    """
    month = require_month(month, 'fetch_sea_ice_grid')
    if hemi not in _GRID:
        raise ConfigurationError(
            f"fetch_sea_ice_grid: hemi must be 'N'/'S'; got {hemi!r}.")
    return SeaIceGrid(concentration=_model()[hemi][month - 1].copy(),
                      hemi=hemi, month=month, provenance=_provenance())


def sea_ice_pixel(point: Coordinate, *, hemi: str = 'N'):
    """Return the ``(row, col)`` of a point in the NSIDC polar grid.

    Shares its cell arithmetic with the value lookup, so a marker lands on the
    cell :func:`fetch_sea_ice_concentration` reads.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    hemi : {'N', 'S'}, optional
        Hemisphere grid. Default is ``'N'``.

    Returns
    -------
    tuple of int or None
        ``(row, col)``, or None outside the grid.

    Raises
    ------
    ConfigurationError
        Without a code: the ``seaice`` cache not installed
        (``MissingCacheError``, ``./install.sh --data seaice``).

    See Also
    --------
    fetch_sea_ice_grid : The grid it indexes.

    Examples
    --------
    >>> import uacpy
    >>> uacpy.data.sea_ice_pixel((80.0, 0.0))  # doctest: +SKIP
    >>> uacpy.data.SEA_ICE_TYPICAL_ROUGHNESS
    1.0
    """
    lat, lon = as_coordinate(point)
    return _rowcol(_model(), hemi, lat, lon)


@one_provenance_notice(subject='the samples',
                       record="the result's .provenance")
def fetch_sea_ice_concentration_transect(start: Coordinate, end: Coordinate, *,
                                         date=None, month: Optional[int] = None,
                                         n_points=None, max_points=None,
                                         max_distance_km: Optional[float] = None,
                                         ) -> AlongTrack:
    """Fetch the sea-ice concentration along ``start`` to ``end``, 0 to 1.

    One ``'seaice'`` record per waypoint (the cell read and its offset; at a
    land waypoint the requested point alone, and a NaN value).

    Parameters
    ----------
    start, end : (float, float)
        Transect endpoints ``(lat, lon)``, decimal degrees; ranges run from
        ``start``.
    date : str or datetime.date, optional
        A date whose month selects the climatology; not with ``month``.
        Default is None.
    month : int, optional
        The month, 1 to 12; not with ``date``. Default is None.
    n_points : int or {'auto'}, optional
        Waypoints, at least 2; ``'auto'`` probes ``max_points`` and keeps one
        per 25 km NSIDC cell crossed, ends anchored. Default is None: 6 (uacpy
        guidance), within ``max_points``.
    max_points : int, optional
        The waypoints ``'auto'`` probes; an explicit ``n_points`` above an
        explicit ``max_points`` is refused. Default is None: 1000 for
        ``'auto'`` (uacpy guidance).
    max_distance_km : float, optional
        Refuse a waypoint whose cell stands farther than this, km. Default is
        None: no limit beyond the per-waypoint warning.

    Returns
    -------
    AlongTrack
        ``quantity='sea_ice_concentration'``, one record per waypoint.

    Raises
    ------
    ConfigurationError
        ``transect.coincident_endpoints``, ``transect.antipodal_endpoints``
        (``end``); without a code: an ``n_points`` not a count of at least 2,
        or above an explicit ``max_points``; both ``date`` and ``month``, or
        neither; a month not an integer 1 to 12; the ``seaice`` cache not
        installed (``MissingCacheError``, ``./install.sh --data seaice``).
    DataFetchError
        A waypoint's cell farther than ``max_distance_km``.

    Warns
    -----
    ProvenanceWarning
        One per call, listing the waypoints read from a neighbouring cell.

    See Also
    --------
    fetch_sea_ice_concentration : One point.
    fetch_sea_ice_surface_transect : The ice as a range-dependent surface.

    Examples
    --------
    >>> import uacpy
    >>> track = uacpy.data.fetch_sea_ice_concentration_transect(
    ...     (75.0, -10.0), (80.0, 0.0), month=3)  # doctest: +SKIP
    >>> uacpy.data.SOURCES['seaice'].id
    'seaice'
    """
    who = 'fetch_sea_ice_concentration_transect'
    limit = checked_max_distance(max_distance_km, who)

    def cell_of(lat, lon):
        hemi = 'N' if lat >= 0 else 'S'
        return hemi, _rowcol(_model(), hemi, lat, lon)

    lats, lons, ranges = along_track_waypoints(
        start, end, n_points, max_points, who=who, cell_of=cell_of)
    out, records = [], []
    for la, lo in zip(lats, lons):
        try:
            conc, prov, warn_km = _sea_ice_reading((la, lo), date, month, who)
        except DataFetchError:
            out.append(np.nan)                  # land along the transect
            records.append(_provenance((float(la), float(lo))))
            continue
        # Outside the try: a refusal past max_distance_km is not land.
        records.append(checked_offset(prov, who=who, warn_km=warn_km,
                                      max_distance_km=limit))
        out.append(conc)
    return AlongTrack(ranges=np.asarray(ranges), lats=np.asarray(lats),
                      lons=np.asarray(lons), data=np.asarray(out),
                      unit='1', quantity='sea_ice_concentration',
                      provenance=tuple(records))


@one_provenance_notice(subject="the ice canopy's data",
                       record='uacpy.data.citations(surface)')
def fetch_sea_ice_surface_transect(start: Coordinate, end: Coordinate, *,
                                   date=None, month: Optional[int] = None,
                                   n_points='auto', max_points=None,
                                   threshold: float = SEA_ICE_EDGE_CONCENTRATION,
                                   roughness: float = 0.0,
                                   max_distance_km: Optional[float] = None):
    """Fetch the ice cover along ``start`` to ``end`` as a ``Surface``.

    Each node is the ice where covered, else open water (vacuum), with the
    record of the cell read; the solvers collapse it, with a
    ``FallbackWarning``.

    Parameters
    ----------
    start, end : (float, float)
        Transect endpoints ``(lat, lon)``, decimal degrees; ranges run from
        ``start``.
    date : str or datetime.date, optional
        A date whose month selects the climatology; not with ``month``.
        Default is None.
    month : int, optional
        The month, 1 to 12; not with ``date``. Default is None.
    n_points : int or {'auto'}, optional
        Waypoints, used as given; ``'auto'`` probes ``max_points`` and keeps
        the samples bracketing each ice or open-water run, ends anchored.
        Default is ``'auto'``.
    max_points : int, optional
        The waypoints ``'auto'`` probes; an explicit ``n_points`` above an
        explicit ``max_points`` is refused. Default is None: 1000 for
        ``'auto'`` (uacpy guidance).
    threshold : float, optional
        Lowest concentration taken as ice cover, a fraction 0 to 1 (NSIDC's
        ice edge, uacpy guidance). Default is 0.15.
    roughness : float, optional
        RMS roughness of the ice underside, m. Default is 0.0.
    max_distance_km : float, optional
        As on :func:`fetch_sea_ice_concentration_transect`. Default is None.

    Returns
    -------
    Surface
        One node per kept waypoint, ranges from ``start``.

    Raises
    ------
    ConfigurationError
        ``transect.coincident_endpoints``, ``transect.antipodal_endpoints``
        (``end``); without a code: an ``n_points`` not a count of at least 2,
        or above an explicit ``max_points``; both ``date`` and ``month``, or
        neither; a month not an integer 1 to 12; a ``threshold`` not a
        fraction; the ``seaice`` cache not installed (``MissingCacheError``,
        ``./install.sh --data seaice``).
    DataFetchError
        A waypoint's cell farther than ``max_distance_km``.

    Warns
    -----
    ProvenanceWarning
        One per call: the waypoints read from a neighbouring cell, and the
        count of land waypoints taken as open water without a measurement.

    See Also
    --------
    fetch_sea_ice_surface : One point.
    fetch_sea_ice_concentration_transect : The concentrations alone.

    Examples
    --------
    >>> import uacpy
    >>> surface = uacpy.data.fetch_sea_ice_surface_transect(
    ...     (75.0, -10.0), (80.0, 0.0), month=3)  # doctest: +SKIP
    >>> uacpy.data.SOURCES['seaice'].id
    'seaice'
    """
    from uacpy.core.surface import Surface
    max_points = checked_max_points(max_points, 'fetch_sea_ice_surface_transect')
    n_points = checked_n_points(n_points, 'fetch_sea_ice_surface_transect',
                                allow_auto=True)
    probe_n = (auto_budget(max_points) if n_points == 'auto'
               else checked_explicit_n_points(n_points, max_points,
                                              'fetch_sea_ice_surface_transect'))
    track = fetch_sea_ice_concentration_transect(
        start, end, date=date, month=month, n_points=probe_n,
        max_distance_km=max_distance_km)
    ranges, conc = track.ranges, track.data
    n_no_data = int(np.count_nonzero(~np.isfinite(np.asarray(conc, float))))
    if n_no_data:
        provenance_fallback(
            f"fetch_sea_ice_surface_transect: {n_no_data} of {len(conc)} waypoints "
            f"have no NSIDC concentration (land / unobserved cells) and are "
            f"classified as open water — no-data nodes, not measured "
            f"open water.")
    nodes = []
    for r, c, record in zip(ranges, conc, track.provenance):
        c = 0.0 if not np.isfinite(c) else float(c)
        bp = sea_ice_surface(c, threshold=threshold, roughness=roughness) \
            or BoundaryProperties(acoustic_type='vacuum')
        bp.data_sources = (record,)
        nodes.append((float(r), bp))
    if n_points == 'auto':
        # Identity = the boundary kind (homogeneous ice canopy vs open-water
        # vacuum); keep the samples bracketing each zone change plus the
        # endpoints, so the nearest-node Surface reproduces each edge where
        # the probe observed it.
        keys = [(bp.acoustic_type, bp.sound_speed, bp.shear_speed)
                for _, bp in nodes]
        nodes = [nodes[i] for i in run_boundary_indices(keys)]
    return Surface.coerce(nodes)
