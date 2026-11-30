"""WOA23 sound-speed fetch — GPS + date → ``SoundSpeedProfile``.

Turns a location (and, optionally, a calendar date/month) into a
depth-vs-sound-speed profile ready for ``Environment(ssp=...)``.

Temperature and salinity come from the NOAA/NCEI **World Ocean Atlas 2023**
objectively-analyzed climatology (``t_an`` / ``s_an``). ``source='woa23'``
(the default) is cache-first, as ``fetch_environment`` is: it reads the fields
from the install-time NetCDF grids (``install.sh --data woa23``) and, when they
are not installed, a single ``(lat, lon)`` water column from the NCEI THREDDS
server via the DAP ``.ascii`` response — stdlib text, no NetCDF dependency.
``source='local'`` reads the installed grids only. Sound speed is then
computed from T, S and pressure with the TEOS-10 equation (default), UNESCO
(Chen-Millero), Del Grosso or Mackenzie, all in :mod:`uacpy.core.acoustics`.

Time handling
-------------
WOA23 is a *climatology*, not a forecast: ``date``/``month`` select a monthly
climatological mean (pass neither for the annual mean), never a specific
year's conditions. WOA's own *seasonal* periods (winter…autumn) are not
reachable from here — a month inside the season is the closest equivalent.
The monthly fields only resolve the upper 1500 m; below that the annual mean
is spliced on (uacpy guidance: the installed grids hold the months and the
annual mean only), giving a full-depth, season-aware profile. For true
date-specific conditions use the Copernicus Marine source
(:mod:`uacpy.data.copernicus`).

Below the cell
--------------
A column ends at its own cell's seafloor, which on a continental slope can
sit kilometres above the seafloor at the point (a 1° shelf cell over 2000 m
of water). A fetch that knows the seafloor (``fetch_environment``, a
transect given ``seafloor=``) continues such a column with the levels of the
nearby cells that hold deeper ones in the same water, blended in at the join
(:func:`_continued_from_deeper_cells`); only below the deepest level any
nearby cell has is it extended along the pressure term
(:func:`extend_ssp_below_data`). A transect column is continued to the
deepest seafloor between its neighbouring columns, the stretch of the track
it is interpolated over (:func:`_span_reaches`).
"""

import datetime as _dt
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq

# teos10 is called directly here; every formula is reached by name through
# SOUND_SPEED_FORMULAS, which lives in core beside the equations and is
# imported rather than restated, so every fetcher resolves the same names.
from uacpy.core.acoustics.seawater import (
    DEFAULT_SOUND_SPEED_FORMULA, REFERENCE_LATITUDE, SOUND_SPEED_FORMULAS,
    canonical_formula,
    depth_to_pressure_dbar, sound_speed_at_depth,
)
from uacpy.core._export import ExportRecord
from uacpy.core.environment import SoundSpeedProfile
from uacpy.data import _cache
from uacpy.core.geo import (
    great_circle_km, Coordinate, as_coordinate, normalize_lon,
    geodesic_waypoints,
)
from uacpy.data._geo import (
    require_month, ring_offsets, run_representative_indices,
    checked_explicit_n_points, require_source, auto_budget, checked_max_points,
    checked_max_days, cut_at_first_invalid,
    checked_n_points, checked_max_distance, checked_offset, cell_half_diagonal_km,
)
from uacpy.core.geo import parse_date
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data._chain import (CACHE_BACKEND, MissingPrerequisiteError,
                               SourceChain, SourceProvider, first_answer,
                               lower_source_spec, unused_setting_notices)
from uacpy.data._http import (ServiceUnreachableError, http_get,
                              unavailable_status)
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy._log import log_message
from uacpy.data._provenance_notice import (one_provenance_notice,
                                           provenance_fallback,
                                           provenance_notice)

__all__ = ['fetch_ssp', 'fetch_ssp_transect', 'ssp_transect_sampling',
           'fetch_ts_profile', 'TSProfile',
           'extend_ssp_below_data', 'extend_column_to_seafloor',
           'deepen_with_climatology']

DEFAULT_BASE_URL = 'https://www.ncei.noaa.gov/thredds-ocean/dodsC/woa23/DATA'
DEFAULT_DECADE = 'decav'              # 1955-2022 average of all decades
#: The WOA23 grid read when ``resolution=None``: the 1° grid, the one
#: ``install.sh --data woa23`` installs.
_DEFAULT_RESOLUTION = '1.00'
WOA_FILL_THRESHOLD = 1e30             # _FillValue is 9.96921e36

# Regular cell-centred grids: (n_lat, n_lon, file_resolution_code,
# first_lat_center, step_deg). Both axes are cell-centred — the first centre
# sits half a step inside the -90 / -180 edge — so the longitude origin is
# derived as -180 + step/2 rather than tabulated (see _cell_center).
_GRIDS = {
    '1.00': (180, 360, '01', -89.5, 1.0),
    '0.25': (720, 1440, '04', -89.875, 0.25),
}


def _fetch_ssp_backend(
    point: Coordinate,
    *,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    formula: str = DEFAULT_SOUND_SPEED_FORMULA,
    resolution: str = '1.00',
    backend: str = 'opendap',
    decade: str = DEFAULT_DECADE,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    max_distance_km: Optional[float] = None,
    who: str = 'fetch_ssp',
    reach: Optional[float] = None,
    reach_of: str = 'seafloor',
) -> SoundSpeedProfile:
    """Backend of :func:`fetch_ssp`: ``backend`` is a backend token, as
    ``fetch_environment`` resolves them; ``who`` is the public function the
    offset notice names. ``reach`` is the seafloor depth (m) the profile is
    wanted down to, ``reach_of`` what the notice calls it: a column that ends
    above it is continued from the nearby cells holding deeper levels
    (:func:`_continued_from_deeper_cells`); ``None`` returns the cell's own
    column."""
    formula = canonical_formula(formula, 'fetch_ssp')
    lat, lon = as_coordinate(point)
    depths, temp, sal, lat_idx, lon_idx = _ts_profile_with_cell(
        point, date=date, month=month, resolution=resolution, source=backend,
        decade=decade, base_url=base_url, timeout=timeout, verbose=verbose,
    )
    # Mackenzie is stated in depth, so it reads the WOA23 depths directly
    # and takes no latitude; the pressure equations convert them at the
    # site latitude.
    c = np.asarray(sound_speed_at_depth(
        temp, sal, depths, formula=formula,
        latitude=None if formula == 'mackenzie' else lat), dtype=float)
    log_message(
        'sound_speed', f"WOA23 SSP at {lat:.3f}, {lon:.3f}: {depths.size} "
        f"levels, c=[{c.min():.1f}, {c.max():.1f}] m/s", verbose=verbose,
    )
    # Provenance: WOA23 is a climatology snapped to a grid cell — the actual
    # "date" is a month/annual period, and the actual coordinates are the
    # centre of the cell the column was read from: the nearest cell, or the
    # closest wet neighbour when the nearest is dry, so ``offset_km`` measures
    # the real hop.
    prov = _woa_provenance(lat, lon, lat_idx, lon_idx, resolution, date,
                           month, deepest_m=float(np.max(depths)), who=who,
                           max_distance_km=max_distance_km)
    profile = SoundSpeedProfile(depths=depths, sound_speed=c, kind='measured',
                                data_sources=(prov,), formula=formula)
    if reach is None:
        return profile
    return _continued_from_deeper_cells(
        profile, reach, point=(lat, lon), cell=(lat_idx, lon_idx), date=date,
        month=month, resolution=resolution, backend=backend, decade=decade,
        base_url=base_url, timeout=timeout, verbose=verbose, who=who,
        max_distance_km=max_distance_km, reach_of=reach_of)


@one_provenance_notice(subject="the profile's data",
                       record='uacpy.data.citations(ssp)')
def fetch_ssp(
    point: Coordinate,
    *,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    formula: str = DEFAULT_SOUND_SPEED_FORMULA,
    resolution: Optional[str] = None,
    source: Union[str, Sequence[str]] = 'woa23',
    decade: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    max_days: Optional[int] = None,
    max_distance_km: Optional[float] = None,
) -> SoundSpeedProfile:
    """Sound-speed profile at a ``(lat, lon)`` point from World Ocean Atlas
    2023, or from the first source of a chain that answers.

    Parameters
    ----------
    point : (lat, lon)
        Latitude/longitude in decimal degrees (WGS84). ``lon`` may be given
        in either ``[-180, 180]`` or ``[0, 360]``.
    date : str or datetime.date, optional
        Calendar date; only its month is used to pick the climatological
        month. Mutually exclusive with ``month``.
    month : int, optional
        Climatological month ``1``–``12``. ``None`` (and no ``date``) selects
        the annual mean.
    formula : {'teos10', 'unesco', 'delgrosso', 'mackenzie'}, optional
        Sound-speed equation. Default ``'teos10'``; see
        :func:`uacpy.core.acoustics.sound_speed_teos10` for why UNESCO
        (Chen-Millero 1977 as published) sits 0.6 m/s above it in deep water.
        ``'mackenzie'`` is :func:`uacpy.core.acoustics.sound_speed_mackenzie`,
        which is stated in depth, so it reads the WOA23 depths directly; the
        pressure equations convert the depths to pressure at the site
        latitude.
    resolution : {'1.00', '0.25'}, optional
        WOA grid spacing in degrees. ``None`` (default) is ``'1.00'``, the
        grid ``install.sh --data woa23`` installs.
    source : str or sequence of str, optional
        ``'woa23'`` (default) is cache-first, as ``fetch_environment`` is: the
        install-time WOA23 grids (``install.sh --data woa23``), else the NCEI
        THREDDS server; ``'local'`` reads the installed grids only.
        ``'copernicus'`` (Copernicus Marine) and ``'argo'`` (the nearest
        Argo cast) need ``date=``; ``'auto'`` is Argo, else Copernicus,
        else WOA23; a sequence of ids is tried in order. A chain answers
        with its first source that returns a profile, each cached first —
        the rule ``fetch_environment(ssp_sources=)`` resolves by.
    decade : str, optional
        WOA averaging period directory; ``None`` (default) is
        :data:`DEFAULT_DECADE` (``'decav'``).
    base_url : str, optional
        THREDDS root; ``None`` (default) is :data:`DEFAULT_BASE_URL`.
    timeout, verbose
        Network timeout, logging gate.
    max_days : int, optional
        The staleness guard (whole days) of the time-specific sources, as in
        :func:`uacpy.data.fetch_environment`; WOA23 does not read it. A
        fraction or a negative is refused before any fetch.
    max_distance_km : float, optional
        Refuse data standing farther than this (km) from ``point``, whichever
        source answers; ``None`` (default) sets no limit beyond the
        ``ProvenanceWarning`` a source gives when its data come from another
        cell than the point's (WOA23's wet-cell hop) or from a far sample.
        ``month``, ``resolution``, ``decade`` and ``base_url`` reach WOA23
        only (``base_url`` its THREDDS server only, not the installed
        grids), and ``max_days`` the other sources only: a set value the
        answering source does not read gives a ``FallbackWarning`` naming it.

    Returns
    -------
    SoundSpeedProfile
        1-D profile (``depths`` m, ``sound_speed`` m/s of shape
        ``(n_depth, 1)``), ready for ``Environment(ssp=...)``.

    Raises
    ------
    ConfigurationError
        Bad ``formula``/``resolution``, or both ``date`` and ``month`` given.
    DataFetchError
        Service failure, or the location is on land / has no profile. Land
        is judged by the GEBCO elevation at ``point``: the installed GEBCO
        grid, else one request to the public OpenTopoData host (throttled to
        1 request/s, 1000 requests/day; offline, a quick retry and a
        ``FallbackWarning`` that the check was skipped). ``source='local'``
        never asks the live host.
    """
    formula = canonical_formula(formula, 'fetch_ssp')
    _checked_optional_resolution(resolution, 'fetch_ssp')
    def woa23_call(backend):
        return _fetch_ssp_backend(
            point, backend=backend, date=date, month=month, formula=formula,
            resolution=resolution or _DEFAULT_RESOLUTION,
            decade=decade or DEFAULT_DECADE,
            base_url=base_url or DEFAULT_BASE_URL,
            timeout=timeout, verbose=verbose, max_distance_km=max_distance_km)

    max_distance_km = checked_max_distance(max_distance_km, 'fetch_ssp')
    max_days = _checked_optional_max_days(max_days, 'fetch_ssp')
    source = _checked_ssp_source(source, 'fetch_ssp')
    from uacpy.data.bathymetry import _refuse_a_dry_point
    _refuse_a_dry_point(point, who='fetch_ssp', cache_only=source == 'local',
                        timeout=timeout, verbose=verbose)
    if isinstance(source, str) and source in WOA_SOURCES:
        profile, backend = _woa_cache_first(source, woa23_call)
        answered = 'woa23'
    else:
        profile, (answered, backend) = _ssp_chain_fetch(
            source, (point,), woa23_call,
            dict(date=date, formula=formula, max_days=max_days,
                 max_distance_km=max_distance_km, timeout=timeout,
                 verbose=verbose, who='fetch_ssp', keyword='source'),
            who='fetch_ssp')
    _unused_ssp_settings_notices(
        'fetch_ssp', answered, backend, max_days=max_days, month=month,
        resolution=resolution, decade=decade, base_url=base_url)
    return profile


def ssp_transect_sampling(
    start: Coordinate, end: Coordinate, *,
    n_points: Union[int, str] = 'auto',
    max_points: Optional[int] = None,
    resolution: Optional[str] = None,
) -> dict:
    """Resolve *where* a WOA23 transect would sample, without fetching.

    Returns ``{'n_points', 'lats', 'lons', 'ranges'}`` — the column
    coordinates the transect fetch would use. With ``n_points='auto'`` the
    sampling reflects the **distinct WOA cells** the great-circle crosses (the
    grid cell is the sample identity, computed analytically — no network), so
    you can see how many independent columns are actually available before
    paying to fetch them. ``max_points`` is the waypoints ``'auto'`` probes
    (and thus bounds the result); an explicit ``n_points`` is used as given,
    and refused when it exceeds an explicit ``max_points`` (as in
    :func:`fetch_bathy_transect`).

    Parameters
    ----------
    start, end : (lat, lon)
        Transect endpoints in decimal degrees.
    n_points : int or 'auto', optional
        Columns, or ``'auto'`` for one per distinct WOA cell. Default
        ``'auto'``.
    max_points : int, optional
        The probe of ``'auto'`` and so the bound on its result; ``None``
        (default) is 1000 (uacpy guidance).
    resolution : str, optional
        WOA23 grid resolution in degrees, ``'1.00'`` or ``'0.25'``. ``None``
        (default) is ``'1.00'``.
    """
    return _ssp_transect_sampling(
        start, end, n_points=n_points, max_points=max_points,
        resolution=_DEFAULT_RESOLUTION if resolution is None else resolution,
        who='ssp_transect_sampling')


def _ssp_transect_sampling(start, end, *, n_points, max_points, resolution, who):
    """:func:`ssp_transect_sampling`, its refusals named after ``who``, the
    public function called."""
    if resolution not in _GRIDS:
        raise ConfigurationError(
            f"{who}: unknown resolution={resolution!r}.",
            remediation=f"Use one of {sorted(_GRIDS)}.")
    max_points = checked_max_points(max_points, who)
    n_points = checked_n_points(n_points, who, allow_auto=True)
    probe_n = (auto_budget(max_points) if n_points == 'auto'
               else checked_explicit_n_points(n_points, max_points, who))
    lats, lons, ranges = geodesic_waypoints(start, end, probe_n)
    if n_points == 'auto':
        # Identity = WOA grid cell (analytic, no fetch). Collapse runs that
        # fall in the same cell so duplicates are never fetched.
        keys = [_grid_index(la, lo, resolution)[:2]
                for la, lo in zip(lats, lons)]
        reps = run_representative_indices(keys)
    else:
        reps = list(range(probe_n))
    idx = np.asarray(reps, dtype=int)
    return {'n_points': int(idx.size), 'lats': lats[idx],
            'lons': lons[idx], 'ranges': ranges[idx]}


def _fetch_ssp_transect_backend(
    start: Coordinate,
    end: Coordinate,
    *,
    n_points: Union[int, str] = 'auto',
    max_points: Optional[int] = None,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    formula: str = DEFAULT_SOUND_SPEED_FORMULA,
    resolution: str = '1.00',
    backend: str = 'opendap',
    decade: str = DEFAULT_DECADE,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    seafloor=None,
    max_distance_km: Optional[float] = None,
    who: str = 'fetch_ssp_transect',
) -> SoundSpeedProfile:
    """Backend of :func:`fetch_ssp_transect`: ``backend`` is a backend token, as
    ``fetch_environment`` resolves them; ``who`` is the public function the
    offset notices name."""
    plan = _ssp_transect_sampling(start, end, n_points=n_points,
                                  max_points=max_points, resolution=resolution,
                                  who=who)
    lats, lons, ranges = plan['lats'], plan['lons'], plan['ranges']
    # A column is interpolated with its neighbours over the whole stretch
    # between them, so it is wanted down to the deepest seafloor of that
    # stretch, not of its own waypoint: a shelf column next to a slope one
    # is continued from deeper cells to the slope's depth.
    reaches = ([None] * len(ranges) if seafloor is None
               else _span_reaches(seafloor, ranges))
    columns = [
        _fetch_ssp_backend((la, lo), date=date, month=month, formula=formula,
                  resolution=resolution, backend=backend, decade=decade,
                  base_url=base_url, timeout=timeout, verbose=verbose,
                  max_distance_km=max_distance_km, who=who, reach=reach,
                  reach_of='seafloor the track reaches between its '
                           'neighbouring columns')
        for la, lo, reach in zip(lats, lons, reaches)
    ]
    # Extend each column to that depth BEFORE stacking: the common-axis
    # assembly flat-holds a shallower column below its deepest level, and a
    # single post-assembly extension repairs only the segment below the
    # common axis — measured -24 to -68 m/s inside the used water column on
    # a 3-column transect. A column that reaches past it is left whole.
    if seafloor is not None:
        columns = [
            _extended_to(col, reach, latitude=la)
            for col, reach, la in zip(columns, reaches, lats)
        ]
    log_message(
        'sound_speed',
        f"WOA23 range-dependent SSP: {len(columns)} columns "
        f"({'auto' if n_points == 'auto' else n_points}) over "
        f"{ranges[-1] / 1000:.1f} km", verbose=verbose,
    )
    return _assemble_range_dependent(columns, ranges)


@one_provenance_notice(subject="the profile's data",
                       record='uacpy.data.citations(ssp)')
def fetch_ssp_transect(
    start: Coordinate,
    end: Coordinate,
    *,
    n_points: Union[int, str] = 'auto',
    max_points: Optional[int] = None,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    formula: str = DEFAULT_SOUND_SPEED_FORMULA,
    resolution: Optional[str] = None,
    source: Union[str, Sequence[str]] = 'woa23',
    decade: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    seafloor=None,
    max_days: Optional[int] = None,
    max_distance_km: Optional[float] = None,
) -> SoundSpeedProfile:
    """Range-dependent sound-speed profile along ``start`` → ``end``.

    ``seafloor`` (a :class:`~uacpy.core.environment.Bathymetry`, optional)
    supplies the seafloor along the transect. The profile between two
    columns is interpolated from both, so a WOA23 column is continued, before
    the columns are stacked, down to the deepest seafloor between its
    neighbouring columns (to the ends of the track for the first and last):
    no column is held flat inside water the track crosses. A column whose
    cell ends more than 50 m above that depth (a shelf cell beside a slope)
    takes the levels of nearby cells, within two cells of its own, that hold
    deeper ones in the same water: they are blended in over the column's
    deepest :data:`CAST_BLEND` metres, and each such cell is cited in the
    profile's ``data_sources`` and named in the ``ProvenanceWarning``. Below
    the deepest level any of them has the column is extended along the
    pressure term. A column that already reaches past that depth is left
    whole — the transect's own reconciliation to the bathymetry happens
    once, on the assembled profile, in :func:`uacpy.data.fetch_environment`.
    A Copernicus column is extended along the pressure term to the seafloor
    under its own waypoint only
    (:func:`extend_column_to_seafloor`), and is held at its deepest value
    below that.

    With ``n_points='auto'`` (default) the transect is sampled at the
    **distinct WOA23 cells** the great-circle crosses: the grid cell is the
    sample identity (computed analytically via ``_grid_index`` — no network),
    consecutive waypoints in the same cell collapse, and one column is fetched
    **per distinct cell crossed**. A crossed cell with no water (a coastal
    one) takes its nearest wet cell's column, which a neighbouring crossed
    cell may also take, so two columns can come from one cell; each record
    names the cell read and its distance. This matches
    WOA's native range resolution — neither over- nor under-sampling. Pass an
    integer to sample exactly that many evenly-spaced columns instead.

    ``max_points`` is the number of waypoints ``'auto'`` probes *before* the
    reduction (the fetch budget); the result is never larger. An explicit
    ``n_points`` is used as given, and refused when it exceeds an explicit
    ``max_points``.

    Columns are placed on a common depth axis (the union of every sampled
    column's own nodes); shallower columns hold their deepest value below their
    own seafloor (constant extrapolation, the usual SSP convention). Parameters
    otherwise mirror :func:`fetch_ssp`; ``start``/``end`` are ``(lat, lon)``.
    ``source`` takes the same chain spec; Argo has no transect fetch, so a
    chain passes over it, and ``'argo'`` alone is refused. The WOA23 sampling
    described above is WOA23's; :func:`ssp_transect_sampling` resolves it without
    fetching.

    Parameters
    ----------
    start, end : (lat, lon)
        Transect endpoints in decimal degrees.
    n_points : int or 'auto', optional
        Columns, or ``'auto'`` (see above). Default ``'auto'``.
    max_points : int, optional
        The waypoints ``'auto'`` probes; ``None`` (default) is 1000 (uacpy
        guidance).
    date : str or datetime.date, optional
        Calendar date; WOA23 uses only its month. Exclusive with ``month``.
    month : int, optional
        Climatological month 1-12; ``None`` with no ``date`` is the annual
        mean.
    formula : {'teos10', 'unesco', 'delgrosso', 'mackenzie'}, optional
        Sound-speed equation. Default ``'teos10'``.
    source : str or sequence of str, optional
        As on :func:`fetch_ssp`, without ``'argo'``. Default ``'woa23'``.
    resolution : {'1.00', '0.25'}, optional
        WOA grid spacing in degrees. ``None`` (default) is ``'1.00'``.
    decade : str, optional
        WOA averaging period directory. ``None`` (default) is
        :data:`DEFAULT_DECADE` (``'decav'``).
    base_url : str, optional
        The THREDDS root. ``None`` (default) is :data:`DEFAULT_BASE_URL`,
        NCEI's WOA23 tree.
        ``month``, ``resolution``, ``decade`` and ``base_url`` reach WOA23
        only, and ``max_days`` Copernicus only: a set value the answering
        source does not read gives a ``FallbackWarning`` naming it.
    timeout : float, optional
        Per-request network timeout in seconds.
    verbose : bool or str, optional
        Logging gate passed through to ``log_message``.
    seafloor : Bathymetry, optional
        The transect's bathymetry; a column short of the seafloor it serves
        is continued to it (see above).
    max_days : int, optional
        Staleness guard (whole days) of the time-specific sources, as on
        :func:`fetch_ssp`.
    max_distance_km : float, optional
        Refuse a waypoint whose data stand farther than this (km) from it;
        ``None`` (default) sets no limit beyond the per-waypoint
        ``ProvenanceWarning``, as in :func:`fetch_ssp`.
    """
    formula = canonical_formula(formula, 'fetch_ssp_transect')
    _checked_optional_resolution(resolution, 'fetch_ssp_transect')
    max_distance_km = checked_max_distance(max_distance_km, 'fetch_ssp_transect')
    max_days = _checked_optional_max_days(max_days, 'fetch_ssp_transect')
    source = _checked_ssp_source(source, 'fetch_ssp_transect')

    def woa23_call(backend):
        return _fetch_ssp_transect_backend(
            start, end, backend=backend, n_points=n_points,
            max_points=max_points, date=date, month=month, formula=formula,
            resolution=resolution or _DEFAULT_RESOLUTION,
            decade=decade or DEFAULT_DECADE,
            base_url=base_url or DEFAULT_BASE_URL,
            timeout=timeout, verbose=verbose, seafloor=seafloor,
            max_distance_km=max_distance_km)

    if isinstance(source, str) and source in WOA_SOURCES:
        profile, backend = _woa_cache_first(source, woa23_call)
        answered = 'woa23'
    else:
        profile, (answered, backend) = _ssp_chain_fetch(
            source, (start, end), woa23_call,
            dict(date=date, n_points=n_points, max_points=max_points,
                 formula=formula, max_days=max_days, timeout=timeout,
                 verbose=verbose, seafloor=seafloor, who='fetch_ssp_transect',
                 keyword='source', max_distance_km=max_distance_km),
            who='fetch_ssp_transect')
    _unused_ssp_settings_notices(
        'fetch_ssp_transect', answered, backend, max_days=max_days,
        month=month, resolution=resolution, decade=decade, base_url=base_url)
    return profile


def _assemble_range_dependent(columns, ranges) -> SoundSpeedProfile:
    """Stack 1-D ``SoundSpeedProfile`` columns into a 2-D range-dependent one.

    The common depth axis is the union of every column's depth nodes (see the
    comment on the assembly for why an axis taken from one column loses the
    others' nodes); shallower columns hold their deepest value below their own
    seafloor (``np.interp`` constant-edge fill).
    Shared by the WOA23 and Copernicus transect fetchers. Columns are reordered
    to strictly increasing range, so a caller that supplies them out of order
    still gets a correctly-ordered range axis (the carriers assume ascending
    range). The columns' provenance is aggregated onto the assembled profile:
    one record per column, stamped with the column's range as ``range``,
    so every column's cell and offset stay on the profile. ``formula`` travels with them when
    every column agrees on it, so a later seafloor extension continues the
    assembled field under the equation that built it. A column that is itself
    range-dependent (more than one range column) raises
    ``ConfigurationError``.

    Parameters
    ----------
    columns : sequence of SoundSpeedProfile
        Range-independent profiles, one per range.
    ranges : array_like
        The range (m) of each column.
    """
    for i, col in enumerate(columns):
        n_ranges = np.asarray(col.sound_speed).shape[1]
        if n_ranges != 1:
            raise ConfigurationError(
                f"_assemble_range_dependent: column {i} has {n_ranges} range "
                f"columns; each input must be a 1-D profile.",
                remediation="Pass one single-range SoundSpeedProfile per "
                            "range in ranges.")
    ranges = np.asarray(ranges, dtype=float)
    order = np.argsort(ranges, kind='stable')
    ranges = ranges[order]
    columns = [columns[i] for i in order]
    # The union of every column's depth nodes (``from_casts``' stacking): an
    # axis taken from any ONE column drops the others' own nodes (their
    # seafloor-extension samples included), and np.interp across the gaps
    # re-flattens what the extension just fixed — measured -11 to -31 m/s.
    # The union reproduces every column exactly (residual 0.0 across 68 real
    # transects). from_casts also carries every column's provenance, stamped
    # with its range, and the formula the columns share.
    return SoundSpeedProfile.from_casts(ranges, columns)


def _woa_provenance(lat, lon, lat_idx, lon_idx, resolution, date, month, *,
                    deepest_m=None, who='fetch_ssp', max_distance_km=None):
    """The ``'woa23'`` record of a column read from cell ``(lat_idx,
    lon_idx)``: WOA23 is a climatology snapped to a grid cell — the actual
    "date" is a month/annual period, and the actual coordinates are the
    centre of the cell the column was read from (the nearest cell, or the
    closest wet neighbour when the nearest is dry), so ``offset_km`` measures
    the real hop. The offset rule (:func:`~uacpy.data._geo.checked_offset`)
    then warns when that hop leaves the cell holding the point, and refuses
    past ``max_distance_km``. A monthly column reaching below the 1500 m the
    monthly fields stop at (``deepest_m``, the column's deepest level) was
    continued by the annual mean, and the record says so: ``split_depth``
    and ``period_below``."""
    prov = _woa_record(lat, lon, lat_idx, lon_idx, resolution, date, month,
                       deepest_m=deepest_m)
    step = _GRIDS[resolution][4]
    return checked_offset(
        prov, who=who,
        warn_km=cell_half_diagonal_km(prov.data_point[0], step, step),
        max_distance_km=max_distance_km)


def _woa_record(lat, lon, lat_idx, lon_idx, resolution, date, month, *,
                deepest_m=None):
    """The ``'woa23'`` record of a column read from cell ``(lat_idx,
    lon_idx)`` for the point ``(lat, lon)``, before the offset rule judges
    it: the period, the cell's centre as the data point, whether the cell is
    the point's own, and the annual mean below 1500 m of a monthly column
    whose deepest level ``deepest_m`` lies below it."""
    period = _resolve_period(date, month)
    lat_c, lon_c = _cell_center(lat_idx, lon_idx, resolution)
    step = _GRIDS[resolution][4]
    own_cell = _grid_index(lat, lon, resolution)[:2]
    return DataProvenance(
        source=SOURCES['woa23'],
        data_date=(f"month {period:02d} (climatology)" if period
                   else "annual mean (climatology)"),
        data_point=(lat_c, lon_c),
        requested_point=(lat, lon),
        requested_date=(str(parse_date(date)) if date is not None else None),
        point_kind='cell', cell_size_deg=float(step),
        from_neighbour_cell=(lat_idx, lon_idx) != own_cell,
        **({'split_depth': _MONTHLY_MAX_DEPTH, 'period_below': 'annual mean'}
           if period and deepest_m is not None
           and deepest_m > _MONTHLY_MAX_DEPTH else {}),
    )


@dataclass(frozen=True, eq=False)
class TSProfile(ExportRecord):
    """A temperature/salinity column, as :func:`fetch_ts_profile` and
    :func:`~uacpy.data.copernicus.fetch_ts_profile_operational` return it.

    Attributes
    ----------
    depths : ndarray
        The levels (m), truncated at the seafloor.
    temperature : ndarray
        Temperature (°C) at each level, of the kind ``temperature_kind``
        names.
    salinity : ndarray
        Practical salinity at each level.
    temperature_kind : {'in_situ'}
        Every source's temperature is in-situ: WOA23's ``t_an`` is, and the
        Copernicus potential ``thetao`` is converted at each level's
        pressure — what a sound-speed equation and Francois-Garrison take.
    provenance : DataProvenance
        The source, the requested point and date, and the actual cell and
        period (WOA23) or date and point (Copernicus) read.
    """

    depths: np.ndarray
    temperature: np.ndarray
    salinity: np.ndarray
    temperature_kind: str
    provenance: DataProvenance

    _ARRAY_FIELDS = ('depths', 'temperature', 'salinity')
    _TABLE_FIELDS = ('depths', 'temperature', 'salinity')


def _fetch_ts_profile_backend(
    point: Coordinate,
    *,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    resolution: str = '1.00',
    backend: str = 'opendap',
    decade: str = DEFAULT_DECADE,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    max_distance_km: Optional[float] = None,
    who: str = 'fetch_ts_profile',
) -> TSProfile:
    """Backend of :func:`fetch_ts_profile`: ``backend`` is a backend token, as
    ``fetch_environment`` resolves them; ``who`` is the public function the
    offset notice names."""
    depths, temp, sal, lat_idx, lon_idx = _ts_profile_with_cell(
        point, date=date, month=month, resolution=resolution, source=backend,
        decade=decade, base_url=base_url, timeout=timeout, verbose=verbose,
    )
    lat, lon = as_coordinate(point)
    return TSProfile(depths=depths, temperature=temp, salinity=sal,
                     temperature_kind='in_situ',
                     provenance=_woa_provenance(
                         lat, lon, lat_idx, lon_idx, resolution, date, month,
                         deepest_m=float(np.max(depths)),
                         who=who, max_distance_km=max_distance_km))


@one_provenance_notice(subject="the column's data",
                       record="the result's .provenance")
def fetch_ts_profile(
    point: Coordinate,
    *,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    resolution: Optional[str] = None,
    source: str = 'woa23',
    decade: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    max_distance_km: Optional[float] = None,
) -> TSProfile:
    """The WOA23 temperature/salinity column at a ``(lat, lon)`` point.

    Returns a :class:`TSProfile` on the WOA standard depth levels, truncated
    at the seafloor, its in-situ temperature in °C and its ``'woa23'``
    provenance (the cell and period read). Useful on its own for building
    absorption models (Francois-Garrison needs T, S — and pH, which WOA does
    not carry).

    See :func:`fetch_ssp` for the parameters; raises identically.

    Parameters
    ----------
    point : (lat, lon)
        Site coordinates in decimal degrees.
    date : str or datetime.date, optional
        Calendar date; only its month is used. Exclusive with ``month``.
    month : int, optional
        Climatological month 1-12; ``None`` with no ``date`` is the annual
        mean.
    source : str, optional
        ``'woa23'`` (default, cached first) or ``'local'``.
    resolution : {'1.00', '0.25'}, optional
        WOA grid spacing in degrees. ``None`` (default) is ``'1.00'``.
    decade : str, optional
        WOA averaging period directory. ``None`` (default) is
        :data:`DEFAULT_DECADE` (``'decav'``).
    base_url : str, optional
        The THREDDS root. ``None`` (default) is :data:`DEFAULT_BASE_URL`,
        NCEI's WOA23 tree. Not read when the installed grids answer: a set
        value then gives a ``FallbackWarning`` naming it.
    timeout : float, optional
        Per-request network timeout in seconds.
    verbose : bool or str, optional
        Logging gate passed through to ``log_message``.
    max_distance_km : float, optional
        Refuse a column read farther than this (km) from ``point``; ``None``
        (default) sets no limit beyond the wet-cell hop's ``ProvenanceWarning``.
    """
    _checked_optional_resolution(resolution, 'fetch_ts_profile')
    max_distance_km = checked_max_distance(max_distance_km, 'fetch_ts_profile')
    source = lower_source_spec(source)
    _check_woa_source(source)
    from uacpy.data.bathymetry import _refuse_a_dry_point
    _refuse_a_dry_point(point, who='fetch_ts_profile',
                        cache_only=source == 'local', timeout=timeout,
                        verbose=verbose)
    profile, backend = _woa_cache_first(
        source, lambda backend: _fetch_ts_profile_backend(
            point, backend=backend, date=date, month=month,
            resolution=resolution or _DEFAULT_RESOLUTION,
            decade=decade or DEFAULT_DECADE,
            base_url=base_url or DEFAULT_BASE_URL, timeout=timeout,
            verbose=verbose, max_distance_km=max_distance_km))
    _unused_ssp_settings_notices(
        'fetch_ts_profile', 'woa23', backend, max_days=None, month=month,
        resolution=resolution, decade=decade, base_url=base_url)
    return profile


def _ts_profile_with_cell(
    point: Coordinate,
    *,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    resolution: str = '1.00',
    source: str = 'opendap',
    decade: str = DEFAULT_DECADE,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """:func:`fetch_ts_profile` plus the grid cell the column actually came
    from: ``(depths, temp, sal, lat_idx, lon_idx)``.

    The returned indices are the wet cell the ring search settled on, which
    differs from the nearest cell when a coastal request snapped onto land —
    provenance stamping reads them so ``offset_km`` reports the real cell.
    """
    if resolution not in _GRIDS:
        raise ConfigurationError(
            f"fetch_ts_profile: unknown resolution={resolution!r}.",
            remediation=f"Use one of {sorted(_GRIDS)}.",
        )
    require_source(source, _WOA_BACKENDS, 'WOA23 backend',
                   "Use 'opendap' or 'local'.")
    lat, lon = as_coordinate(point)
    period = _resolve_period(date, month)
    lat_idx, lon_idx, lat_c, lon_c = _grid_index(lat, lon, resolution)

    # A coastal request often snaps onto a land cell even though the point is
    # at sea, so fall back to the nearest wet neighbour rather than refusing.
    depths, temp, sal, lat_idx, lon_idx = _nearest_wet_column(
        lambda i, j: _get_column(
            source, period, i, j, resolution=resolution, decade=decade,
            base_url=base_url, timeout=timeout, verbose=verbose,
        ),
        lat_idx, lon_idx, resolution, lat=lat, lon=lon,
    )
    if depths.size == 0:
        raise DataFetchError(
            f"WOA23 has no water-column data at {lat_c:.3f}, {lon_c:.3f} "
            f"or within {_WET_CELL_SEARCH_RINGS} grid cells "
            "(on land or outside the analyzed domain).",
            remediation="Pick an ocean location, or a coarser resolution.",
        )
    # A wet-cell hop is reported once, by the offset rule on the provenance
    # (_woa_provenance): its ProvenanceWarning names the cell and the km.

    depths, temp, sal = _with_annual_below(
        depths, temp, sal, period, lambda: _get_column(
            source, 0, lat_idx, lon_idx, resolution=resolution, decade=decade,
            base_url=base_url, timeout=timeout, verbose=verbose))
    return depths, temp, sal, lat_idx, lon_idx


# Deepest level of the WOA23 monthly fields (57 standard levels to 1500 m,
# against the annual fields' 102 to 5500 m, read off the installed files).
_MONTHLY_MAX_DEPTH = 1500.0
# Deepest level of the annual fields, so of any column this module builds.
_ANNUAL_MAX_DEPTH = 5500.0


def _with_annual_below(depths, temp, sal, period, annual_column):
    """A cell's ``(depths, temp, sal)`` of ``period``, continued below the
    monthly fields' deepest level by the annual mean of the same cell,
    ``annual_column()``.

    Monthly fields cap at 1500 m (this module reads monthly and annual
    fields only). A column that reached that cap has deeper water below it,
    so the annual mean is spliced on underneath; one that stopped shallower
    already hit its cell's seafloor and is returned as it is. The annual
    mean is uacpy guidance: no source chooses it over the season, and the
    installed grids hold the months and the annual mean only.
    """
    if period != 0 and depths.size and depths[-1] >= _MONTHLY_MAX_DEPTH:
        z_a, t_a, s_a = annual_column()
        below = z_a > depths[-1]
        depths = np.concatenate([depths, z_a[below]])
        temp = np.concatenate([temp, t_a[below]])
        sal = np.concatenate([sal, s_a[below]])
    return depths, temp, sal


def _resolve_period(date, month) -> int:
    """Map ``date``/``month`` to a WOA period code (0 annual, 1-12 monthly)."""
    if date is not None and month is not None:
        raise ConfigurationError(
            "WOA23: pass either date= or month=, not both.",
        )
    if date is not None:
        month = parse_date(date).month
    if month is None:
        return 0
    return require_month(month, "WOA23")


# How far the wet-cell search may wander from the nearest cell, in grid cells.
# A coastal point can snap onto a land cell whose column is entirely fill; the
# search then takes the nearest wet cell within this many rings. uacpy
# guidance: kept small so a land-locked request fails instead of silently
# sampling a distant sea.
_WET_CELL_SEARCH_RINGS = 2


def _nearest_wet_column(fetch, lat_idx, lon_idx, resolution, lat=None, lon=None):
    """``(depths, temp, sal, lat_idx, lon_idx)`` for the closest wet cell.

    ``fetch(lat_idx, lon_idx)`` returns one column; an empty depth axis means a
    dry (land / unanalysed) cell. The nearest cell is probed first; if it is
    dry, the cells within :data:`_WET_CELL_SEARCH_RINGS` rings are probed in
    order of great-circle distance from the REQUESTED point (``lat``, ``lon``;
    the nearest cell's centre when not given) — not in ring order, whose ties
    break in file order and whose distance ignores where inside the cell the
    request falls (a meridional neighbour is 111 km away, a zonal one 80 km at
    44°N). Longitude wraps; a row past either pole is skipped.
    """
    depths, temp, sal = fetch(lat_idx, lon_idx)
    if depths.size:
        return depths, temp, sal, lat_idx, lon_idx
    if lat is None or lon is None:
        lat, lon = _cell_center(lat_idx, lon_idx, resolution)
    for _km, i, j in _neighbour_cells(lat_idx, lon_idx, resolution, lat, lon):
        depths, temp, sal = fetch(i, j)
        if depths.size:
            return depths, temp, sal, i, j
    return depths, temp, sal, lat_idx, lon_idx


def _neighbour_cells(lat_idx, lon_idx, resolution, lat, lon):
    """``(km, lat_idx, lon_idx)`` of the cells within
    :data:`_WET_CELL_SEARCH_RINGS` rings of cell ``(lat_idx, lon_idx)``,
    nearest first by the great-circle distance of their centres from the
    point ``(lat, lon)``. Longitude wraps; a row past either pole is
    skipped."""
    return sorted(candidate for ring in _neighbour_rings(
        lat_idx, lon_idx, resolution, lat, lon) for candidate in ring)


def _neighbour_rings(lat_idx, lon_idx, resolution, lat, lon):
    """The cells of :func:`_neighbour_cells` ring by ring, the adjacent ring
    first: one list of ``(km, lat_idx, lon_idx)`` per ring, each nearest
    first."""
    n_lat, n_lon, _code, _first, _step = _GRIDS[resolution]
    rings = []
    for radius in range(1, _WET_CELL_SEARCH_RINGS + 1):
        ring = []
        for d_lat, d_lon in ring_offsets(radius):
            i = lat_idx + d_lat
            if not 0 <= i < n_lat:
                continue
            j = (lon_idx + d_lon) % n_lon          # longitude wraps
            c_lat, c_lon = _cell_center(i, j, resolution)
            ring.append((float(great_circle_km(lat, lon, c_lat, c_lon)), i, j))
        rings.append(sorted(ring))
    return rings


def _cell_center(lat_idx, lon_idx, resolution) -> Tuple[float, float]:
    """Centre ``(lat, lon)`` in degrees of one WOA grid cell."""
    _n_lat, _n_lon, _code, first_lat, step = _GRIDS[resolution]
    return first_lat + lat_idx * step, (-180.0 + step / 2) + lon_idx * step


def _grid_index(lat, lon, resolution) -> Tuple[int, int, float, float]:
    """Nearest WOA grid-cell indices and snapped centre coordinates."""
    if not -90.0 <= lat <= 90.0:
        raise ConfigurationError(f"fetch_ssp: lat must be in [-90, 90], got {lat}.")
    lon = normalize_lon(lon)
    n_lat, n_lon, _code, first_lat, step = _GRIDS[resolution]
    lat_idx = int(np.clip(round((lat - first_lat) / step), 0, n_lat - 1))
    lon_idx = int(np.clip(round((lon - (-180.0 + step / 2)) / step), 0, n_lon - 1))
    return (lat_idx, lon_idx) + _cell_center(lat_idx, lon_idx, resolution)


def _fetch_column(
    period: int, lat_idx: int, lon_idx: int, *,
    resolution: str, decade: str, base_url: str, timeout: float,
    verbose: Union[bool, str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fetch one ``(depths, temperature, salinity)`` water column.

    The temperature and salinity files share an identical depth axis, so the
    axis length (which varies: ~102 levels annual, ~57 monthly) is read once
    and reused to request the exact hyperslab from each variable.
    """
    code = _GRIDS[resolution][2]
    t_file = _file_url('temperature', 't', period, code, resolution, decade, base_url)
    s_file = _file_url('salinity', 's', period, code, resolution, decade, base_url)

    z = _AXIS_MEMO.get(t_file)
    if z is None:
        z = _AXIS_MEMO[t_file] = _fetch_axis(t_file, 'depth', timeout=timeout,
                                             verbose=verbose)
    last = z.size - 1
    t = _fetch_data(t_file, 't_an', last, lat_idx, lon_idx,
                    timeout=timeout, verbose=verbose)
    s = _fetch_data(s_file, 's_an', last, lat_idx, lon_idx,
                    timeout=timeout, verbose=verbose)

    return _truncate_column(z, t, s)


def _truncate_column(z, t, s) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trim a raw WOA column to its valid (surface-to-seafloor) extent.

    WOA columns are valid from the surface to the seafloor, then fill-valued;
    truncate at the first fill (``cut == 0`` means the cell is on land). A
    level is invalid either as a raw above-threshold fill (the OPeNDAP ASCII
    path, which has no mask to read) or as ``NaN`` (the local reader, which
    resolves ``_FillValue`` through the netCDF mask).
    """
    z, t, s = np.asarray(z, float), np.asarray(t, float), np.asarray(s, float)
    n = min(z.size, t.size, s.size)
    z, t, s = z[:n], t[:n], s[:n]
    valid = (np.isfinite(t) & np.isfinite(s)
             & (t < WOA_FILL_THRESHOLD) & (s < WOA_FILL_THRESHOLD))
    return cut_at_first_invalid(valid, z, t, s)


# Public source names: ``'woa23'`` is cache-first — the install-time grids,
# else the NCEI THREDDS server — as ``fetch_environment`` resolves it, and
# ``'local'`` the grids only (:data:`_WOA23_SSP`'s cached twin). The private
# ``_*_backend`` functions take the backend tokens.
WOA_SOURCES = ('woa23', 'local')
_WOA_BACKENDS = ('opendap', 'local')


def _check_woa_source(source):
    """Refuse a ``source`` that is not one of :data:`WOA_SOURCES`."""
    require_source(source, WOA_SOURCES, 'WOA23 source',
                   "Use 'woa23' (the installed grids, else NCEI THREDDS "
                   "online) or 'local' (the installed grids only; "
                   "install.sh --data woa23).")


def _checked_optional_max_days(max_days, who):
    """``max_days`` validated in ``who``'s name; ``None`` (each source's own
    default) passes."""
    return None if max_days is None else checked_max_days(max_days, who)


def _checked_ssp_source(source, who):
    """``source`` with its ids lower-cased, after refusing in ``who``'s
    name an id the SSP chain does not know — before any fetch, so a
    misspelled source costs no request."""
    source = lower_source_spec(source)
    if not (isinstance(source, str) and source in WOA_SOURCES):
        sources, cache_only = _SSP_CHAIN.resolve(source)
        _SSP_CHAIN.attempts(sources, cache_only=cache_only, who=who,
                            keyword='source=')
    return source


def _woa_cache_first(source, call):
    """``(call(backend), backend)`` for the first backend ``source`` names
    that answers, cached first, raising the most substantive error if none
    answers.

    The installed grids fall through to THREDDS only when they are absent or
    unreadable (:func:`uacpy.data._cache.is_cache_miss`); a column the grids
    read as dry ends the chain, since THREDDS serves the same files."""
    _check_woa_source(source)
    answer, (_source, backend) = first_answer(
        _WOA23_SSP.attempts(cache_only=(source == 'local')),
        lambda _source, backend: call(backend))
    return answer, backend


def _woa23_point(backend, point, *, date, formula, resolution, timeout,
                 verbose, max_distance_km=None, who='fetch_environment',
                 seafloor=None, **_request):
    """A ``fetch_environment`` SSP point fetch from one WOA23 backend; the
    column is wanted down to the deepest point of ``seafloor`` (the one
    profile serves the whole track), so one whose cell ends above it is
    continued from deeper cells."""
    return _fetch_ssp_backend(
        point, date=date, formula=formula, resolution=resolution,
        backend=backend, timeout=timeout, verbose=verbose,
        max_distance_km=max_distance_km, who=who,
        reach=(None if seafloor is None
               else float(np.max(seafloor.depths))))


def _woa23_transect(backend, start, end, *, n_points, max_points, date,
                    formula, resolution, timeout, verbose, seafloor,
                    max_distance_km=None, who='fetch_environment',
                    **_request):
    """A ``fetch_environment`` SSP transect from one WOA23 backend; each
    column is continued to the deepest ``seafloor`` between its neighbouring
    columns before stacking."""
    return _fetch_ssp_transect_backend(
        start, end, n_points=n_points, max_points=max_points, date=date,
        formula=formula, resolution=resolution, backend=backend,
        timeout=timeout, verbose=verbose, seafloor=seafloor,
        max_distance_km=max_distance_km, who=who)


#: WOA23 as a sound-speed source: the installed grids, then NCEI THREDDS.
_WOA23_SSP = SourceProvider('woa23', ('local', 'opendap'), _woa23_point,
                            _woa23_transect)


def _require_ssp_date(source, date, *, who='fetch_environment',
                      keyword='ssp_sources'):
    """Refuse a time-specific SSP source without ``date=``, naming the
    ``who`` that chained it and the ``keyword`` it was named by. A chain
    passes over the refusal to its next source; when no source answers, it
    is the call's error even where a literal could stand in."""
    if date is None:
        raise MissingPrerequisiteError(
            f"{who}: {keyword}={source!r} requires date=.",
            remediation=f"Pass a date, or use {keyword}='woa23'.",
        )


def _copernicus_ssp_point(backend, point, *, date, formula, max_days,
                          verbose, who='fetch_environment',
                          keyword='ssp_sources', max_distance_km=None,
                          **_request):
    """A Copernicus Marine sound-speed profile at ``point`` for ``date``."""
    _require_ssp_date('copernicus', date, who=who, keyword=keyword)
    from uacpy.data.copernicus import fetch_ssp_operational
    extra = {} if max_days is None else {'max_days': max_days}
    return fetch_ssp_operational(
        point, date=date, formula=formula, verbose=verbose,
        max_distance_km=max_distance_km, **extra,
    )


def _copernicus_ssp_transect(backend, start, end, *, date, n_points,
                             max_points, formula, max_days, verbose, seafloor,
                             who='fetch_environment',
                             keyword='ssp_sources', max_distance_km=None,
                             **_request):
    """A Copernicus Marine sound-speed transect for ``date``; each column
    extends to its own local ``seafloor`` before stacking."""
    _require_ssp_date('copernicus', date, who=who, keyword=keyword)
    from uacpy.data.copernicus import fetch_ssp_transect_operational
    extra = {} if max_days is None else {'max_days': max_days}
    return fetch_ssp_transect_operational(
        start, end, date=date, n_points=n_points, max_points=max_points,
        formula=formula, verbose=verbose, seafloor=seafloor,
        max_distance_km=max_distance_km, **extra)


def _argo_ssp_point(backend, point, *, date, formula, max_distance_km,
                    max_days, timeout, verbose, who='fetch_environment',
                    keyword='ssp_sources', **_request):
    """The sound-speed profile of the Argo cast nearest ``point`` and
    ``date``."""
    _require_ssp_date('argo', date, who=who, keyword=keyword)
    from uacpy.data.argo import fetch_ssp_argo
    extra = {} if max_days is None else {'max_days': max_days}
    return fetch_ssp_argo(
        point, date=date, formula=formula, timeout=timeout, verbose=verbose,
        max_distance_km=max_distance_km, **extra,
    )


#: The SSP sources, each with its backends cached first. ``'auto'`` prefers
#: real → model → climatology (the first two need ``date=`` / a Copernicus
#: login, else they fall through to WOA23). Argo has no transect fetch.
_SSP_CHAIN = SourceChain(
    'ssp',
    providers=(
        _WOA23_SSP,
        SourceProvider('copernicus', ('opendap',), _copernicus_ssp_point,
                       _copernicus_ssp_transect),
        SourceProvider('argo', ('opendap',), _argo_ssp_point),
    ),
    auto=('argo', 'copernicus', 'woa23'),
)


def _ssp_chain_fetch(source, where, woa23_call, request, *, who):
    """The first answer of the SSP chain ``source`` (a chain spec:
    ``'auto'``, ``'local'``, one id or a sequence) at ``where`` — the
    point, or both ends of a transect — and the ``(source id, backend)``
    that gave it. WOA23 is fetched by ``woa23_call(backend)``, which carries the
    caller's WOA-only knobs; the other sources by their chain fetch with
    ``request``."""
    sources, cache_only = _SSP_CHAIN.resolve(source)
    attempts = _SSP_CHAIN.attempts(sources, cache_only=cache_only,
                                   who=who, keyword='source=')

    def call(src, backend):
        if src == 'woa23':
            return woa23_call(backend)
        return _SSP_CHAIN.fetch(src, backend, where, request, who=who,
                                keyword='source=')

    return first_answer(attempts, call)


#: The SSP sources' names in the notices.
_SSP_SOURCE_NAMES = {'woa23': 'WOA23', 'copernicus': 'Copernicus',
                     'argo': 'Argo'}


def _unused_ssp_settings_notices(who, answered, backend, *, max_days, month,
                                 resolution, decade, base_url):
    """A ``FallbackWarning`` for each set SSP setting the answering source
    ``answered`` (read through ``backend``) does not read: ``max_days`` on
    WOA23 (a climatology keyed on month), ``base_url`` on the installed WOA23
    grids (it addresses the THREDDS server), ``month`` and the WOA23 grid
    knobs on Argo or Copernicus."""
    if answered == 'woa23':
        unused = [('max_days', max_days,
                   "WOA23 answered, a climatology keyed on month only")]
        if backend == CACHE_BACKEND:
            unused.append((
                'base_url', base_url,
                "the installed WOA23 grids answered, so no THREDDS server "
                "was contacted"))
    else:
        why = (f"{_SSP_SOURCE_NAMES.get(answered, answered)} answered, and "
               f"month, resolution, decade and base_url reach WOA23 only")
        unused = [(name, value, why) for name, value in (
            ('month', month), ('resolution', resolution),
            ('decade', decade), ('base_url', base_url))]
    unused_setting_notices(who, unused)


def _checked_optional_resolution(resolution, who):
    """Refuse a ``resolution`` that names no WOA23 grid, before any fetch
    and whichever source then answers; ``None`` passes (the default grid)."""
    if resolution is not None and (not isinstance(resolution, str)
                                   or resolution not in _GRIDS):
        raise ConfigurationError(
            f"{who}: unknown resolution={resolution!r}.",
            remediation=f"Use one of {sorted(_GRIDS)}, or None for "
                        f"{_DEFAULT_RESOLUTION!r}.")


#: Network columns already fetched in this process, keyed on everything
#: that selects one: ``fetch_environment(with_absorption=True)`` reads the
#: same T/S column twice (sound speed, then absorption), and a coastal ring
#: search probes the same dry cells each time. Bounded; a climatology column
#: does not change under a running process.
_COLUMN_MEMO: dict = {}
_COLUMN_MEMO_MAX = 64
_cache.register_cache(_COLUMN_MEMO.clear)
#: The depth axis of each WOA23 file read from the server in this process,
#: keyed on the file's address. Every column of a file shares it, and
#: ranking the cells around a short column reads up to 24 columns of one
#: file, so it is asked for once per file (a period's temperature and
#: salinity files share one axis).
_AXIS_MEMO: dict = {}
_cache.register_cache(_AXIS_MEMO.clear)


def _get_column(source, period, lat_idx, lon_idx, *, resolution, decade,
                base_url, timeout, verbose):
    """One ``(z, t, s)`` column from the selected WOA23 backend."""
    if source == 'local':
        from uacpy.data import woa23_local
        return woa23_local.column(period, lat_idx, lon_idx,
                                  resolution=resolution, decade=decade)
    # Keyed on the request alone; a test that swaps ``http_get`` for a stub
    # clears the memo through ``_cache.invalidate_grids()`` (it is registered
    # above) so it is never answered from a previous stub's column.
    key = (period, int(lat_idx), int(lon_idx), resolution, decade, base_url)
    hit = _COLUMN_MEMO.get(key)
    if hit is None:
        if len(_COLUMN_MEMO) >= _COLUMN_MEMO_MAX:
            _COLUMN_MEMO.clear()
        hit = _fetch_column(
            period, lat_idx, lon_idx, resolution=resolution, decade=decade,
            base_url=base_url, timeout=timeout, verbose=verbose,
        )
        _COLUMN_MEMO[key] = hit
    return tuple(np.array(a, copy=True) for a in hit)


def _file_url(folder, var, period, code, resolution, decade, base_url) -> str:
    fname = f"woa23_{decade}_{var}{period:02d}_{code}.nc"
    return (f"{base_url.rstrip('/')}/{folder}/netcdf/{decade}/{resolution}/"
            f"{fname}")


def _fetch_axis(file_url, name, *, timeout, verbose) -> np.ndarray:
    """Read a 1-D coordinate array (e.g. ``depth``) from a WOA file."""
    text = http_get(f"{file_url}.ascii?{name}", timeout=timeout,
                    verbose=verbose, source='sound_speed').decode('utf-8', 'replace')
    axis = _parse_dods_axis(text, name)
    if axis is None:
        raise DataFetchError(
            f"Could not read '{name}' axis from {file_url}.",
            remediation="Check the WOA23 file/resolution exists on the server.",
        )
    return np.asarray(axis, dtype=float)


def _fetch_data(file_url, var, last, lat_idx, lon_idx, *, timeout, verbose) -> np.ndarray:
    """Read a single ``var`` water column ``[0][0:last][lat][lon]``.

    WOA fields are stored ``(time, depth, lat, lon)`` with a singleton time
    axis, hence the leading ``[0]``. DAP hyperslab bounds are **inclusive**, so
    the whole depth axis is ``0:n_depth-1`` — what the caller passes as ``last``.
    """
    query = f"{var}[0][0:{last}][{lat_idx}][{lon_idx}]"
    text = http_get(f"{file_url}.ascii?{query}", timeout=timeout,
                    verbose=verbose, source='sound_speed').decode('utf-8', 'replace')
    return np.asarray(_parse_dods_ascii(text), dtype=float)


# A DAP .ascii data row is an index tuple, a comma, then the value:
# ``[0][17][130][188], 3.4512``.
_DATA_ROW = re.compile(r'^\[[\d\]\[]*\],\s*(\S+)')


def _parse_dods_axis(text: str, name: str) -> Optional[List[float]]:
    """Parse a standalone 1-D coordinate response (``name[N]`` then values)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith(f"{name}[") and i + 1 < len(lines):
            return [float(x) for x in lines[i + 1].split(',') if x.strip()]
    return None


def _parse_dods_ascii(text: str) -> List[float]:
    """Parse a DAP ``.ascii`` body into the variable's values.

    Collects the variable's array rows (``[i][j][k], value``) in order. The
    depth axis is fetched separately (see :func:`_parse_dods_axis`).
    """
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('---'):
            start = i + 1
            break

    values: List[float] = []
    for line in lines[start:]:
        m = _DATA_ROW.match(line.strip())
        if m:
            values.append(float(m.group(1)))
    return values


# Reference salinity for the extrapolation below. Medwin & Clay (Fundamentals
# of Acoustical Oceanography 3.3.5) and Jensen et al. (Computational Ocean
# Acoustics, prob. 1.1) both take S = 35 for the deep ocean. The extrapolated
# increment moves by under 0.05 m/s over a 3.3 km span across S_ref in
# 33..36, because the inversion absorbs the difference into the temperature.
_DEEP_REFERENCE_SALINITY = 35.0
# Effective-temperature search bracket, wider than any ocean water mass:
# the equations span 1435-1555 m/s across it at the surface. Sub-zero
# temperatures are in range because polar deep water reaches -1.9 C and the
# profiles being extended were themselves built by evaluating the formula at
# those temperatures.
_EFFECTIVE_T_BRACKET_DEGC = (-3.0, 35.0)
# Below this, holding the last value is close enough to be not worth a warning:
# 50 m at the deep gradient is 0.9 m/s.
_EXTRAPOLATION_WARN_M = 50.0


def _deep_increment(c_deepest: float, z_from: float, z_to: float,
                    latitude: float, speed_fn=None) -> float:
    """Sound-speed increment from ``z_from`` down to ``z_to`` under the
    formula ``speed_fn(t, s, p_dbar)`` that built the column, a
    :data:`SOUND_SPEED_FORMULAS` entry (``None``: the default, TEOS-10).

    Extrapolation only ever happens below the deepest analysed level, so in the
    deep isothermal layer, where temperature is nearly constant and sound speed
    rises almost linearly under the pressure term alone (Stergiopoulos,
    *Advanced Signal Processing Handbook* 10.2). The increment is therefore
    the formula at fixed T/S. The temperature is not assumed: it is inverted
    from the column's own deepest sound speed, which holds the increment to
    0.07 m/s over a 3.3 km span against the formula at the true T/S (worst
    case over T in -1..6 C,
    S in 33..35.5, z in 1..8 km). Any single gradient is 7.3 m/s out over that
    span, because dc/dz is itself a function of depth: 0.0168 s^-1 at 1 km
    against 0.0189 s^-1 at 8 km.
    """
    if speed_fn is None:
        speed_fn = SOUND_SPEED_FORMULAS[DEFAULT_SOUND_SPEED_FORMULA]
    p_from = float(depth_to_pressure_dbar(z_from, latitude))
    p_to = float(depth_to_pressure_dbar(z_to, latitude))
    t_lo, t_hi = _EFFECTIVE_T_BRACKET_DEGC
    salinity = _DEEP_REFERENCE_SALINITY
    if c_deepest <= speed_fn(t_lo, salinity, p_from):
        t_eff = t_lo                     # unphysical column: clamp, stay finite
    elif c_deepest >= speed_fn(t_hi, salinity, p_from):
        t_eff = t_hi
    else:
        t_eff = brentq(
            lambda t: speed_fn(t, salinity, p_from) - c_deepest,
            t_lo, t_hi, xtol=1e-8)
    return float(speed_fn(t_eff, salinity, p_to)
                 - speed_fn(t_eff, salinity, p_from))


def extend_ssp_below_data(ssp, depth_max: float,
                          latitude: float = REFERENCE_LATITUDE):
    """Extend ``ssp`` down to ``depth_max`` along its own deep gradient.

    Bathymetry (GEBCO, 15 arc-sec) and analysed T/S (WOA23, 1 deg) come from
    independent products, so the seafloor routinely sits below the deepest
    analysed level — by more than 200 m at ~15% of ocean points, and by 3.3 km
    in a trench. The carrier's generic ``extend_to`` holds the last value,
    which drops the entire pressure term: at (29.78, 142.77) the annual 1°
    WOA23 column ends at 5500 m / 1550.40 m/s (1.56 °C, 34.69), while TEOS-10
    at the 8801 m seafloor holding that deepest T/S gives 1611.07 m/s, so a
    held profile is 61 m/s (3.9%) slow over the bottom 3.3 km — enough to
    move ray turning depths and convergence-zone structure.

    The increment is :func:`_deep_increment`, evaluated per column from that
    column's own deepest sound speed, so it carries the depth dependence of the
    pressure term rather than a single gradient. At the trench point above the
    extension gives 1611.08 m/s, 0.01 m/s from that 1611.07 m/s reference.

    It holds only for a profile that already reaches the deep isothermal
    layer: the increment keeps the deepest temperature and adds the pressure
    term alone. A cast that stops in or above the main thermocline still has
    colder water below it, so its extension runs fast. At (45.6, -6.2) in
    July the WOA23 column cut at 1000 m and extended to the 4782 m seafloor
    reaches 1571.9 m/s, against 1541.9 m/s for the analysed column and
    1507.4 m/s for the constant hold. Continue such a cast with a measured or
    climatology column below its last level instead. A WOA23 column that
    ``fetch_environment`` reads is continued that way before it gets here,
    from the nearest cells that hold deeper levels
    (:func:`_continued_from_deeper_cells`), so this extension covers only
    what lies below the deepest of them.

    Parameters
    ----------
    ssp : SoundSpeedProfile
        The profile to extend.
    depth_max : float
        Depth (m) to extend to.
    latitude : float, optional
        Latitude (deg) of the depth-to-pressure conversion. Default 45.
    """
    depths = np.asarray(ssp.depths, dtype=float)
    last = float(depths[-1])
    if depth_max <= last or np.isclose(depth_max, last, rtol=1e-9, atol=1e-9):
        return ssp.extend_to(depth_max)      # trimming is the carrier's job

    data = np.asarray(ssp.sound_speed, dtype=float)
    span = depth_max - last
    # The extension continues the column under the formula that built it (a
    # Del Grosso column extended with UNESCO is 0.33 m/s off at 8.8 km); a
    # literal profile carries no formula and takes the package default.
    speed_fn = SOUND_SPEED_FORMULAS.get(
        ssp.formula or DEFAULT_SOUND_SPEED_FORMULA,
        SOUND_SPEED_FORMULAS[DEFAULT_SOUND_SPEED_FORMULA])
    new_row = np.empty(data.shape[1], dtype=float)
    for j in range(data.shape[1]):
        new_row[j] = data[-1, j] + _deep_increment(
            float(data[-1, j]), last, depth_max, latitude, speed_fn)

    if span > _EXTRAPOLATION_WARN_M:
        provenance_fallback(
            f"sound-speed profile ends at {last:.0f} m but the seafloor is at "
            f"{depth_max:.0f} m; extrapolated the last {span:.0f} m under "
            f"the pressure term alone, at the temperature of its deepest "
            f"level, to {new_row[0]:.1f} m/s (right from the deep "
            f"isothermal layer down, fast above it) — supply a measured "
            f"profile (ssp=) or a nearby point if the deep column matters. "
            f"Analysed T/S products are shallower than bathymetry over much "
            f"of the deep ocean.")

    return type(ssp)(
        depths=np.append(depths, depth_max),
        sound_speed=np.vstack([data, new_row[None, :]]),
        ranges=(ssp.ranges.copy() if ssp.ranges is not None else None),
        kind=ssp.kind,
        data_sources=ssp.data_sources,
        # The rebuild has to restate ``formula``: without it the result
        # looks literal, and a *second* extension (transect column, then the
        # assembled profile against the bathymetry) reverts to the default. The
        # carrier's own copies (``SoundSpeedProfile._replace``, which every
        # slicer, ``collapse`` and ``extend_to`` go through, and ``copy``)
        # keep it, so this constructor call is the only one that must.
        formula=ssp.formula,
    )


def extend_column_to_seafloor(column, seafloor, range: float,
                              latitude: float = REFERENCE_LATITUDE):
    """One transect column, extended down to the seafloor under ``range``.

    Extension only: a column that already reaches past its local seafloor is
    returned unchanged. :func:`extend_ssp_below_data` delegates the shallower
    case to ``SoundSpeedProfile.extend_to``, which *truncates* — right for a
    single profile being reconciled to one water column, wrong per column
    along a transect. Bathymetry is sampled far more finely (50-60 points)
    than the SSP columns (7-35), so the seafloor *between* two column
    waypoints is routinely deeper than at either; a column cut back to its own
    waypoint's seafloor has lost analysed levels that the assembled field
    still interpolates through at those intermediate ranges, and the cut value
    is flat-held where real data existed. Sampling only inside the genuine
    water column, the cut costs 3.97 / 13.22 / 29.08 m/s on Biscay / North
    Atlantic / Hawaii-ridge transects against 1.64 / 1.96 / 9.63 m/s without
    it. Nothing downstream needs the cut here: ``fetch_environment``
    reconciles the assembled profile to the bathymetry afterwards, and each
    solver masks below its own local seafloor.

    This is the per-waypoint form. A WOA23 transect column is continued
    further, to the deepest seafloor between its neighbouring columns
    (:func:`_span_reaches`), since the profile there is interpolated from it.

    Parameters
    ----------
    column : SoundSpeedProfile
        One range-independent transect column.
    seafloor : Bathymetry
        The transect's bathymetry.
    range : float
        The column's range (m).
    latitude : float, optional
        Latitude (deg) of the depth-to-pressure conversion. Default 45.
    """
    return _extended_to(column, _seafloor_depth(seafloor, range), latitude)


def _seafloor_depth(seafloor, range: float) -> float:
    """The depth (m) of the ``seafloor`` carrier under ``range`` (m)."""
    return float(np.asarray(seafloor.eval(range=range)).flat[0])


def _span_reaches(seafloor, ranges):
    """For each transect column, the deepest seafloor (m) over the stretch
    of the track it is interpolated over.

    The profile at a range between two columns is interpolated from both,
    and held at the end column beyond the first and the last. Column ``k``
    at ``ranges[k]`` therefore serves the track from ``ranges[k - 1]`` to
    ``ranges[k + 1]`` (from the start of ``seafloor`` for the first column,
    to its end for the last), and has to hold water down to the deepest
    seafloor there: the samples of ``seafloor`` inside the stretch and its
    depth at both ends.
    """
    ranges = np.asarray(ranges, dtype=float)
    nodes = np.asarray(seafloor.ranges, dtype=float)
    depths = np.asarray(seafloor.depths, dtype=float)
    starts = np.concatenate([[min(nodes[0], ranges[0])], ranges[:-1]])
    ends = np.concatenate([ranges[1:], [max(nodes[-1], ranges[-1])]])
    return [float(max(_seafloor_depth(seafloor, a), _seafloor_depth(seafloor, b),
                      *depths[(nodes > a) & (nodes < b)]))
            for a, b in zip(starts, ends)]


def _extended_to(column, depth: float, latitude: float):
    """``column`` extended along the pressure term down to ``depth`` (m)
    (:func:`extend_ssp_below_data`); one that already reaches it is returned
    whole, never cut."""
    if depth <= float(np.asarray(column.depths)[-1]):
        return column
    return extend_ssp_below_data(column, depth, latitude=latitude)


#: Depth span (m) over which a cast hands over to the climatology column below
#: it: the cast's deepest this-many metres (all of a shorter cast) are a
#: raised-cosine blend from the cast to the column, so the joined profile
#: carries no step and no gradient kink at the join (a step would read as a
#: reflector and a kink as a false turning depth to a ray model). Core Argo
#: floats stop near 2000 dbar, so for them the blend spans 1500-2000 m. The
#: span is uacpy guidance, not a published value.
CAST_BLEND = 500.0


def _blend_below(z_upper, c_upper, z_lower, c_lower, floor=None):
    """``(depths, speeds, top)`` of one column continued below its deepest
    level by another that reaches deeper.

    Over the upper column's deepest :data:`CAST_BLEND` metres, from ``top``
    down (all of a shorter column), the profile blends from the upper to the
    lower column with a raised-cosine weight, at the union of both columns'
    levels there; above ``top`` it is the upper column and below the upper
    column's deepest level it is the lower one. The join therefore carries
    no step, and the weight's zero slope at both ends no gradient kink.
    ``floor`` (m) is a depth the blend may not start above: the depth of an
    earlier join of the same profile, whose own blend the levels above it
    already carry.
    """
    z_last = float(z_upper[-1])
    top = max(float(z_upper[0]), z_last - CAST_BLEND,
              -np.inf if floor is None else float(floor))
    above = z_upper < top
    blend_z = np.union1d(z_upper[(z_upper >= top) & (z_upper <= z_last)],
                         z_lower[(z_lower >= top) & (z_lower <= z_last)])
    span = z_last - top
    weight = (0.5 * (1.0 - np.cos(np.pi * (blend_z - top) / span))
              if span > 0.0 else np.ones_like(blend_z))
    blend_c = ((1.0 - weight) * np.interp(blend_z, z_upper, c_upper)
               + weight * np.interp(blend_z, z_lower, c_lower))
    below = z_lower > z_last
    return (np.concatenate([z_upper[above], blend_z, z_lower[below]]),
            np.concatenate([c_upper[above], blend_c, c_lower[below]]), top)


def _blend_cast_onto_column(cast, column, *, verbose=False):
    """``cast`` continued below its deepest level by ``column``, joined by
    :func:`_blend_below`. The result cites both, and keeps the cast's
    ``formula``. ``cast`` itself is returned when the column ends no deeper
    than it.
    """
    z_cast = np.asarray(cast.depths, dtype=float)
    z_last = float(z_cast[-1])
    z_col = np.asarray(column.depths, dtype=float)
    if z_col[-1] <= z_last:
        return cast
    depths, speeds, top = _blend_below(
        z_cast, np.asarray(cast.sound_speed, dtype=float)[:, 0],
        z_col, np.asarray(column.sound_speed, dtype=float)[:, 0])
    log_message('sound_speed', f"the cast ends at {z_last:.0f} m; the "
                f"climatology continues it to {z_col[-1]:.0f} m (blended over "
                f"{top:.0f}-{z_last:.0f} m)", verbose=verbose)
    return SoundSpeedProfile(
        depths=depths, sound_speed=speeds, kind='measured',
        data_sources=tuple(cast.data_sources) + tuple(column.data_sources),
        formula=cast.formula)


#: Depth span (m), ending at a profile's deepest level, over which a cell is
#: compared with it to tell whether both hold the same water: the levels the
#: join is made at, below the surface layer where neighbouring cells differ
#: for local reasons. uacpy guidance.
_SAME_WATER_SPAN = 100.0
#: How far (m/s, by :func:`_water_mismatch`) a cell may stand from a profile's
#: deepest levels and still hold the same water, so that the search ends at
#: it: neighbouring cells of one basin differ by 0.1-1.9 m/s by this measure
#: and cells across a sill or a front by 5-13 (Bay of Biscay, the Celebes
#: against the Sulu Sea, the Gulf of Cadiz against the Alboran Sea, the
#: slope water against the Gulf Stream off Cape Hatteras). uacpy guidance.
_SAME_WATER_TOLERANCE = 2.0


def _water_mismatch(tail, candidate, z_last, formula, latitude):
    """How far (m/s) the water of the ``candidate`` cell is from that of the
    ``tail`` cell at the tail's deepest levels, both ``(z, t, s)`` columns.

    A water mass is a body of water with its own temperature-salinity
    relation (Etter, Underwater Acoustic Modeling and Simulation, App. B),
    so the two are compared in temperature and in salinity separately: the
    mean, over the tail's levels in the :data:`_SAME_WATER_SPAN` ending at
    ``z_last``, of the sound-speed effect of the temperature difference plus
    that of the salinity difference. Taken apart, a warmer and fresher
    column cannot pass for the same water because the two effects cancel in
    the sound speed (the Atlantic and Mediterranean sides of the Strait of
    Gibraltar at 200 m).
    """
    z_tail, t_tail, s_tail = tail
    z_cand, t_cand, s_cand = candidate
    z_end = min(z_last, float(z_tail[-1]), float(z_cand[-1]))
    window = (z_tail <= z_end) & (z_tail >= z_end - _SAME_WATER_SPAN)
    z, t, s = z_tail[window], t_tail[window], s_tail[window]

    def speed(temperature, salinity):
        return np.asarray(sound_speed_at_depth(
            temperature, salinity, z, formula=formula,
            latitude=None if formula == 'mackenzie' else latitude),
            dtype=float)

    own = speed(t, s)
    return float(np.mean(
        np.abs(speed(np.interp(z, z_cand, t_cand), s) - own)
        + np.abs(speed(t, np.interp(z, z_cand, s_cand)) - own)))


def _continued_from_deeper_cells(profile, reach, *, point, cell, date, month,
                                 resolution, backend, decade, base_url,
                                 timeout, verbose, who, max_distance_km,
                                 reach_of='seafloor'):
    """``profile``, the WOA23 column read from grid cell ``cell`` for
    ``point``, continued towards the depth ``reach`` (m, the ``reach_of``
    the notice names) by nearby cells that hold deeper levels.

    A column ends at its own cell's seafloor. Where the seafloor at the
    point lies deeper — a 1° shelf cell over a continental slope: at
    (47.1, -6.2) the July column ends at 175 m over 2084 m of water — the
    water below is still in the thermocline and keeps cooling, which the
    fixed-temperature extension of :func:`extend_ssp_below_data` cannot
    follow: there it runs 21 m/s fast at 1500 m and 31 m/s at the seafloor,
    and the deep sound channel is gone. The analysed water of a neighbouring
    cell is the estimate to take instead.

    Which cell. The candidates are the cells within
    :data:`_WET_CELL_SEARCH_RINGS` rings of the point's own
    (:func:`_neighbour_cells`), no farther than ``max_distance_km``, that
    reach below the profile built so far. The nearest is not always the
    same water: the distribution of sound speed follows the water-mass
    structure (Etter, Underwater Acoustic Modeling and Simulation, §2.2.3),
    and a sill, "the low part of a ridge or rise separating ocean basins"
    (Etter, App. B), keeps the deep water of two basins apart — the
    Mediterranean profile against the Atlantic one across the Strait of
    Gibraltar (Jensen et al., Computational Ocean Acoustics, §1.4.2.2). At
    (5.5, 121.0), on the Celebes side of the Sulu ridge, the Sulu Sea cell
    and a Celebes Sea one stand equally far (124 km) and differ by 19 m/s
    at the 849 m seafloor. So a candidate is judged by how well its water
    agrees with the profile's deepest levels (:func:`_water_mismatch`, on
    the annual mean, which every cell holds down to its own seafloor). The
    cells are read nearest first, the adjacent ring before the outer one,
    and the search ends at the first that agrees within
    :data:`_SAME_WATER_TOLERANCE`; the outer ring is read only when no
    adjacent cell agrees, and when none does anywhere the one that differs
    least is taken. Reading stops there, so a column is seldom continued at
    the cost of more than two or three others (each is three requests to
    the server), where ranking every neighbour would read twenty-four.

    A cell whose column cannot be read is passed over and named in a
    provenance notice; the fetch fails only when a whole ring was tried, no
    cell could be read and the service was down — not reached at all, or
    answering "unavailable" through every retry — with that error, which a
    source chain names.

    The cell supplies the levels under the profile, down to the first one at
    or below ``reach``, and the search repeats below it until ``reach`` is
    covered or no candidate goes deeper. A cell's column is what a fetch at
    that cell reads (a month continued by the annual mean below 1500 m), its
    sound speed computed with the profile's own ``formula`` at the point's
    latitude. Each join is the blend a cast gets (:func:`_blend_below`), and
    starts no higher than the join before it, so a cell blends into the
    levels of the one before it and not into those above. Each cell used
    adds its record to the profile's ``data_sources`` and one provenance
    notice naming it, its distance and the depth it takes over at.

    Nothing is read when the profile already ends within
    :data:`_EXTRAPOLATION_WARN_M` of ``reach`` (the gap the extension covers
    unannounced) or on the deepest level WOA23 has. A cell farther than
    ``max_distance_km`` is not read: the limit says where data may come
    from, and the profile is the cell's own without it. What still lies
    below the result is left to :func:`extend_ssp_below_data`.
    """
    lat, lon = point
    period = _resolve_period(date, month)
    formula = profile.formula
    grid = dict(resolution=resolution, decade=decade, base_url=base_url,
                timeout=timeout, verbose=verbose)

    def short():
        z_last = float(profile.depths[-1])
        return (reach - z_last > _EXTRAPOLATION_WARN_M
                and z_last < _ANNUAL_MAX_DEPTH)

    if not short():
        return profile
    own_cell = _grid_index(lat, lon, resolution)[:2]
    rings = [[(i, j) for km, i, j in ring
              if (i, j) != tuple(cell)
              and (max_distance_km is None or km <= max_distance_km)]
             for ring in _neighbour_rings(*own_cell, resolution, lat, lon)]
    annual, unread = {}, {}             # columns read; cells that failed

    def annual_of(key):
        """The annual column of cell ``key``, read once; ``None`` when the
        read failed (the cell is then named in ``unread``). The annual field
        reaches each cell's own seafloor, so it says how deep a cell goes
        and what water it holds before its month is read."""
        if key not in annual:
            try:
                annual[key] = _get_column(backend, 0, *key, **grid)
            except (DataFetchError, ConfigurationError) as exc:
                annual[key], unread[key] = None, exc
        return annual[key]

    def agreeing_cell(z_last):
        """The cell that continues the profile below ``z_last``: the first,
        nearest ring first, that reaches deeper and agrees with ``tail``;
        else the one that differs least; ``None`` when none reaches
        deeper."""
        closest = None
        for ring in rings:
            for key in ring:
                column = annual_of(key)
                if (column is None or not column[0].size
                        or column[0][-1] <= z_last):
                    continue
                mismatch = (0.0 if tail is None or not tail[0].size
                            else _water_mismatch(tail, column, z_last,
                                                 formula, lat))
                if mismatch <= _SAME_WATER_TOLERANCE:
                    return key
                if closest is None or mismatch < closest[0]:
                    closest = (mismatch, key)
            # A ring tried with nothing read from a service that is down —
            # not reached, or answering "unavailable" (429 / 5xx) through
            # every retry: the next ring would fail the same way, 18.5 s of
            # retries a cell, and extending the column as if no deeper cell
            # existed would hide the outage.
            down = [exc for exc in unread.values()
                    if isinstance(exc, ServiceUnreachableError)
                    or unavailable_status(exc) is not None]
            if down and all(column is None for column in annual.values()):
                raise down[0]
        return None if closest is None else closest[1]

    try:
        tail = _get_column(backend, 0, *cell, **grid)
    except (DataFetchError, ConfigurationError):
        tail = None                     # nothing to compare with: nearest
    join = None                         # depth of the join before this one
    while short():
        z_last = float(profile.depths[-1])
        key = agreeing_cell(z_last)
        if key is None:
            break
        rings = [[other for other in ring if other != key] for ring in rings]
        column = annual[key]
        try:
            depths, temp, sal = column if period == 0 else _with_annual_below(
                *_get_column(backend, period, *key, **grid), period,
                lambda: column)
        except (DataFetchError, ConfigurationError) as exc:
            unread[key] = exc
            continue
        if not depths.size or depths[-1] <= z_last:
            continue
        closing = int(np.searchsorted(depths, reach)) + 1
        depths, temp, sal = depths[:closing], temp[:closing], sal[:closing]
        speed = np.asarray(sound_speed_at_depth(
            temp, sal, depths, formula=formula,
            latitude=None if formula == 'mackenzie' else lat), dtype=float)
        record = _woa_record(lat, lon, *key, resolution, date, month,
                             deepest_m=float(depths[-1]))
        joined_z, joined_c, top = _blend_below(
            np.asarray(profile.depths, dtype=float),
            np.asarray(profile.sound_speed, dtype=float)[:, 0], depths, speed,
            floor=join)
        provenance_notice(
            f"{who}: {record.source.name}: the column ends at "
            f"{z_last:.0f} m, above the {reach:.0f} m {reach_of}: below "
            f"{z_last:.0f} m the profile is the column of the "
            f"{record.describe_point()}, {record.offset_km:.1f} km from the "
            f"requested point, blended in over {top:.0f}-{z_last:.0f} m.")
        profile = SoundSpeedProfile(
            depths=joined_z, sound_speed=joined_c, kind='measured',
            data_sources=tuple(profile.data_sources) + (record,),
            formula=formula)
        tail, join = column, z_last
    if unread:
        _unread_cells_notice(unread, resolution, who)
    return profile


def _unread_cells_notice(unread, resolution, who):
    """Name the cells a search for deeper levels could not read and passed
    over (``unread``: cell → the error of its read), so a profile continued
    from a farther cell, or extended for want of one, says why."""
    centres = [DataProvenance(source=SOURCES['woa23'],
                              data_point=_cell_center(i, j, resolution)
                              ).describe_point() for i, j in unread]
    listed = ' and '.join(centres[:3]) + (
        f" and {len(centres) - 3} more" if len(centres) > 3 else '')
    kinds = ', '.join(dict.fromkeys(type(exc).__name__
                                    for exc in unread.values()))
    several = len(centres) > 1
    provenance_notice(
        f"{who}: {SOURCES['woa23'].name}: {len(centres)} neighbouring "
        f"cell{'s' if several else ''} could not be read ({kinds}) and "
        f"{'were' if several else 'was'} passed over in the search for "
        f"levels below the column: centred {listed}.")


@one_provenance_notice(subject="the profile's data",
                       record='uacpy.data.citations(ssp)')
def deepen_with_climatology(
    ssp,
    point: Coordinate,
    *,
    date: Union[str, _dt.date, None] = None,
    month: Optional[int] = None,
    source: str = 'woa23',
    resolution: Optional[str] = None,
    formula: Optional[str] = None,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    max_distance_km: Optional[float] = None,
) -> SoundSpeedProfile:
    """A measured cast continued below its deepest level by the WOA23
    climatology column at the same point and month.

    A CTD, XBT or glider cast usually stops above the seafloor, and the water
    below it keeps cooling. :func:`extend_ssp_below_data` holds the deepest
    temperature and adds the pressure term alone, which is right only from
    the deep isothermal layer down; a cast cut in the thermocline extends
    fast (30 m/s at 4.8 km for a 1000 m cast in the Bay of Biscay in July).
    This takes the analysed column instead. Over the cast's deepest
    :data:`CAST_BLEND` metres (all of a shorter cast) the profile blends
    from the cast to the column with a raised-cosine weight, so the join
    carries no step (a false reflector) and no gradient kink (a false turning
    depth for a ray model); below the cast it is the column. The result
    cites both records. It is what ``fetch_environment`` does to a fetched
    Argo cast; a profile passed to ``fetch_environment(ssp=...)`` is used as
    given, so deepen it with this first.

    Parameters
    ----------
    ssp : SoundSpeedProfile
        The cast: one column (not range-dependent).
    point : (lat, lon)
        Where the cast was taken, in decimal degrees.
    date : str or datetime.date, optional
        The cast's date; its month picks the climatological month. Mutually
        exclusive with ``month``.
    month : int, optional
        Climatological month ``1``–``12``. ``None`` (and no ``date``) takes
        the annual mean.
    source : {'woa23', 'local'}, optional
        ``'woa23'`` (default) reads the installed WOA23 grids, else the NCEI
        THREDDS server; ``'local'`` reads the installed grids only.
    resolution : {'1.00', '0.25'}, optional
        WOA23 grid spacing in degrees. ``None`` (default) is ``'1.00'``.
    formula : {'teos10', 'unesco', 'delgrosso', 'mackenzie'}, optional
        The equation the climatology's sound speed is computed with.
        ``None`` (default) takes the cast's own ``ssp.formula`` when it
        records one, else TEOS-10, so both sides of the join share one
        equation.
    timeout : float, optional
        Network timeout (s) of a THREDDS read. Default 60.
    verbose : bool or str, optional
        Logging gate. Default False.
    max_distance_km : float, optional
        Refuse a climatology column standing farther than this (km) from
        ``point``, as :func:`fetch_ssp` does; ``None`` (default) sets no
        limit beyond the wet-cell hop's ``ProvenanceWarning``.

    Returns
    -------
    SoundSpeedProfile
        The cast down to its deepest level, then the climatology column to
        its own deepest level (the WOA23 cell's seafloor). The cast itself
        when the column ends no deeper than the cast.

    Raises
    ------
    ConfigurationError
        ``ssp`` is not a one-column ``SoundSpeedProfile``, or ``source`` is
        not a WOA23 source.
    DataFetchError
        No WOA23 column at ``point`` (a dry cell, or ``source='local'``
        with the grids not installed), as :func:`fetch_ssp` raises it.

    Examples
    --------
    >>> import uacpy
    >>> cast = uacpy.SoundSpeedProfile(depths=[0.0, 200.0, 1000.0],
    ...                                sound_speed=[1512.0, 1505.0, 1492.0])
    >>> deep = uacpy.data.deepen_with_climatology(
    ...     cast, (45.6, -6.2), month=7, source='local')  # doctest: +SKIP
    """
    who = 'deepen_with_climatology'
    if not isinstance(ssp, SoundSpeedProfile):
        raise ConfigurationError(
            f"{who}: ssp is a {type(ssp).__name__}, not a "
            f"SoundSpeedProfile.",
            remediation="Build the cast as SoundSpeedProfile(depths=..., "
                        "sound_speed=...).")
    if ssp.is_range_dependent:
        raise ConfigurationError(
            f"{who}: ssp holds {ssp.sound_speed.shape[1]} range columns; it "
            f"deepens one cast.",
            remediation="Deepen each column on its own point and stack them "
                        "with SoundSpeedProfile.from_casts(ranges, "
                        "columns).")
    # Source ids match in any case, as on every other fetcher.
    if not isinstance(source, str) or source.lower() not in WOA_SOURCES:
        raise ConfigurationError(
            f"{who}: source={source!r} is not a climatology source.",
            remediation="Use 'woa23' (the installed grids, else NCEI "
                        "THREDDS online) or 'local' (the installed grids "
                        "only).")
    max_distance_km = checked_max_distance(max_distance_km, who)
    column = fetch_ssp(point, date=date, month=month,
                       formula=formula or ssp.formula
                       or DEFAULT_SOUND_SPEED_FORMULA,
                       resolution=resolution, source=source.lower(),
                       timeout=timeout, verbose=verbose,
                       max_distance_km=max_distance_km)
    return _blend_cast_onto_column(ssp, column, verbose=verbose)
