"""NOAA/NCEI Blended Seawinds (NBS) live 10 m wind (public domain).

NBS blends all available scatterometers over an ERA5 background into a global
0.25°, 6-hourly 10 m wind field spanning 1987→present — so it serves any
historical date, not just recent ones. Served live from the NOAA CoastWatch
**ERDDAP** griddap service (no auth), like the Argo / EMODnet fetchers.

The 10 m wind speed feeds two consumers: the Wenz ambient-noise wind term
(:class:`uacpy.noise.WenzNoise`, whose ``wind_speed_kn`` is in **knots**, the unit
returned here) and the Pierson-Moskowitz sea surface
(:func:`uacpy.data.fetch_sea_surface`, when no wave source is available).

NBS is a U.S. Government work — **public domain**.
"""

import numpy as np

from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.core.units import mps_to_knots
from uacpy.core.geo import as_coordinate
from uacpy.data._chain import lower_source_spec, raise_substantive
from uacpy.data._geo import (AlongTrack, along_track_waypoints,
                             cell_half_diagonal_km, checked_max_distance,
                             checked_offset, require_source)
from uacpy.data._http import (USER_AGENT, ServiceUnreachableError,
                              erddap_griddap_url, erddap_point, http_get)
from uacpy.core.geo import parse_date
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy.data._provenance_notice import (one_provenance_notice,
                                           provenance_notice)

__all__ = ['fetch_wind', 'fetch_wind_transect', 'ERDDAP_URL', 'WIND_SOURCES']

ERDDAP_URL = 'https://coastwatch.noaa.gov/erddap/griddap'
DATASET = 'noaacwBlendedWinds6hr'
#: NBS's grid spacing (deg), the cell the offset rule measures against.
NBS_GRID_DEG = 0.25
#: (u, v) component pairs to combine — ``noaacwBlendedWinds6hr`` carries
#: ``u_wind`` / ``v_wind`` — then scalar speed candidates as schema tolerance.
_COMPONENT_VARS = (('u_wind', 'v_wind'), ('u', 'v'))
_SPEED_VARS = ('windspeed', 'wind_speed')

#: The live NBS product by its catalogue id (the id its provenance records
#: carry), and ``'local'`` for its cached monthly climatology.
WIND_SOURCES = ('nbs', 'local')


#: The sources :func:`fetch_wind` and :func:`fetch_wind_transect` take:
#: :data:`WIND_SOURCES` and ``'auto'`` (live, then the climatology).
_FETCH_WIND_SOURCES = WIND_SOURCES + ('auto',)


def _check_source(source, allowed=WIND_SOURCES):
    require_source(source, allowed, 'wind source',
                   "Use 'nbs' (NBS live), 'local' (cached monthly "
                   "climatology; see install.sh --data wind)"
                   + (" or 'auto' (live, then the climatology)."
                      if 'auto' in allowed else "."))


def _griddap_url(var, when, lat, lon, base_url=None):
    return erddap_griddap_url(
        ERDDAP_URL if base_url is None else str(base_url).rstrip('/'),
        DATASET, var, when, lat, lon, level=10.0)


def _refuse_an_unread_base_url(base_url, source, who):
    """Refuse a ``base_url`` with ``source='local'``: the cached
    climatology reads no host."""
    if base_url is not None and source == 'local':
        raise ConfigurationError(
            f"{who}: base_url= is the NBS ERDDAP griddap root, which "
            f"source='nbs' and source='auto' read; source='local' reads the "
            f"cached climatology.",
            remediation="Drop base_url=, or pass source='nbs'.")


def _fetch_var(var, when, lat, lon, *, timeout, verbose, base_url=None):
    """``(value, node, time)``: ``var`` at the grid node NBS selected for the
    query, that node's ``(lat, lon)`` (``None`` when unnamed) and the time
    step read (ISO 8601 UTC, ``None`` when unnamed)."""
    url = _griddap_url(var, when, lat, lon, base_url)
    body = http_get(url, timeout=timeout, verbose=verbose, source='wind',
                    user_agent=USER_AGENT).decode('utf-8', 'replace')
    point = erddap_point(body)
    node = None if point.lat is None else (point.lat, point.lon)
    return point.value, node, point.time


def _wind_speed(lat, lon, when, *, timeout, verbose, base_url=None):
    """``(speed, node, time)``: the 10 m wind speed (m/s) at a cell,
    √(u²+v²), else a scalar speed var, the ``(lat, lon)`` of the node read
    and the time step read. Each variable is its own request; a server that
    cannot be reached at all (``ServiceUnreachableError``) ends the search
    at the first, since no other variable name would reach it."""
    last_exc = None
    for u_var, v_var in _COMPONENT_VARS:
        try:
            u, node, step = _fetch_var(u_var, when, lat, lon,
                                       timeout=timeout, verbose=verbose,
                                       base_url=base_url)
            v, _, _ = _fetch_var(v_var, when, lat, lon, timeout=timeout,
                                 verbose=verbose, base_url=base_url)
        except ServiceUnreachableError:
            raise
        except DataFetchError as exc:
            last_exc = exc
            continue
        if not (np.isfinite(u) and np.isfinite(v)):
            raise DataFetchError(
                f"NBS has no wind at ({lat:.4f}, {lon:.4f}) on {parse_date(when)}.",
                remediation="Pick an ocean location/date in range, or "
                            "source='local'.",
            )
        return float(np.hypot(u, v)), node, step
    for var in _SPEED_VARS:
        try:
            speed, node, step = _fetch_var(var, when, lat, lon,
                                           timeout=timeout, verbose=verbose,
                                           base_url=base_url)
        except ServiceUnreachableError:
            raise
        except DataFetchError as exc:
            last_exc = exc
            continue
        # A speed cannot be negative: a negative number is a fill or a schema
        # change, and reads as no value rather than as its magnitude.
        if np.isfinite(speed) and speed >= 0.0:
            return speed, node, step
    raise DataFetchError(
        f"NBS returned no wind speed at ({lat:.4f}, {lon:.4f}): "
        f"{last_exc.message}",
        remediation="Retry, or use source='local' (cached climatology).",
    ) from last_exc


def _wind_at(point, *, date, source='nbs', timeout=60.0, verbose=False,
            max_distance_km=None, who='fetch_wind', base_url=None):
    """``(speed in knots, the 'nbs' DataProvenance of the cell read)`` at a
    ``(lat, lon)`` point: the reading :func:`fetch_wind` returns and the
    record :func:`uacpy.data.fetch_sea_surface` stamps, through the offset
    rule (a warning once the cell read is not the point's own 0.25° cell, a
    refusal past ``max_distance_km``). The record's ``data_date`` is the step
    read (live) or the climatology's month and reference period (cached).
    ``base_url`` is the NBS griddap root (``None``: :data:`ERDDAP_URL`)."""
    source = lower_source_spec(source)
    _check_source(source)
    _refuse_an_unread_base_url(base_url, source, who)
    lat, lon = as_coordinate(point)
    if source == 'local':
        from uacpy.data import wind_local
        speed = wind_local.wind_speed(point, date=date)
        node = wind_local.wind_cell(point)
        step = (f"month {parse_date(date).month:02d}, "
                f"{wind_local.climatology_period()}")
    else:
        speed, node, step = _wind_speed(lat, lon, date, timeout=timeout,
                                        verbose=verbose, base_url=base_url)
    prov = checked_offset(
        DataProvenance(source=SOURCES['nbs'], data_point=node,
                       data_date=step,
                       requested_point=(lat, lon),
                       requested_date=parse_date(date).isoformat(),
                       point_kind='cell', cell_size_deg=NBS_GRID_DEG),
        who=who,
        warn_km=cell_half_diagonal_km(lat if node is None else node[0],
                                      NBS_GRID_DEG, NBS_GRID_DEG),
        max_distance_km=max_distance_km)
    return float(mps_to_knots(speed)), prov


def fetch_wind(point, *, date, source='nbs', timeout=60.0, verbose=False,
               max_distance_km=None, base_url=None):
    """Fetch the 10 m wind speed at one point and date, kn.

    The source's m/s converted to knots. The value is raw, with no provenance:
    :func:`fetch_wind_transect` and :func:`fetch_sea_surface` record the cell
    and period read.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    date : str or datetime.date
        Calendar date, read at 00:00 UTC (a time of day is ignored).
    source : {'nbs', 'local', 'auto'}, optional
        NBS live at 00:00 UTC of ``date``, the cached monthly climatology
        (``./install.sh --data wind``), or live then the climatology with a
        time-offset notice. Default is ``'nbs'``.
    timeout : float, optional
        Network timeout of each request, s. Default is 60.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.
    max_distance_km : float, optional
        Refuse a cell farther than this, km. Default is None: no limit
        beyond its warning.
    base_url : str, optional
        The NBS ERDDAP griddap root, for a mirror; refused with
        ``source='local'``. Default is None: the module's ``ERDDAP_URL``.

    Returns
    -------
    float
        The wind speed, kn.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown source; ``base_url`` with ``'local'``;
        a ``max_distance_km`` not None or positive.
    DataFetchError
        No wind at the point (land, out of range), or the cell farther than
        ``max_distance_km``.

    Warns
    -----
    ProvenanceWarning
        The cell read is not the point's own; ``'auto'`` answered by the
        climatology (the month's mean instead of ``date``).

    See Also
    --------
    fetch_wind_transect : The wind along a great circle.
    fetch_sea_surface : A sea surface from the wind or the waves.

    Examples
    --------
    >>> import uacpy
    >>> wind_kn = uacpy.data.fetch_wind(
    ...     (45.6, -6.2), date='2024-07-15')  # doctest: +SKIP
    >>> uacpy.data.SOURCES['nbs'].name
    'NOAA/NCEI Blended Seawinds (NBS)'
    """
    limit = checked_max_distance(max_distance_km, 'fetch_wind')
    source = lower_source_spec(source)
    _check_source(source, _FETCH_WIND_SOURCES)
    kw = dict(date=date, timeout=timeout, verbose=verbose,
              max_distance_km=limit)
    if source != 'auto':
        return _wind_at(point, source=source, base_url=base_url, **kw)[0]
    return _wind_live_then_cached(point, base_url=base_url, **kw)[0]


def _wind_live_then_cached(point, *, date, timeout, verbose,
                           max_distance_km, who='fetch_wind', base_url=None):
    """``source='auto'``: :func:`_wind_at` from NBS live and, when it gives
    no wind, from the cached climatology, with a provenance notice stating
    the time offset; both failures raise as one."""
    kw = dict(date=date, timeout=timeout, verbose=verbose,
              max_distance_km=max_distance_km, who=who)
    try:
        return _wind_at(point, source='nbs', base_url=base_url, **kw)
    except DataFetchError as live:
        why = str(live).splitlines()[0]
        try:
            speed, prov = _wind_at(point, source='local', **kw)
        except (ConfigurationError, DataFetchError) as cached:
            raise_substantive([live, cached])
    provenance_notice(
        f"{who}: NBS live gave no wind for {parse_date(date).isoformat()} "
        f"({why}); the cached climatology answered, the {prov.data_date} "
        f"mean: a mean state, not that day's.")
    return speed, prov


@one_provenance_notice(subject='the samples',
                       record="the result's .provenance")
def fetch_wind_transect(start, end, *, date, n_points=None, max_points=None,
                        source='nbs', timeout=60.0, verbose=False,
                        max_distance_km=None, base_url=None):
    """Fetch the 10 m wind speed along ``start`` to ``end``, kn.

    One ``'nbs'`` record per waypoint: the cell read, its offset, the requested
    date and the date of the data (the live step, or the climatology's month
    and period).

    Parameters
    ----------
    start, end : (float, float)
        Transect endpoints ``(lat, lon)``, decimal degrees; ranges run from
        ``start``.
    date : str or datetime.date
        Calendar date.
    n_points : int or {'auto'}, optional
        Waypoints, at least 2; ``'auto'`` probes ``max_points`` and keeps one
        per 0.25 degree climatology cell crossed, with ``source='local'`` only,
        ends anchored. Default is None: 6 (uacpy guidance), within
        ``max_points``.
    max_points : int, optional
        The waypoints ``'auto'`` probes; an explicit ``n_points`` above an
        explicit ``max_points`` is refused. Default is None: 1000 for
        ``'auto'`` (uacpy guidance).
    source : {'nbs', 'local', 'auto'}, optional
        NBS live at 00:00 UTC of ``date``, the cached monthly climatology
        (``./install.sh --data wind``), or live then the climatology with a
        time-offset notice. Default is ``'nbs'``.
    timeout : float, optional
        Network timeout of each request, s. Default is 60.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.
    max_distance_km : float, optional
        Refuse a waypoint whose cell stands farther than this, km. Default is
        None: no limit beyond the per-waypoint warning.
    base_url : str, optional
        The NBS ERDDAP griddap root, for a mirror; refused with
        ``source='local'``. Default is None: the module's ``ERDDAP_URL``.

    Returns
    -------
    AlongTrack
        ``quantity='wind_speed'``, in kn, one record per waypoint.

    Raises
    ------
    ConfigurationError
        ``transect.coincident_endpoints``, ``transect.antipodal_endpoints``
        (``end``); without a code: an ``n_points`` not a count of at least 2,
        or above an explicit ``max_points``; ``'auto'`` with a live source; an
        unknown source; ``base_url`` with ``'local'``; a ``max_distance_km``
        not None or positive.
    DataFetchError
        No wind at a waypoint.

    Warns
    -----
    ProvenanceWarning
        One per call, listing the waypoints read from another cell or from
        the climatology.

    See Also
    --------
    fetch_wind : One point.
    AlongTrack : The record returned.

    Examples
    --------
    >>> import uacpy
    >>> track = uacpy.data.fetch_wind_transect(
    ...     (45.0, -6.0), (45.0, -5.0), date='2024-07-15',
    ...     source='local')  # doctest: +SKIP
    >>> uacpy.data.SOURCES['nbs'].commercial_use
    True
    """
    who = 'fetch_wind_transect'
    limit = checked_max_distance(max_distance_km, who)
    source = lower_source_spec(source)
    _check_source(source, _FETCH_WIND_SOURCES)
    _refuse_an_unread_base_url(base_url, source, who)
    if isinstance(n_points, str) and n_points == 'auto' and source != 'local':
        raise ConfigurationError(
            f"{who}: n_points='auto' probes the cells of the cached "
            f"climatology (source='local'); the live NBS service answers one "
            f"request per waypoint, so it has no cells to probe.",
            remediation="Pass source='local', or an integer n_points.")

    def cell_of(lat, lon):
        from uacpy.data import wind_local
        return wind_local.wind_cell((lat, lon))

    lats, lons, ranges = along_track_waypoints(
        start, end, n_points, max_points, who=who, cell_of=cell_of)
    kw = dict(date=date, timeout=timeout, verbose=verbose,
              max_distance_km=limit, who=who, base_url=base_url)
    readings = [(_wind_live_then_cached((la, lo), **kw) if source == 'auto'
                 else _wind_at((la, lo), source=source, **kw))
                for la, lo in zip(lats, lons)]
    return AlongTrack(ranges=np.asarray(ranges), lats=np.asarray(lats),
                      lons=np.asarray(lons),
                      data=np.array([speed for speed, _prov in readings]),
                      unit='kn', quantity='wind_speed',
                      provenance=tuple(prov for _speed, prov in readings))
