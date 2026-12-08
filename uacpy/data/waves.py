"""Significant wave height dispatcher — Copernicus WAVERYS / WaveWatch III.

Sea state is live-only (a mean-state climatology would smooth away the day-to-day
wave field it is meant to capture). Two sources, tried in order by ``'auto'``:
the Copernicus WAVERYS reanalysis (full history, 1980→present, needs the
``copernicusmarine`` login) and NOAA WaveWatch III (no auth, recent window).

The wave height drives the Pierson-Moskowitz sea surface in
:func:`uacpy.data.fetch_sea_surface`.
"""

from dataclasses import dataclass
from typing import Optional

from uacpy.core._export import ExportRecord
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.geo import as_coordinate
from uacpy.data._chain import (SourceChain, SourceProvider,
                               unused_setting_notices)
from uacpy.data._geo import checked_max_days, checked_max_distance
from uacpy.data.sources import DataProvenance
from uacpy.data._provenance_notice import one_provenance_notice

__all__ = ['SeaStateRecord', 'fetch_waves', 'WAVE_SOURCES']


@dataclass(frozen=True, eq=False)
class SeaStateRecord(ExportRecord):
    """The sea state at one point and date.

    What :func:`fetch_waves` and :func:`fetch_waves_operational` return.

    Parameters
    ----------
    hs : float
        Significant wave height, m.
    tp : float or None
        Peak wave period, s; None where the source has none (WaveWatch III,
        a WAVERYS dataset without it).
    provenance : DataProvenance
        The answering source (``provenance.source.id``), the requested point
        and date and, for WAVERYS, the snapped date and cell.

    See Also
    --------
    fetch_waves : What returns it.
    hs_to_pm_wind : The wind that raises ``hs``.

    Examples
    --------
    >>> import uacpy
    >>> record = uacpy.data.SeaStateRecord(
    ...     hs=2.0, tp=None,
    ...     provenance=uacpy.data.DataProvenance(
    ...         source=uacpy.data.SOURCES['ww3']))
    >>> record.provenance.source.id
    'ww3'
    """

    hs: float
    tp: Optional[float]
    provenance: DataProvenance

    _REPR_UNITS = {'hs': 'm', 'tp': 's'}

#: Valid wave sources — their catalogue ids — in the order ``'auto'`` tries
#: them: Copernicus WAVERYS (full history, needs the login) before WaveWatch
#: III (no auth, recent).
WAVE_SOURCES = ('waverys', 'ww3')


def _waverys_point(_backend, point, *, date, verbose, max_distance_km,
                   max_days, **_request):
    """A :data:`_WAVE_CHAIN` point fetch: the Copernicus WAVERYS record."""
    from uacpy.data.copernicus import fetch_waves_operational
    extra = {} if max_days is None else {'max_days': max_days}
    return fetch_waves_operational(point, date=date, verbose=verbose,
                                   max_distance_km=max_distance_km, **extra)


def _ww3_point(_backend, point, *, date, timeout, verbose, max_distance_km,
               base_url=None, **_request):
    """A :data:`_WAVE_CHAIN` point fetch: the WaveWatch III record."""
    from uacpy.data.ww3_live import _hs_at
    hs, prov = _hs_at(point, date=date, timeout=timeout, verbose=verbose,
                     max_distance_km=max_distance_km, who='fetch_waves',
                     base_url=base_url)
    return SeaStateRecord(hs=hs, tp=None, provenance=prov)


#: The wave sources, both live (sea state has no cached twin, so ``'auto'``
#: is the one preset).
_WAVE_CHAIN = SourceChain(
    'wave',
    providers=(SourceProvider('waverys', ('live',), _waverys_point),
               SourceProvider('ww3', ('live',), _ww3_point)),
    auto=WAVE_SOURCES, presets=('auto',))


@one_provenance_notice(subject="the sea state's data",
                       record="the result's .provenance")
def fetch_waves(point, *, date, source='auto', max_days=None, timeout=120.0,
                verbose=False, max_distance_km=None,
                base_url=None) -> SeaStateRecord:
    """Fetch the significant wave height at one point and date, m.

    ``'auto'`` tries the Copernicus WAVERYS reanalysis (full history), then
    NOAA WaveWatch III (recent).

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    date : str or datetime.date
        Calendar date of the sea state.
    source : str or sequence of str, optional
        ``'waverys'``, ``'ww3'``, a sequence of them, or ``'auto'``. Default
        is ``'auto'``.
    max_days : int, optional
        Time tolerance of the WAVERYS read, whole days. Default is None:
        its own (31).
    timeout : float, optional
        WaveWatch III request timeout, s; the Copernicus session owns its
        own. Default is 120.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.
    max_distance_km : float, optional
        Refuse a grid node farther than this, km. Default is None: no limit
        beyond its warning.
    base_url : str, optional
        The ERDDAP griddap root WaveWatch III is read from (a mirror serving
        ``ww3_global``). Default is None: ``uacpy.data.ww3_live.ERDDAP_URL``.

    Returns
    -------
    SeaStateRecord
        ``hs`` (m), ``tp`` (s, may be None) and the answering source's
        provenance.

    Raises
    ------
    ConfigurationError
        Without a code: ``base_url`` with no ``'ww3'`` in ``source``; an
        unknown source; a ``max_distance_km`` not None or positive; a
        ``max_days`` not a whole number of days at least 0.
    DataFetchError
        No source yields a value.

    Warns
    -----
    FallbackWarning
        ``max_days`` when WaveWatch III answered (it reads ``date`` itself);
        ``base_url`` when WAVERYS answered.
    ProvenanceWarning
        One per call: the node read far or stale from the point asked.

    See Also
    --------
    fetch_waves_operational : The WAVERYS read alone.
    fetch_sea_surface : A sea surface from the sea state.

    Examples
    --------
    >>> import uacpy
    >>> sea = uacpy.data.fetch_waves(
    ...     (45.6, -6.2), date='2024-07-15')  # doctest: +SKIP
    >>> uacpy.data.SOURCES['waverys'].name
    'Copernicus Marine WAVERYS global wave reanalysis'
    """
    as_coordinate(point)                       # validate before any request
    limit = checked_max_distance(max_distance_km, 'fetch_waves')
    if max_days is not None:
        max_days = checked_max_days(max_days, 'fetch_waves')
    if base_url is not None and 'ww3' not in _WAVE_CHAIN.resolve(source)[0]:
        raise ConfigurationError(
            f"fetch_waves: base_url= is the WaveWatch III ERDDAP griddap "
            f"root, which only source 'ww3' reads; source={source!r} does "
            f"not read it.",
            remediation="Drop base_url=, or include 'ww3' in source=.")
    request = dict(date=date, timeout=timeout, verbose=verbose,
                   max_distance_km=limit, max_days=max_days,
                   base_url=base_url)
    out, (name, _backend) = _WAVE_CHAIN.answer(
        source,
        lambda src, backend: _WAVE_CHAIN.fetch(
            src, backend, (point,), request, who='fetch_waves',
            keyword='source='),
        who='fetch_waves', keyword='source=')
    if name == 'ww3':
        unused_setting_notices('fetch_waves', [(
            'max_days', max_days,
            "WaveWatch III answered, and it reads the field at 00:00 UTC of "
            "date= itself, with no time tolerance (only WAVERYS reads "
            "max_days)")])
    else:
        unused_setting_notices('fetch_waves', [(
            'base_url', base_url,
            "WAVERYS answered, and only WaveWatch III reads base_url")])
    return out
