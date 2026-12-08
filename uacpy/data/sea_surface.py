"""Fetched sea-state → a Pierson-Moskowitz sea-surface altimetry realization.

Turns a fetched sea state into the :class:`~uacpy.core.altimetry.Altimetry`
carrier ``Environment(altimetry=...)`` consumes for rough-surface scattering,
with the sea state's provenance on its ``data_sources``. The
observed significant wave height ``Hs`` is inverted to the effective
Pierson-Moskowitz wind ``U = √(Hs / 0.0213)`` (the inverse of
:data:`uacpy.core.altimetry.PM_WAVE_HEIGHT_COEFFICIENT`) and handed to
:func:`uacpy.core.altimetry.generate_sea_surface`, so the realization reproduces the
observed ``Hs`` regardless of whether the sea is fully developed. When no wave
source is available it falls back to the fetched 10 m wind, scaled to the
19.5 m PM reference height (a fully-developed assumption) — the live NBS field
first, then the cached NBS monthly climatology.
"""

import numpy as np

from uacpy.core.altimetry import Altimetry
from uacpy.core.altimetry import (PM_WAVE_HEIGHT_COEFFICIENT,
                                  SEA_SURFACE_CALM_WIND, generate_sea_surface)
from uacpy.core.units import knots_to_mps, mps_to_knots
from uacpy._log import log_message
from uacpy.core.geo import as_coordinate
from uacpy.data._geo import checked_max_days, checked_max_distance
from uacpy.data._chain import (SourceChain, SourceProvider,
                               unused_setting_notices)
from uacpy.data._provenance_notice import one_provenance_notice
from uacpy.data.wind_live import WIND_SOURCES

__all__ = ['fetch_sea_surface', 'hs_to_pm_wind', 'SEA_SURFACE_SOURCES']

SEA_SURFACE_SOURCES = ('waverys', 'ww3', 'nbs', 'local', 'auto')
#: Wind scaling from the 10 m observation height to the 19.5 m
#: Pierson-Moskowitz reference height: the inverse of the approximate ratio
#: v10/v20 ≈ 0.94 (Dobson 1981) of Ainslie, *Principles of Sonar Performance
#: Modelling*, §8.1.1.1.2 Eq. (8.12), whose 20 m is the PM measurement height
#: of 19.5 m rounded (§4.3.2.1, footnote 23). A neutral log profile over a
#: plausible sea roughness gives 1.05-1.06, close to it; the ratio depends on
#: the air-sea stability (Ainslie Fig. 4.19), so it is a neutral-stability
#: value, and a wave height built from a 10 m wind is approximate.
_U10_TO_U195 = 1.0 / 0.94


def _pm_wind_ms(hs):
    """The Pierson-Moskowitz wind (m/s, 19.5 m) of significant wave height
    ``hs`` (m): ``U = √(Hs / PM_WAVE_HEIGHT_COEFFICIENT)``, the inverse of
    the height :func:`generate_sea_surface` draws at; a negative ``hs`` is
    taken as 0."""
    return float(np.sqrt(max(float(hs), 0.0) / PM_WAVE_HEIGHT_COEFFICIENT))


def hs_to_pm_wind(hs):
    """Return the Pierson-Moskowitz wind that raises wave height ``hs``, kn.

    Inverts the fully developed sea's height law; the wind is at the 19.5 m
    reference height, not 10 m, and feeds
    :func:`~uacpy.generate_sea_surface`'s ``wind_speed_19_5m_kn``.

    Parameters
    ----------
    hs : float
        Significant wave height, m; a negative value counts as 0.

    Returns
    -------
    float
        The wind at 19.5 m, kn.

    See Also
    --------
    fetch_sea_surface : Builds the surface from a fetched ``hs``.
    uacpy.generate_sea_surface : The realization.

    Examples
    --------
    >>> import uacpy
    >>> round(uacpy.data.hs_to_pm_wind(2.0), 1)
    18.8
    """
    return float(mps_to_knots(_pm_wind_ms(hs)))


@one_provenance_notice(subject="the surface's data",
                       record='uacpy.data.citations(surface)')
def fetch_sea_surface(point, *, date, rmax, n_points=None, rng=None,
                      source='auto', max_days=None, timeout=120.0,
                      verbose=False, max_distance_km=None):
    """Fetch a sea-surface realization and the provenance of its sea state.

    A Pierson-Moskowitz realization over ``0`` to ``rmax`` from the first
    source that answers: a wave height, or a wind taken as fully developed.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    date : str or datetime.date
        Calendar date of the sea state.
    rmax : float
        Range extent of the realization, m: the transect length.
    n_points : int, optional
        Range samples. Default is None: 8 per peak wavelength, 500 to
        200 000.
    rng : numpy.random.Generator, optional
        Generator the realization draws from, for a reproducible surface.
        Default is None: a fresh one each call.
    source : str or sequence of str, optional
        ``'waverys'``, ``'ww3'`` (wave height), ``'nbs'`` (live 10 m wind),
        ``'local'`` (cached wind climatology, a mean state), tried in order.
        Default is ``'auto'``: all four in that order.
    max_days : int, optional
        Time tolerance of the WAVERYS read, whole days. Default is None: its
        own.
    timeout : float, optional
        Network timeout of each request, s. Default is 120.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.
    max_distance_km : float, optional
        Refuse a sea state read farther than this, km. Default is None: no
        limit beyond its warning.

    Returns
    -------
    Altimetry
        ``.ranges`` 0 to ``rmax``, ``.heights`` (m), and one
        ``.data_sources`` record of the source that answered.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown source; a ``max_distance_km`` not None or
        positive; a ``max_days`` not a whole number of days at least 0.
    DataFetchError
        No source yields a sea state.

    Warns
    -----
    FallbackWarning
        ``max_days`` when a wind source answered.
    NumericsWarning
        A count capped at 200 000, or pinned too coarse for the peak (an
        aliased, flatter surface).
    ProvenanceWarning
        One per call: the sea state read far or stale from the point asked.

    See Also
    --------
    hs_to_pm_wind : The wind a wave height stands for.
    fetch_waves : The sea state alone.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> surface = uacpy.data.fetch_sea_surface(
    ...     (45.6, -6.2), date='2024-07-15', rmax=20000.0,
    ...     rng=np.random.default_rng(1))  # doctest: +SKIP
    >>> round(uacpy.data.hs_to_pm_wind(2.0), 1)
    18.8
    """
    as_coordinate(point)                       # validate before any request
    limit = checked_max_distance(max_distance_km, 'fetch_sea_surface')
    if max_days is not None:
        max_days = checked_max_days(max_days, 'fetch_sea_surface')
    request = dict(date=date, max_days=max_days, timeout=timeout,
                   verbose=verbose, max_distance_km=limit, rmax=rmax,
                   n_points=n_points, rng=rng)
    surface, (answered, _backend) = _SEA_SURFACE_CHAIN.answer(
        source,
        lambda src, backend: _SEA_SURFACE_CHAIN.fetch(
            src, backend, (point,), request, who='fetch_sea_surface',
            keyword='source='),
        who='fetch_sea_surface', keyword='source=')
    if answered in WIND_SOURCES:
        unused_setting_notices('fetch_sea_surface', [(
            'max_days', max_days,
            "the NBS wind answered, which takes no time tolerance (only "
            "WAVERYS reads max_days)")])
    return surface


def _wave_surface(backend, point, *, date, max_days, timeout, verbose,
                  max_distance_km, rmax, n_points, rng, **_request):
    """A :data:`_SEA_SURFACE_CHAIN` fetch from a wave source (``backend`` is
    its :func:`~uacpy.data.fetch_waves` source): the realization of the
    Pierson-Moskowitz wind of the significant wave height read."""
    from uacpy.data.waves import fetch_waves
    w = fetch_waves(point, date=date, source=backend, max_days=max_days,
                    timeout=timeout, verbose=verbose,
                    max_distance_km=max_distance_km)
    u = _pm_wind_ms(w.hs)
    log_message('waves', f"Hs {w.hs:.2f} m ({w.provenance.source.id}) → "
                f"PM wind {float(mps_to_knots(u)):.1f} kn", verbose=verbose)
    return _altimetry(_surface(rmax, u, n_points, rng), w.provenance)


def _wind_surface(backend, point, *, date, timeout, verbose, max_distance_km,
                  rmax, n_points, rng, **_request):
    """A :data:`_SEA_SURFACE_CHAIN` fetch from the NBS wind (``backend`` is
    the live ``'nbs'`` or the cached ``'local'`` climatology): the
    realization of the 10 m wind scaled to the 19.5 m reference height."""
    from uacpy.data.wind_live import _wind_at
    knots, wind_prov = _wind_at(point, date=date, source=backend,
                               timeout=timeout, verbose=verbose,
                               max_distance_km=max_distance_km,
                               who='fetch_sea_surface')
    u = float(knots_to_mps(knots)) * _U10_TO_U195
    kind = 'climatology' if backend == 'local' else 'live'
    log_message('wind', f"U10 {knots:.1f} kn (nbs {kind}) → PM wind "
                f"{float(mps_to_knots(u)):.1f} kn", verbose=verbose)
    # The wind reading's own record: the 0.25° cell read and the live step
    # (or the cached climatology's month and reference period), through the
    # offset rule already.
    return _altimetry(_surface(rmax, u, n_points, rng), wind_prov)


#: The sea-surface sources: the wave heights, then the live 10 m wind, then
#: the cached NBS monthly climatology (``install.sh --data wind``) — a mean
#: state, not the day's, so it is the last source of ``'auto'`` rather than
#: the cache-first twin the other axes try first: for sea state the
#: date-specific product is the better answer. ``'local'`` (the cached
#: sources alone) is that climatology.
_SEA_SURFACE_CHAIN = SourceChain(
    'sea surface',
    providers=(SourceProvider('waverys', ('waverys',), _wave_surface),
               SourceProvider('ww3', ('ww3',), _wave_surface),
               SourceProvider('nbs', ('nbs',), _wind_surface),
               SourceProvider('local', ('local',), _wind_surface)),
    auto=('waverys', 'ww3', 'nbs', 'local'))


def _altimetry(pairs, prov):
    """``(n, 2)`` ``[range, height]`` pairs → an ``Altimetry`` stamped
    with ``prov``."""
    pairs = np.asarray(pairs, dtype=float)
    return Altimetry(ranges=pairs[:, 0], heights=pairs[:, 1],
                     data_sources=(prov,))


def _surface(rmax, wind_ms, n_points, rng):
    # A calm sea (near-zero wind / wave) would trip generate_sea_surface's
    # positive-wind guard; floor it to the calm threshold, which the core
    # sizing rule answers with its fixed count and no warning — the
    # realization stands in for a flat surface either way. Sizing, cap and
    # the under-resolution warning are generate_sea_surface's.
    wind_ms = max(wind_ms, SEA_SURFACE_CALM_WIND)
    return generate_sea_surface(rmax, mps_to_knots(wind_ms), n_points=n_points,
                                rng=rng)
