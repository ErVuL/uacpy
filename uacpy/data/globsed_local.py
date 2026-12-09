"""Offline GlobSed total sediment thickness (NCEI, public domain).

``install.sh --data globsed`` downloads the GlobSed v3 grid — a global
5-arc-minute ``z(lat, lon)`` field of **total sediment thickness (m)** (Straume
et al. 2019, NOAA NCEI) — into the cache. This module samples it locally.

Sediment thickness is the low-frequency complement to a surficial grain size:
at tens of Hz the field penetrates the whole sediment column, so whether it
reaches basement (and how thick the column is) matters more than the top-cm
texture. Pair it with :mod:`uacpy.data.crust1_local` for a layered bottom.
"""

from pathlib import Path
from typing import Optional

import numpy as np

from uacpy.core.exceptions import DataFetchError
from uacpy.data import _cache
from uacpy.core.geo import as_coordinate
from uacpy.data._geo import (AlongTrack, along_track_waypoints,
                             checked_max_distance)
from uacpy.data._http import download_grid_file
from uacpy.data._netcdf import NetcdfGrid
from uacpy.data._provenance_notice import one_provenance_notice

__all__ = ['download_globsed_db', 'fetch_sediment_thickness',
           'fetch_sediment_thickness_transect']

GLOBSED_FILE = 'GlobSed-v3.nc'
GLOBSED_URL = ('https://www.ncei.noaa.gov/data/oceans/archive/arc0231/0305030/'
               '1.1/data/0-data/GlobSed/GlobSed_package3/GlobSed-v3.nc')


def download_globsed_db(cache_dir=None, *, url: Optional[str] = None,
                        timeout=300.0, verbose=False):
    """Download the GlobSed v3 sediment-thickness grid into the cache.

    Writes ``GlobSed-v3.nc``, by curl where available (NCEI throttles Python's
    urllib), else urllib.

    Parameters
    ----------
    cache_dir : str or path-like, optional
        Directory to write into. Default is None: ``dataset_root('globsed')``.
    url : str, optional
        The one address to fetch (a mirror); the result is the same.
        Default is None: ``uacpy.data.globsed_local.GLOBSED_URL``.
    timeout : float, optional
        Network timeout of the download, s. Default is 300.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.

    Returns
    -------
    pathlib.Path
        The path: the grid written.

    Raises
    ------
    DataFetchError
        The download fails.

    See Also
    --------
    fetch_sediment_thickness : Reads it.
    dataset_root : Where it is written.

    Examples
    --------
    >>> import uacpy
    >>> path = uacpy.data.download_globsed_db()  # doctest: +SKIP
    >>> uacpy.data.dataset_root('globsed').name
    'globsed'
    """
    return download_grid_file(
        'globsed', url or GLOBSED_URL, GLOBSED_FILE,
        "downloading GlobSed v3 sediment thickness (~11 MB)",
        "GlobSed grid cached", cache_dir=cache_dir, timeout=timeout,
        verbose=verbose)


class _GlobSedGrid(NetcdfGrid):
    """Nearest-cell accessor over the GlobSed ``z(lat, lon)`` thickness grid.

    GlobSed is **gridline**-registered, not cell-centre: its 5′ axes are nodes
    at exact degrees, latitude south-up over −90 → 90 (2161 nodes) and longitude
    over −180 → 180 (4321). Both meridian ends are therefore stored, and a query
    at +180° wraps to the −180° column — harmless, since the two columns hold
    identical values. Land and unmapped cells are ``NaN``, not zero, so a real
    zero means "no sediment", not "no data".
    """

    dataset_name = 'globsed'

    def __init__(self, path):
        try:
            super().__init__(path)
            self._z = self.var('z')
        except KeyError as exc:
            raise _cache.UnreadableCacheError(
                f"GlobSed NetCDF {Path(path).name} is missing an expected "
                f"variable ({exc}); its schema may have changed.",
                remediation="Re-run ./install.sh --data globsed.",
            ) from exc

    def thickness(self, lat, lon):
        return self.cell(self._z, self.row(lat), self.col(lon))


def _grid():
    return _cache.cached_grid('globsed', GLOBSED_FILE, _GlobSedGrid)


def fetch_sediment_thickness(point, *, max_distance_km=None):
    """Fetch the total sediment thickness at one point from GlobSed, m.

    Raw, with no provenance: ``fetch_bottom(source='crust1')``, which rescales
    the CRUST1.0 sediment column to it, records it.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    max_distance_km : float, optional
        Refuse a grid node farther than this, km. Default is None: no limit
        beyond its ``ProvenanceWarning``.

    Returns
    -------
    float
        The thickness, m.

    Raises
    ------
    ConfigurationError
        Without a code: a ``max_distance_km`` not None or positive; the
        ``globsed`` cache not installed (``MissingCacheError``, ``./install.sh
        --data globsed``).
    DataFetchError
        No value at the point (land, unmapped); the node farther than
        ``max_distance_km``; the cached file unreadable
        (``UnreadableCacheError``).

    Warns
    -----
    ProvenanceWarning
        The node read stands off the point.

    See Also
    --------
    fetch_sediment_thickness_transect : Along a great circle.
    download_globsed_db : Installs the grid.

    Examples
    --------
    >>> import uacpy
    >>> h = uacpy.data.fetch_sediment_thickness((45.6, -6.2))  # doctest: +SKIP
    >>> uacpy.data.SOURCES['globsed'].name
    'GlobSed total sediment thickness (NOAA NCEI)'
    """
    lat, lon = as_coordinate(point)
    globsed_node(lat, lon, who='fetch_sediment_thickness',
                 max_distance_km=checked_max_distance(
                     max_distance_km, 'fetch_sediment_thickness'))
    thk = _grid().thickness(lat, lon)
    if not np.isfinite(thk):
        raise DataFetchError(
            f"GlobSed has no sediment thickness at {lat:.3f}, {lon:.3f} "
            "(land or unmapped).",
            remediation="Pick an offshore point, or supply a thickness directly.",
        )
    return thk


def globsed_node(lat, lon, *, who, max_distance_km=None):
    """The ``'globsed'`` provenance of the node a ``(lat, lon)`` read lands
    on, through the offset rule."""
    return _grid().node_provenance('globsed', lat, lon, who=who,
                                   max_distance_km=max_distance_km)


@one_provenance_notice(subject='the samples',
                       record="the result's .provenance")
def fetch_sediment_thickness_transect(start, end, *, n_points=None,
                                      max_points=None,
                                      max_distance_km=None) -> AlongTrack:
    """Fetch the GlobSed sediment thickness along ``start`` to ``end``, m.

    One ``'globsed'`` record per waypoint (the node read and its offset); NaN
    where GlobSed has no value.

    Parameters
    ----------
    start, end : (float, float)
        Transect endpoints ``(lat, lon)``, decimal degrees; ranges run from
        ``start``.
    n_points : int or {'auto'}, optional
        Waypoints, at least 2; ``'auto'`` probes ``max_points`` and keeps one
        per 5 arc-minute grid node crossed, ends anchored. Default is None: 6
        (uacpy guidance), within ``max_points``.
    max_points : int, optional
        The waypoints ``'auto'`` probes; an explicit ``n_points`` above an
        explicit ``max_points`` is refused. Default is None: 1000 for
        ``'auto'`` (uacpy guidance).
    max_distance_km : float, optional
        Refuse a waypoint whose node stands farther than this, km. Default is
        None: no limit beyond the per-waypoint warning.

    Returns
    -------
    AlongTrack
        ``quantity='sediment_thickness'``, m, one record per waypoint.

    Raises
    ------
    ConfigurationError
        ``transect.coincident_endpoints``, ``transect.antipodal_endpoints``
        (``end``); without a code: an ``n_points`` not a count of at least 2,
        or above an explicit ``max_points``; the ``globsed`` cache not
        installed (``MissingCacheError``, ``./install.sh --data globsed``).
    DataFetchError
        A waypoint's node farther than ``max_distance_km``.

    Warns
    -----
    ProvenanceWarning
        One per call, listing the waypoints whose node stands off them.

    See Also
    --------
    fetch_sediment_thickness : One point.
    AlongTrack : The record returned.

    Examples
    --------
    >>> import uacpy
    >>> track = uacpy.data.fetch_sediment_thickness_transect(
    ...     (45.0, -6.0), (45.0, -5.0))  # doctest: +SKIP
    >>> uacpy.data.SOURCES['globsed'].commercial_use
    True
    """
    who = 'fetch_sediment_thickness_transect'
    limit = checked_max_distance(max_distance_km, who)
    lats, lons, ranges = along_track_waypoints(
        start, end, n_points, max_points, who=who,
        cell_of=lambda la, lo: (_grid().row(la), _grid().col(lo)))
    records = tuple(globsed_node(la, lo, who=who, max_distance_km=limit)
                    for la, lo in zip(lats, lons))
    g = _grid()
    thk = np.array([g.thickness(la, lo) for la, lo in zip(lats, lons)])
    return AlongTrack(ranges=np.asarray(ranges), lats=np.asarray(lats),
                      lons=np.asarray(lons), data=thk, unit='m',
                      quantity='sediment_thickness', provenance=records)
