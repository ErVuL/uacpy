"""Offline GLODAPv2.2016b seawater pH (GLODAP, CC-BY 4.0).

``install.sh --data glodap`` downloads the GLODAPv2.2016b Mapped Climatology pH
field — a global 1° × 1°, 33-level ``pH(depth, lat, lon)`` grid on the total
scale at in-situ temperature and pressure (Lauvset et al. 2016) — into the
cache. This module samples it locally.

pH is the one Francois-Garrison absorption input WOA23 does not carry, so
without it :func:`uacpy.data.fetch_environment` falls back to a constant
(8.0, ``core.constants.REFERENCE_PH``, on the NBS scale). A cached GLODAP
grid replaces that constant with the real in-situ column, which the
absorption takes as ``(depth, pH)`` pairs on GLODAP's own levels.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from uacpy._log import log_message
from uacpy.core._export import ExportRecord
from uacpy.core.exceptions import DataFetchError
from uacpy.data import _cache
from uacpy.core.geo import as_coordinate
from uacpy.data._geo import checked_max_distance, value_at_depth
from uacpy.data._netcdf import NetcdfGrid, netcdf_lock
from uacpy.data.sources import DataProvenance
from uacpy.core.constants import PH_MAX, PH_MIN

__all__ = ['download_glodap_db', 'fetch_ph_profile', 'fetch_ph']

GLODAP_FILE = 'GLODAPv2.2016b.pHtsinsitutp.nc'
GLODAP_TARBALL = 'GLODAPv2.2016b.MappedProduct.tar.gz'
GLODAP_URL = ('https://glodap.info/glodap_files/v2.2023/'
              'GLODAPv2.2016b.MappedProduct.tar.gz')
# The pH variable inside the mapped product; the depth axis is a separate
# coordinate variable (the mapped files name it ``Depth``). Only in-situ pH on
# the total scale is read: the product's ``pHts25p0`` is pH at 25 °C and 0 dbar,
# another quantity, and a bare ``ph`` names no scale, so a file holding only
# one of those is refused, not relabelled.
_PH_VARS = ('pHtsinsitutp',)
_DEPTH_VARS = ('depth', 'depth_surface')


def download_glodap_db(cache_dir=None, *, url: Optional[str] = None,
                       timeout=600.0, verbose=False):
    """Download the GLODAPv2.2016b mapped pH field into the cache.

    Fetches the mapped-product tarball (about 211 MB), keeps only
    ``GLODAPv2.2016b.pHtsinsitutp.nc`` and discards the rest; curl first, then
    urllib.

    Parameters
    ----------
    cache_dir : str or path-like, optional
        Directory to write into. Default is None: ``dataset_root('glodap')``.
    url : str, optional
        The one address to fetch (a mirror); the result is the same.
        Default is None: ``uacpy.data.glodap_local.GLODAP_URL``.
    timeout : float, optional
        Network timeout of the download, s. Default is 600.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.

    Returns
    -------
    pathlib.Path
        The path: the pH grid written.

    Raises
    ------
    DataFetchError
        The download fails.

    See Also
    --------
    fetch_ph_profile : Reads it.
    dataset_root : Where it is written.

    Examples
    --------
    >>> import uacpy
    >>> path = uacpy.data.download_glodap_db()  # doctest: +SKIP
    >>> uacpy.data.dataset_root('glodap').name
    'glodap'
    """
    from uacpy.data._http import download_member
    dest = _cache.prepare_download(
        'glodap', "downloading GLODAPv2.2016b mapped product (~211 MB)",
        cache_dir=cache_dir, verbose=verbose)
    # Only the pH member is kept; the 211 MB tarball is staged beside the
    # cache and discarded (download_member).
    out = download_member('glodap', url or GLODAP_URL, GLODAP_FILE,
                          dest / GLODAP_FILE, timeout=timeout,
                          verbose=verbose, member_kind='netcdf')
    _cache.invalidate_grids()
    log_message('glodap', f"GLODAP pH grid cached → {out}", verbose=verbose)
    return out


class _GlodapGrid(NetcdfGrid):
    """Column accessor over the GLODAP ``pH(depth, lat, lon)`` grid.

    Reuses :class:`NetcdfGrid` for nearest lat/lon indexing and binds the depth
    axis plus the pH variable for whole-column reads.

    The mapped product's axes are 1° cell centres with latitude running south-up
    (−89.5 → 89.5) and longitude on a **shifted** origin, 20.5 → 379.5 °E — it
    is neither ``[-180, 180)`` nor ``[0, 360)``. ``NetcdfGrid.col`` wraps a query
    modulo 360 onto whatever origin the file declares, so no conversion is needed
    here; the 33 levels of the depth axis run 0 → 5500 m.
    """

    dataset_name = 'glodap'

    def __init__(self, path):
        try:
            super().__init__(path)
            self._ph = self.var(*_PH_VARS)
            with netcdf_lock:
                self._depth = np.asarray(self.var(*_DEPTH_VARS)[:], dtype=float)
        except KeyError as exc:
            raise _cache.UnreadableCacheError(
                f"GLODAP NetCDF {Path(path).name} is missing an expected "
                f"variable ({exc}); its schema may have changed.",
                remediation="Re-run ./install.sh --data glodap.",
            ) from exc

    def profile(self, lat, lon):
        """``(depths_m, pH)`` at the nearest cell, trimmed to finite levels.

        The mapped product masks land and sub-seafloor levels as ``_FillValue``;
        drop them so the returned column runs surface → deepest analysed level.
        """
        # np.asarray() on a netCDF4 masked array discards the mask and exposes
        # the raw value, which for this file is the declared _FillValue of -999
        # — a number np.isfinite then accepts as a real pH. Fill *through* the
        # mask instead.
        # Same lock and typing as NetcdfGrid.cell: this reads the netCDF
        # variable directly rather than cell by cell.
        with netcdf_lock, _cache.reading('glodap', self.path):
            col = np.ma.filled(
                np.ma.asarray(self._ph[:, self.row(lat), self.col(lon)],
                              dtype=float),
                np.nan)
        # Backstop for a file whose fill is a bare sentinel with no mask:
        # seawater pH cannot leave the 0-14 scale.
        col[(col < PH_MIN) | (col > PH_MAX)] = np.nan
        valid = np.isfinite(col)
        return self._depth[valid], col[valid]


def _grid():
    return _cache.cached_grid('glodap', GLODAP_FILE, _GlodapGrid)


@dataclass(frozen=True, eq=False)
class PHProfile(ExportRecord):
    """A seawater pH column, as :func:`fetch_ph_profile` returns it.

    Parameters
    ----------
    depths : ndarray
        The GLODAP standard levels, m, trimmed at the seafloor.
    pH : ndarray
        In-situ pH at each level, on the scale ``ph_scale`` names.
    ph_scale : {'total'}
        GLODAP's scale; :class:`~uacpy.FrancoisGarrison` takes
        ``ph_scale='total'`` and converts to the NBS scale it was fitted on.
    provenance : DataProvenance
        The ``'glodap'`` record with the requested point.

    See Also
    --------
    fetch_ph_profile : What returns it.
    uacpy.FrancoisGarrison : Reads it.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> column = uacpy.data.PHProfile(
    ...     depths=np.array([0.0, 100.0]), pH=np.array([8.05, 7.95]),
    ...     ph_scale='total',
    ...     provenance=uacpy.data.DataProvenance(
    ...         source=uacpy.data.SOURCES['glodap']))
    >>> column.ph_scale
    'total'
    """

    depths: np.ndarray
    pH: np.ndarray
    ph_scale: str
    provenance: DataProvenance

    _ARRAY_FIELDS = ('depths', 'pH')
    _TABLE_FIELDS = ('depths', 'pH')


def fetch_ph_profile(point, *, max_distance_km=None) -> PHProfile:
    """Fetch the seawater pH column at one point, total scale, in situ.

    On the GLODAP standard levels, trimmed at the seafloor.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    max_distance_km : float, optional
        Refuse a grid node farther than this, km. Default is None: no limit
        beyond its ``ProvenanceWarning``.

    Returns
    -------
    PHProfile
        The column, with its ``'glodap'`` provenance.

    Raises
    ------
    ConfigurationError
        Without a code: a ``max_distance_km`` not None or positive; the
        ``glodap`` cache not installed (``MissingCacheError``,
        ``./install.sh --data glodap``).
    DataFetchError
        No column (land, unmapped); the node farther than
        ``max_distance_km``; the cached file unreadable
        (``UnreadableCacheError``).

    Warns
    -----
    ProvenanceWarning
        The node read stands off the point.

    See Also
    --------
    PHProfile : The record returned.
    fetch_ph : One representative value.

    Examples
    --------
    >>> import uacpy
    >>> column = uacpy.data.fetch_ph_profile((45.6, -6.2))  # doctest: +SKIP
    >>> uacpy.data.SOURCES['glodap'].license
    'CC-BY 4.0'
    """
    return _ph_profile(point, max_distance_km=checked_max_distance(
        max_distance_km, 'fetch_ph_profile'), who='fetch_ph_profile')


def _ph_profile(point, *, max_distance_km, who, read_at=None) -> PHProfile:
    """:func:`fetch_ph_profile` at ``point``, read at the GLODAP node
    nearest ``read_at`` (the cell another dataset's column at ``point`` came
    from) when given; the record and the offset rule measure from ``point``
    either way, its notices named after ``who``."""
    lat, lon = as_coordinate(point)
    r_lat, r_lon = (lat, lon) if read_at is None else as_coordinate(read_at)
    prov = _grid().node_provenance('glodap', lat, lon, who=who,
                                   max_distance_km=max_distance_km,
                                   read_at=(r_lat, r_lon))
    depths, ph = _grid().profile(r_lat, r_lon)
    if depths.size == 0:
        raise DataFetchError(
            f"GLODAP has no pH column at {r_lat:.3f}, {r_lon:.3f} "
            "(land or unmapped).",
            remediation="Pick an ocean location, or supply pH directly.",
        )
    return PHProfile(depths=depths, pH=ph, ph_scale='total',
                     provenance=prov)


def fetch_ph(point, *, reference_depth=None, max_distance_km=None):
    """Fetch a representative seawater pH at one point, total scale, in situ.

    A bare float with no provenance: pass ``ph_scale='total'`` with it to
    :class:`~uacpy.FrancoisGarrison`.
    ``fetch_environment(with_absorption=True)`` reads the whole column
    (:func:`fetch_ph_profile`) instead.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    reference_depth : float, optional
        Depth of the row returned, m (nearest level); the GLODAP column ends
        at its own seafloor level. Default is None: the column's mid-depth.
    max_distance_km : float, optional
        As on :func:`fetch_ph_profile`. Default is None.

    Returns
    -------
    float
        The pH, total scale.

    Raises
    ------
    ConfigurationError
        Without a code: as :func:`fetch_ph_profile`.
    DataFetchError
        As :func:`fetch_ph_profile`.

    Warns
    -----
    ProvenanceWarning
        The node read stands off the point.

    See Also
    --------
    fetch_ph_profile : The column.
    fetch_ph_operational : The dated Copernicus value.

    Examples
    --------
    >>> import uacpy
    >>> ph = uacpy.data.fetch_ph((45.6, -6.2))  # doctest: +SKIP
    >>> uacpy.data.SOURCES['glodap'].commercial_use
    True
    """
    return _ph_at_depth(fetch_ph_profile(point, max_distance_km=max_distance_km),
                       reference_depth)


def _ph_at_depth(profile: PHProfile, reference_depth=None) -> float:
    """The pH of ``profile`` at ``reference_depth`` (m, nearest level), or at
    the column's mid-depth when ``None`` — the row :func:`fetch_ph` returns."""
    return value_at_depth(profile.depths, profile.pH, reference_depth)
