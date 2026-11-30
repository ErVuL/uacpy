"""EMODnet Bathymetry DTM live fetch (European seas + Caribbean, high-res).

A higher-resolution regional alternative to GEBCO/GMRT: the EMODnet Digital
Terrain Model is a ~1/16 arc-minute (~115 m) hydrographic-survey compilation of
the European seas, with a separate Caribbean tile. Licence **CC-BY-4.0**
(commercial use OK, attribution required); served live from the EMODnet
**ERDDAP** griddap service (no auth) — no download.

Coverage is regional: a point outside the European/Caribbean tiles raises
``DataFetchError`` so a fallback source (GMRT, GEBCO) can take over. Elevation is
referenced to **Lowest Astronomical Tide (LAT)** where the tide is significant,
not mean sea level (EMODnet Bathymetry DTM product metadata). LAT,
the lowest predicted tide, lies below MSL, so a returned depth is *shallower*
than an MSL-referenced depth by the local MSL − LAT offset, which the local
tide sets: it matters in shallow water on tidal coasts, not offshore.

Every fetch takes ``base_url=``, the griddap root the datasets hang under (a
mirror); ``None`` reads the module constant :data:`ERDDAP_URL`.
"""

import urllib.parse

import numpy as np

from uacpy.core.exceptions import DataFetchError
from uacpy.core.geo import as_coordinate, normalize_lon
from uacpy.data._geo import depth_from_elevation, depth_mesh, plain_lon_box
from uacpy.data._http import (USER_AGENT, erddap_point, http_get,
                              unanswered_error)

__all__ = ['point_depth', 'depths_along', 'region_grid', 'ERDDAP_URL',
           'DATASETS']

ERDDAP_URL = 'https://erddap.emodnet.eu/erddap/griddap'
#: The European DTM then the Caribbean tile — tried in order so a point in
#: either is resolved and one outside both falls through.
DATASETS = ('bathymetry_dtm_2024', 'bathymetry_dtm_carib_2024')
#: DTM native grid spacing (1/16 arc-minute ≈ 0.001041667°) — used to size the
#: strided ``region_grid`` subset.
EMODNET_NATIVE_DEG = 1.0 / 960.0


def _griddap_url(dataset, constraint, base_url=None):
    """ERDDAP griddap CSV URL for a variable ``constraint`` expression,
    under ``base_url`` (``None``: :data:`ERDDAP_URL`)."""
    query = urllib.parse.quote(f"elevation{constraint}", safe='[]():.,-')
    root = ERDDAP_URL if base_url is None else str(base_url).rstrip('/')
    return f"{root}/{dataset}.csv?{query}"


def _elevation(lat, lon, dataset, *, timeout, verbose, base_url=None):
    """The griddap reading at one cell of ``dataset``: its elevation (m,
    +up, LAT datum; ``NaN`` where the service reports no value) and the
    node the service selected, which its reply names.

    Raises ``DataFetchError`` (out-of-range coordinate) via :func:`http_get`
    when the point lies outside the tile — the caller treats both as "no
    coverage here".
    """
    url = _griddap_url(dataset, f"[({lat})][({normalize_lon(lon)})]",
                       base_url)
    body = http_get(url, timeout=timeout, verbose=verbose, source='bathymetry',
                    user_agent=USER_AGENT).decode('utf-8', 'replace')
    return erddap_point(body)


def _elevation_any(lat, lon, *, timeout, verbose, base_url=None):
    """``(elevation, node)``: the first finite elevation across the DTM
    tiles and the ``(lat, lon)`` of the node read (``None`` when the reply
    names none), or raise naming what each tile answered — a
    land/unsurveyed cell (the service returns NaN there), an out-of-range
    rejection, and a transport failure are three different situations, and
    the caller's error reports which occurred."""
    outcomes, failures = [], []
    for dataset in DATASETS:
        try:
            reading = _elevation(lat, lon, dataset, timeout=timeout,
                                 verbose=verbose, base_url=base_url)
        except DataFetchError as exc:
            outcomes.append(f"{dataset}: {exc.message}")
            failures.append(exc)
            continue
        if np.isfinite(reading.value):
            node = (None if reading.lat is None
                    else (reading.lat, reading.lon))
            return reading.value, node
        outcomes.append(
            f"{dataset}: no value at the nearest cell (land, or unsurveyed)")
    # A DTM no tile of which was reached, or that answered "unavailable" on
    # every tile, said nothing about coverage: the error keeps that, so a
    # source chain tells a service that is down from a point outside it.
    raise unanswered_error(
        f"EMODnet DTM has no depth for ({lat:.4f}, {lon:.4f}) — no coverage "
        f"or no value there ({'; '.join(outcomes)}).",
        failures, len(DATASETS),
        remediation="Use bathymetry_sources='gmrt' or 'gebco' for global "
                    "coverage.",
    )


def point_depth(point, *, timeout=30.0, verbose=False, base_url=None):
    """Water depth (m, positive down) at a single point from the EMODnet DTM."""
    return _depth_and_node(point, timeout=timeout, verbose=verbose,
                           base_url=base_url)[0]


def _depth_and_node(point, *, timeout, verbose, base_url=None):
    """:func:`point_depth` and the ``(lat, lon)`` of the DTM node read
    (``None`` when the reply names none)."""
    lat, lon = as_coordinate(point)
    elev, node = _elevation_any(lat, lon, timeout=timeout, verbose=verbose,
                                base_url=base_url)
    return depth_from_elevation(elev, lat, lon, dataset='EMODnet DTM'), node


def depths_along(lats, lons, *, timeout=30.0, verbose=False, base_url=None):
    """Depths (m) at paired ``lats``/``lons`` waypoints (one griddap call each)."""
    return _depths_and_nodes_along(lats, lons, timeout=timeout,
                                   verbose=verbose, base_url=base_url)[0]


def _depths_and_nodes_along(lats, lons, *, timeout, verbose, base_url=None):
    """:func:`depths_along` and the DTM node each waypoint read."""
    out, nodes = np.empty(len(lats)), []
    for k, (la, lo) in enumerate(zip(lats, lons)):
        elev, node = _elevation_any(la, lo, timeout=timeout, verbose=verbose,
                                    base_url=base_url)
        out[k] = depth_from_elevation(elev, la, lo, dataset='EMODnet DTM')
        nodes.append(node)
    return out, nodes


def region_grid(lat_range, lon_range, n_lat, n_lon, *, timeout=120.0,
                verbose=False, base_url=None):
    """``(lats, lons, depth)`` over a region; land / uncovered cells are NaN.

    Requests a strided ERDDAP griddap subset (sized so the native DTM is
    down-sampled to roughly ``n_lat × n_lon`` nodes), then nearest-samples it
    onto the requested mesh so the return shape matches
    :func:`uacpy.data.fetch_bathy_grid`.
    """
    la0, la1 = sorted((float(lat_range[0]), float(lat_range[1])))
    lo0, lo1 = plain_lon_box(lon_range, 'emodnet_bathy_live')
    stride_lat = _stride(la1 - la0, n_lat)
    stride_lon = _stride(lo1 - lo0, n_lon)
    constraint = (f"[({la0}):{stride_lat}:({la1})]"
                  f"[({lo0}):{stride_lon}:({lo1})]")
    glat, glon, gz = _subset(constraint, timeout=timeout, verbose=verbose,
                             base_url=base_url)

    lats = np.linspace(la0, la1, n_lat)
    lons = np.linspace(lo0, lo1, n_lon)
    return lats, lons, depth_mesh(glat, glon, gz, lats, lons)


def _stride(span_deg, n):
    """Index stride down-sampling the native DTM to ~``n`` nodes over ``span``."""
    native_nodes = span_deg / EMODNET_NATIVE_DEG
    return max(1, int(round(native_nodes / max(int(n) - 1, 1))))


def _subset(constraint, *, timeout, verbose, base_url=None):
    """Fetch a griddap subset and pivot it to ``(lats, lons, elev_2d)``.

    Tries each DTM tile in turn; the first that returns a grid wins, so a region
    in the Caribbean tile resolves after the European tile reports out-of-range.
    When none does, the error names what each tile answered, so an
    out-of-coverage region and a network failure read differently.
    """
    outcomes, failures = [], []
    for dataset in DATASETS:
        url = _griddap_url(dataset, constraint, base_url)
        try:
            body = http_get(url, timeout=timeout, verbose=verbose,
                            source='bathymetry', user_agent=USER_AGENT)
        except DataFetchError as exc:
            outcomes.append(f"{dataset}: {exc.message}")
            failures.append(exc)
            continue
        return _parse_grid_csv(body.decode('utf-8', 'replace'))
    raise unanswered_error(
        f"EMODnet DTM returned no grid over the requested region (covered: "
        f"European seas + Caribbean) — {'; '.join(outcomes)}.",
        failures, len(DATASETS),
        remediation="Outside that coverage, use bathymetry_sources='gmrt' or "
                    "'gebco'; a transport failure above is the network, not "
                    "the region.",
    )


def _parse_grid_csv(body):
    """Pivot an ERDDAP griddap ``.csv`` grid response to ``(lats, lons, z)``.

    Rows are ``latitude,longitude,elevation`` combinations (after two header
    rows); collect the unique sorted axes and lay each elevation into its cell
    (missing cells stay ``NaN``).
    """
    lat_lon_z = []
    for ln in body.splitlines()[2:]:
        if not ln.strip():
            continue
        parts = ln.split(',')
        if len(parts) < 3:
            continue
        try:
            lat_lon_z.append((float(parts[0]), float(parts[1]), float(parts[2])))
        except ValueError:
            continue                                 # a malformed row
    if not lat_lon_z:
        raise DataFetchError(
            "EMODnet DTM subset returned no parseable cells.",
            remediation="Retry, or use bathymetry_sources='gmrt' / 'gebco'.",
        )
    lats = np.array(sorted({t[0] for t in lat_lon_z}))
    lons = np.array(sorted({t[1] for t in lat_lon_z}))
    lat_idx = {v: i for i, v in enumerate(lats)}
    lon_idx = {v: i for i, v in enumerate(lons)}
    z = np.full((lats.size, lons.size), np.nan)
    for la, lo, elev in lat_lon_z:
        z[lat_idx[la], lon_idx[lo]] = elev
    return lats, lons, z
