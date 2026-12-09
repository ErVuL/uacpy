"""EMODnet seabed-substrate fetch (European seas + Caribbean) → ``BoundaryProperties``.

There is no clean *global* no-auth point service for seabed geoacoustics — the
canonical reference (WOSS) bundles the global **DECK41** sample database and
looks it up locally. EMODnet Geology, however, serves harmonised seabed
substrate (Folk classification) for **European seas** (and the Caribbean) through a public OGC
**WFS**, which *is* lat/lon-queryable. This module turns that into a
model-ready bottom.

Coverage is regional: outside its footprint (European seas + Caribbean) the fetch raises
``DataFetchError``; ``fetch_environment(bottom_sources='auto')`` then falls
through to the global sources (grain-size samples, Diesing, MARS, pelagic),
and a direct caller can pick one of those or supply an explicit grain size (ϕ)
or sediment class (see
:meth:`~uacpy.core.environment.BoundaryProperties.from_grain_size`).

The Folk 5-class (EUNIS) categories are mapped to representative grain sizes /
materials, then converted with the grain-size relations of
:func:`uacpy.core.sediment.grain_size_to_geoacoustics`. The classes describe
shelf sediments, so the ``'auto'`` and ``'local'`` seabed chains ask this
source first on the continental shelf only: where the water is known to be
deeper than 200 m they ask the Diesing deep-sea map first and this source
after their other ones (``uacpy.data.environment._order_at_depth``). A fetch
that names ``'emodnet'`` reads it at any depth.
"""

import dataclasses
import json
import math
import urllib.parse
from typing import Optional, Union

from uacpy.core.environment import BoundaryProperties
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.core.geo import Coordinate, as_coordinate, normalize_lon
from uacpy.data._chain import (CACHE_BACKEND, SourceChain, SourceProvider,
                               lower_source_spec, unused_setting_notices)
from uacpy.data._geo import checked_max_distance, checked_offset, require_source
from uacpy.data._http import http_get
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy.data.sediment import SeabedSample
from uacpy._log import log_message
from uacpy.core.sediment import DEFAULT_GRAIN_SIZE_MODEL

__all__ = ['fetch_emodnet_substrate', 'fetch_bottom_emodnet']

EMODNET_WFS_URL = 'https://drive.emodnet-geology.eu/geoserver/wfs'
EMODNET_LAYER = 'gtk:seabed_substrate_1m'

# EMODnet Folk 5-class code → representative geoacoustic handle.
# ('phi', ϕ) routes through the grain-size relation; ('class', name) uses a
# material preset (for hard substrata that grain size cannot describe).
# A Folk class is a sediment classification, so the four sediment classes go
# through ϕ, as MARS converts its Folk classes (``uacpy.data.mars``); only a
# DECK41 lithology *word* such as 'gravel' takes a material preset (see
# :func:`uacpy.core.sediment.grain_size_to_geoacoustics`). Class 3 is placed at
# -1 ϕ, the sand/gravel boundary (Medwin & Clay Sect. 14.5: gravel is 2 to 256
# mm, ϕ = -1 to -8) and the coarse end of the grain-size relations, where
# MARS places each Folk class at its own centroid (e.g. 'G' at -3.3 ϕ). At -1 ϕ
# the 'hamilton' relation gives a density of 2.56 g/cm³ (TR 9407 Table 2's
# ratio 2.492 × 1.027). The ϕ of classes 1, 2 and 4 are uacpy guidance: each
# class groups several Folk classes, and no source gives one ϕ per group.
# Class 5 takes the 'limestone' preset, uacpy guidance too: the class names no
# rock, and no source gives one for it.
_FOLK5_TO_BOTTOM = {
    1: ('phi', 5.0),     # Mud to muddy Sand
    2: ('phi', 2.0),     # Sand
    3: ('phi', -1.0),    # Coarse-grained sediment
    4: ('phi', 3.0),     # Mixed sediment
    5: ('class', 'limestone'),  # Rock or other hard substrata
}
#: A sixth code the harmonised layer carries that the Folk 5-class legend does
#: not define. It is not an oddity of one response: the cached 1:1M layer holds
#: 70 such polygons — slivers in the North Sea, the Gulf of Finland and the
#: Caspian totalling 0.8 deg², against class 5's 10 622 polygons and 89 deg² —
#: so they read as gaps in the harmonisation rather than a substrate type.
#: There is nothing to convert, so a point inside one is refused the way a
#: point outside coverage is, and an 'auto' bottom chain falls through to the
#: global grain-size DB. Refused with its own message so a real-data gap is not
#: reported as a schema change.
_FOLK5_UNCLASSIFIED = 6


def _bottom_from_folk5(code, lat, lon, *, roughness, water_sound_speed=None,
                       water_density=None, model=DEFAULT_GRAIN_SIZE_MODEL,
                       hamilton_fit=None):
    """``BoundaryProperties`` for one Folk 5-class code, or a typed refusal.

    Shared by the live WFS backend and the offline polygon backend
    (:mod:`uacpy.data.emodnet_local`) so both convert a class — and refuse one
    they cannot convert — identically.
    """
    if code not in _FOLK5_TO_BOTTOM:
        message = (
            f"The EMODnet polygon at {lat:.3f}, {lon:.3f} carries "
            f"folk_5cl={_FOLK5_UNCLASSIFIED}, a code the Folk 5-class legend "
            f"(1-5) does not define, so it names no substrate to convert."
            if code == _FOLK5_UNCLASSIFIED else
            f"EMODnet returned an unrecognised Folk-5 class {code!r} at "
            f"{lat:.3f}, {lon:.3f}; refusing to fabricate a default bottom.")
        raise DataFetchError(
            message,
            remediation="Pass an explicit grain size (ϕ) or sediment class, or "
                        "let the 'auto' bottom chain fall through to another "
                        "source.",
        )
    kind, value = _FOLK5_TO_BOTTOM[code]
    if kind == 'phi':
        return BoundaryProperties.from_grain_size(
            value, roughness=roughness, model=model,
            hamilton_fit=hamilton_fit, water_sound_speed=water_sound_speed,
            water_density=water_density)
    return BoundaryProperties.from_preset(value, elastic=True,
                                          roughness=roughness)


#: EPSG:3857's own latitude limit: the Mercator ordinate diverges at the poles,
#: and the projection is defined only where |y| <= pi*R, i.e. within this many
#: degrees of the equator. ``as_coordinate`` admits the full +/-90, and an
#: unclamped polar request would reach ``log(tan(...))`` with an argument of 0
#: at -90 (an untyped ``ValueError: math domain error``) and give y = 2.4e8 m
#: at +90 -- an ordinate twelve times the world extent, which the WFS answers
#: with an empty feature set rather than an error.
WEB_MERCATOR_MAX_LAT = 85.05112877980659


def _bottom_from_substrate(sub, lat, lon, label, *, verbose, **folk_kw):
    """The seabed of the EMODnet substrate record ``sub`` at ``(lat, lon)``:
    its Folk 5-class bottom (:func:`_bottom_from_folk5`, ``folk_kw`` its
    keywords), logged under ``label`` and stamped with the record's
    provenance. Shared by the live and the offline EMODnet fetchers."""
    bottom = _bottom_from_folk5(sub.folk_class, lat, lon, **folk_kw)
    log_message(
        'seabed', f"{label} at {lat:.3f}, {lon:.3f} → {bottom.acoustic_type} "
        f"c_p={bottom.sound_speed:.0f} m/s", verbose=verbose)
    return dataclasses.replace(bottom, data_sources=(sub.provenance,))


def _to_web_mercator(lat: float, lon: float):
    """(lat, lon) degrees → (x, y) metres in EPSG:3857 (the EMODnet CRS).

    Latitude is clamped to :data:`WEB_MERCATOR_MAX_LAT`, the projection's
    own limit. EMODnet's coverage is European seas + Caribbean, so no clamped request
    returns a substrate: the clamp keeps a polar point on the typed "no seabed
    substrate" path instead of a bare ``ValueError``.
    """
    # EPSG:3857 projects WGS84 coordinates onto a *sphere* of the WGS84
    # semi-major axis, so this single radius is the whole datum.
    radius_m = 6378137.0
    lon = normalize_lon(lon)
    lat = max(-WEB_MERCATOR_MAX_LAT, min(WEB_MERCATOR_MAX_LAT, lat))
    return (radius_m * math.radians(lon),
            radius_m * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)))


def fetch_emodnet_substrate(
    point: Coordinate,
    *,
    source: str = 'emodnet',
    layer: str = EMODNET_LAYER,
    base_url: str = EMODNET_WFS_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    max_distance_km: Optional[float] = None,
) -> SeabedSample:
    """Fetch the raw EMODnet seabed-substrate record at one point, cache first.

    The installed polygons (``./install.sh --data emodnet``), else the live WFS
    when they are absent or unreadable; a polygon answering "no substrate" ends
    the call. ``fetch_bottom(source='emodnet')`` resolves the same way.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    source : {'emodnet', 'local'}, optional
        The installed polygons then the WFS, or the installed polygons only.
        Default is ``'emodnet'``.
    layer : str, optional
        The WFS layer queried. Default is ``'gtk:seabed_substrate_1m'``.
    base_url : str, optional
        The WFS endpoint. Default is
        ``'https://drive.emodnet-geology.eu/geoserver/wfs'``.
    timeout : float, optional
        Network timeout of each request, s. Default is 60.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.
    max_distance_km : float, optional
        The offset rule's refusal distance, km; the polygon contains the
        point, so every limit passes. Default is None.

    Returns
    -------
    SeabedSample
        ``folk_class`` (scheme ``'folk5'``), the ``'emodnet'`` provenance at
        the point; from the WFS, ``details`` holds ``folk_5cl_txt`` and
        ``original_grain_size``, from the cache nothing.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``source``; ``'local'`` with a ``layer`` or
        ``base_url`` it does not read; the ``emodnet`` cache not installed
        (``MissingCacheError``, ``./install.sh --data emodnet``) with
        ``'local'``; a ``max_distance_km`` not None or positive.
    DataFetchError
        The service fails; no coverage (European seas and Caribbean only).

    Warns
    -----
    FallbackWarning
        A non-default ``layer`` or ``base_url`` when the installed polygons
        answered.

    See Also
    --------
    fetch_bottom : The substrate as a seabed.
    download_emodnet_db : Installs the polygons.

    Examples
    --------
    >>> import uacpy
    >>> record = uacpy.data.fetch_emodnet_substrate(
    ...     (45.6, -6.2))  # doctest: +SKIP
    >>> uacpy.data.SOURCES['emodnet'].license
    'CC-BY 4.0'
    """
    source = lower_source_spec(source)
    require_source(source, ('emodnet', 'local'),
                   'fetch_emodnet_substrate: source',
                   remediation="Use 'emodnet' (the installed polygons, then "
                               "the live WFS) or 'local' (the installed "
                               "polygons only).")
    if source == 'local' and (layer != EMODNET_LAYER
                              or base_url != EMODNET_WFS_URL):
        raise ConfigurationError(
            "fetch_emodnet_substrate: layer= and base_url= name the live WFS, "
            "which source='local' does not read.",
            remediation="Drop them, or pass source='emodnet'.")
    limit = checked_max_distance(max_distance_km, 'fetch_emodnet_substrate')
    request = dict(layer=layer, base_url=base_url, timeout=timeout,
                   verbose=verbose, max_distance_km=limit)
    sample, (_src, backend) = _SUBSTRATE_CHAIN.answer(
        source,
        lambda src, backend: _SUBSTRATE_CHAIN.fetch(
            src, backend, (point,), request, who='fetch_emodnet_substrate',
            keyword='source='),
        who='fetch_emodnet_substrate', keyword='source=')
    if backend == CACHE_BACKEND:
        # Compared with the defaults, which a call carries when unset.
        why = "the installed polygons answered, so no WFS was asked"
        unused_setting_notices('fetch_emodnet_substrate', [
            ('layer', None if layer == EMODNET_LAYER else layer, why),
            ('base_url', None if base_url == EMODNET_WFS_URL else base_url,
             why)])
    return sample


def _emodnet_substrate_point(backend, point, *, layer, base_url, timeout,
                             verbose, max_distance_km):
    """A :data:`_SUBSTRATE_CHAIN` point fetch: the installed polygons'
    record (``backend`` :data:`~uacpy.data._chain.CACHE_BACKEND`), else the
    live WFS's."""
    if backend == CACHE_BACKEND:
        from uacpy.data.emodnet_local import fetch_emodnet_substrate_local
        return fetch_emodnet_substrate_local(point,
                                             max_distance_km=max_distance_km)
    return _emodnet_substrate_live(
        point, layer=layer, base_url=base_url, timeout=timeout,
        verbose=verbose, max_distance_km=max_distance_km)


#: The EMODnet substrate record: the installed polygons, then the live WFS
#: (``'local'``, the cached sources alone, is the polygons).
_SUBSTRATE_CHAIN = SourceChain(
    'substrate',
    providers=(SourceProvider('emodnet', (CACHE_BACKEND, 'wfs'),
                              _emodnet_substrate_point),),
    auto=('emodnet',))


def _emodnet_substrate_live(point, *, layer, base_url, timeout, verbose,
                            max_distance_km):
    """The :func:`fetch_emodnet_substrate` record from the live WFS alone:
    the twin of :func:`uacpy.data.emodnet_local.fetch_emodnet_substrate_local`
    that :func:`fetch_bottom_emodnet` reads; ``max_distance_km`` arrives
    checked."""
    lat, lon = as_coordinate(point)
    x, y = _to_web_mercator(lat, lon)
    query = urllib.parse.urlencode({
        'service': 'WFS', 'version': '2.0.0', 'request': 'GetFeature',
        'typeNames': layer, 'outputFormat': 'application/json', 'count': '1',
        'CQL_FILTER': f"INTERSECTS(geom,POINT({x:.1f} {y:.1f}))",
    })
    body = http_get(f"{base_url}?{query}", timeout=timeout, verbose=verbose,
                    source='seabed')
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise DataFetchError(
            f"EMODnet WFS returned a non-JSON body: {exc}.",
        ) from exc

    features = data.get('features') or []
    if not features:
        raise DataFetchError(
            f"EMODnet has no seabed substrate at {lat:.3f}, {lon:.3f} "
            "(coverage is European seas + Caribbean only).",
            remediation="Outside that coverage, pass an explicit grain size "
                        "(ϕ) or sediment class as the bottom.",
        )
    p = features[0].get('properties') or {}
    # A polygon without a Folk code is a state of the layer (the offline index
    # builder skips the same features), so it is refused as no coverage.
    try:
        folk = int(p['folk_5cl'])
    except (KeyError, TypeError, ValueError) as exc:
        raise DataFetchError(
            f"EMODnet has no Folk class at {lat:.3f}, {lon:.3f} (the polygon "
            f"there carries folk_5cl={p.get('folk_5cl')!r}).",
            remediation="Pass an explicit grain size (ϕ) or sediment class "
                        "as the bottom, or use another bottom source.",
        ) from exc
    return SeabedSample(
        grain_size_phi=None, material=None, folk_class=folk,
        folk_class_scheme='folk5', sample_point=None, distance_km=None,
        provenance=checked_offset(
            DataProvenance(source=SOURCES['emodnet'], data_point=(lat, lon),
                           requested_point=(lat, lon)),
            who='fetch_emodnet_substrate', warn_km=0.0,
            max_distance_km=max_distance_km),
        details={'folk_5cl_txt': p.get('folk_5cl_txt'),
                 'original_grain_size': p.get('original_grain_size')})


def fetch_bottom_emodnet(
    point: Coordinate,
    *,
    roughness: float = 0.0,
    water_sound_speed: Optional[float] = None,
    water_density: Optional[float] = None,
    model: str = DEFAULT_GRAIN_SIZE_MODEL,
    hamilton_fit: Optional[str] = None,
    layer: str = EMODNET_LAYER,
    base_url: str = EMODNET_WFS_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
    max_distance_km: Optional[float] = None,
) -> BoundaryProperties:
    """Model-ready bottom from EMODnet seabed substrate at a ``(lat, lon)`` point.

    The live twin of :func:`uacpy.data.emodnet_local.fetch_bottom_emodnet_local`:
    the WFS record of :func:`fetch_emodnet_substrate` → Folk-class mapping →
    ``BoundaryProperties.from_grain_size`` / ``from_preset``. Raises
    ``DataFetchError`` outside its coverage (European seas + Caribbean). ``water_sound_speed``
    (m/s) scales the grain-size velocity ratio to the in-situ near-seabed
    water; ``None`` uses the package's one water (1500 m/s; class bottoms
    are absolute and unaffected). ``water_density`` (g/cm³) is the
    near-seabed water the density ratio is carried against; ``None`` uses the package's one water
    (1.027). ``model`` picks the grain-size relations
    (``'hamilton'`` or ``'apl-uw'``), see
    :func:`uacpy.core.sediment.grain_size_to_geoacoustics`.
    ``max_distance_km`` is as in :func:`fetch_emodnet_substrate`.
    """
    from uacpy.core.sediment import _canonical_grain_size_selection
    model, hamilton_fit = _canonical_grain_size_selection(
        model, hamilton_fit, who='fetch_bottom_emodnet')
    lat, lon = as_coordinate(point)
    sub = _emodnet_substrate_live(
        point, layer=layer, base_url=base_url, timeout=timeout,
        verbose=verbose, max_distance_km=checked_max_distance(
            max_distance_km, 'fetch_bottom_emodnet'))
    return _bottom_from_substrate(
        sub, lat, lon, f"EMODnet '{sub.details['folk_5cl_txt']}'",
        verbose=verbose, roughness=roughness,
        water_sound_speed=water_sound_speed, water_density=water_density,
        model=model, hamilton_fit=hamilton_fit)
