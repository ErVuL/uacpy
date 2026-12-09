"""AusSeabed MARS sediment samples (Australia) → ``BoundaryProperties``.

The Australian counterpart of :mod:`uacpy.data.seabed` (EMODnet, European
seas): Geoscience Australia's Marine Sediments (MARS) database serves ~100k
quality-controlled seabed samples through a public no-auth WFS. Coverage is the
Australian margin; a point outside :data:`_COVERAGE_BOX` raises
``DataFetchError`` without issuing a request, so the ``'auto'`` bottom chain
falls through for free.

Each sample is converted to a mean grain size (ϕ) by the first usable of:

1. ``MEAN_GRAIN_SIZE`` (µm) → ϕ = −log₂(mm),
2. ``MUD/SAND/GRAVEL_PERCENT`` → fraction-weighted representative ϕ,
3. ``FOLK_CLASS`` (Folk code, e.g. ``'mS'``) → the ϕ of that class's centroid
   on Folk's ternary diagram, through the same mixture expression as (2),

then through
:meth:`~uacpy.core.environment.BoundaryProperties.from_grain_size`. The
server rejects
CQL ``BBOX`` filters (Oracle backend), so queries use the plain ``bbox=``
parameter over an expanding search-radius ladder and filter client-side.
"""

import dataclasses
import json
import math
import urllib.parse
import warnings
from typing import Dict, Optional, Union

from uacpy.core.environment import BoundaryProperties
from uacpy.core.exceptions import DataFetchError, IOWarning, ValidityWarning
from uacpy.core.sediment import (DEFAULT_GRAIN_SIZE_MODEL,
                                 GRAIN_SIZE_MODEL_RANGES)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.geo import (
    Coordinate, as_coordinate, great_circle_km, normalize_lon,
)
from uacpy.data._geo import checked_max_distance, checked_offset
from uacpy.data._http import http_get
from uacpy.data.sediment import SeabedSample
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy._log import log_message

from uacpy.data._offset_policy import MARS_OFFSET_WARN_KM

__all__ = ['fetch_mars_sediment', 'fetch_bottom_mars']

MARS_WFS_URL = 'https://warehouse.ausseabed.gov.au/geoserver/wfs'
MARS_LAYER = 'ausseabed:Seabed_Sediments_Collection'

#: How far (km) the WFS search reaches for a sample when the caller sets no
#: ``max_distance_km``: uacpy guidance (a search budget), not a physical bound.
MARS_SEARCH_RADIUS_KM = 100.0
# Expanding search radii (km): most points on the shelf resolve in the first
# small box; the final rung is the search radius itself.
_SEARCH_RADII_KM = (10.0, 30.0)
_MAX_FEATURES = 2000
#: ``(lat_min, lat_max, lon_min, lon_max)`` enclosing Australia's marine
#: jurisdiction (mainland margin, the Indian/Southern Ocean external
#: territories and the Australian Antarctic Territory). Deliberately far wider
#: than the sampled area: it exists only so a point on another ocean's shelf
#: fails without a request, which matters because MARS sits in the ``'auto'``
#: bottom chain and its search is a three-rung radius ladder.
_COVERAGE_BOX = (-90.0, 0.0, 40.0, 180.0)

# Folk's three aggregates as ϕ intervals — the grades each is built out of,
# from the ladder in USGS Scientific Investigations Report 2019-5073, figure 2
# (grade name, grain-diameter range, ϕ, and the aggregate each grade belongs
# to), whose caption records that "the composite gravel grades and the gravel,
# sand, silt, and clay sediment aggregates are from Wentworth (1922); and the
# mud sediment aggregate is from Folk (1954)". Its ϕ column is the authority
# and its millimetre column the rounded decimal of the same fractions, so the
# bounds are taken in ϕ: sand runs from very coarse (2 mm, -1 ϕ) to very fine
# (1/16 mm, 4 ϕ), and mud from coarse silt (4 ϕ) to fine clay (0.0005 mm,
# 11 ϕ).
#
# Gravel's coarse end is a **choice**, because the ladder does not stop: its
# gravel aggregate runs to very coarse boulder gravel at 4096 mm (-12 ϕ). This
# takes Medwin & Clay's definition instead (Fundamentals of Acoustical
# Oceanography §14.5, after Gross 1972) — "gravel … ranges in size from 2 to
# 256 mm" — so -8 ϕ. The ladder's own -12 is not used, on what it
# produces rather than on taste: it puts the end member
# at -6.5 ϕ, and then 'mG', a class that is half mud, converts to -0.30 ϕ,
# coarser than pure sand. That is a statement about arithmetic, not about a
# seabed.
_AGGREGATE_PHI_LIMITS = {
    'gravel': (-8.0, -1.0),     # 256 mm to 2 mm
    'sand': (-1.0, 4.0),        # 2 mm to 1/16 mm
    'mud': (4.0, 11.0),         # 1/16 mm to 0.0005 mm
}


def _grade_midpoint_phi(aggregate: str) -> float:
    """The representative ϕ of one aggregate: the midpoint of its grade range
    (:data:`_AGGREGATE_PHI_LIMITS`, whose limits are cited above).

    The midpoint is taken in **ϕ**, which is logarithmic, so it is the
    geometric mean of the diameters — gravel's 2 and 256 mm give 22.6 mm,
    where an arithmetic midpoint in millimetres would give 129 mm (-7 ϕ).
    Taking the midpoint as the representative value is uacpy guidance; the
    Folk class centroids built from it are checked against Ainslie (2010)
    Table 4.16 below. It gives ``sand`` 1.5 ϕ (APL-UW TR 9407 Table 2's
    medium sand) and ``mud`` 7.5 ϕ, the values the DECK41 lithology map
    (``sediment_db._DECK41_LITHOLOGY_TO_PHI``) takes for those two words.
    """
    lo, hi = _AGGREGATE_PHI_LIMITS[aggregate]
    return 0.5 * (lo + hi)


#: Representative ϕ per end-member fraction, which the percentage route weights
#: and every Folk class centroid is built from. A mixture that lands outside a
#: grain-size model's range is announced by ``_warn_outside_the_fit`` rather
#: than converted in silence — which is what makes a gravel end member the fits
#: do not cover an honest weight rather than a hidden substitution.
_GRAVEL_PHI = _grade_midpoint_phi('gravel')     # -4.5 ϕ, 22.6 mm
_SAND_PHI = _grade_midpoint_phi('sand')         # 1.5 ϕ, 0.354 mm
_MUD_PHI = _grade_midpoint_phi('mud')           # 7.5 ϕ, 5.5 µm


def _phi_of_mixture(gravel: float, sand: float, mud: float) -> float:
    """Mean ϕ of a gravel / sand / mud mixture, weights in any common unit.

    The one expression both conversions use: the percentage route hands it the
    sample's own measured fractions, and every Folk class's representative ϕ is
    this evaluated at that class's centroid, so the two agree wherever they
    describe the same composition.
    """
    total = gravel + sand + mud
    return (gravel * _GRAVEL_PHI + sand * _SAND_PHI + mud * _MUD_PHI) / total


# Folk's 15 textural classes, as boundaries rather than as assigned values:
# ``(gravel_lo, gravel_hi): ((x_lo, x_hi, code), ...)`` where gravel is a
# weight fraction and ``x = s / (s + m)``, so Folk's sand:mud ratio cuts of
# 1:9, 1:1 and 9:1 are x = 0.1, 0.5 and 0.9.
#
# The two families are cut differently and the table keeps that: the gravel
# lines are percentages of gravel (80 / 30 / 5 / 0.01), while the sand-mud
# lines are a ratio, and which ratio lines apply depends on the gravel band —
# the 1:9 cut exists only where there is no gravel modifier to spend, which is
# why the two upper bands hold three classes and the two lower ones hold four.
#
# Read off Folk's diagram as two USGS publications reproduce it, both read
# directly rather than summarised: USGS Open-File Report 2006-1195
# ("Surficial sediment character of the Louisiana offshore continental shelf
# region"), Nomenclature > Folk, figure ``htmldocs/images/folk.gif``; and USGS
# Scientific Investigations Report 2019-5073 ("Sediment Classification and the
# Characterization ... of the Glaciated Gulf of Maine Seabed"), figure 3, whose
# text states the thresholds in prose — "Sediments with only 0.01 to <5 weight
# percent gravel are classified as slightly gravelly, and sediments with >=30
# weight percent are classified as gravel" — and cites "Folk, 1954, fig. 1a,
# table 1; 1980, p. 25-28, table 1". Folk (1954) is also in APL-UW TR
# 9407's reference list.
_FOLK_CLASS_LIMITS = {
    (0.80, 1.00): ((0.0, 1.0, 'G'),),
    (0.30, 0.80): ((0.0, 0.5, 'mG'), (0.5, 0.9, 'msG'), (0.9, 1.0, 'sG')),
    (0.05, 0.30): ((0.0, 0.5, 'gM'), (0.5, 0.9, 'gmS'), (0.9, 1.0, 'gS')),
    (0.0001, 0.05): ((0.0, 0.1, '(g)M'), (0.1, 0.5, '(g)sM'),
                     (0.5, 0.9, '(g)mS'), (0.9, 1.0, '(g)S')),
    (0.0, 0.0001): ((0.0, 0.1, 'M'), (0.1, 0.5, 'sM'),
                    (0.5, 0.9, 'mS'), (0.9, 1.0, 'S')),
}


def _folk_class_centroid(g_lo, g_hi, x_lo, x_hi):
    """``(gravel, sand, mud)`` at the centroid of one Folk class.

    The centroid is taken over the class's own area on the ternary diagram the
    classification is drawn on, whose measure is ``(1 - g) dg dx``: at a given
    gravel fraction the sand-mud edge is only ``1 - g`` long, so a band's
    coarse end carries less of the diagram than its fine end and a plain
    midpoint would misplace every class. Every class is bounded — ``'G'`` by
    the gravel apex, the ratio classes by x in [0, 1] — so no convention is
    needed for an open end. The zero-gravel band is the diagram's base edge,
    a sliver 0.01 % tall; its centroid sits at 0.005 % gravel, which is the
    base edge to any precision that matters here.
    """
    area = (g_hi - g_lo) - (g_hi ** 2 - g_lo ** 2) / 2.0
    g_moment = (g_hi ** 2 - g_lo ** 2) / 2.0 - (g_hi ** 3 - g_lo ** 3) / 3.0
    gravel = g_moment / area
    sand_and_mud = 1.0 - gravel
    x = 0.5 * (x_lo + x_hi)
    return gravel, sand_and_mud * x, sand_and_mud * (1.0 - x)


# Folk code → representative ϕ, each class evaluated at its own centroid
# through ``_phi_of_mixture`` — the expression the percentage route uses — so a
# sample classified 'sG' and a sample whose measured percentages sit at the
# centroid of 'sG' convert to the same ϕ by construction. The values are
# derived at import rather than written down, so the table cannot drift from
# the boundaries above.
#
# These are MIXTURE MEANS, not class ranges, and the distinction matters if
# anyone is tempted to "correct" them: 'mG' is half gravel and around a third
# mud, so its mean sits in the sands at 0.71 ϕ even though its dominant end
# member is gravel and gravel proper begins at ϕ = -1. The ordering by ϕ is
# therefore *not* the ordering by gravel content — 'gM' carries 5 to 30 %
# gravel and still lands at 4.23 ϕ, finer than gravel-free 'mS' at 3.30 —
# which is a property of a linear mean in ϕ, not a fault in the table.
#
# Ainslie, *Principles of Sonar Performance Modelling* Table 4.16, reads the
# relation the other way: given a mean grain size it names the "typical mixed
# sample" of that size, and for five of these classes the two agree — a -3.3 ϕ
# sample is his Gravel, +0.74 his Gravelly sand, +3.3 his Muddy sand, +7.2 his
# Mud. Where they part it is by one class, and his own footnote says why:
# "Mean grain size is not enough on its own to determine either the Folk or
# Shepard class unambiguously". A class has a ϕ; a ϕ does not have a class.
#
# The ϕ scale is Krumbein's, ϕ = -log2(d / 1 mm) — the same conversion
# :func:`_phi_from_properties` applies to MEAN_GRAIN_SIZE just below. Medwin &
# Clay Sect. 14.5 fixes the coarse end against it: "Marine geologists define
# gravel as being the loose material that ranges in size from 2 to 256 mm
# (Gross 1972, Glossary)", i.e. ϕ = -1 down to -8.
_FOLK_TO_PHI = {
    code: _phi_of_mixture(*_folk_class_centroid(g_lo, g_hi, x_lo, x_hi))
    for (g_lo, g_hi), cells in _FOLK_CLASS_LIMITS.items()
    for x_lo, x_hi, code in cells
}


def _property_as_float(name: str, value) -> float:
    """``float(value)`` for a MARS server property, or ``DataFetchError``.

    A property the server populated with something non-numeric raises the
    typed error the source-fallback chains catch, so the ``'auto'`` bottom
    chain falls through to its next source instead of aborting.
    """
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise DataFetchError(
            f"AusSeabed MARS returned a non-numeric {name}: {value!r}.",
            remediation="Use another bottom source, or let the 'auto' bottom "
                        "chain fall through.",
        ) from exc


def _phi_from_properties(p: Dict) -> Optional[Dict]:
    """First usable ϕ from a MARS feature's properties, or ``None``.

    Returns ``{'phi', 'via'}`` — the conversion chain is grain size (µm) →
    mud/sand/gravel percentages → Folk class. A property populated with a
    non-numeric value raises ``DataFetchError`` (:func:`_property_as_float`).
    """
    grain_um = p.get('MEAN_GRAIN_SIZE')
    if grain_um is not None:
        grain_um = _property_as_float('MEAN_GRAIN_SIZE', grain_um)
        if grain_um > 0.0:
            return {'phi': -math.log2(grain_um / 1000.0),
                    'via': 'grain_size'}
    names = ('GRAVEL_PERCENT', 'SAND_PERCENT', 'MUD_PERCENT')
    fracs = [p.get(n) for n in names]
    if any(f is not None for f in fracs):
        g, s, m = (0.0 if f is None else max(_property_as_float(n, f), 0.0)
                   for n, f in zip(names, fracs))
        if g + s + m > 0.0:
            return {'phi': _phi_of_mixture(g, s, m), 'via': 'percentages'}
    folk = p.get('FOLK_CLASS')
    if folk in _FOLK_TO_PHI:
        return {'phi': _FOLK_TO_PHI[folk], 'via': 'folk_class'}
    return None


def _warn_outside_the_fit(sample: SeabedSample, model: str) -> None:
    """Announce a sample whose ϕ lies outside ``model``'s own fitted range.

    MARS carries seabed coarser than either grain-size relation covers — a
    gravel-dominant Folk class, a gravel-weighted percentage mixture, or a
    measured ``MEAN_GRAIN_SIZE`` above 2 mm — and
    :func:`~uacpy.core.sediment.grain_size_to_geoacoustics` answers those with
    its fit at the nearer end of the range. That conversion reports which of
    its quantities came from an endpoint; what it cannot say, because it is
    handed a bare ϕ, is **which sample** the ϕ came from and by which of the
    three routes. That is what this adds, at the layer that knows it.

    Reported rather than replaced by a preset, because every route here starts
    from a measurement:
    :func:`uacpy.core.sediment.grain_size_to_geoacoustics` states that rule and
    how the three places that face it differ.
    """
    bounds = GRAIN_SIZE_MODEL_RANGES.get(model)
    if bounds is None:
        return                      # unknown model: the conversion raises
    lo, hi = bounds
    phi = float(sample.grain_size_phi)
    if lo <= phi <= hi:
        return
    coarsest = min(a for a, _ in GRAIN_SIZE_MODEL_RANGES.values())
    coarse_note = (
        f" No grain-size relation in uacpy is fitted coarser than "
        f"{coarsest:g} ϕ; a class from uacpy.core.materials describes a "
        f"seabed this coarse and a grain-size relation does not."
        if phi < coarsest else "")
    warnings.warn(
        f"AusSeabed MARS sample at {sample.sample_point[0]:.3f}, "
        f"{sample.sample_point[1]:.3f} has ϕ={phi:.2f} (via "
        f"{sample.details['via']}), "
        f"outside the [{lo:g}, {hi:g}] ϕ the {model!r} grain-size relations "
        f"are fitted over; the conversion's own warning names what each "
        f"returned quantity was evaluated at.{coarse_note}",
        ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)


def _require_coverage(lat, lon, max_distance_km):
    """Raise ``DataFetchError`` for a point outside :data:`_COVERAGE_BOX`.

    The box is padded by ``max_distance_km`` converted at a flat 111 km/degree.
    That is exact in latitude but under-pads in longitude away from the equator
    (at 65°S a degree is only ~47 km, so the pad spans ~42 km of a 100 km
    guard). Harmless only because :data:`_COVERAGE_BOX` is drawn far outside the
    sampled area — the pad is a courtesy margin, not the thing keeping a real
    sample in scope.
    """
    lat_min, lat_max, lon_min, lon_max = _COVERAGE_BOX
    pad = float(max_distance_km) / 111.0    # ~111 km per degree of latitude
    lon = normalize_lon(lon)
    if (lat_min - pad <= lat <= lat_max + pad
            and lon_min - pad <= lon <= lon_max + pad):
        return
    raise DataFetchError(
        f"AusSeabed MARS does not cover {lat:.3f}, {lon:.3f} (coverage is the "
        "Australian margin).",
        remediation="Pick a covered point, use another bottom source, or let "
                    "the 'auto' bottom chain fall through.",
    )


def _query_bbox(lat, lon, radius_km, *, layer, base_url, timeout, verbose):
    """All MARS features inside a ``radius_km`` box around ``(lat, lon)``."""
    dlat = radius_km / 111.0                # ~111 km per degree of latitude
    dlon = radius_km / (111.0 * max(math.cos(math.radians(lat)), 0.1))
    lon = normalize_lon(lon)
    # The server wants lon-lat axis order for EPSG:4326 bbox values; clamp
    # the box into [-180, 180] so a point near the coverage edge (180 E)
    # cannot emit an out-of-range longitude (coverage ends there anyway).
    lon_lo = max(lon - dlon, -180.0)
    lon_hi = min(lon + dlon, 180.0)
    lat_lo = max(lat - dlat, -90.0)
    lat_hi = min(lat + dlat, 90.0)
    bbox = f"{lon_lo:.4f},{lat_lo:.4f},{lon_hi:.4f},{lat_hi:.4f}"
    query = urllib.parse.urlencode({
        'service': 'WFS', 'version': '2.0.0', 'request': 'GetFeature',
        'typeNames': layer, 'outputFormat': 'application/json',
        'count': str(_MAX_FEATURES), 'bbox': f"{bbox},EPSG:4326",
    })
    body = http_get(f"{base_url}?{query}", timeout=timeout, verbose=verbose,
                    source='mars')
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise DataFetchError(
            f"AusSeabed WFS returned a non-JSON body: {exc}.",
        ) from exc
    features = payload.get('features') or []
    matched = payload.get('numberMatched')
    if isinstance(matched, (int, float)) and matched > len(features):
        warnings.warn(
            f"AusSeabed MARS returned {len(features)} of {int(matched)} "
            f"matching samples (server page cap) — the result may not be the "
            f"nearest sample; use a smaller search radius.",
            IOWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return features


def fetch_mars_sediment(
    point: Coordinate,
    *,
    max_distance_km: Optional[float] = None,
    layer: str = MARS_LAYER,
    base_url: str = MARS_WFS_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
) -> SeabedSample:
    """Fetch the nearest usable AusSeabed MARS sediment sample to a point.

    Coverage is the Australian margin; the live WFS is asked each call.

    Parameters
    ----------
    point : (float, float)
        ``(lat, lon)``, decimal degrees (WGS84).
    max_distance_km : float, optional
        Farthest sample accepted, km. Default is None: a 100 km search
        (``MARS_SEARCH_RADIUS_KM``), warning past 10 km.
    layer : str, optional
        The WFS layer queried. Default is
        ``'ausseabed:Seabed_Sediments_Collection'``.
    base_url : str, optional
        The WFS endpoint. Default is
        ``'https://warehouse.ausseabed.gov.au/geoserver/wfs'``.
    timeout : float, optional
        Network timeout of each request, s. Default is 60.0.
    verbose : bool or str, optional
        Logging gate: ``False``/``'off'``/``'silent'`` (warnings only),
        ``True``/``'info'`` or ``'debug'``. Default is False.

    Returns
    -------
    SeabedSample
        ``grain_size_phi``, the Folk class (scheme ``'folk'``) when given,
        ``sample_point``, ``distance_km``, ``details['via']``
        (``'grain_size'``, ``'percentages'`` or ``'folk_class'``), the
        ``'mars'`` provenance.

    Raises
    ------
    ConfigurationError
        Without a code: a ``max_distance_km`` not None or positive.
    DataFetchError
        The service fails; no usable sample within ``max_distance_km``.

    Warns
    -----
    ProvenanceWarning
        A sample farther than 10 km (``MARS_OFFSET_WARN_KM``).
    IOWarning
        The server capped its page below the matching count: the sample may
        not be the nearest.

    See Also
    --------
    fetch_bottom : The sample as a seabed.
    SeabedSample : The record returned.

    Examples
    --------
    >>> import uacpy
    >>> record = uacpy.data.fetch_mars_sediment(
    ...     (-33.9, 151.4))  # doctest: +SKIP
    >>> uacpy.data.SOURCES['mars'].license
    'CC-BY 4.0'
    """
    lat, lon = as_coordinate(point)
    limit = checked_max_distance(max_distance_km, 'fetch_mars_sediment')
    max_distance_km = MARS_SEARCH_RADIUS_KM if limit is None else limit
    _require_coverage(lat, lon, max_distance_km)
    radii = [r for r in _SEARCH_RADII_KM if r < max_distance_km]
    radii.append(max_distance_km)
    best = None
    for radius in radii:
        for f in _query_bbox(lat, lon, radius, layer=layer, base_url=base_url,
                             timeout=timeout, verbose=verbose):
            conv = _phi_from_properties(f.get('properties') or {})
            if conv is None:
                continue
            coords = (f.get('geometry') or {}).get('coordinates') or None
            if not coords or len(coords) < 2:
                continue
            d = great_circle_km(lat, lon, coords[1], coords[0])
            if best is None or d < best['distance_km']:
                best = {**conv, 'distance_km': float(d),
                        'folk_class': (f['properties'] or {}).get('FOLK_CLASS'),
                        'latitude': float(coords[1]),
                        'longitude': float(coords[0])}
        # A bbox-corner hit can lie beyond the rung radius while a closer
        # sample sits just outside the box — only settle once the best find
        # is within the rung actually searched.
        if best is not None and best['distance_km'] <= radius:
            break
    if best is None or best['distance_km'] > max_distance_km:
        raise DataFetchError(
            f"AusSeabed MARS has no usable sediment sample within "
            f"{max_distance_km:.0f} km of {lat:.3f}, {lon:.3f} "
            "(coverage is the Australian margin; max_distance_km guard).",
            remediation="Raise max_distance_km, pick a covered point, or let "
                        "the 'auto' bottom chain fall through.",
        )
    log_message(
        'mars', f"MARS sample {best['distance_km']:.1f} km from "
        f"{lat:.3f}, {lon:.3f}: ϕ={best['phi']:.2f} via {best['via']}",
        verbose=verbose,
    )
    return SeabedSample(
        grain_size_phi=best['phi'], material=None,
        folk_class=best['folk_class'],
        folk_class_scheme=None if best['folk_class'] is None else 'folk',
        sample_point=(best['latitude'], best['longitude']),
        distance_km=best['distance_km'],
        provenance=checked_offset(
            DataProvenance(source=SOURCES['mars'],
                           data_point=(best['latitude'], best['longitude']),
                           requested_point=(lat, lon), point_kind='sample'),
            who='fetch_mars_sediment', warn_km=MARS_OFFSET_WARN_KM,
            max_distance_km=limit),
        details={'via': best['via']})


def fetch_bottom_mars(
    point: Coordinate,
    *,
    roughness: float = 0.0,
    water_sound_speed: Optional[float] = None,
    water_density: Optional[float] = None,
    model: str = DEFAULT_GRAIN_SIZE_MODEL,
    hamilton_fit: Optional[str] = None,
    max_distance_km: Optional[float] = None,
    layer: str = MARS_LAYER,
    base_url: str = MARS_WFS_URL,
    timeout: float = 60.0,
    verbose: Union[bool, str] = False,
) -> BoundaryProperties:
    """Model-ready bottom from the nearest MARS sample at a ``(lat, lon)`` point.

    Convenience wrapper: :func:`fetch_mars_sediment` →
    :meth:`~uacpy.core.environment.BoundaryProperties.from_grain_size`.
    ``water_sound_speed`` (m/s)
    scales the grain-size velocity ratio to the in-situ near-seabed water;
    ``None`` uses the package's one water (1500 m/s).
    ``water_density`` (g/cm³) is the near-seabed water the density
    ratio is carried against; ``None`` uses the package's one water (1.027).
    ``model`` picks the grain-size
    relations (``'hamilton'`` or ``'apl-uw'``); a sample coarser or finer than
    the chosen relations are fitted over is converted at the nearer end of
    that fit, with a ``ValidityWarning`` naming the sample and the route its ϕ
    came from.
    """
    from uacpy.core.sediment import _canonical_grain_size_selection
    model, hamilton_fit = _canonical_grain_size_selection(
        model, hamilton_fit, who='fetch_bottom_mars')
    sample = fetch_mars_sediment(
        point, max_distance_km=max_distance_km, layer=layer,
        base_url=base_url, timeout=timeout, verbose=verbose)
    _warn_outside_the_fit(sample, model)
    bottom = BoundaryProperties.from_grain_size(
        sample.grain_size_phi, roughness=roughness, model=model,
        hamilton_fit=hamilton_fit,
        water_sound_speed=water_sound_speed, water_density=water_density)
    # Point samples are sparse, so the nearest one can sit far from the
    # requested position; the sample's own record
    # says where it came from, so ``citations(env)`` reports the hop and
    # ``prov.offset_km`` measures it — as the local grain-size DB does.
    return dataclasses.replace(bottom, data_sources=(sample.provenance,))
