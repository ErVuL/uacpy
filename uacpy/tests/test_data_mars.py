"""Tests for the AusSeabed MARS sediment fetch (uacpy.data.mars).

Stubs the WFS with canned GeoJSON so the grain-size / percentage / Folk-class
conversion chain, the nearest-usable-sample pick, the search-radius ladder and
the ``fetch_environment`` wiring run offline; one ``requires_network`` test
hits the live service.
"""

import json

import numpy as np
import pytest

import uacpy.data as data
from uacpy.core.environment import BoundaryProperties
from uacpy.core.exceptions import DataFetchError
from uacpy.data import mars
from uacpy.data.environment import _AUTO_BOTTOM_ORDER
from uacpy.tests._cache_builders import _skip_or_fail
from uacpy.tests.conftest import recorded_warnings


def _feature(lat, lon, *, grain_um=None, mud=None, sand=None, gravel=None,
             folk=None):
    return {
        'type': 'Feature',
        'geometry': {'type': 'Point', 'coordinates': [lon, lat, -50]},
        'properties': {
            'MEAN_GRAIN_SIZE': grain_um,
            'MUD_PERCENT': mud, 'SAND_PERCENT': sand, 'GRAVEL_PERCENT': gravel,
            'FOLK_CLASS': folk,
        },
    }


def _collection(*features):
    return json.dumps({'type': 'FeatureCollection',
                       'features': list(features),
                       'numberMatched': len(features)}).encode()


def _install(monkeypatch, body):
    """Point the module's http_get at a canned (or callable) response."""
    fn = body if callable(body) else (lambda url, **kw: body)
    monkeypatch.setattr(mars, 'http_get', fn)


_P = (-34.0, 151.3)                                    # off Sydney


# ── conversion chain ────────────────────────────────────────────────────────

def test_grain_size_um_to_phi(monkeypatch):
    # 500 µm = 0.5 mm → ϕ = -log2(0.5) = 1.0; grain size beats the other fields.
    _install(monkeypatch, _collection(
        _feature(-34.0, 151.31, grain_um=500.0, mud=100.0, folk='M')))
    s = mars.fetch_mars_sediment(_P)
    assert s.grain_size_phi == pytest.approx(1.0)
    assert s.details['via'] == 'grain_size'
    assert (s.folk_class, s.folk_class_scheme) == ('M', 'folk')


def test_percentages_fallback(monkeypatch):
    # No grain size → gravel/sand/mud weighted ϕ: 50 % sand + 50 % mud → 4.5.
    _install(monkeypatch, _collection(
        _feature(-34.0, 151.31, mud=50.0, sand=50.0, gravel=0.0)))
    s = mars.fetch_mars_sediment(_P)
    assert s.grain_size_phi == pytest.approx(0.5 * 1.5 + 0.5 * 7.5)
    assert s.details['via'] == 'percentages'
    assert (s.folk_class, s.folk_class_scheme) == (None, None)


def test_folk_class_fallback(monkeypatch):
    # 'S' is Folk's sand class, not pure sand: its centroid carries 5 % mud, so
    # it converts a little finer than the sand end member's own 1.5 ϕ. The
    # 2e-4 slack is the class's own band, which reaches 0.01 % gravel.
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, folk='S')))
    s = mars.fetch_mars_sediment(_P)
    assert s.grain_size_phi == pytest.approx(0.95 * 1.5 + 0.05 * 7.5, abs=1e-3)
    assert s.details['via'] == 'folk_class'


def test_every_folk_class_phi_is_its_centroid_through_the_percentage_route():
    """The rule the table is built from, not the fifteen numbers it produces.

    Each class's ϕ is that class's own centroid on Folk's ternary diagram put
    through the *percentage* conversion, so a sample labelled ``'sG'`` and a
    sample whose measured percentages sit at the centroid of ``'sG'`` come back
    with the same ϕ. Asserting the numbers would only pin the arithmetic that
    produced them; this pins that the two routes cannot drift apart."""
    for (g_lo, g_hi), cells in mars._FOLK_CLASS_LIMITS.items():
        for x_lo, x_hi, code in cells:
            g, s, m = mars._folk_class_centroid(g_lo, g_hi, x_lo, x_hi)
            through_percentages = mars._phi_from_properties({
                'GRAVEL_PERCENT': 100.0 * g, 'SAND_PERCENT': 100.0 * s,
                'MUD_PERCENT': 100.0 * m})
            assert through_percentages['via'] == 'percentages'
            assert through_percentages['phi'] == pytest.approx(
                mars._FOLK_TO_PHI[code], abs=1e-9), code


def test_the_class_centroids_are_area_centroids_of_the_ternary_diagram():
    """The centroid rule itself, by a method that assumes none of it.

    A uniform grid over the triangle carries the diagram's own area measure, so
    averaging the compositions that fall in a class reproduces its ϕ without
    the closed form, and without the ``(1 - g) dg dx`` weight that form
    assumes. A plain midpoint of the class's boundaries would miss by tenths of
    a ϕ; the four zero-gravel classes are the diagram's base edge and hold no
    grid points, so they are left to the test above."""
    step = 0.002
    axis = np.arange(step / 2.0, 1.0, step)
    gg, ss = np.meshgrid(axis, axis, indexing='ij')
    inside = (gg + ss) < 1.0
    g, s = gg[inside], ss[inside]
    m = 1.0 - g - s
    x = s / (s + m)
    checked = 0
    for (g_lo, g_hi), cells in mars._FOLK_CLASS_LIMITS.items():
        for x_lo, x_hi, code in cells:
            sel = (g >= g_lo) & (g < g_hi) & (x >= x_lo) & (x < x_hi)
            if sel.sum() < 200:
                continue
            phi = mars._phi_of_mixture(g[sel].mean(), s[sel].mean(),
                                       m[sel].mean())
            assert phi == pytest.approx(mars._FOLK_TO_PHI[code], abs=0.01), code
            checked += 1
    assert checked == 11, f"the grid resolved {checked} classes, not 11"


def test_the_end_members_are_the_phi_midpoints_of_their_grade_ranges():
    """The rule the three end members follow, not the three numbers.

    Each aggregate's representative ϕ is the midpoint of the grade interval it
    is built from, taken in **ϕ** — which is logarithmic, so it is the
    geometric mean of the interval's diameters. The convention is load-bearing:
    an arithmetic midpoint in millimetres would put gravel at −7.01 ϕ instead
    of −4.5, sand at −0.04 instead of 1.5, and mud at 4.99 instead of 7.5. The
    evidence for it is that under the ϕ midpoint sand and mud come out at
    exactly the values this module and the DECK41 lithology map have always
    used for those two words, which is what identifies gravel as the outlier.

    Grade intervals from USGS SIR 2019-5073 fig. 2, whose caption gives the
    gravel/sand/silt/clay aggregates to Wentworth (1922) and the mud aggregate
    to Folk (1954); gravel's coarse bound is Medwin & Clay's "2 to 256 mm"
    rather than that ladder's own 4096 mm, a choice the module records."""
    from uacpy.data.sediment_db import _DECK41_LITHOLOGY_TO_PHI as deck41
    assert mars._AGGREGATE_PHI_LIMITS == {'gravel': (-8.0, -1.0),
                                          'sand': (-1.0, 4.0),
                                          'mud': (4.0, 11.0)}
    for aggregate, member in (('gravel', mars._GRAVEL_PHI),
                              ('sand', mars._SAND_PHI),
                              ('mud', mars._MUD_PHI)):
        lo, hi = mars._AGGREGATE_PHI_LIMITS[aggregate]
        assert member == pytest.approx(0.5 * (lo + hi)), aggregate
        coarse, fine = 2.0 ** -lo, 2.0 ** -hi          # the interval in mm
        assert 2.0 ** -member == pytest.approx((coarse * fine) ** 0.5), aggregate
    assert mars._SAND_PHI == deck41['sand']
    assert mars._MUD_PHI == deck41['mud']


def test_the_class_limits_are_folks_published_thresholds():
    """The tiling test below would pass just as well with 0.25 in place of
    0.30: it checks that the bands partition the diagram, not that they are
    *Folk's* bands. These are the published numbers, and every derived ϕ moves
    with them — silently and consistently, which is what makes them worth
    pinning here.

    Folk's gravel lines are 80 / 30 / 5 / 0.01 weight percent and his sand-mud
    lines are the ratios 1:9, 1:1 and 9:1, so x = s/(s+m) cuts at 0.1, 0.5,
    0.9. Which ratio lines apply depends on the band: the 1:9 cut exists only
    below 5 % gravel, leaving three classes in each of the two upper bands and
    four in each of the two lower ones. Read off the figure in USGS Open-File
    Report 2006-1195 (Nomenclature > Folk) and USGS Scientific Investigations
    Report 2019-5073 (fig. 3), whose text gives the thresholds in prose and
    cites Folk (1954, fig. 1a, table 1; 1980, p. 25-28, table 1)."""
    assert mars._FOLK_CLASS_LIMITS == {
        (0.80, 1.00): ((0.0, 1.0, 'G'),),
        (0.30, 0.80): ((0.0, 0.5, 'mG'), (0.5, 0.9, 'msG'), (0.9, 1.0, 'sG')),
        (0.05, 0.30): ((0.0, 0.5, 'gM'), (0.5, 0.9, 'gmS'), (0.9, 1.0, 'gS')),
        (0.0001, 0.05): ((0.0, 0.1, '(g)M'), (0.1, 0.5, '(g)sM'),
                         (0.5, 0.9, '(g)mS'), (0.9, 1.0, '(g)S')),
        (0.0, 0.0001): ((0.0, 0.1, 'M'), (0.1, 0.5, 'sM'),
                        (0.5, 0.9, 'mS'), (0.9, 1.0, 'S')),
    }


def test_folks_bands_and_ratio_cells_tile_the_ternary():
    """A gap would drop compositions the percentage route still converts; an
    overlap would make a class depend on dict order. The gravel bands partition
    the whole gravel axis and each band's ratio cells partition the sand:mud
    axis, which is what makes every class's centroid well defined."""
    bands = sorted(mars._FOLK_CLASS_LIMITS)
    assert bands[0][0] == 0.0 and bands[-1][1] == 1.0
    for (_, hi), (lo, _) in zip(bands, bands[1:]):
        assert hi == lo, f"gravel bands meet badly at {hi} / {lo}"
    for cells in mars._FOLK_CLASS_LIMITS.values():
        edges = sorted((lo, hi) for lo, hi, _ in cells)
        assert edges[0][0] == 0.0 and edges[-1][1] == 1.0
        for (_, hi), (lo, _) in zip(edges, edges[1:]):
            assert hi == lo, f"ratio cells meet badly at {hi} / {lo}"
    codes = [c for cells in mars._FOLK_CLASS_LIMITS.values()
             for _, _, c in cells]
    assert len(codes) == len(set(codes)) == 15


def test_unknown_folk_class_is_unusable(monkeypatch):
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, folk='??')))
    with pytest.raises(DataFetchError, match='no usable sediment sample'):
        mars.fetch_mars_sediment(_P)


# ── nearest pick + guards ───────────────────────────────────────────────────

def test_picks_nearest_usable(monkeypatch):
    # The nearest feature has no usable fields; the next-nearest wins.
    _install(monkeypatch, _collection(
        _feature(-34.001, 151.301),                      # closest, unusable
        _feature(-34.05, 151.35, grain_um=1000.0),       # usable → ϕ = 0
        _feature(-34.5, 151.8, grain_um=62.5),           # farther
    ))
    s = mars.fetch_mars_sediment(_P)
    assert s.grain_size_phi == pytest.approx(0.0)
    assert s.distance_km < 10.0


def test_no_coverage_raises(monkeypatch):
    _install(monkeypatch, _collection())
    with pytest.raises(DataFetchError, match='no usable sediment sample'):
        mars.fetch_mars_sediment(_P)


def test_max_distance_guard(monkeypatch):
    # Only sample is ~55 km away; a 20 km guard rejects it.
    _install(monkeypatch, _collection(
        _feature(-34.5, 151.3, grain_um=500.0)))
    with pytest.raises(DataFetchError, match='max_distance_km'):
        mars.fetch_mars_sediment(_P, max_distance_km=20.0)


def test_radius_ladder_expands(monkeypatch):
    # First (small-radius) query returns nothing; the wider retry finds the
    # sample — the fetch must not give up after the first empty bbox.
    calls = []

    def responder(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            return _collection()
        return _collection(_feature(-34.3, 151.3, grain_um=250.0))

    _install(monkeypatch, responder)
    s = mars.fetch_mars_sediment(_P)
    assert len(calls) > 1
    assert s.grain_size_phi == pytest.approx(2.0)


# ── bottom builders ─────────────────────────────────────────────────────────

def test_bottom_from_mars(monkeypatch):
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, grain_um=500.0)))
    bp = mars.fetch_bottom_mars(_P)
    assert bp.acoustic_type == 'half-space'
    assert bp.grain_size_phi == pytest.approx(1.0)
    assert bp.sound_speed > 1510.0                       # coarse sand: faster


@pytest.mark.parametrize('folk, model', [('G', 'hamilton'),    # -3.30 ϕ
                                         ('sG', 'hamilton'),   # -1.37 ϕ
                                         ('sG', 'apl-uw')])    # -1.37 < -1
def test_a_sample_coarser_than_the_relations_says_so(monkeypatch, folk, model):
    """MARS reaches seabed coarser than either grain-size relation is fitted
    over, and the conversion answers those with its fit at the nearer end —
    the -1 ϕ value under both models, which nothing downstream can tell from
    a real -1 ϕ sediment. The sample's own ϕ still travels on the bottom; only
    the geoacoustics are the fit's."""
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, folk=folk)))
    with pytest.warns(UserWarning, match='fitted over'):
        bp = mars.fetch_bottom_mars(_P, model=model)
    assert bp.grain_size_phi == pytest.approx(mars._FOLK_TO_PHI[folk])
    edge = BoundaryProperties.from_grain_size(
        mars.GRAIN_SIZE_MODEL_RANGES[model][0], model=model)
    assert bp.sound_speed == pytest.approx(edge.sound_speed)


@pytest.mark.parametrize('model, fitted, per_quantity', [
    ('hamilton', '[-1, 9.5]',
     "sound_speed and density come from data covering -1 to 9 ϕ, so they "
     "are its ϕ=-1 values; attenuation's k_p comes from data covering 0 to "
     "9.5 ϕ, so it is its ϕ=0 value"),
    ('apl-uw', '[-1, 9]',
     "sound_speed, density and attenuation's k_p come from data covering -1 "
     "to 9 ϕ, so they are its ϕ=-1 values")])
def test_a_coarse_sample_names_its_fit_and_the_conversion_each_quantitys_range(
        monkeypatch, model, fitted, per_quantity):
    """The MARS notice names the sample, its route and the range the chosen
    relations are fitted over, and sends a coarser seabed to a material
    class, not to the other model; what each returned quantity was evaluated
    at is the conversion's own warning (both models' sound speed and density
    stop at -1 ϕ, Hamilton's attenuation at 0 ϕ), stated there once."""
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, folk='G')))
    with recorded_warnings() as caught:
        mars.fetch_bottom_mars(_P, model=model)
    said = [str(w.message) for w in caught]
    [notice] = [m for m in said if 'fitted over' in m]
    assert f"outside the {fitted} ϕ the '{model}' grain-size relations" in notice
    assert "the conversion's own warning" in notice
    assert 'uacpy.core.materials' in notice and "'apl-uw' relations" not in notice
    [conversion] = [m for m in said if m.startswith('grain_size_to_geoacoustics')]
    assert per_quantity in conversion


@pytest.mark.parametrize('folk, model', [('msG', 'apl-uw'),    # -0.63 ϕ
                                         ('msG', 'hamilton'),  # -0.63 ϕ
                                         ('S', 'hamilton')])   # 1.80 ϕ
def test_a_sample_inside_the_relations_is_not_announced(
        monkeypatch, folk, model):
    """The other side of each model's range. 'msG' at -0.63 ϕ is the case that
    moved when the conversion began evaluating Hamilton & Bachman's regressions
    coarse of their table: it is now inside *both* models' ranges, where it
    used to be announced by 'hamilton'. (Under 'hamilton' the conversion still
    reports its *attenuation* separately — ``k_p`` starts at 0 ϕ — which is the
    per-quantity statement pinned in test_sediment.py, not this one.)"""
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, folk=folk)))
    with recorded_warnings() as caught:
        bp = mars.fetch_bottom_mars(_P, model=model)
    assert not [w for w in caught if 'fitted over' in str(w.message)]
    assert bp.grain_size_phi == pytest.approx(mars._FOLK_TO_PHI[folk])


@pytest.mark.parametrize('gravel, sand, warns', [(45.0, 55.0, True),    # -1.20 ϕ
                                                 (40.0, 60.0, False)])  # -0.90 ϕ
def test_the_announcement_turns_over_at_the_models_own_edge(
        monkeypatch, gravel, sand, warns):
    """Both sides of the threshold itself, which no Folk class lands on: the
    percentage route makes ϕ continuous, so two mixtures either side of the
    -1 ϕ where both models' relations stop separate the samples they can
    convert from the ones they answer with an edge value."""
    _install(monkeypatch, _collection(
        _feature(-34.0, 151.31, gravel=gravel, sand=sand, mud=0.0)))
    with recorded_warnings() as caught:
        mars.fetch_bottom_mars(_P)
    announced = [w for w in caught if 'fitted over' in str(w.message)]
    assert bool(announced) is warns
    # Filtered on this warning's own text rather than run under
    # simplefilter('error'): the conversion has its own per-quantity report,
    # a different statement from this one, pinned in test_sediment.py.


@pytest.mark.parametrize('model, warns', [('apl-uw', True),      # 9.2 > 9
                                          ('hamilton', False)])  # 9.2 < 9.5
def test_one_sample_can_be_announced_by_one_model_and_not_the_other(
        monkeypatch, model, warns):
    """The models' ranges differ only between 9 and 9.5 ϕ now, where Hamilton's
    ``k_p`` regression still runs and TR 9407's equations have stopped. A
    measured 1.7 µm grain — the third conversion route — lands there."""
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, grain_um=1.7)))
    with recorded_warnings() as caught:
        bp = mars.fetch_bottom_mars(_P, model=model)
    assert bp.grain_size_phi == pytest.approx(9.2, abs=0.01)
    assert bool([w for w in caught if 'fitted over' in str(w.message)]) is warns


def test_bottom_from_mars_stamps_sample_provenance(monkeypatch):
    """Regression: a MARS hit can be up to max_distance_km from the request,
    so the bottom must carry a ``DataProvenance`` with the sample's own
    coordinates — the stamp the local grain-size DB already carries —
    rather than a bare ``BoundaryProperties``."""
    _install(monkeypatch, _collection(_feature(-34.4, 151.31, grain_um=500.0)))
    bp = mars.fetch_bottom_mars(_P)
    assert [p.source.id for p in bp.data_sources] == ['mars']
    prov = bp.data_sources[0]
    assert prov.data_point == (-34.4, 151.31)
    assert prov.requested_point == _P
    assert prov.offset_km == pytest.approx(44.5, abs=0.5)


def test_bottom_transect(monkeypatch):
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, grain_um=500.0)))
    bottom = data.fetch_bottom_transect(
        (-34.0, 151.3), (-34.0, 151.8), source='mars', n_points=3)
    assert np.allclose(bottom.halfspace_sound_speed,
                       bottom.halfspace_sound_speed[0])
    # Each rebuilt column carries the sample's provenance stamp.
    for col in bottom.columns:
        assert [p.source.id for p in col.data_sources] == ['mars']


# ── registry wiring ─────────────────────────────────────────────────────────

def test_mars_in_auto_chain_after_diesing():
    """MARS is live-only, so the installed Diesing raster is consulted first."""
    order = list(_AUTO_BOTTOM_ORDER)
    assert 'mars' in order
    assert order.index('diesing') < order.index('mars') < order.index('pelagic')


# ── coverage guard ──────────────────────────────────────────────────────────

@pytest.mark.parametrize('point', [
    (43.2, 7.5),            # Ligurian Sea
    (36.0, -70.0),          # North Atlantic
    (26.0, -90.0),          # Gulf of Mexico shelf
    (60.0, 150.0),          # Sea of Okhotsk (right longitude, wrong hemisphere)
])
def test_out_of_coverage_never_hits_the_network(monkeypatch, point):
    def boom(url, **kw):
        raise AssertionError(f"MARS issued a request for {point}: {url}")

    monkeypatch.setattr(mars, 'http_get', boom)
    with pytest.raises(DataFetchError, match='does not cover'):
        mars.fetch_mars_sediment(point)


def test_auto_chain_reaches_no_mars_request_outside_australia(monkeypatch,
                                                              tmp_path):
    """The 'auto' bottom chain must not call AusSeabed for a Ligurian point."""
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    import uacpy.data.pelagic as pelagic_mod
    import uacpy.data.seabed as seabed_mod

    def no_emodnet(point, **kw):
        raise DataFetchError("European seas only")

    def boom(url, **kw):
        raise AssertionError(f"MARS issued a request: {url}")

    monkeypatch.setattr(seabed_mod, 'fetch_bottom_emodnet', no_emodnet)
    monkeypatch.setattr(pelagic_mod, '_water_depth',
                        lambda *a, **k: (5000.0, 'api'))
    monkeypatch.setattr(mars, 'http_get', boom)
    env = data.fetch_environment((43.2, 7.5), bathymetry=2000.0, ssp=1500.0,
                                 bottom_sources='auto')
    assert env.data_sources[-1].source.id == 'pelagic'


def test_fetch_environment_bottom_sources_mars(monkeypatch, tmp_path):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    _install(monkeypatch, _collection(_feature(-34.0, 151.31, grain_um=500.0)))
    env = data.fetch_environment(_P, bathymetry=1000.0, ssp=1500.0,
                                 bottom_sources='mars')
    assert env.bottom.halfspace_sound_speed[0] > 1510.0
    assert 'mars' in [s.source.id for s in env.data_sources]


# ── live ────────────────────────────────────────────────────────────────────

@pytest.mark.requires_network
def test_live_mars_point():
    try:
        s = mars.fetch_mars_sediment((-34.0, 151.5))     # off Sydney
    except DataFetchError as exc:
        _skip_or_fail(exc, 'AusSeabed WFS')
    assert -5.0 < s.grain_size_phi < 13.0


# ── OFFLINE stubs: nearest-sample correctness ───────────────────────────────

def test_radius_ladder_corner_sample_keeps_expanding(monkeypatch):
    # Rung 1 (10 km) bbox corner holds a ~13.8 km sample — beyond the rung
    # radius — while a closer ~11 km sample sits due east, outside that bbox.
    # The ladder must keep expanding instead of settling for the corner hit.
    corner = _feature(-34.088, 151.405, grain_um=1000.0)     # ϕ = 0, 13.8 km
    closer = _feature(-34.0, 151.4196, grain_um=250.0)       # ϕ = 2, 11.0 km
    calls = []

    def responder(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            return _collection(corner)
        return _collection(corner, closer)

    _install(monkeypatch, responder)
    s = mars.fetch_mars_sediment(_P)
    assert len(calls) > 1
    assert s.grain_size_phi == pytest.approx(2.0)
    assert s.distance_km == pytest.approx(11.0, abs=0.2)


def test_corner_sample_confirmed_by_wider_rung(monkeypatch):
    # A rung-1 corner hit beyond the rung radius is re-checked at the wider
    # rung; with nothing closer there, it is still the returned sample.
    calls = []

    def responder(url, **kw):
        calls.append(url)
        return _collection(_feature(-34.088, 151.405, grain_um=1000.0))

    _install(monkeypatch, responder)
    s = mars.fetch_mars_sediment(_P)
    assert len(calls) == 2                       # 13.8 km ≤ 30 km ends rung 2
    assert s.grain_size_phi == pytest.approx(0.0)
    assert s.distance_km == pytest.approx(13.76, abs=0.1)


def test_capped_response_warns_not_nearest(monkeypatch):
    # numberMatched above the returned feature count means the server capped
    # the page — the true nearest sample may be missing from the response.
    body = json.dumps({
        'type': 'FeatureCollection',
        'features': [_feature(-34.0, 151.31, grain_um=500.0)],
        'numberMatched': 5000,
    }).encode()
    _install(monkeypatch, body)
    with pytest.warns(UserWarning, match='nearest'):
        s = mars.fetch_mars_sediment(_P)
    assert s.grain_size_phi == pytest.approx(1.0)


def _mars_payload(properties):
    return json.dumps({'type': 'FeatureCollection', 'numberMatched': 1,
                       'features': [{
                           'type': 'Feature',
                           'geometry': {'type': 'Point',
                                        'coordinates': [151.4, -33.9]},
                           'properties': properties}]})


def _patch_mars_http(monkeypatch, properties):
    _install(monkeypatch, _mars_payload(properties))
    return mars


@pytest.mark.parametrize('properties', [
    {'MEAN_GRAIN_SIZE': 'N/A'},
    {'SAND_PERCENT': 'trace'},
    {'MEAN_GRAIN_SIZE': [125.0]},
], ids=['string-grain-size', 'string-percent', 'list-grain-size'])
def test_a_malformed_mars_property_raises_the_typed_fetch_error(
        monkeypatch, properties):
    mars = _patch_mars_http(monkeypatch, properties)
    with pytest.raises(DataFetchError, match='non-numeric'):
        mars.fetch_mars_sediment((-33.9, 151.5))


def test_the_bottom_chain_falls_through_a_malformed_mars_sample(monkeypatch):
    from uacpy.data import environment as env_mod
    _patch_mars_http(monkeypatch, {'MEAN_GRAIN_SIZE': 'N/A'})
    _bottom, source = env_mod._fetch_bottom(
        ('mars', 'pelagic'), (-33.9, 151.5), transect=False,
        max_distance_km=100.0, depth=1000.0, timeout=5.0, verbose=False)
    assert source == 'pelagic'
