"""Tests for the EMODnet seabed-substrate fetch (uacpy.data.seabed)."""

import json

import pytest

from uacpy.core.environment import BoundaryProperties
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data import emodnet_local, seabed
from uacpy.data.sediment import SeabedSample, transect_fetcher
from uacpy.data.sources import SOURCES, DataProvenance


@pytest.fixture(autouse=True)
def _no_installed_cache(monkeypatch, tmp_path):
    """``fetch_emodnet_substrate`` is cache-first; the stubbed WFS these tests
    read must not be pre-empted by the workspace's installed polygons."""
    from uacpy.data import _cache
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'no_cache'))
    _cache.invalidate_grids()
    emodnet_local._index.memo.clear()


def _live_emodnet_transect(start, end, **kw):
    """The live EMODnet WFS alone along a transect (the chain would try the
    cached polygons first)."""
    return transect_fetcher(seabed.fetch_bottom_emodnet, 'EMODnet')(
        start, end, **kw)


def _geojson(folk_5cl, txt):
    return json.dumps({'features': [{'properties': {
        'folk_5cl': folk_5cl, 'folk_5cl_txt': txt,
        'original_grain_size': 'Folk - 16'}}]}).encode()


def test_web_mercator_transform():
    x0, y0 = seabed._to_web_mercator(0.0, 0.0)
    assert x0 == pytest.approx(0.0, abs=1e-3)
    assert y0 == pytest.approx(0.0, abs=1e-3)
    x, _ = seabed._to_web_mercator(0.0, 90.0)
    assert x == pytest.approx(10018754.17, rel=1e-6)   # quarter of the world
    # Longitude is normalized: 220 (== -140) maps the same as -140.
    assert seabed._to_web_mercator(0.0, 220.0) == seabed._to_web_mercator(0.0, -140.0)


def _cached_record(folk):
    return SeabedSample(
        grain_size_phi=None, material=None, folk_class=folk,
        folk_class_scheme='folk5', sample_point=None, distance_km=None,
        provenance=DataProvenance(source=SOURCES['emodnet'],
                                  data_point=(56.0, 3.0),
                                  requested_point=(56.0, 3.0)))


def _installed_polygons(monkeypatch, answer):
    """The installed-polygon lookup replaced: ``answer`` is the record it
    returns, or the exception it raises."""
    def lookup(point, **kw):
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(emodnet_local, 'fetch_emodnet_substrate_local', lookup)


def _counted_wfs(monkeypatch):
    calls = []

    def http_get(url, **kw):
        calls.append(url)
        return _geojson(2, '2. Sand')
    monkeypatch.setattr(seabed, 'http_get', http_get)
    return calls


def test_the_record_comes_from_the_installed_polygons_first(monkeypatch):
    calls = _counted_wfs(monkeypatch)
    _installed_polygons(monkeypatch, _cached_record(4))
    for source in ('emodnet', 'local', 'EMODnet'):
        sub = seabed.fetch_emodnet_substrate((56.0, 3.0), source=source)
        assert sub.folk_class == 4 and sub.details == {}
    assert calls == []


def test_the_live_wfs_answers_only_when_the_polygons_are_absent(monkeypatch):
    calls = _counted_wfs(monkeypatch)
    _installed_polygons(monkeypatch, ConfigurationError('not installed'))
    sub = seabed.fetch_emodnet_substrate((56.0, 3.0))
    assert sub.folk_class == 2 and sub.details['folk_5cl_txt'] == '2. Sand'
    assert len(calls) == 1
    with pytest.raises(ConfigurationError, match='not installed'):
        seabed.fetch_emodnet_substrate((56.0, 3.0), source='local')
    assert len(calls) == 1


def test_polygons_that_answered_no_substrate_end_the_call(monkeypatch):
    calls = _counted_wfs(monkeypatch)
    _installed_polygons(monkeypatch, DataFetchError('no seabed substrate'))
    with pytest.raises(DataFetchError, match='no seabed substrate'):
        seabed.fetch_emodnet_substrate((56.0, 3.0))
    assert calls == []


@pytest.mark.parametrize('kwargs, match', [
    (dict(source='wfs'), "source must be one of"),
    (dict(source='local', base_url='http://mirror/wfs'), "base_url="),
    (dict(source='local', layer='other:layer'), "layer="),
])
def test_a_source_the_record_fetcher_cannot_read_is_refused(monkeypatch,
                                                            kwargs, match):
    calls = _counted_wfs(monkeypatch)
    with pytest.raises(ConfigurationError, match=match):
        seabed.fetch_emodnet_substrate((56.0, 3.0), **kwargs)
    assert calls == []


def test_fetch_seabed_substrate_parses(monkeypatch):
    monkeypatch.setattr(seabed, 'http_get',
                        lambda url, **kw: _geojson(2, '2. Sand'))
    sub = seabed.fetch_emodnet_substrate((56.0, 3.0))
    assert sub.folk_class == 2
    assert sub.details['folk_5cl_txt'] == '2. Sand'
    assert sub.folk_class_scheme == 'folk5'
    assert sub.provenance.source.id == 'emodnet'
    assert sub.provenance.requested_point == (56.0, 3.0)


@pytest.mark.parametrize('body', [
    _geojson(None, None),
    json.dumps({'features': [{'properties': {'folk_5cl_txt': 'x'}}]}).encode(),
], ids=['null-code', 'no-code'])
def test_a_polygon_without_a_folk_code_is_no_coverage(monkeypatch, body):
    """The offline index skips such features; the live fetch refuses them
    with the chains' own error, so ``'auto'`` falls through."""
    monkeypatch.setattr(seabed, 'http_get', lambda url, **kw: body)
    with pytest.raises(DataFetchError, match='no Folk class'):
        seabed.fetch_emodnet_substrate((56.0, 3.0))


# The coarse Folk class (ϕ=−1) is outside Hamilton's continental-terrace range,
# so the geoacoustic conversion clamps and warns by design — capture it here.
@pytest.mark.filterwarnings('ignore:grain_size_to_geoacoustics')
@pytest.mark.parametrize('folk,phi', [
    (1, 5.0),    # Mud to muddy Sand
    (2, 2.0),    # Sand
    (3, -1.0),   # Coarse-grained
    (4, 3.0),    # Mixed
])
def test_fetch_bottom_emodnet_grain_size_classes(monkeypatch, folk, phi):
    monkeypatch.setattr(seabed, 'http_get',
                        lambda url, **kw: _geojson(folk, f'{folk}. x'))
    bp = seabed.fetch_bottom_emodnet((56.0, 3.0))
    assert isinstance(bp, BoundaryProperties)
    assert bp.acoustic_type == 'half-space'   # universal, model-agnostic
    assert bp.grain_size_phi == phi           # ϕ retained as metadata
    assert [(p.source.id, p.requested_point) for p in bp.data_sources] == [
        ('emodnet', (56.0, 3.0))]


def test_fetch_bottom_emodnet_hard_substrate(monkeypatch):
    monkeypatch.setattr(seabed, 'http_get',
                        lambda url, **kw: _geojson(5, '5. Rock'))
    bp = seabed.fetch_bottom_emodnet((56.0, 3.0))
    assert bp.acoustic_type == 'half-space'      # limestone preset, not grain-size


def test_no_coverage_raises(monkeypatch):
    monkeypatch.setattr(seabed, 'http_get',
                        lambda url, **kw: json.dumps({'features': []}).encode())
    with pytest.raises(DataFetchError, match=r'European seas \+ Caribbean only'):
        seabed.fetch_bottom_emodnet((0.0, -140.0))         # mid-Pacific: no EMODnet data


def test_live_emodnet_along_a_transect_gives_a_range_dependent_bottom(monkeypatch):
    from uacpy.core.environment import Bottom
    monkeypatch.setattr(seabed, 'http_get',
                        lambda url, **kw: _geojson(2, '2. Sand'))
    rdb = _live_emodnet_transect((0.0, 0.0), (1.0, 0.0), n_points=4)
    assert isinstance(rdb, Bottom)
    assert rdb.ranges.shape == (4,) and rdb.halfspace_sound_speed.shape == (4,)
    assert rdb.ranges[0] == 0.0
    assert (rdb.halfspace_sound_speed > 1500).all()


def test_live_emodnet_along_a_transect_holds_gaps(monkeypatch):
    # First point covered (Sand), rest uncovered → forward-filled, no raise.
    calls = {'n': 0}

    def flaky(url, **kw):
        calls['n'] += 1
        if calls['n'] == 1:
            return _geojson(2, '2. Sand')
        return json.dumps({'features': []}).encode()

    monkeypatch.setattr(seabed, 'http_get', flaky)
    rdb = _live_emodnet_transect((0.0, 0.0), (1.0, 0.0), n_points=3)
    assert (rdb.halfspace_sound_speed == rdb.halfspace_sound_speed[0]).all()   # held across gaps


def test_live_emodnet_along_an_uncovered_transect_raises(monkeypatch):
    monkeypatch.setattr(seabed, 'http_get',
                        lambda url, **kw: json.dumps({'features': []}).encode())
    with pytest.raises(DataFetchError, match='along the transect'):
        _live_emodnet_transect((0.0, -140.0), (1.0, -140.0), n_points=3)


@pytest.mark.requires_network
def test_live_emodnet_north_sea():
    try:
        bp = seabed.fetch_bottom_emodnet((56.0, 3.0))      # North Sea: sandy
    except DataFetchError as exc:
        pytest.skip(f"EMODnet unreachable: {exc.message}")
    assert isinstance(bp, BoundaryProperties)
    assert bp.sound_speed > 1500.0


def test_undefined_folk_class_is_refused_as_a_data_gap():
    # folk_5cl = 6 is real: 70 polygons carry it in the cached 1:1M layer, so
    # its refusal must read as a coverage gap, not as a schema change.
    with pytest.raises(DataFetchError, match='does not define'):
        seabed._bottom_from_folk5(seabed._FOLK5_UNCLASSIFIED, 54.6, 5.3,
                                  roughness=0.0)


def test_out_of_legend_folk_class_is_refused_as_unrecognised():
    with pytest.raises(DataFetchError, match='unrecognised Folk-5'):
        seabed._bottom_from_folk5(99, 54.6, 5.3, roughness=0.0)


def test_folk_class_5_keeps_the_rock_shear_pair():
    # Hard substrata route to the limestone preset; both shear fields travel.
    bottom = seabed._bottom_from_folk5(5, 54.6, 5.3, roughness=0.0)
    assert bottom.shear_speed == pytest.approx(1500.0)
    assert bottom.shear_attenuation == pytest.approx(0.2)


@pytest.mark.parametrize('lat', [-90.0, 90.0])
def test_web_mercator_is_finite_at_both_poles(lat):
    """Mercator's ordinate diverges at the poles: -90 raised an untyped
    ``ValueError: math domain error`` out of ``log(0)`` and +90 returned
    y = 2.4e8 m, twelve times the world extent. Clamped to EPSG:3857's own
    limit, both land on the world edge +/- pi*R."""
    import math
    x, y = seabed._to_web_mercator(lat, 0.0)
    assert math.isfinite(y)
    assert abs(y) == pytest.approx(math.pi * 6378137.0, rel=1e-9)
    assert math.copysign(1.0, y) == math.copysign(1.0, lat)
    assert x == pytest.approx(0.0, abs=1e-3)


def test_the_clamp_leaves_every_in_range_latitude_alone():
    """The clamp must not move any latitude EMODnet actually covers."""
    import math
    for lat in (-85.0, -60.0, -1e-9, 0.0, 43.2, 56.0, 85.0):
        _x, y = seabed._to_web_mercator(lat, 3.0)
        expected = 6378137.0 * math.log(
            math.tan(math.pi / 4 + math.radians(lat) / 2))
        assert y == pytest.approx(expected, rel=1e-12, abs=1e-6)


@pytest.mark.parametrize('lat', [-90.0, 90.0])
def test_a_polar_request_gets_the_typed_no_coverage_error(monkeypatch, lat):
    """A pole must reach the documented ``DataFetchError``, not a bare
    ``ValueError`` from the projection."""
    monkeypatch.setattr(seabed, 'http_get',
                        lambda url, **kw: json.dumps({'features': []}).encode())
    with pytest.raises(DataFetchError, match='no seabed substrate'):
        seabed.fetch_emodnet_substrate((lat, 0.0))


class TestASeabedSampleNamesItsFolkScheme:
    """A Folk class means nothing without its scheme (EMODnet's 1-5 code vs
    Folk's ``'sG'``), so a record refuses one without the other, and
    ``samples_table`` lays any samples side by side."""

    @staticmethod
    def _prov(source='emodnet'):
        from uacpy.data import SOURCES, DataProvenance
        return DataProvenance(source=SOURCES[source],
                              requested_point=(56.0, 3.0))

    def test_a_folk_class_without_its_scheme_is_refused(self):
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.data import SeabedSample
        with pytest.raises(ConfigurationError, match='folk_class_scheme'):
            SeabedSample(grain_size_phi=None, material=None, folk_class=2,
                         folk_class_scheme=None, sample_point=None,
                         distance_km=None, provenance=self._prov())

    def test_a_scheme_names_the_class(self):
        from uacpy.data import SeabedSample
        s = SeabedSample(grain_size_phi=None, material=None, folk_class=2,
                         folk_class_scheme='folk5', sample_point=None,
                         distance_km=None, provenance=self._prov())
        assert (s.folk_class, s.folk_class_scheme) == (2, 'folk5')

    def test_the_table_is_one_row_per_sample(self):
        pytest.importorskip('pandas')
        from uacpy.data import SeabedSample, samples_table
        a = SeabedSample(grain_size_phi=None, material=None, folk_class=2,
                         folk_class_scheme='folk5', sample_point=None,
                         distance_km=None, provenance=self._prov())
        b = SeabedSample(grain_size_phi=3.0, material=None, folk_class=None,
                         folk_class_scheme=None, sample_point=(30.5, -40.5),
                         distance_km=1.2,
                         provenance=self._prov('grainsize'))
        frame = samples_table(a, b)
        assert frame['source'].tolist() == ['emodnet', 'grainsize']
        assert frame['sample_lat'].tolist()[1] == 30.5
        assert frame['folk_class_scheme'].tolist()[0] == 'folk5'

