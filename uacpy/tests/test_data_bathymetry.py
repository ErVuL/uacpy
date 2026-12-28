"""Tests for the on-demand bathymetry fetch (uacpy.data.bathymetry).

The unit tests stub the HTTP layer so they run fully offline; one
``requires_network``-marked test exercises the live OpenTopoData endpoint
(auto-skipped offline).
"""

import threading
import time
import warnings

import numpy as np
import pytest

import uacpy
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data import bathymetry
from uacpy.data.bathymetry import bathy_transect_sampling, fetch_bathy_transect


@pytest.fixture(autouse=True)
def _no_installed_cache(monkeypatch, tmp_path):
    """The per-layer fetchers are cache-first; the stubbed network paths
    these tests check must not be pre-empted by the workspace's installed
    grids. A test that wants a cache points UACPY_DATA_CACHE at its own."""
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'no_cache'))
    from uacpy.data import _cache
    _cache.invalidate_grids()



def _ok(elevations):
    """Build an OpenTopoData-shaped OK payload from elevation values."""
    return {
        'status': 'OK',
        'results': [{'elevation': e, 'location': {'lat': 0, 'lng': 0}}
                    for e in elevations],
    }


@pytest.fixture(autouse=True)
def _no_rate_limit(monkeypatch):
    """Disable the OpenTopoData ≤1 req/s spacing so chunked tests run instantly.

    The throttle itself is exercised explicitly in ``test_rate_limit_*``.
    """
    monkeypatch.setattr(bathymetry, 'OPENTOPODATA_MIN_INTERVAL', 0.0)


@pytest.fixture
def stub_http(monkeypatch):
    """Patch the HTTP getter; returns a list capturing requested URLs.

    The replacement reads ``elevations`` from the fixture's closure so each
    test sets the depths it expects back.
    """
    state = {'elevations': [-2458.0], 'urls': []}

    def fake_get(url, *, timeout, verbose):
        state['urls'].append(url)
        return _ok(state['elevations'])

    monkeypatch.setattr(bathymetry, '_http_get_json', fake_get)
    return state


def test_point_depth_converts_elevation_sign(stub_http):
    stub_http['elevations'] = [-2458.0]
    depth = bathymetry.fetch_bathy((43.2, 7.5))
    assert depth == pytest.approx(2458.0)
    # Result is directly usable as a scalar bathymetry.
    env = uacpy.Environment(name='pt', bathymetry=depth, ssp=1500)
    assert env.depth == pytest.approx(2458.0)


def test_longitude_normalized_to_pm180(stub_http):
    # lon given in [0, 360) must be wrapped before hitting OpenTopoData.
    stub_http['elevations'] = [-2458.0]
    bathymetry.fetch_bathy((0.0, 220.0))
    assert '-140.000000' in stub_http['urls'][-1]   # 220 - 360
    assert '220.000000' not in stub_http['urls'][-1]


def test_point_on_land_raises(stub_http):
    stub_http['elevations'] = [2359.0]
    with pytest.raises(DataFetchError, match='on land'):
        bathymetry.fetch_bathy((45.0, 6.0))


def test_null_elevation_raises(monkeypatch):
    monkeypatch.setattr(
        bathymetry, '_http_get_json',
        lambda url, *, timeout, verbose: {
            'status': 'OK',
            'results': [{'elevation': None, 'location': {'lat': 0, 'lng': 0}}],
        },
    )
    with pytest.raises(DataFetchError, match='no data'):
        bathymetry.fetch_bathy((0.0, 0.0))


def test_non_ok_status_raises(monkeypatch):
    monkeypatch.setattr(
        bathymetry, '_http_get_json',
        lambda url, *, timeout, verbose: {'status': 'INVALID', 'error': 'bad'},
    )
    with pytest.raises(DataFetchError, match='status'):
        bathymetry.fetch_bathy((0.0, 0.0))


def test_transect_shape_and_range_axis(stub_http):
    elevs = [-2458.0, -2644.0, -2692.0, -2700.0, -2710.0]
    stub_http['elevations'] = elevs
    bathy = bathymetry.fetch_bathy_transect((43.2, 7.5), (42.8, 8.1), n_points=5)

    assert bathy.shape == (5, 2)
    assert bathy[0, 0] == 0.0                      # range starts at 0
    assert np.all(np.diff(bathy[:, 0]) > 0)        # monotonic increasing range
    np.testing.assert_allclose(bathy[:, 1], [-e for e in elevs])
    # Directly consumable as range-dependent bathymetry.
    env = uacpy.Environment(name='slope', bathymetry=bathy, ssp=1500)
    assert env.bathymetry.varies_with_range


def test_transect_range_matches_known_distance(stub_http):
    # 1 degree of latitude ≈ 111.2 km along a meridian.
    stub_http['elevations'] = [-1000.0, -1000.0]
    bathy = bathymetry.fetch_bathy_transect((0.0, 0.0), (1.0, 0.0), n_points=2)
    assert bathy[-1, 0] == pytest.approx(111_195.0, rel=1e-3)


def test_transect_requires_two_points():
    with pytest.raises(ConfigurationError, match='n_points'):
        bathymetry.fetch_bathy_transect((0.0, 0.0), (1.0, 1.0), n_points=1)


def test_transect_coincident_endpoints_raise():
    with pytest.raises(ConfigurationError, match='coincide') as excinfo:
        bathymetry.fetch_bathy_transect((1.0, 2.0), (1.0, 2.0), n_points=10)
    assert excinfo.value.code == 'transect.coincident_endpoints'
    assert excinfo.value.parameter == 'end'


def test_transect_chunks_large_requests(monkeypatch):
    # 250 points must split into 3 calls (100 + 100 + 50).
    calls = {'n': 0}

    def fake_get(url, *, timeout, verbose):
        calls['n'] += 1
        count = url.count('%2C')  # one comma (encoded) per lat,lon pair
        return _ok([-1500.0] * count)

    monkeypatch.setattr(bathymetry, '_http_get_json', fake_get)
    bathy = bathymetry.fetch_bathy_transect((0.0, 0.0), (2.0, 2.0),
                                            n_points=250, max_points=250)
    assert bathy.shape == (250, 2)
    assert calls['n'] == 3


def test_fetch_bathy_grid(stub_http):
    # 3×3 grid; one land cell (positive elevation) becomes NaN, no raise.
    stub_http['elevations'] = [-1000, -1100, -1200,
                               -900, 50.0, -1300,
                               -800, -850, -950]
    grid = bathymetry.fetch_bathy_grid((40, 42), (7, 9), n_lat=3, n_lon=3)
    lats, lons, depth = grid.lats, grid.lons, grid.depths
    assert grid.provenance.source.id == 'gebco'
    assert lats.shape == (3,) and lons.shape == (3,) and depth.shape == (3, 3)
    assert depth[0, 0] == 1000.0
    assert np.isnan(depth[1, 1])       # land cell → NaN (point fetchers would raise)


@pytest.mark.parametrize('spelling', ['GEBCO', 'Gebco', ('GEBCO',)])
def test_a_bathymetry_source_id_or_preset_matches_in_any_case(stub_http,
                                                             spelling):
    assert bathymetry.fetch_bathy((40.0, 7.0), source=spelling) == 2458.0


def test_the_local_preset_matches_in_any_case(tmp_path, monkeypatch):
    pytest.importorskip('netCDF4')
    from uacpy.data import _cache
    from uacpy.tests._cache_builders import _write_gebco
    _write_gebco(tmp_path)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    _cache.invalidate_grids()
    assert bathymetry.fetch_bathy((40.0, 7.0), source='LOCAL') == 1500.0
    grid = bathymetry.fetch_bathy_grid((40, 41), (7, 8), n_lat=2, n_lon=2,
                                       source='Local')
    assert grid.provenance.source.id == 'gebco'


_MIRROR = 'https://topo.example.org/v1'


@pytest.mark.parametrize('source, reads', [
    ('local', 'no live service'),
    ('auto', '3 live services'),
    (('gmrt', 'emodnet_dtm'), '2 live services'),
    (('gebco', 'gmrt'), '2 live services')])
def test_a_base_url_without_one_live_service_to_read_is_refused(source,
                                                                reads):
    """``base_url=`` is one service's address: a source reading none or
    several is refused rather than sent to the wrong host."""
    with pytest.raises(ConfigurationError,
                       match=f"base_url= is the address of the one live "
                             f"service the source reads; .* reads {reads}"):
        bathymetry.fetch_bathy((40.0, 7.0), source=source, base_url=_MIRROR)


def test_the_default_base_url_is_not_refused_with_a_source_that_ignores_it():
    # 'local' with no installed grid fails on the cache, not on base_url.
    with pytest.raises(ConfigurationError, match='not found'):
        bathymetry.fetch_bathy((40.0, 7.0), source='local')


def test_a_base_url_reaches_gebcos_online_fallback(stub_http):
    bathymetry.fetch_bathy((40.0, 7.0), source='gebco', base_url=_MIRROR)
    assert stub_http['urls'] and stub_http['urls'][0].startswith(_MIRROR)


def test_the_bathy_grid_records_the_online_gebco_vintage(stub_http):
    stub_http['elevations'] = [-1000.0] * 4
    grid = bathymetry.fetch_bathy_grid((40, 41), (7, 8), n_lat=2, n_lon=2)
    assert grid.provenance.data_date == 'gebco2020 via OpenTopoData'


def test_the_bathy_grid_records_the_installed_gebco_release(tmp_path,
                                                            monkeypatch):
    pytest.importorskip('netCDF4')
    from uacpy.data import _cache
    from uacpy.tests._cache_builders import _write_gebco
    _write_gebco(tmp_path)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    _cache.invalidate_grids()
    for source in ('gebco', 'local'):
        grid = bathymetry.fetch_bathy_grid((40, 41), (7, 8), n_lat=2,
                                           n_lon=2, source=source)
        assert grid.provenance.source.id == 'gebco'
        assert grid.provenance.data_date == 'GEBCO_2025'


def test_the_bathy_grid_is_labelled_on_its_lat_lon_axes(stub_http):
    pytest.importorskip('xarray')
    stub_http['elevations'] = [-1000, -1100, -1200,
                               -900, 50.0, -1300,
                               -800, -850, -950]
    grid = bathymetry.fetch_bathy_grid((40, 42), (7, 9), n_lat=3, n_lon=3)
    ds = grid.to_xarray()
    assert ds['depth'].dims == ('lat', 'lon')
    assert ds['depth'].attrs['units'] == 'm'
    assert float(ds['depth'].sel(lat=40.0, lon=7.0)) == 1000.0
    back = bathymetry.BathyGrid.from_xarray(ds)
    np.testing.assert_array_equal(back.depths, grid.depths)
    assert back.provenance.source.id == 'gebco'


def test_fetch_bathy_grid_warns_when_the_eastward_lon_span_exceeds_180(
        stub_http):
    stub_http['elevations'] = [-100.0] * 9
    with pytest.warns(UserWarning, match=r'355° eastward'):
        bathymetry.fetch_bathy_grid((40, 42), (10, 5), n_lat=3, n_lon=3)


@pytest.mark.parametrize('lon_range', [(0, 180), (179, -179), (7, 9)])
def test_fetch_bathy_grid_eastward_span_up_to_180_is_silent(stub_http,
                                                            lon_range):
    stub_http['elevations'] = [-100.0] * 9
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        bathymetry.fetch_bathy_grid((40, 42), lon_range, n_lat=3, n_lon=3)


def test_fetch_bathy_grid_span_just_past_180_warns(stub_http):
    stub_http['elevations'] = [-100.0] * 9
    with pytest.warns(UserWarning, match='eastward'):
        bathymetry.fetch_bathy_grid((40, 42), (0, -179), n_lat=3, n_lon=3)


def test_fetch_bathy_grid_latitudes_ascend_for_descending_range(stub_http):
    # A (max, min) lat_range yields the same ascending latitude axis as
    # (min, max) — all four sources share that order.
    stub_http['elevations'] = [-1000, -1100, -1200,
                               -900, -950, -1300,
                               -800, -850, -975]
    grid = bathymetry.fetch_bathy_grid((42, 40), (7, 9), n_lat=3, n_lon=3)
    lats, depth = grid.lats, grid.depths
    assert np.all(np.diff(lats) > 0)
    assert lats[0] == 40.0 and lats[-1] == 42.0
    assert depth[0, 0] == 1000.0          # first fetched row = southernmost


def test_fetch_grid_too_small_raises():
    with pytest.raises(ConfigurationError, match='>= 2'):
        bathymetry.fetch_bathy_grid((40, 42), (7, 9), n_lat=1, n_lon=5)


def test_fetch_grid_allows_50x50(stub_http):
    # 50×50 = 2500 points (25 requests) is within budget; just check it runs.
    stub_http['elevations'] = [-1000.0] * 100   # any 100-long chunk reply
    grid = bathymetry.fetch_bathy_grid((36, 44), (0, 10))   # defaults 50×50
    assert grid.depths.shape == (50, 50)


def test_fetch_grid_too_many_requests_raises():
    with pytest.raises(ConfigurationError, match='requests'):
        bathymetry.fetch_bathy_grid((0, 10), (0, 10), n_lat=110, n_lon=110)


def test_rate_limit_spaces_public_host_chunks(monkeypatch):
    # Two chunks against the public host must be spaced by the throttle.
    monkeypatch.setattr(bathymetry, 'OPENTOPODATA_MIN_INTERVAL', 1.0)
    monkeypatch.setattr(bathymetry, '_last_request_monotonic', 0.0)
    sleeps = []
    monkeypatch.setattr(bathymetry.time, 'sleep', lambda s: sleeps.append(s))
    monkeypatch.setattr(bathymetry, '_http_get_json',
                        lambda url, *, timeout, verbose: _ok([-1500.0] * url.count('%2C')))
    bathymetry.fetch_bathy_transect((0.0, 0.0), (2.0, 2.0),
                                    n_points=150, max_points=150)  # 2 chunks
    assert any(s > 0.0 for s in sleeps)


def test_rate_limit_skipped_for_self_hosted(monkeypatch):
    # A self-hosted base_url lifts the limit → no throttle sleep.
    monkeypatch.setattr(bathymetry, 'OPENTOPODATA_MIN_INTERVAL', 1.0)
    monkeypatch.setattr(bathymetry, '_last_request_monotonic', 0.0)
    sleeps = []
    monkeypatch.setattr(bathymetry.time, 'sleep', lambda s: sleeps.append(s))
    monkeypatch.setattr(bathymetry, '_http_get_json',
                        lambda url, *, timeout, verbose: _ok([-1500.0] * url.count('%2C')))
    bathymetry.fetch_bathy_transect((0.0, 0.0), (2.0, 2.0), n_points=150,
                                    max_points=150, base_url='http://localhost:5000/v1')
    assert sleeps == []


@pytest.mark.requires_network
def test_live_opentopodata_point():
    try:
        depth = bathymetry.fetch_bathy((43.2, 7.5))
    except DataFetchError as exc:
        pytest.skip(f"OpenTopoData unreachable: {exc.message}")
    # Ligurian Sea abyssal plain — a few thousand metres deep.
    assert 1000.0 < depth < 4000.0


def test_the_rate_limiter_serializes_concurrent_callers(monkeypatch):
    """Unguarded, every thread read the same stale timestamp and fired at once:
    eight calls at a 0.2 s interval left 0.2 ms between them."""
    from uacpy.data import bathymetry
    monkeypatch.setattr(bathymetry, 'OPENTOPODATA_MIN_INTERVAL', 0.05)
    monkeypatch.setattr(bathymetry, '_last_request_monotonic', 0.0)
    stamps, guard = [], threading.Lock()

    def worker():
        bathymetry._rate_limit()
        with guard:
            stamps.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stamps.sort()
    gaps = np.diff(stamps)
    assert gaps.min() >= 0.045, f"calls {gaps.min() * 1e3:.1f} ms apart"


class TestBathyTransectNPointsForms:
    """``n_points`` has exactly the documented forms — an integer >= 2,
    ``'auto'``, or ``None`` for the default — and any other string raises a
    typed error naming them, before any fetch happens."""

    def test_a_non_auto_string_raises_naming_the_valid_forms(self):
        with pytest.raises(ConfigurationError,
                           match=r"n_points='lots' is not a sample count"):
            bathy_transect_sampling((0.0, 0.0), (1.0, 0.0), n_points='lots')

    def test_fetch_bathy_transect_raises_the_same_error_before_fetching(self):
        with pytest.raises(ConfigurationError, match=r"'auto'"):
            fetch_bathy_transect((0.0, 0.0), (1.0, 0.0), n_points='lots')

    def test_none_is_the_unset_count(self):
        assert bathy_transect_sampling(
            (0.0, 0.0), (1.0, 0.0), n_points=None)['n_points'] == 50

    def test_integer_and_auto_forms_resolve_the_sampling(self):
        assert bathy_transect_sampling(
            (0.0, 0.0), (1.0, 0.0), n_points=5)['n_points'] == 5
        assert bathy_transect_sampling(
            (0.0, 0.0), (1.0, 0.0), n_points='auto')['n_points'] >= 2


@pytest.mark.parametrize('bad', [2.5, 'x'], ids=['non-integral', 'non-numeric'])
def test_a_bad_sample_count_raises_the_typed_configuration_error(bad):
    from uacpy.data.bathymetry import bathy_transect_sampling
    with pytest.raises(ConfigurationError, match='is not a sample count'):
        bathy_transect_sampling((45.0, -30.0), (46.0, -30.0), n_points=bad)


# ── radials: a fan of transects cut at the coast (land cell at (0, 0)) ───────

_OFF_THE_LAND = (0.0, 2.0)


@pytest.fixture
def gebco_cache(tmp_path, monkeypatch):
    pytest.importorskip('netCDF4')
    from uacpy.data import _cache
    from uacpy.tests._cache_builders import _write_gebco
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    _write_gebco(tmp_path, land_at=(0.0, 0.0))
    _cache.invalidate_grids()
    yield
    _cache.invalidate_grids()


def _radials(bearings=None, **kwargs):
    return uacpy.data.fetch_radials(
        _OFF_THE_LAND, bearings_deg=bearings,
        **{'range_max': 300e3, 'source': 'local', **kwargs})


def test_a_radial_runs_to_its_range_or_stops_short_of_the_coast(gebco_cache):
    (east, west), lengths = _radials([90.0, 270.0])
    shore = uacpy.data.transect_length(_OFF_THE_LAND, (0.0, 0.5))
    assert lengths[0] == pytest.approx(300e3)
    assert shore - 50.0 < lengths[1] < shore
    for end, length in zip((east, west), lengths):
        assert uacpy.data.transect_length(_OFF_THE_LAND, end) == (
            pytest.approx(length))


def test_a_radial_that_clips_the_corner_of_a_land_cell_is_cut(gebco_cache):
    # The ray crosses about 200 m of land behind the corner (0.5, 0.5).
    _ends, (length,) = _radials([288.42])
    assert length < 200e3


def test_every_radial_is_a_transect_the_bathymetry_fetcher_accepts(gebco_cache):
    ends, _lengths = _radials([90.0, 270.0, 288.42])
    for end in ends:
        for n in (2, 7, 50):
            uacpy.data.fetch_bathy_transect(_OFF_THE_LAND, end, n_points=n,
                                            source='local')


def test_a_fan_needs_water_deeper_than_its_least_depth(gebco_cache):
    _ends, (length,) = _radials([90.0], depth_min=1000.0)
    assert length == pytest.approx(300e3)
    with pytest.raises(DataFetchError, match='1500 m deep'):
        _radials([90.0], depth_min=2000.0)
    with pytest.raises(DataFetchError, match='land'):
        uacpy.data.fetch_radials((0.0, 0.0), bearings_deg=[0.0],
                                 range_max=1e3, source='local')


def test_a_live_fan_asks_each_cell_once(monkeypatch):
    asked = []

    def elevations(coords, **kwargs):
        asked.extend(coords)
        return np.full(len(coords), -80.0)

    monkeypatch.setattr(bathymetry, '_fetch_elevations', elevations)
    ends, _lengths = uacpy.data.fetch_radials(
        (56.9, -6.3), bearings_deg=np.arange(0.0, 360.0, 10.0),
        range_max=6000.0)
    assert len(ends) == 36
    assert len(set(asked)) == len(asked) < 1200


@pytest.mark.parametrize('bad, code', [
    ({'range_max': 0.0}, 'value.not_positive'),
    ({'source': 'gmrt'}, 'choice.unknown'),
    ({'bearings': []}, 'value.empty')])
def test_a_fan_refuses_a_bad_range_or_source(gebco_cache, bad, code):
    with pytest.raises(ConfigurationError) as excinfo:
        _radials(**{'bearings': [0.0], **bad})
    assert excinfo.value.code == code
