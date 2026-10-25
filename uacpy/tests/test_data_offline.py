"""Tests for the offline local-cache backend (uacpy.data._cache + readers).

Builds a synthetic ``$UACPY_DATA_CACHE`` (tiny GEBCO/WOA23 NetCDF + sediment
CSVs) so the GEBCO/WOA23/DECK41 readers (``source='local'``) and a cache-first
``fetch_environment`` (gebco/woa23 + ``bottom_sources='grainsize'``) run from the
cache with no network. Skipped where netCDF4 is unavailable (the grids need it).
"""

import datetime as _dt
import importlib
import os
import pickle
import re
import warnings

import numpy as np
import pytest

from uacpy.data import _cache

netCDF4 = pytest.importorskip('netCDF4')

import uacpy.data as data
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data import (
    crust1_local, emodnet_local, gebco_local, pelagic,
    sediment_db, sound_speed, woa23_local,
)
from uacpy.tests._cache_builders import (
    _FILL, _write_crust1, _write_gebco, _write_globsed, _write_sediment,
    _write_woa,
)
from uacpy.tests.conftest import recorded_warnings


@pytest.fixture(autouse=True)
def _no_live_dry_point_check(monkeypatch):
    """fetch_ssp / fetch_ts_profile / fetch_bottom first ask whether the
    point is dry, from the GEBCO grid or else OpenTopoData; these tests are
    about the fetchers behind that check, so it never reaches the network."""
    from uacpy.data import bathymetry, environment
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point',
                        lambda point, **kw: None)
    monkeypatch.setattr(environment, '_refuse_a_dry_point',
                        lambda point, **kw: None)


def _write_emodnet(cache):
    """One synthetic Folk-5 Sand polygon over the North Sea; skipped sans shapely.

    Deliberately *not* over the grain-size test point (30.5, -40.5) so 'auto'
    there exercises the EMODnet-miss → grain-size fallthrough.
    """
    try:
        import shapely
    except ImportError:                              # pragma: no cover
        return
    edir = cache / 'emodnet'; edir.mkdir(parents=True)
    poly = shapely.geometry.box(2.0, 54.0, 3.0, 56.0)       # lon0,lat0,lon1,lat1
    wkb = shapely.to_wkb(poly)
    np.savez_compressed(edir / emodnet_local.INDEX_FILE,
                        codes=np.asarray([2], dtype=np.int32),
                        wkb=np.frombuffer(wkb, dtype=np.uint8),
                        offsets=np.asarray([0, len(wkb)], dtype=np.int64))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A synthetic, fully-populated offline cache wired via $UACPY_DATA_CACHE."""
    root = tmp_path / 'data_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    # Module-level open-once caches are keyed by path; clear for isolation.
    _cache.invalidate_grids()
    woa23_local._DATASETS.clear()
    sediment_db._samples.memo.clear()
    emodnet_local._index.memo.clear()
    _write_gebco(root, land_at=(0.0, 0.0))
    _write_woa(root, periods=('00', '03'))
    _write_sediment(root)
    _write_emodnet(root)
    return root


@pytest.fixture
def seismic_cache(tmp_path, monkeypatch):
    """Cache with the GlobSed + CRUST1.0 layered-bottom stack (and GEBCO/WOA).

    Kept separate from ``cache`` so the bulky GlobSed grid / CRUST1.0 columns are
    built only for the one capstone test that needs the layered seabed, not on
    every offline test.
    """
    root = tmp_path / 'seismic_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    woa23_local._DATASETS.clear()
    crust1_local._model.memo.clear()
    _cache.invalidate_grids()
    _write_gebco(root)
    _write_woa(root, periods=('00', '03'))
    _write_globsed(root)
    _write_crust1(root)
    return root


# ── cache resolver ──────────────────────────────────────────────────────────

def test_cache_root_honors_env(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'x'))
    assert _cache.cache_root() == tmp_path / 'x'


@pytest.mark.parametrize('call', [
    lambda: _cache.dataset_root('woa'),
    lambda: _cache.require('woa'),
    lambda: _cache.is_installed('woa'),
    lambda: _cache.prepare_download('woa', 'x', cache_dir='.'),
])
def test_an_unknown_dataset_name_is_a_configuration_error(call):
    with pytest.raises(ConfigurationError, match="unknown dataset 'woa'") as info:
        call()
    assert 'woa23' in info.value.remediation
    assert _cache.dataset_root('woa23').name == 'woa23'


def test_the_bathy_grid_counts_are_whole_numbers_of_at_least_two(cache):
    with pytest.raises(ConfigurationError, match='n_lat=2.5'):
        data.fetch_bathy_grid((45, 46), (-7, -6), n_lat=2.5, n_lon=3,
                              source='local')
    with pytest.raises(ConfigurationError, match='n_lon must be >= 2'):
        data.fetch_bathy_grid((45, 46), (-7, -6), n_lat=2, n_lon=1,
                              source='local')
    grid = data.fetch_bathy_grid((45, 46), (-7, -6), n_lat=2, n_lon=2,
                                 source='local')
    assert grid.lats.size == grid.lons.size == 2
    assert grid.provenance.source.id == 'gebco'


def test_require_missing_names_install_flag(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    with pytest.raises(ConfigurationError, match='install.sh --data gebco'):
        _cache.require('gebco')


@pytest.mark.parametrize('name, downloader', [
    ('emodnet', 'uacpy.data.download_emodnet_db()'), ('gebco', None)])
def test_a_cache_miss_names_the_python_downloader_where_one_exists(
        tmp_path, monkeypatch, name, downloader):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    with pytest.raises(ConfigurationError,
                       match=f'Offline {name} data not found') as excinfo:
        _cache.require(name)
    remediation = excinfo.value.remediation
    assert f'install.sh --data {name}` from the uacpy repository root' \
        in remediation
    if downloader is None:
        assert 'download_' not in remediation
    else:
        assert f'or call {downloader} in Python' in remediation


def test_every_named_downloader_is_a_public_function():
    import importlib
    named = {name: ds.downloader for name, ds in _cache.DATASETS.items()
             if ds.downloader is not None}
    assert set(_cache.DATASETS) - set(named) == {'gebco', 'woa23'}
    for name, call in named.items():
        module, _, function = call.removesuffix('()').rpartition('.')
        assert callable(getattr(importlib.import_module(module), function)), name


# ── GEBCO local ─────────────────────────────────────────────────────────────

def test_gebco_point_depth_and_land(cache):
    assert gebco_local.point_depth((10.0, 20.0)) == 1500.0
    with pytest.raises(DataFetchError, match='land'):
        gebco_local.point_depth((0.0, 0.0))


def test_gebco_region_grid_latitudes_ascend_for_descending_range(cache):
    ref_lats, _ref_lons, ref_depth = gebco_local.region_grid((-3, 3), (-3, 3), 7, 7)
    lats, lons, depth = gebco_local.region_grid((3, -3), (-3, 3), 7, 7)
    assert np.all(np.diff(lats) > 0)
    np.testing.assert_array_equal(lats, ref_lats)
    np.testing.assert_array_equal(depth, ref_depth)


def test_gebco_region_grid_marks_land_nan(cache):
    lats, lons, depth = gebco_local.region_grid((-3, 3), (-3, 3), 7, 7)
    assert depth.shape == (7, 7)
    assert np.isnan(depth).sum() == 1            # the single land cell
    assert np.nanmin(depth) == 1500.0


def test_gebco_masked_cell_raises(tmp_path, monkeypatch):
    # A _FillValue/masked cell must raise DataFetchError, not coerce a fill
    # sentinel into a depth. GEBCO_2025 itself declares no _FillValue (int16
    # elevation, every cell valued), so this guards the shared NetcdfGrid.cell
    # path that the fill-bearing sibling grids (WOA23, GLODAP) depend on, and a
    # future GEBCO release that starts masking. The sentinel value is arbitrary.
    root = tmp_path / 'masked_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    gdir = root / 'gebco'; gdir.mkdir(parents=True)
    lat = np.arange(-90, 91, 1.0)
    lon = np.arange(-180, 180, 1.0)
    elev = np.full((lat.size, lon.size), -1500.0)
    ds = netCDF4.Dataset(gdir / 'GEBCO_2025.nc', 'w')
    ds.createDimension('lat', lat.size); ds.createDimension('lon', lon.size)
    ds.createVariable('lat', 'f8', ('lat',))[:] = lat
    ds.createVariable('lon', 'f8', ('lon',))[:] = lon
    var = ds.createVariable('elevation', 'f4', ('lat', 'lon'),
                            fill_value=_FILL)
    var[:] = elev
    var[120, 220] = _FILL                         # masked cell at (30, 40)
    ds.close()
    with pytest.raises(DataFetchError, match='fill / masked'):
        gebco_local.point_depth((30.0, 40.0))


def test_gebco_missing_variable_raises_typed(tmp_path, monkeypatch):
    # A GEBCO file whose schema changed must surface as DataFetchError naming
    # the install flag, like every sibling grid — not a bare KeyError.
    root = tmp_path / 'schema_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    gdir = root / 'gebco'; gdir.mkdir(parents=True)
    ds = netCDF4.Dataset(gdir / 'GEBCO_2025.nc', 'w')
    ds.createDimension('lat', 3); ds.createDimension('lon', 3)
    ds.createVariable('lat', 'f8', ('lat',))[:] = [-1.0, 0.0, 1.0]
    ds.createVariable('lon', 'f8', ('lon',))[:] = [-1.0, 0.0, 1.0]
    ds.createVariable('bathymetry', 'f4', ('lat', 'lon'))[:] = -1500.0
    ds.close()
    with pytest.raises(DataFetchError, match='install.sh --data gebco'):
        gebco_local.point_depth((0.0, 0.0))


def test_gebco_region_across_the_antimeridian(cache):
    # An eastward range crossing 180° splits into a high-index and a low-index
    # column run. Reading min..max would pull the whole globe; the result must
    # equal the point-wise depths and each slab must stay narrow.
    grid = gebco_local._grid()
    widths = []
    raw = grid._elev

    class _Spy:
        def __getitem__(self, key):
            block = raw[key]
            widths.append(np.shape(block)[1])
            return block

    grid._elev = _Spy()
    try:
        lats, lons, depth = gebco_local.region_grid((-3, 3), (179, -179), 7, 7)
    finally:
        grid._elev = raw
    assert lons[0] == 179.0 and lons[-1] == pytest.approx(-179.0)
    expected = np.array([[gebco_local.point_depth((la, lo)) for lo in lons]
                         for la in lats])
    assert np.allclose(depth, expected)
    # Two runs, each a handful of columns — never the 360-column full width.
    assert len(widths) == 2 and max(widths) <= 10


def test_gebco_region_reads_only_requested_rows_and_cols(cache):
    # Regression: a coarse request over a wide box must read only the
    # requested rows/cols (orthogonal indexing), never the min..max bounding
    # slab — on the real 43 200 × 86 400 grid that slab is tens of GB for a
    # 50×50 global request. Values must still match the point-wise depths.
    grid = gebco_local._grid()
    shapes = []
    raw = grid._elev

    class _Spy:
        def __getitem__(self, key):
            block = raw[key]
            shapes.append(np.shape(block))
            return block

    grid._elev = _Spy()
    try:
        # Latitudes chosen so no waypoint hits the fixture's land cell (0, 0).
        lats, lons, depth = gebco_local.region_grid((-58, 62), (-150, 150), 7, 9)
    finally:
        grid._elev = raw
    # One contiguous column run; the block is exactly the 7 unique rows by the
    # 9 unique cols — not the 121 × 301 bounding slab of the 1° fixture.
    assert shapes == [(7, 9)]
    expected = np.array([[gebco_local.point_depth((la, lo)) for lo in lons]
                         for la in lats])
    assert np.allclose(depth, expected)


def test_bathymetry_sources_local(cache):
    assert data.fetch_bathy((12.0, 34.0), source='local') == 1500.0
    t = data.fetch_bathy_transect((1.0, 1.0), (2.0, 2.0), n_points=4, source='local')
    assert t.shape == (4, 2) and np.all(t[:, 1] == 1500.0)


def test_bathymetry_bad_source_raises():
    with pytest.raises(ConfigurationError, match='source'):
        data.fetch_bathy((1.0, 2.0), source='nope')


# ── the bathymetry fetchers take the fetch_environment chain spec ─────────


def _refuse_live_bathymetry(monkeypatch):
    """The live bathymetry backends answer with a failure, so a chain has
    to fall through them to the installed GEBCO grid."""
    from uacpy.data import emodnet_bathy_live, gmrt_live

    def refuse(*args, **kwargs):
        raise DataFetchError('live bathymetry refused in this test')

    for module in (gmrt_live, emodnet_bathy_live):
        monkeypatch.setattr(module, 'point_depth', refuse)
        monkeypatch.setattr(module, 'depths_along', refuse)


def test_fetch_bathy_auto_falls_through_to_the_installed_grid(cache,
                                                              monkeypatch):
    _refuse_live_bathymetry(monkeypatch)
    assert data.fetch_bathy((12.0, 34.0), source='auto') == 1500.0


def test_fetch_bathy_takes_a_sequence_of_sources(cache, monkeypatch):
    _refuse_live_bathymetry(monkeypatch)
    assert data.fetch_bathy((12.0, 34.0), source=('gmrt', 'gebco')) == 1500.0


def test_fetch_bathy_transect_takes_a_sequence_of_sources(cache,
                                                         monkeypatch):
    _refuse_live_bathymetry(monkeypatch)
    chained = data.fetch_bathy_transect(
        (1.0, 1.0), (2.0, 2.0), n_points=4, source=['emodnet_dtm', 'gebco'])
    single = data.fetch_bathy_transect(
        (1.0, 1.0), (2.0, 2.0), n_points=4, source='local')
    np.testing.assert_array_equal(chained, single)


def test_a_bathymetry_chain_refuses_an_unknown_source_before_fetching():
    with pytest.raises(ConfigurationError,
                       match="fetch_bathy: unknown bathymetry source 'nope'"):
        data.fetch_bathy((1.0, 2.0), source=('gebco', 'nope'))
    with pytest.raises(ConfigurationError,
                       match="preset for the whole source= value"):
        data.fetch_bathy((1.0, 2.0), source=('auto', 'gebco'))


_MIRROR = 'http://127.0.0.1:9/mirror'


@pytest.mark.parametrize('call, notices', [
    (lambda: data.fetch_bathy((12.0, 34.0), base_url=_MIRROR),
     [f"fetch_bathy: base_url={_MIRROR!r} was not used: the installed GEBCO "
      f"grid answered, so no live service was contacted."]),
    (lambda: data.fetch_bathy((12.0, 34.0), dataset='srtm90m'),
     ["fetch_bathy: dataset='srtm90m' was not used: only the OpenTopoData "
      "fallback reads it, and the installed GEBCO grid answered."]),
    (lambda: data.fetch_bathy((12.0, 34.0), dataset='gebco2020'), []),
    (lambda: data.fetch_bathy((12.0, 34.0)), []),
    (lambda: data.fetch_bathy_transect((1.0, 1.0), (2.0, 2.0), n_points=4,
                                       base_url=_MIRROR),
     [f"fetch_bathy_transect: base_url={_MIRROR!r} was not used: the "
      f"installed GEBCO grid answered, so no live service was contacted."]),
    (lambda: data.fetch_bathy_grid((45, 46), (-7, -6), n_lat=2, n_lon=2,
                                   base_url=_MIRROR),
     [f"fetch_bathy_grid: base_url={_MIRROR!r} was not used: the installed "
      f"GEBCO grid answered, so no live service was contacted."]),
    (lambda: sound_speed.fetch_ssp((30.5, -40.5), base_url=_MIRROR),
     [f"fetch_ssp: base_url={_MIRROR!r} was not used: the installed WOA23 "
      f"grids answered, so no THREDDS server was contacted."]),
    (lambda: sound_speed.fetch_ssp((30.5, -40.5)), []),
    (lambda: sound_speed.fetch_ssp_transect(
        (30.5, -40.5), (31.5, -39.5), n_points=2, base_url=_MIRROR),
     [f"fetch_ssp_transect: base_url={_MIRROR!r} was not used: the "
      f"installed WOA23 grids answered, so no THREDDS server was "
      f"contacted."]),
    (lambda: sound_speed.fetch_ts_profile((30.5, -40.5), base_url=_MIRROR),
     [f"fetch_ts_profile: base_url={_MIRROR!r} was not used: the installed "
      f"WOA23 grids answered, so no THREDDS server was contacted."]),
    (lambda: sound_speed.fetch_ts_profile((30.5, -40.5)), []),
], ids=['bathy-base_url', 'bathy-dataset', 'bathy-default-dataset',
        'bathy-unset', 'bathy-transect', 'bathy-grid', 'ssp', 'ssp-unset',
        'ssp-transect', 'ts-profile', 'ts-profile-unset'])
def test_a_live_service_setting_is_announced_when_the_installed_grid_answers(
        cache, call, notices):
    """The address (and OpenTopoData dataset) of the live twin is not read
    when the installed grid answers: a set one says so, an unset one (or the
    default dataset) says nothing."""
    with recorded_warnings() as caught:
        call()
    assert [str(w.message) for w in caught
            if 'was not used' in str(w.message)] == notices


def test_a_bathymetry_base_url_the_live_service_reads_is_not_announced(
        tmp_path, monkeypatch):
    """With no installed grid the OpenTopoData fallback reads base_url, so
    nothing is announced."""
    from uacpy.data import bathymetry
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    _cache.invalidate_grids()
    seen = []
    monkeypatch.setattr(bathymetry, '_fetch_depths',
                        lambda points, **kw: seen.append(kw['base_url'])
                        or [1500.0])
    with recorded_warnings() as caught:
        assert data.fetch_bathy((12.0, 34.0), base_url=_MIRROR) == 1500.0
    assert seen == [_MIRROR]
    assert not [w for w in caught if 'was not used' in str(w.message)]


def test_an_emodnet_wfs_setting_is_announced_when_the_polygons_answer(cache):
    pytest.importorskip('shapely')
    with recorded_warnings() as caught:
        data.fetch_emodnet_substrate((55.0, 2.5), base_url=_MIRROR,
                                     layer='x:y')
        data.fetch_emodnet_substrate((55.0, 2.5))
    why = "the installed polygons answered, so no WFS was asked."
    assert sorted(str(w.message) for w in caught
                  if 'was not used' in str(w.message)) == [
        f"fetch_emodnet_substrate: base_url={_MIRROR!r} was not used: {why}",
        f"fetch_emodnet_substrate: layer='x:y' was not used: {why}"]


def test_fetch_bathy_grid_takes_one_source_only():
    with pytest.raises(ConfigurationError,
                       match='bathymetry source must be one of'):
        data.fetch_bathy_grid((0.0, 1.0), (0.0, 1.0), source='auto')


# ── WOA23 local ─────────────────────────────────────────────────────────────

def test_woa_local_ssp(cache):
    prof = sound_speed.fetch_ssp((30.5, -40.5), source='local')
    assert prof.depths.tolist() == [0.0, 50.0, 100.0, 500.0, 1000.0]
    assert np.all((1450 < prof.sound_speed[:, 0])
                  & (prof.sound_speed[:, 0] < 1560))


# ── the sound-speed fetchers take the fetch_environment chain spec ────────


def _same_profile(a, b):
    np.testing.assert_array_equal(a.depths, b.depths)
    np.testing.assert_array_equal(a.sound_speed, b.sound_speed)
    assert [s.source.id for s in a.data_sources] == \
        [s.source.id for s in b.data_sources]


def test_fetch_ssp_auto_without_a_date_answers_from_woa23(cache):
    """Argo and Copernicus need a date, so without one ``'auto'`` falls
    through them to WOA23, cache first."""
    _same_profile(sound_speed.fetch_ssp((30.5, -40.5), source='auto'),
                  sound_speed.fetch_ssp((30.5, -40.5), source='local'))


def test_fetch_ssp_takes_a_sequence_of_sources(cache, monkeypatch):
    """The WOA-only knobs (``month``, ``decade``) reach WOA23 inside a
    chain as they do on its own."""
    _same_profile(
        sound_speed.fetch_ssp((30.5, -40.5), month=3,
                              source=['argo', 'woa23']),
        sound_speed.fetch_ssp((30.5, -40.5), month=3, source='woa23'))
    seen = []
    backend = sound_speed._fetch_ssp_backend

    def spy(point, **kwargs):
        seen.append(kwargs)
        return backend(point, **kwargs)

    monkeypatch.setattr(sound_speed, '_fetch_ssp_backend', spy)
    sound_speed.fetch_ssp((30.5, -40.5), month=3, decade='decav',
                          source=['argo', 'woa23'])
    assert [(kw['month'], kw['decade']) for kw in seen] == [(3, 'decav')]


def test_a_time_specific_ssp_source_alone_needs_a_date():
    with pytest.raises(ConfigurationError,
                       match=r"fetch_ssp: source='copernicus' requires date="):
        sound_speed.fetch_ssp((30.5, -40.5), source='copernicus')


def test_an_ssp_chain_refuses_an_unknown_source_before_fetching():
    with pytest.raises(ConfigurationError,
                       match="fetch_ssp: unknown ssp source 'nope'"):
        sound_speed.fetch_ssp((30.5, -40.5), source=('woa23', 'nope'))
    with pytest.raises(ConfigurationError,
                       match="preset for the whole source= value"):
        sound_speed.fetch_ssp((30.5, -40.5), source=('local', 'woa23'))


def test_fetch_ssp_transect_passes_over_a_source_with_no_transect(cache):
    chained = sound_speed.fetch_ssp_transect(
        (30.5, -40.5), (31.5, -39.5), n_points=2, source=('argo', 'woa23'))
    single = sound_speed.fetch_ssp_transect(
        (30.5, -40.5), (31.5, -39.5), n_points=2, source='local')
    np.testing.assert_array_equal(chained.sound_speed, single.sound_speed)
    with pytest.raises(ConfigurationError,
                       match="fetch_ssp_transect: source='argo' has no transect"):
        sound_speed.fetch_ssp_transect((30.5, -40.5), (31.5, -39.5),
                                       n_points=2, source='argo',
                                       date='2024-06-01')


def test_the_transect_samplings_are_exported():
    from uacpy.data import bathymetry
    assert data.ssp_transect_sampling is sound_speed.ssp_transect_sampling
    assert data.bathy_transect_sampling is bathymetry.bathy_transect_sampling
    assert {'ssp_transect_sampling', 'bathy_transect_sampling'} <= set(data.__all__)


def test_woa_local_ts_column(cache):
    # The local column feeds the *same* UNESCO conversion as OPeNDAP; check the
    # raw T/S surface values come through untouched.
    ts = sound_speed.fetch_ts_profile((30.5, -40.5), source='local')
    z, t, s = ts.depths, ts.temperature, ts.salinity
    assert t[0] == 18.0 and s[0] == 36.0 and z[0] == 0.0
    assert ts.temperature_kind == 'in_situ'
    assert ts.provenance.source.id == 'woa23'
    assert ts.provenance.data_point is not None


def test_woa_local_reads_fill_through_the_mask(tmp_path, monkeypatch):
    # The reader must resolve _FillValue via the netCDF mask, not rely on the
    # fill being numerically huge: a product filling with -999 would otherwise
    # enter the column as a real temperature.
    root = tmp_path / 'fill_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    woa23_local.close()
    wdir = root / 'woa23'; wdir.mkdir(parents=True)
    depth = np.array([0, 50, 100, 500, 1000.0])
    for var, vals in (('t00', [18, 16, 13, -999.0, -999.0]),
                      ('s00', [36, 36.1, 36.2, -999.0, -999.0])):
        ds = netCDF4.Dataset(wdir / f'woa23_decav_{var}_01.nc', 'w')
        for d, n in [('time', 1), ('depth', depth.size), ('lat', 180),
                     ('lon', 360)]:
            ds.createDimension(d, n)
        ds.createVariable('depth', 'f4', ('depth',))[:] = depth
        name = 't_an' if var[0] == 't' else 's_an'
        v = ds.createVariable(name, 'f4', ('time', 'depth', 'lat', 'lon'),
                              fill_value=-999.0)
        v[:] = np.ma.masked_equal(np.full((1, depth.size, 180, 360), -999.0),
                                  -999.0)
        v[0, :, 120, 139] = np.ma.masked_equal(np.asarray(vals), -999.0)
        ds.close()
    ts = sound_speed.fetch_ts_profile((30.5, -40.5), source='local')
    z, t, s = ts.depths, ts.temperature, ts.salinity
    assert z.tolist() == [0.0, 50.0, 100.0]        # truncated at the fill
    assert t.min() > 0.0 and s.min() > 0.0         # no -999 admitted as data


def test_woa_close_releases_the_handles(cache):
    sound_speed.fetch_ssp((30.5, -40.5), source='local')
    assert woa23_local._DATASETS                   # opened once, kept open
    woa23_local.close()
    assert woa23_local._DATASETS == {}
    # The next read reopens transparently.
    assert sound_speed.fetch_ssp((30.5, -40.5), source='local').depths[0] == 0.0


# ── sediment local ──────────────────────────────────────────────────────────

def test_sediment_sample_and_bottom(cache):
    s = sediment_db.fetch_sediment_sample((30.51, -40.51))
    assert s.grain_size_phi == 3.0 and s.distance_km < 5.0
    assert s.sample_point == s.provenance.data_point          # (lat, lon)
    assert s.sample_point[0] == pytest.approx(30.51, abs=0.05)
    bp = sediment_db.fetch_bottom_grainsize((30.51, -40.51))
    assert bp.acoustic_type == 'half-space' and bp.grain_size_phi == 3.0


def test_sediment_deck41_lithology_path(cache):
    # Also the far side of the grain-size preference: this point sits 1.37 km
    # from the DECK41 'Sand' record and 138.74 km from the nearest grain-size
    # sample, both inside the 250 km default reach. The class next door wins —
    # preferring the measurement whatever the separation would answer from a
    # different sediment province 101x farther away.
    bp = sediment_db.fetch_bottom_grainsize((44.01, 8.01))
    assert bp.grain_size_phi == 1.5            # 'Sand' → ϕ 1.5


def test_a_hand_placed_deck41_that_is_not_utf8_lets_the_chain_fall_through(
        cache):
    """A latin-1 ``deck41.csv`` is a typed refusal of the grain-size source,
    so a chain reaches its next source rather than aborting."""
    (cache / 'sediment' / 'deck41.csv').write_bytes(
        b'latitude,longitude,lithology\n44.0,8.0,sand \xe9pais\n')
    with pytest.raises(DataFetchError, match='not UTF-8'):
        sediment_db.fetch_bottom_grainsize((44.01, 8.01))
    bp = data.fetch_bottom((44.01, 8.01), source=['grainsize', 'pelagic'],
                           depth=100.0)
    assert bp.data_sources[0].source.id == 'pelagic'


def _normalized_g00127(tmp_path, monkeypatch, samples, classes):
    """``{latitude: mean_phi}`` of ``download_sediment_db`` run on a G00127-
    style tarball built from ``samples`` ``(mggid, cruise, sample, device,
    lat, lon)`` and ``classes`` ``(mggid, cruise, sample, device, interval,
    replicate, lower_phi, upper_phi, weight_percent)``, the download stubbed."""
    import csv
    import io
    import tarfile

    sample = "mggid\tcruise\tsample\tdevice_code\tlat\tlon\n" + "".join(
        "\t".join(map(str, row)) + "\n" for row in samples)
    phi = ("mggid\tcruise\tsample\tdevice_code\tsubcore\tinterval\treplicate"
           "\tlower_phi_limit\tupper_phi_limit\tweight_percent\n") + "".join(
        "\t".join(map(str, row[:4] + (0,) + row[4:])) + "\n" for row in classes)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name, text in [('g00127sample.txt', sample), ('g00127phi.txt', phi)]:
            blob = text.encode()
            info = tarfile.TarInfo(name); info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))
    monkeypatch.setattr(sediment_db, 'http_get', lambda url, **kw: buf.getvalue())
    out = sediment_db.download_sediment_db(cache_dir=str(tmp_path))
    with open(out, newline='') as fh:
        return {float(r['latitude']): float(r['mean_phi'])
                for r in csv.DictReader(fh)}


def test_download_sediment_db_writes_each_samples_surficial_graphic_mean(
        tmp_path, monkeypatch):
    """Folk & Ward's (ϕ16 + ϕ50 + ϕ84)/3 off the cumulative curve, linear
    between class limits, of the shallowest interval's first replicate.

    Hand values: A/C1 50 % in [1, 2] + 50 % in [3, 4] → ϕ16 1.32, ϕ50 2.0,
    ϕ84 3.68 → 7/3 (the weight-percent moment mean is 2.5; its deeper
    interval and second replicate, both elsewhere in ϕ, are not read).
    C/C1 50 % in [4, 5] + 50 % in the overlapping [4, 4.5]: the curve is 75 %
    at 4.5 ϕ → ϕ16 4.1067, ϕ50 4.3333, ϕ84 4.68 → 4.3733."""
    rows = _normalized_g00127(
        tmp_path, monkeypatch,
        samples=[('A', 'C1', '1', '100', 40.0, -60.0),
                 ('C', 'C1', '1', '300', 20.0, 30.0)],
        classes=[('A', 'C1', '1', '100', 1, 0, 1, 2, 50),
                 ('A', 'C1', '1', '100', 1, 0, 3, 4, 50),
                 ('A', 'C1', '1', '100', 2, 0, 9, 10, 100),
                 ('A', 'C1', '1', '100', 1, 1, 5, 6, 100),
                 ('C', 'C1', '1', '300', 0, 0, 4, 5, 50),
                 ('C', 'C1', '1', '300', 0, 0, 4, 4.5, 50)])
    assert rows[40.0] == pytest.approx(7.0 / 3.0, abs=1e-3)
    assert rows[20.0] == pytest.approx(13.12 / 3.0, abs=1e-3)


def test_download_sediment_db_keys_samples_by_cruise_and_device_too(
        tmp_path, monkeypatch):
    """One ``mggid`` and sample label on two cruises are two samples, each
    at its own position with its own distribution (the sample table's key)."""
    rows = _normalized_g00127(
        tmp_path, monkeypatch,
        samples=[('A', 'C1', '1', '100', 40.0, -60.0),
                 ('A', 'C2', '1', '101', 41.0, -61.0)],
        classes=[('A', 'C1', '1', '100', 0, 0, 1, 2, 50),
                 ('A', 'C1', '1', '100', 0, 0, 3, 4, 50),
                 ('A', 'C2', '1', '101', 0, 0, 7, 8, 100)])
    assert rows == pytest.approx({40.0: 7.0 / 3.0, 41.0: 7.5}, abs=1e-3)


def test_download_sediment_db_takes_the_25_50_75_mean_when_phi84_is_open(
        tmp_path, monkeypatch):
    """Hamilton & Bachman's fallback applies exactly when ϕ84 lies in the
    open-ended fine class ([4, 99] ϕ, read over [4, 13]).

    Hand values, 60 % in [0, 1] and 25 % / 23 % in [2, 3]:
    15 % open → ϕ84 = 2.96 is measured: (16/60 + 50/60 + 2.96)/3 = 1.3533
    (the fallback would give 1.2833); 17 % open → ϕ84 = 4 + 9/17 lies in
    the open class: (25/60 + 50/60 + 2 + 15/23)/3 = 1.3007 (the 16/50/84
    mean would give 1.8765)."""
    rows = _normalized_g00127(
        tmp_path, monkeypatch,
        samples=[('B', 'C1', '2', '200', 11.0, 21.0),
                 ('B', 'C1', '1', '200', 10.0, 20.0)],
        classes=[('B', 'C1', '2', '200', 0, 0, 0, 1, 60),
                 ('B', 'C1', '2', '200', 0, 0, 2, 3, 25),
                 ('B', 'C1', '2', '200', 0, 0, 4, 99, 15),
                 ('B', 'C1', '1', '200', 0, 0, 0, 1, 60),
                 ('B', 'C1', '1', '200', 0, 0, 2, 3, 23),
                 ('B', 'C1', '1', '200', 0, 0, 4, 99, 17)])
    assert rows[11.0] == pytest.approx(4.06 / 3.0, abs=1e-3)
    assert rows[10.0] == pytest.approx(
        (25 / 60 + 50 / 60 + 2 + 15 / 23) / 3.0, abs=1e-3)


def test_sediment_too_far_raises(cache):
    with pytest.raises(DataFetchError, match='km away'):
        sediment_db.fetch_sediment_sample((-80.0, 150.0), max_distance_km=100)


def test_sediment_transect(cache):
    rdb = data.fetch_bottom_transect(
        (30.5, -40.5), (43.0, 7.0), source='grainsize', n_points=4)
    assert rdb.halfspace_sound_speed.shape == (4,)


# ── capstone from the cache ───────────────────────────────────────────────────
# These pin cache-only sources (gebco/woa23 cache-first, bottom_sources='grainsize'
# /'crust1'), so every fetch resolves locally with no network call.

def test_fetch_environment_from_cache(cache):
    # Cache-first: gebco/woa23 resolve to their local twin, grainsize to the
    # installed sediment DB — no network, fully reproducible.
    env = data.fetch_environment((30.5, -40.5), bottom_sources='grainsize')
    assert env.depth == 1500.0
    assert env.ssp.n_depths >= 5
    assert env.bottom.columns[0].halfspace.grain_size_phi == 3.0
    assert [s.source.id for s in env.data_sources] == ['gebco', 'woa23', 'grainsize']


def test_fetch_environment_cache_preset(cache):
    # *_sources='local' resolves every axis from local data only (no network):
    # bathy→GEBCO-local, ssp→WOA23-local, bottom→cache chain (EMODnet local miss
    # here → grain-size DB).
    env = data.fetch_environment((30.5, -40.5), bathymetry_sources='local',
                                 ssp_sources='local', bottom_sources='local')
    assert env.depth == 1500.0
    assert env.bottom.columns[0].halfspace.grain_size_phi == 3.0
    assert [s.source.id for s in env.data_sources] == ['gebco', 'woa23', 'grainsize']


def test_cache_preset_never_hits_network(tmp_path, monkeypatch):
    # 'local' must never reach the network. With an empty cache and literal
    # bathy/ssp, the bottom 'local' chain falls through every cached source to
    # the pelagic last resort, which classifies off the *supplied* bathymetry
    # instead of looking up its own — so the environment builds with no fetch.
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    _cache.invalidate_grids()
    from uacpy.data import bathymetry
    monkeypatch.setattr(bathymetry, '_fetch_depths', lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("ssp_sources/bottom_sources='local' hit the live API")))
    env = data.fetch_environment((30.5, -40.5), bathymetry=3000.0, ssp=1500.0,
                                 bottom_sources='local')
    assert [s.source.id for s in env.data_sources] == ['pelagic']
    # 3000 m is above the CCD at this latitude → calcareous ooze (ϕ 7.5), and
    # ϕ 7.5 goes through the Hamilton & Bachman (T) density regression,
    # (2.374 − 0.175·7.5 + 0.008·7.5²)/1.026 × 1.027 = 1.5130 g/cm³, the ratio
    # carried back to the package's one water density. (The table this
    # replaced interpolated its 7.13 and 8.80 rows to 1.4831; the fit runs
    # above its own class means over 5.4–7.2 ϕ, by up to 0.071 g/cm³.)
    assert env.bottom.columns[0].halfspace.density == pytest.approx(1.513, abs=1e-3)


def test_pelagic_without_a_supplied_depth_needs_the_cache(tmp_path,
                                                          monkeypatch):
    # The depth lookup is only skipped when the caller supplies one. Called
    # directly with cache_only and no depth=, pelagic must still fail fast on
    # the missing GEBCO cache rather than falling back to the live API.
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    _cache.invalidate_grids()
    from uacpy.data import bathymetry
    monkeypatch.setattr(bathymetry, '_fetch_depths', lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("cache_only pelagic hit the live API")))
    with pytest.raises(ConfigurationError, match='install.sh --data'):
        pelagic.fetch_bottom_pelagic((30.5, -40.5), cache_only=True)


def test_pelagic_cites_gebco_only_when_it_fetched_the_depth(cache):
    given = pelagic.fetch_bottom_pelagic((10.0, 20.0), depth=4000.0)
    fetched = pelagic.fetch_bottom_pelagic((10.0, 20.0), cache_only=True)
    assert [p.source.id for p in given.data_sources] == ['pelagic']
    assert [p.source.id for p in fetched.data_sources] == ['pelagic', 'gebco']
    # The GEBCO record is the one a fetched bathymetry carries: the
    # installed grid's vintage and the centre of the cell read.
    gebco = fetched.data_sources[1]
    expected = data.fetch_environment((10.0, 20.0),
                                      bathymetry_sources='local',
                                      ssp=1500.0).bathymetry.data_sources[0]
    assert (gebco.data_date, gebco.data_point, gebco.point_kind) == (
        expected.data_date, expected.data_point, expected.point_kind)
    assert gebco.data_date is not None and gebco.point_kind == 'cell'


def test_a_direct_crust1_fetch_cites_crust1_and_globsed(seismic_cache):
    point = crust1_local.fetch_bottom_crust1((30.5, -40.5))
    transect = crust1_local.fetch_bottom_crust1_transect(
        (30.5, -40.5), (30.5, -39.5), n_points=2)
    assert [p.source.id for p in point.data_sources] == ['crust1', 'globsed']
    # A transect keeps each column's pair, at its range.
    assert [(p.source.id, p.range) for p in transect.data_sources] == [
        (s, r) for r in transect.ranges for s in ('crust1', 'globsed')]
    bare = crust1_local.fetch_bottom_crust1((30.5, -40.5), use_globsed=False)
    assert [p.source.id for p in bare.data_sources] == ['crust1']


def test_cache_preset_ssp_no_cache_raises(tmp_path, monkeypatch):
    # ssp_sources='local' with no WOA23 cache fails fast (no OpenDAP fallback).
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    woa23_local._DATASETS.clear()
    with pytest.raises(ConfigurationError, match='install.sh --data woa23'):
        data.fetch_environment((30.5, -40.5), bathymetry=3000.0,
                               ssp_sources='local')


def test_fetch_environment_crust1_pulls_globsed(seismic_cache):
    # bottom_sources='crust1' rescales its column with GlobSed by default, so
    # both CRUST1.0 and GlobSed appear in the environment's provenance.
    env = data.fetch_environment((30.5, -40.5), bottom_sources='crust1')
    ids = [s.source.id for s in env.data_sources]
    assert ids == ['gebco', 'woa23', 'crust1', 'globsed']
    assert env.bottom.columns[0].total_thickness() == pytest.approx(500.0)


def _ice_reading(conc_at):
    """A stand-in for ``seaice_local._sea_ice_reading``: ``conc_at(point)``
    with the point's own ``'seaice'`` record (no cell read, so no offset)."""
    from uacpy.data import seaice_local
    return lambda pt, date, month, who: (
        conc_at(pt), seaice_local._provenance(tuple(float(v) for v in pt)),
        0.0)


def test_fetch_environment_sea_ice(cache, monkeypatch):
    # surface_sources='seaice' sets the surface from the climatological
    # concentration; an ice-covered point gets an elastic canopy + provenance.
    from uacpy.data import seaice_local
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: 0.85))
    env = data.fetch_environment((30.5, -40.5), date='2026-03-15',
                                 bottom_sources='grainsize',
                                 surface_sources='seaice')
    assert env.surface.acoustic_type == 'half-space'
    assert env.surface.shear_speed == 1800.0 and env.surface.is_elastic
    assert 'seaice' in [s.source.id for s in env.data_sources]


def test_fetch_environment_sea_ice_open_water(cache, monkeypatch):
    # Below the ice-edge → free surface untouched, no 'seaice' provenance.
    from uacpy.data import seaice_local
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: 0.0))
    env = data.fetch_environment((30.5, -40.5), date='2026-03-15',
                                 bottom_sources='grainsize',
                                 surface_sources='auto')
    assert env.surface.acoustic_type == 'vacuum'
    assert 'seaice' not in [s.source.id for s in env.data_sources]


def test_fetch_environment_sea_ice_requires_date(cache):
    with pytest.raises(ConfigurationError, match="surface_sources='seaice' needs date"):
        data.fetch_environment((30.5, -40.5), surface_sources='seaice')


def test_fetch_environment_sea_ice_transect_classifies_each_zone(monkeypatch):
    # Concentration keyed on latitude — 0.9 pack ice at/above 83°N, 0.0 open
    # water below — with literal bathymetry/SSP so only the surface fetches.
    # The waypoints at 85, 83.33, 81.67, 80°N each classify from their own
    # zone: canopy, canopy, open water, open water.
    from uacpy.data import seaice_local
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: 0.9 if pt[0] >= 83.0 else 0.0))
    env = data.fetch_environment((85.0, 0.0), transect_to=(80.0, 0.0),
                                 date='2026-03-15', bathymetry=3000.0,
                                 ssp=1500.0, surface_sources='seaice',
                                 surface_n_points=4)
    assert [bp.acoustic_type for bp in env.surface.nodes] == \
        ['half-space', 'half-space', 'vacuum', 'vacuum']
    assert env.surface.at(range=0.0).shear_speed == 1800.0
    assert {s.source.id for s in env.data_sources} == {'seaice'}
    assert [s.range for s in env.data_sources] == list(env.surface.ranges)


def test_fetch_environment_sea_ice_straddles_the_ice_edge_threshold(monkeypatch):
    # 15.1 % — just above the NSIDC 15 % ice-edge → elastic canopy with
    # 'seaice' provenance.
    from uacpy.data import seaice_local
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: 0.151))
    env = data.fetch_environment((30.5, -40.5), date='2026-03-15',
                                 bathymetry=3000.0, ssp=1500.0,
                                 surface_sources='seaice')
    assert env.surface.acoustic_type == 'half-space'
    assert 'seaice' in [s.source.id for s in env.data_sources]
    # 14.9 % — just below → the free surface stands, no 'seaice' provenance.
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: 0.149))
    env = data.fetch_environment((30.5, -40.5), date='2026-03-15',
                                 bathymetry=3000.0, ssp=1500.0,
                                 surface_sources='seaice')
    assert env.surface.acoustic_type == 'vacuum'
    assert 'seaice' not in [s.source.id for s in env.data_sources]


@pytest.mark.parametrize('threshold, conc, kind', [
    (0.5, 0.49, 'vacuum'), (0.5, 0.5, 'half-space'),
    (None, 0.2, 'half-space'), (None, 0.149, 'vacuum')])
def test_fetch_environment_takes_the_users_ice_threshold(
        monkeypatch, threshold, conc, kind):
    # surface_threshold= moves the switch both ways around the user's value;
    # unset, it is the 15 % ice edge.
    from uacpy.data import seaice_local
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: conc))
    env = data.fetch_environment((30.5, -40.5), date='2026-03-15',
                                 bathymetry=3000.0, ssp=1500.0,
                                 surface_sources='seaice',
                                 surface_threshold=threshold)
    assert env.surface.acoustic_type == kind


def test_the_ice_threshold_reaches_every_transect_waypoint(monkeypatch):
    # 0.9 north of 83°N, 0.4 south of it: the default edge makes all four
    # waypoints canopy; surface_threshold=0.5 keeps the northern two only.
    from uacpy.data import seaice_local
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: 0.9 if pt[0] >= 83.0 else 0.4))
    kinds = {}
    for threshold in (None, 0.5):
        env = data.fetch_environment(
            (85.0, 0.0), transect_to=(80.0, 0.0), date='2026-03-15',
            bathymetry=3000.0, ssp=1500.0, surface_sources='seaice',
            surface_n_points=4, surface_threshold=threshold)
        kinds[threshold] = [bp.acoustic_type for bp in env.surface.nodes]
    assert kinds[None] == ['half-space'] * 4
    assert kinds[0.5] == ['half-space', 'half-space', 'vacuum', 'vacuum']


def test_an_ice_threshold_with_no_surface_fetched_is_announced():
    from uacpy.core.exceptions import FallbackWarning
    with pytest.warns(FallbackWarning,
                      match='surface_threshold=0.3 was not used'):
        data.fetch_environment((30.5, -40.5), bathymetry=3000.0, ssp=1500.0,
                               bottom='sand', surface_threshold=0.3)


@pytest.mark.parametrize('bad', [15, -0.01, 1.01, float('nan'), True, '0.2'])
def test_an_ice_threshold_that_is_no_fraction_is_refused(bad):
    with pytest.raises(ConfigurationError, match='surface_threshold'):
        data.fetch_environment((30.5, -40.5), date='2026-03-15',
                               bathymetry=3000.0, ssp=1500.0,
                               surface_sources='seaice',
                               surface_threshold=bad)


def test_fetch_environment_sea_ice_canopy_full_property_set(monkeypatch):
    # A canopy point carries the complete ice canopy of core.constants —
    # elastic half-space, c_p 3500 m/s, c_s 1800 m/s, ρ 0.9 g/cm³,
    # α_p 0.4 dB/λ, α_s 1.0 dB/λ, roughness 0, no grain size.
    from uacpy.data import seaice_local
    monkeypatch.setattr(seaice_local, '_sea_ice_reading',
                        _ice_reading(lambda pt: 0.85))
    env = data.fetch_environment((30.5, -40.5), date='2026-03-15',
                                 bathymetry=3000.0, ssp=1500.0,
                                 surface_sources='seaice')
    s = env.surface
    assert s.acoustic_type == 'half-space'
    assert (s.sound_speed, s.shear_speed, s.density) == (3500.0, 1800.0, 0.9)
    assert (s.attenuation, s.shear_attenuation) == (0.4, 1.0)
    assert s.roughness == 0.0 and s.grain_size_phi is None


def test_offline_emodnet_local_bottom(cache):
    pytest.importorskip('shapely')
    bp = emodnet_local.fetch_bottom_emodnet_local((55.0, 2.5))     # inside the polygon
    assert bp.acoustic_type == 'half-space' and bp.grain_size_phi == 2.0
    assert [(p.source.id, p.requested_point) for p in bp.data_sources] == [
        ('emodnet', (55.0, 2.5))]
    with pytest.raises(DataFetchError, match=r'European seas \+ Caribbean only'):
        emodnet_local.fetch_emodnet_substrate_local((30.5, -40.5))    # outside it


def test_offline_emodnet_missing_names_flag(tmp_path, monkeypatch):
    pytest.importorskip('shapely')
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    emodnet_local._index.memo.clear()
    with pytest.raises(ConfigurationError, match='install.sh --data emodnet'):
        emodnet_local.fetch_bottom_emodnet_local((56.0, 3.0))


def test_every_backend_memo_is_registered_for_invalidation():
    # invalidate_grids() is the single "drop everything" entry point, so a
    # backend that memoises on its own must register that memo. Scan the layer
    # for module-level cache dicts and require a register_cache call alongside.
    import pathlib
    import uacpy.data
    root = pathlib.Path(uacpy.data.__file__).parent
    # Matches the shape every backend memo currently uses: a module-level
    # `_UPPER_NAME = {}` (optionally annotated `: dict`). A digit in the name or
    # a parameterised annotation would slip past — widen this if one appears.
    declares = re.compile(r'^_[A-Z_]+ *(?:: *dict *)?= *\{\}', re.M)
    missing = [p.name for p in sorted(root.glob('*.py'))
               if p.name != '_cache.py'
               and declares.search(p.read_text())
               and 'register_cache' not in p.read_text()]
    assert not missing, f"memo declared but never registered: {missing}"


def test_invalidate_grids_empties_every_registered_memo():
    # Hand-listed, so it pins the *behaviour* of the registered clears rather
    # than the roster; the scanner above is what fails when a new backend adds
    # a memo without registering it.
    from uacpy.data import (crust1_local, diesing_local, emodnet_local,
                            sediment_db, seaice_local, wind_local, woa23_local)
    memos = [_cache._GRIDS, crust1_local._model.memo, diesing_local._model.memo,
             emodnet_local._index.memo, sediment_db._samples.memo, seaice_local._model.memo,
             wind_local._CLIM, woa23_local._DATASETS]

    class _Handle:                     # WOA23 closes its handles before dropping
        closed = False

        def close(self):
            self.closed = True

    sentinel = _Handle()
    for m in memos:
        m['sentinel'] = sentinel
    _cache.invalidate_grids()
    assert all(not m for m in memos)
    assert sentinel.closed


class TestParseDateUsesUTC:
    """Every dataset the date feeds — WOA23, NSIDC, Copernicus — is indexed in
    UTC, and the **month** selects the climatology slice. Taking the local
    calendar date picked the wrong month either side of midnight UTC:
    ``2024-01-01T01:00+05:00`` is 2023-12-31 UTC (December, not January) and
    ``2024-06-30T22:00-06:00`` is 2024-07-01 UTC (July, not June)."""

    @pytest.mark.parametrize('value,expected', [
        (_dt.datetime(2024, 1, 1, 1, 0,
                      tzinfo=_dt.timezone(_dt.timedelta(hours=5))),
         _dt.date(2023, 12, 31)),
        (_dt.datetime(2024, 6, 30, 22, 0,
                      tzinfo=_dt.timezone(_dt.timedelta(hours=-6))),
         _dt.date(2024, 7, 1)),
    ])
    def test_tz_aware_datetime_resolves_in_utc(self, value, expected):
        from uacpy.core.geo import parse_date
        assert parse_date(value) == expected

    def test_tz_aware_iso_string_resolves_in_utc(self):
        from uacpy.core.geo import parse_date
        assert parse_date('2024-01-01T01:00:00+05:00') == _dt.date(2023, 12, 31)

    @pytest.mark.parametrize('value,expected', [
        ('2024-01-01', _dt.date(2024, 1, 1)),
        (_dt.date(2024, 1, 1), _dt.date(2024, 1, 1)),
        (_dt.datetime(2024, 1, 1, 1, 0), _dt.date(2024, 1, 1)),
    ])
    def test_naive_and_plain_dates_are_unchanged(self, value, expected):
        # The discriminating counterpart: a naive value has no offset to
        # apply and must not move.
        from uacpy.core.geo import parse_date
        assert parse_date(value) == expected


class TestPelagicIsDeepSeaOnly:
    """Both facies this model returns are open-ocean: the siliceous belt and
    the carbonate compensation depth. The latitude test fires first and
    returns unconditionally, so an 80 m shelf point at 60 deg came back as
    diatom ooze (phi 9.0, c 1494.9, rho 1.48) — identical to a 4800 m abyssal
    point — from a function whose own docstring says "deep-sea". It is the
    last fallback in the 'auto' chain and documented as never failing, so it
    returns a value and warns rather than refusing."""

    @pytest.mark.parametrize('lat,depth', [(60.0, 80.0), (30.0, 80.0),
                                           (-65.0, 120.0)])
    def test_shelf_depth_warns(self, lat, depth):
        from uacpy.data.pelagic import pelagic_lithology
        with pytest.warns(UserWarning, match='shelf break'):
            pelagic_lithology(depth, lat)

    @pytest.mark.parametrize('lat,depth,expected', [
        (60.0, 4800.0, 'diatom ooze'),
        (30.0, 5000.0, 'pelagic clay'),
        (30.0, 1000.0, 'calcareous ooze'),
    ])
    def test_deep_sea_is_unchanged_and_silent(self, lat, depth, expected):
        # The discriminating counterpart: the model's own domain must keep
        # working, unchanged and without noise.
        from uacpy.data.pelagic import pelagic_lithology
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert pelagic_lithology(depth, lat) == expected


class TestNpzReadsCloseTheirFile:
    """A failed read of the wind climatology closes its file: an ``np.load``
    without ``with`` keeps one descriptor per failed read (measured 1 -> 5
    over five attempts), and the DataFetchError it raises tells the user to
    delete and re-fetch, which invites the retry loop that exhausts them."""

    def test_a_failed_climatology_read_leaks_no_descriptors(self, tmp_path):
        from uacpy.data.wind_local import _Climatology

        bad = tmp_path / 'wind_bad.npz'
        np.savez(bad, lat=np.arange(3.0), lon=np.arange(3.0))  # no 'speed'

        def open_count():
            return len(os.listdir('/proc/self/fd'))

        for _ in range(3):                      # warm the import/stat caches
            with pytest.raises(_cache.UnreadableCacheError,
                               match='is present but unreadable'):
                _Climatology(bad)
        before = open_count()
        for _ in range(5):
            with pytest.raises(_cache.UnreadableCacheError,
                               match='is present but unreadable'):
                _Climatology(bad)
        assert open_count() == before


def _write_gebco_like(path, elevation):
    netCDF4 = pytest.importorskip('netCDF4')
    lat = np.linspace(-2.0, 2.0, 5)
    lon = np.linspace(-2.0, 2.0, 5)
    ds = netCDF4.Dataset(path, 'w')
    ds.createDimension('lat', lat.size)
    ds.createDimension('lon', lon.size)
    ds.createVariable('lat', 'f8', ('lat',))[:] = lat
    ds.createVariable('lon', 'f8', ('lon',))[:] = lon
    ds.createVariable('elevation', 'f4', ('lat', 'lon'))[:] = \
        np.full((5, 5), elevation)
    ds.close()


def test_grid_samples_the_newest_cached_gebco_and_warns_naming_it(
        tmp_path, monkeypatch):
    root = tmp_path / 'gebco'
    root.mkdir(parents=True)
    _write_gebco_like(root / 'GEBCO_2024.nc', -1000.0)
    _write_gebco_like(root / 'GEBCO_2025.nc', -2000.0)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    with recorded_warnings() as rec:
        depth = gebco_local.point_depth((0.0, 0.0))
    assert depth == 2000.0                       # the GEBCO_2025.nc value
    hits = [w for w in rec if '2 grids' in str(w.message)]
    assert len(hits) == 1
    assert 'GEBCO_2025.nc' in str(hits[0].message)


def test_a_non_release_file_is_neither_sampled_nor_cited_as_gebco(
        tmp_path, monkeypatch):
    root = tmp_path / 'gebco'
    root.mkdir(parents=True)
    _write_gebco_like(root / 'GEBCO_2025.nc', -2000.0)
    _write_gebco_like(root / 'my_bathy.nc', -10.0)        # sorts after 'G'
    _write_gebco_like(root / 'gebco_2023.nc', -500.0)     # lower case, older
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    with pytest.warns(UserWarning, match='my_bathy.nc .* not sampled'):
        assert gebco_local.point_depth((0.0, 0.0)) == 2000.0
        assert gebco_local.grid_name() == 'GEBCO_2025'
    (root / 'GEBCO_2025.nc').unlink()
    (root / 'gebco_2023.nc').unlink()
    with pytest.warns(UserWarning, match='my_bathy.nc'), \
            pytest.raises(ConfigurationError, match='not found'):
        gebco_local.grid_name()


def test_the_gebco_directory_is_listed_once_while_it_is_unchanged(
        tmp_path, monkeypatch):
    """A point read does not glob the cache directory again: it is listed
    once, and afresh when a file is added."""
    import os
    root = tmp_path / 'gebco'
    root.mkdir(parents=True)
    _write_gebco_like(root / 'GEBCO_2025.nc', -1500.0)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    _cache.invalidate_grids()
    listed = []
    real = gebco_local._listing
    monkeypatch.setattr(gebco_local, '_listing',
                        lambda path: listed.append(path) or real(path))
    for _ in range(3):
        assert gebco_local.point_depth((0.0, 0.0)) == 1500.0
    assert gebco_local.grid_name() == 'GEBCO_2025'
    assert len(listed) == 1
    _write_gebco_like(root / 'GEBCO_2026.nc', -1600.0)
    stamp = os.stat(root).st_mtime_ns + 1_000_000
    os.utime(root, ns=(stamp, stamp))     # a later mtime, whatever the clock
    assert gebco_local.grid_name() == 'GEBCO_2026'
    assert len(listed) == 2
    # A release removed within the mtime's resolution (the same mtime) is
    # still noticed: the newest listed file is gone, so the directory is
    # listed again.
    stamp = os.stat(root).st_mtime_ns
    (root / 'GEBCO_2026.nc').unlink()
    os.utime(root, ns=(stamp, stamp))
    assert gebco_local.grid_name() == 'GEBCO_2025'
    assert len(listed) == 3


def test_grid_with_a_single_cached_gebco_does_not_warn(tmp_path, monkeypatch):
    root = tmp_path / 'gebco'
    root.mkdir(parents=True)
    _write_gebco_like(root / 'GEBCO_2025.nc', -1500.0)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    with recorded_warnings() as rec:
        depth = gebco_local.point_depth((0.0, 0.0))
    assert depth == 1500.0
    assert not [w for w in rec if 'grids are cached' in str(w.message)]


def test_atomic_write_leaves_no_destination_on_an_interrupted_build(tmp_path):
    """Ctrl-C mid-write must leave neither the destination nor the staging
    file — the cache accepts any file that merely exists."""
    out = tmp_path / 'index.pkl'
    with pytest.raises(KeyboardInterrupt):
        with _cache.atomic_write(out) as part:
            part.write_bytes(b'half a pickle')
            raise KeyboardInterrupt
    assert not out.exists()
    assert not (tmp_path / 'index.pkl.part').exists()
    # The staging name is mkstemp's now, so naming one file cannot show the
    # directory is clean: nothing at all may survive the interrupt.
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_publishes_only_on_success(tmp_path):
    out = tmp_path / 'index.pkl'
    with _cache.atomic_write(out) as part:
        part.write_bytes(pickle.dumps({'codes': [2]}))
    assert pickle.loads(out.read_bytes()) == {'codes': [2]}
    assert not (tmp_path / 'index.pkl.part').exists()
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize('dataset, filename, module_name, reader_name', [
    ('emodnet', 'seabed_substrate.npz', 'emodnet_local', '_index'),
    ('seaice', 'seaice_climatology.npz', 'seaice_local', '_model'),
    ('crust1', 'crust1.bnds', 'crust1_local', '_model'),
])
def test_a_truncated_cache_file_raises_the_layers_typed_error(
        dataset, filename, module_name, reader_name, tmp_path, monkeypatch):
    """``require`` only tests that the path exists, so a file truncated by an
    interrupted install reaches the parser and fails with *its* exception —
    numpy's ``ValueError`` on a headerless npz, ``UnicodeDecodeError`` on the
    CRUST1 text — which the source-fallback chains do not catch."""
    pytest.importorskip('shapely')
    import importlib
    module = importlib.import_module(f'uacpy.data.{module_name}')
    root = tmp_path / 'data_cache'
    (root / dataset).mkdir(parents=True)
    (root / dataset / filename).write_bytes(b'\x80\x05\x95 truncated')
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    with pytest.raises(DataFetchError, match='present but unreadable'):
        getattr(module, reader_name)()
    _cache.invalidate_grids()


def test_a_corrupt_cache_lets_the_auto_bottom_chain_reach_its_terminus(
        tmp_path, monkeypatch):
    """``bottom_sources='auto'`` is documented never to fail: it ends at the
    pelagic model. An untyped error from a corrupt cache aborted the chain at
    its first source instead."""
    pytest.importorskip('shapely')
    from uacpy.data import environment as env_mod
    root = tmp_path / 'data_cache'
    (root / 'emodnet').mkdir(parents=True)
    (root / 'emodnet' / 'seabed_substrate.npz').write_bytes(b'PK\x03\x04 cut')
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    order, _ = env_mod._bottom_order('auto')
    assert order[0] == 'emodnet'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, source = env_mod._fetch_bottom(order, (54.0, 3.0), transect=False,
                                          cache_only=True, depth=40.0)
    assert source == 'pelagic'
    _cache.invalidate_grids()


@pytest.fixture
def regional_grid(tmp_path):
    """A 40-50 N, 10 W-0 grid: neither axis spans a full 360 deg."""
    netCDF4 = pytest.importorskip('netCDF4')
    from uacpy.data._netcdf import NetcdfGrid
    path = tmp_path / 'regional.nc'
    lat = np.arange(40.0, 50.1, 1.0)
    lon = np.arange(-10.0, 0.1, 1.0)
    ds = netCDF4.Dataset(path, 'w')
    ds.createDimension('lat', lat.size)
    ds.createDimension('lon', lon.size)
    ds.createVariable('lat', 'f8', ('lat',))[:] = lat
    ds.createVariable('lon', 'f8', ('lon',))[:] = lon
    ds.createVariable('z', 'f4', ('lat', 'lon'))[:] = np.zeros(
        (lat.size, lon.size))
    ds.close()
    grid = NetcdfGrid(path)
    yield grid
    grid.ds.close()


def test_a_regional_grid_warns_outside_its_coverage(regional_grid):
    with pytest.warns(UserWarning, match='outside this grid'):
        assert regional_grid.row(60.0) == 10
    with pytest.warns(UserWarning, match='outside this grid'):
        assert regional_grid.col(20.0) == 10


def test_a_regional_grid_is_silent_inside_its_coverage(regional_grid):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert regional_grid.row(45.0) == 5
        assert regional_grid.col(-5.0) == 5
        # Half a step past the outermost node is still that node's cell.
        assert regional_grid.row(50.4) == 10
        assert regional_grid.col(-10.4) == 0


class TestCorruptNetcdfCacheRaisesTheTypedError:
    """The source-fallback chains catch ``DataFetchError`` and
    ``ConfigurationError`` only, so a reader that lets netCDF4's bare
    ``OSError`` escape aborts the chain — and ``'auto'``, documented never to
    fail, never reaches its pelagic terminus. The five netCDF-backed readers
    open through ``_cache.cached_grid_at``/``reading`` like the pickle- and
    raster-backed ones, which covers the two largest and most
    download-interruptible files in the cache (GEBCO 7.5 GB, WOA23 1.5 GB).
    """

    def test_an_unreadable_grid_file_is_a_data_fetch_error(self, tmp_path):
        from uacpy.core.exceptions import DataFetchError
        from uacpy.data import _cache
        bad = tmp_path / 'broken.nc'
        bad.write_bytes(b'not a netcdf file at all')
        _cache.invalidate_grids()

        def factory(path):
            from uacpy.data._netcdf import open_netcdf
            return open_netcdf(path)

        with pytest.raises(DataFetchError, match='unreadable'):
            _cache.cached_grid_at(bad, factory, 'test-grid')
        _cache.invalidate_grids()


def test_an_uninstalled_quarter_degree_woa23_grid_names_the_live_route(
        cache):
    """``install.sh --data woa23`` fetches the 1° grids only, so "run the
    install" cannot answer a missing 0.25° file: the refusal says so and
    names the live read; a 0.25° file placed in the cache by hand is used."""
    with pytest.raises(ConfigurationError,
                       match='woa23_decav_t00_04.nc is not in') as info:
        sound_speed.fetch_ssp((30.5, -40.5), source='local',
                              resolution='0.25')
    assert 'installs the 1.00° grids only' in info.value.message
    assert "source='woa23'" in info.value.remediation
    placed = cache / 'woa23' / 'woa23_decav_t00_04.nc'
    placed.write_bytes(b'')
    assert woa23_local._field(0, 't', resolution='0.25',
                              decade='decav') == placed


def _netcdf4_whose_import(monkeypatch, fail):
    """Put a ``netCDF4`` in ``sys.modules`` whose ``from netCDF4 import
    Dataset`` calls ``fail()``: the import-time failure of a netCDF4 built
    against another numpy, which no cached file causes."""
    import sys
    import types
    fake = types.ModuleType('netCDF4')
    fake.__getattr__ = lambda name: fail()
    monkeypatch.setitem(sys.modules, 'netCDF4', fake)


def _abi_warning():
    warnings.warn("numpy.ndarray size changed, may indicate binary "
                  "incompatibility. Expected 16 from C header, got 96 from "
                  "PyObject", RuntimeWarning)


def _abi_error():
    raise ValueError("numpy.dtype size changed, may indicate binary "
                     "incompatibility")


def _no_live_twin(monkeypatch):
    from uacpy.data import bathymetry
    monkeypatch.setattr(bathymetry, '_fetch_depths', lambda *a, **k: (
        pytest.fail("the live GEBCO twin was asked")))
    monkeypatch.setattr(sound_speed, 'http_get', lambda *a, **k: (
        pytest.fail("the live WOA23 twin was asked")))


_CACHED_READS = [lambda: data.fetch_bathy((12.0, 34.0)),
                 lambda: sound_speed.fetch_ssp((30.5, -40.5))]


def test_an_escalated_warning_in_a_cache_read_leaves_as_raised(tmp_path):
    """A warning the caller's filter makes an exception is their request,
    not a damaged file: no "present but unreadable … Delete" diagnosis."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(RuntimeWarning, match='size changed'):
            with _cache.reading('gebco', tmp_path / 'GEBCO_2025.nc'):
                _abi_warning()


@pytest.mark.parametrize('read', _CACHED_READS, ids=['gebco', 'woa23'])
def test_an_escalated_netcdf4_import_warning_asks_no_live_twin(
        cache, monkeypatch, read):
    """Under ``simplefilter('error', RuntimeWarning)`` after numpy is
    imported, netCDF4's import warns about the numpy ABI; the cached file is
    good, so it is neither blamed nor skipped for the network."""
    _netcdf4_whose_import(monkeypatch, _abi_warning)
    _no_live_twin(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(RuntimeWarning, match='size changed'):
            read()


@pytest.mark.parametrize('read', _CACHED_READS, ids=['gebco', 'woa23'])
def test_a_netcdf4_that_fails_to_import_is_named_not_the_file(
        cache, monkeypatch, read):
    """A netCDF4 built against another numpy fails at import: the error
    names netCDF4 and its remedy, not the cached file, and no live twin is
    asked in its place."""
    _netcdf4_whose_import(monkeypatch, _abi_error)
    _no_live_twin(monkeypatch)
    with pytest.raises(DataFetchError,
                       match='netCDF4 is installed but failed') as info:
        read()
    assert not isinstance(info.value, _cache.UnreadableCacheError)
    assert 'netCDF4 is installed but failed to import' in str(info.value)
    assert 'Delete' not in str(info.value)


def test_the_per_layer_defaults_are_cache_first(cache, monkeypatch):
    """fetch_bathy / fetch_ssp default to the catalogue ids 'gebco' /
    'woa23', which read the installed grids before any network call — the
    same resolution fetch_environment makes."""
    from uacpy.data import bathymetry
    monkeypatch.setattr(bathymetry, '_fetch_depths', lambda *a, **k: (
        pytest.fail("the installed GEBCO grid was bypassed for the API")))
    monkeypatch.setattr(sound_speed, 'http_get', lambda *a, **k: (
        pytest.fail("the installed WOA23 grids were bypassed for THREDDS")))
    assert data.fetch_bathy((12.0, 34.0)) == 1500.0
    assert sound_speed.fetch_ssp((30.5, -40.5)).depths[0] == 0.0


#: What a cached twin can raise, and whether its live twin is asked next: an
#: absent or unreadable cache leaves the question open; a read answer ("no
#: coverage", "on land") does not, the live twin serving the same dataset.
_LOCAL_FAILURES = [
    (ConfigurationError('Offline data not found'), True),
    (_cache.UnreadableCacheError('present but unreadable'), True),
    (DataFetchError('reports land here'), False),
]
_LOCAL_FAILURE_IDS = ['absent', 'unreadable', 'answered']


@pytest.mark.parametrize('local_exc,asks_live', _LOCAL_FAILURES,
                         ids=_LOCAL_FAILURE_IDS)
def test_the_gebco_source_asks_the_api_only_on_a_cache_miss(
        monkeypatch, local_exc, asks_live):
    from uacpy.data import bathymetry
    asked = []

    def fake_backend(point, *, backend, **kw):
        asked.append(backend)
        if backend == 'local':
            raise local_exc
        return 1234.0

    monkeypatch.setattr(bathymetry, '_fetch_bathy_backend', fake_backend)
    if asks_live:
        assert bathymetry.fetch_bathy((1.0, 2.0)) == 1234.0
        assert asked == ['local', 'api']
    else:
        with pytest.raises(DataFetchError, match='reports land'):
            bathymetry.fetch_bathy((1.0, 2.0))
        assert asked == ['local']


@pytest.mark.parametrize('local_exc,asks_live', _LOCAL_FAILURES,
                         ids=_LOCAL_FAILURE_IDS)
def test_the_woa23_source_asks_thredds_only_on_a_cache_miss(
        monkeypatch, local_exc, asks_live):
    asked = []

    def fake_backend(point, *, backend, **kw):
        asked.append(backend)
        if backend == 'local':
            raise local_exc
        return 'live profile'

    monkeypatch.setattr(sound_speed, '_fetch_ssp_backend', fake_backend)
    if asks_live:
        assert sound_speed.fetch_ssp((1.0, 2.0)) == 'live profile'
        assert asked == ['local', 'opendap']
    else:
        with pytest.raises(DataFetchError, match='reports land'):
            sound_speed.fetch_ssp((1.0, 2.0))
        assert asked == ['local']


@pytest.mark.parametrize('local_exc,asks_live', _LOCAL_FAILURES,
                         ids=_LOCAL_FAILURE_IDS)
def test_fetch_environment_asks_a_sources_live_twin_only_on_a_cache_miss(
        local_exc, asks_live):
    """A read answer ends that source and the chain moves to the next one;
    a cache miss moves to the same source's live backend."""
    from uacpy.data import environment as env_mod
    asked = []

    def call(token):
        asked.append(token)
        if token[1] == 'local':
            raise local_exc
        return 'value'

    order = [('gebco', 'local'), ('gebco', 'api'), ('gmrt', 'gmrt')]
    result, token = env_mod._resolve_cached(call, order, axis='bathymetry')
    assert result == 'value'
    expected = ([('gebco', 'local'), ('gebco', 'api')] if asks_live
                else [('gebco', 'local'), ('gmrt', 'gmrt')])
    assert asked == expected


@pytest.mark.parametrize('local_exc,asks_live', _LOCAL_FAILURES,
                         ids=_LOCAL_FAILURE_IDS)
def test_a_bottom_providers_live_twin_is_asked_only_on_a_cache_miss(
        monkeypatch, local_exc, asks_live):
    import dataclasses
    from uacpy.data import environment as env_mod
    asked = []

    def resolve(cached):
        def fetch(*a, **kw):
            asked.append(cached)
            if cached:
                raise local_exc
            return 'live bottom'
        return fetch, fetch

    provider = dataclasses.replace(env_mod._BOTTOM_BY_ID['emodnet'],
                                   resolve=resolve)
    monkeypatch.setitem(env_mod._BOTTOM_BY_ID, 'emodnet', provider)
    monkeypatch.setitem(env_mod._BOTTOM_BY_ID, 'pelagic', dataclasses.replace(
        env_mod._BOTTOM_BY_ID['pelagic'],
        resolve=lambda cached: ((lambda *a, **k: 'pelagic bottom'),) * 2))
    bottom, name = env_mod._fetch_bottom(('emodnet', 'pelagic'), (1.0, 2.0),
                                         transect=False)
    if asks_live:
        assert (bottom, name, asked) == ('live bottom', 'emodnet',
                                         [True, False])
    else:
        assert (bottom, name, asked) == ('pelagic bottom', 'pelagic', [True])


def test_the_backend_tokens_are_not_public_source_names():
    with pytest.raises(ConfigurationError, match="bathymetry source"):
        data.fetch_bathy((1.0, 2.0), source='api')
    with pytest.raises(ConfigurationError,
                       match="fetch_ssp: unknown ssp source 'opendap'"):
        sound_speed.fetch_ssp((1.0, 2.0), source='opendap')


# ── dict results carry a DataProvenance, not a text label ──────────────────

def _dict_waves(monkeypatch):
    from uacpy.data import ww3_live
    from uacpy.data.sources import SOURCES, DataProvenance
    monkeypatch.setattr(ww3_live, '_hs_at', lambda point, **kw: (
        1.5, DataProvenance(source=SOURCES['ww3'],
                            requested_point=tuple(point))))
    record = data.fetch_waves((50.0, 0.0), date='2020-01-01', source='ww3')
    return vars(record), 'ww3'


def _dict_argo(monkeypatch):
    from uacpy.data import argo
    csv = (",".join(argo._COLUMNS) + "\n" + "," * (len(argo._COLUMNS) - 1)
           + "\n"
           "4900001,1,A,2024-06-04T00:00:00Z,30.1,-40.1,5,20,36,1,1,1,1,"
           "R,NaN,NaN,NaN,,,\n"
           "4900001,1,A,2024-06-04T00:00:00Z,30.1,-40.1,100,15,36.2,1,1,1,1,"
           "R,NaN,NaN,NaN,,,\n")
    monkeypatch.setattr(argo, 'http_get', lambda url, **kw: csv)
    profile = data.fetch_argo_profile((30.0, -40.0), date='2024-06-04')
    return vars(profile), 'argo'


def _dict_substrate(monkeypatch):
    import json
    from uacpy.data import seabed
    from uacpy.data._cache import UnreadableCacheError
    body = json.dumps({'features': [{'properties': {
        'folk_5cl': 2, 'folk_5cl_txt': '2. Sand'}}]})
    monkeypatch.setattr(seabed, 'http_get', lambda url, **kw: body)
    # The installed polygons unreadable, so the live WFS record is the one read.
    monkeypatch.setattr(
        emodnet_local, 'fetch_emodnet_substrate_local',
        lambda *a, **kw: (_ for _ in ()).throw(UnreadableCacheError('x')))
    return vars(data.fetch_emodnet_substrate((56.0, 3.0))), 'emodnet'


def _dict_seabed_local(monkeypatch):
    pytest.importorskip('shapely')
    return vars(data.fetch_emodnet_substrate((55.0, 2.5),
                                             source='local')), 'emodnet'


def _dict_sediment_sample(monkeypatch):
    return vars(data.fetch_sediment_sample((30.51, -40.51))), 'grainsize'


def _dict_lithology(monkeypatch):
    from uacpy.data import diesing_local
    # What the real lookup returns: the class and the centre of the cell read.
    monkeypatch.setattr(diesing_local, '_class_code',
                        lambda lat, lon: (1, (0.0, -150.0)))
    monkeypatch.setattr(diesing_local, '_model',
                        lambda: {'sx': 1000.0, 'sy': 1000.0})
    return vars(data.fetch_seafloor_lithology((0.0, -150.0))), 'diesing'


def _dict_crust1(monkeypatch):
    column = (np.array([0, -4, -4, -5, -5, -5, -10, -20, -30], float),
              np.array([1.5, 3.8, 2.0, 0, 0, 5.0, 6.5, 7.1, 8.1]),
              np.array([0, 1.9, 0.6, 0, 0, 2.7, 3.7, 4.0, 4.5]),
              np.array([1.02, 0.9, 1.9, 0, 0, 2.6, 2.8, 3.0, 3.3]))
    monkeypatch.setattr(crust1_local, '_column', lambda lat, lon: column)
    return vars(data.fetch_crust1_profile((30.5, -40.5))), 'crust1'


def _dict_mars(monkeypatch):
    from uacpy.data import mars
    feature = {'geometry': {'coordinates': [151.31, -34.0, -50]},
               'properties': {'MEAN_GRAIN_SIZE': 500.0}}
    monkeypatch.setattr(mars, '_query_bbox', lambda *a, **kw: [feature])
    return vars(data.fetch_mars_sediment((-34.0, 151.3))), 'mars'


@pytest.mark.parametrize('fetch', [
    _dict_waves, _dict_argo, _dict_substrate, _dict_seabed_local,
    _dict_sediment_sample, _dict_lithology, _dict_crust1, _dict_mars,
], ids=lambda f: f.__name__[len('_dict_'):])
def test_every_dict_fetcher_carries_a_data_provenance(fetch, cache,
                                                      monkeypatch):
    result, source_id = fetch(monkeypatch)
    assert isinstance(result['provenance'], data.DataProvenance)
    assert result['provenance'].source.id == source_id
    assert result['provenance'].requested_point is not None
    assert 'source' not in result and 'dataset' not in result


@pytest.mark.parametrize('module_name, bottom_fetch, dict_fetch, point', [
    ('uacpy.data.sediment_db', 'fetch_bottom_grainsize',
     'fetch_sediment_sample', (30.51, -40.51)),
    ('uacpy.data.emodnet_local', 'fetch_bottom_emodnet_local',
     'fetch_emodnet_substrate_local', (55.0, 2.5)),
])
def test_a_bottom_cites_the_record_of_the_sample_it_was_built_from(
        module_name, bottom_fetch, dict_fetch, point, cache, monkeypatch):
    pytest.importorskip('shapely')
    records = []
    module = importlib.import_module(module_name)
    original = getattr(module, dict_fetch)

    def spy(*a, **kw):
        records.append(original(*a, **kw))
        return records[-1]
    monkeypatch.setattr(module, dict_fetch, spy)
    bottom = getattr(module, bottom_fetch)(point)
    assert bottom.data_sources == (records[0].provenance,)
    assert bottom.data_sources[0] is records[0].provenance
