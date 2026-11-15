"""Tests for the WOA23 sound-speed fetch (uacpy.data.sound_speed).

Unit tests stub the OPeNDAP HTTP layer with canned DAP ``.ascii`` bodies so
they run fully offline; one ``requires_network`` test hits the live NCEI
THREDDS server (auto-skipped offline).
"""

import warnings

import numpy as np
import pytest

from uacpy.data import bathymetry

import uacpy
from uacpy.core.environment import Bathymetry, SoundSpeedProfile
from uacpy.core.exceptions import (
    ConfigurationError, DataFetchError, ProvenanceWarning,
)
from uacpy.data import _cache
from uacpy.data import sound_speed as ss
from uacpy.tests.conftest import recorded_warnings


#: The real dry-point check, for the tests that are about it.
_REAL_DRY_POINT_CHECK = bathymetry._refuse_a_dry_point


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


@pytest.fixture(autouse=True)
def _no_installed_cache(monkeypatch, tmp_path):
    """The per-layer fetchers are cache-first; the stubbed network paths
    these tests check must not be pre-empted by the workspace's installed
    grids. A test that wants a cache points UACPY_DATA_CACHE at its own."""
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'no_cache'))
    from uacpy.data import _cache
    _cache.invalidate_grids()



@pytest.fixture(autouse=True)
def _fresh_column_memo():
    """Each test stubs its own ``http_get``; the network-column memo is keyed
    on the request alone, so it must not answer one test from another's
    stub."""
    _cache.invalidate_grids()
    yield
    _cache.invalidate_grids()

FILL = '9.96921E36'
SEP = '-' * 45


def _axis_body(name, values):
    body = '\n'.join(str(v) for v in [
        "Dataset {", f"    Float32 {name}[{name} = {len(values)}];",
        "} file;", SEP, f"{name}[{len(values)}]",
        ', '.join(str(v) for v in values),
    ])
    return body.encode()


def _data_body(var, values):
    rows = [f"[0][{k}][0], {v}" for k, v in enumerate(values)]
    body = '\n'.join([
        "Dataset {", "} file;", SEP,
        f"{var}.{var}[1][{len(values)}][1][1]", *rows, "",
    ])
    return body.encode()


def _make_fake_http(columns):
    """Build a fake ``http_get`` from ``{(var, period): (depths, values)}``.

    ``var`` is ``'t'``/``'s'``, ``period`` is the WOA code (0 annual, 1-12).
    Dispatches on the URL: ``?depth`` → axis, ``?t_an[``/``?s_an[`` → data.
    """
    def fake_http(url, *, timeout, verbose, source='data'):
        # filename .../woa23_decav_t07_01.nc.ascii?...
        fname = url.split('/')[-1]
        var = 't' if "_t" in fname.split('.')[0] else 's'
        period = int(fname.split('_')[2][1:3])
        depths, values = columns[(var, period)]
        if '.ascii?depth' in url:
            return _axis_body('depth', depths)
        return _data_body(f"{var}_an", values)
    return fake_http


# A short, realistic-ish column: warm surface, cooler at depth.
_Z = [0.0, 50.0, 100.0, 500.0, 1000.0]
_ANNUAL = {
    ('t', 0): (_Z, [18.0, 16.0, 13.0, 8.0, 5.0]),
    ('s', 0): (_Z, [36.0, 36.1, 36.2, 35.5, 35.0]),
}


@pytest.fixture
def annual_http(monkeypatch):
    monkeypatch.setattr(ss, 'http_get', _make_fake_http(_ANNUAL))


def test_fetch_ssp_builds_profile(annual_http):
    profile = ss.fetch_ssp((30.5, -40.5))
    assert isinstance(profile, SoundSpeedProfile)
    np.testing.assert_allclose(profile.depths, _Z)
    # Sound speed is physical and decreases into the cold layer then rises.
    assert np.all((1450 < profile.sound_speed[:, 0]) & (profile.sound_speed[:, 0] < 1560))
    env = uacpy.Environment(name='woa', bathymetry=1000.0, ssp=profile)
    assert env.ssp.n_depths == 5


def test_mackenzie_reads_the_woa23_depths_directly(annual_http):
    # Mackenzie is stated in depth: no pressure round trip at any latitude,
    # and no notice about a latitude the caller never passed.
    from uacpy.core.acoustics import sound_speed_mackenzie
    temp, sal = _ANNUAL[('t', 0)][1], _ANNUAL[('s', 0)][1]
    for point in ((0.5, -40.5), (60.5, -40.5)):
        with recorded_warnings() as rec:
            c = ss.fetch_ssp(point, formula='mackenzie').sound_speed[:, 0]
        assert not [w for w in rec if 'latitude' in str(w.message)]
        np.testing.assert_allclose(
            c, sound_speed_mackenzie(temperature=np.array(temp),
                                     salinity=np.array(sal),
                                     depth=np.array(_Z)), rtol=0, atol=1e-9)


def test_unesco_vs_delgrosso_close(annual_http):
    cu = ss.fetch_ssp((30.5, -40.5), formula='unesco').sound_speed[:, 0]
    cd = ss.fetch_ssp((30.5, -40.5), formula='delgrosso').sound_speed[:, 0]
    assert np.allclose(cu, cd, atol=1.0)  # standard formulas agree ~1 m/s


def test_wet_cell_fallback_stamps_the_cell_actually_used(monkeypatch):
    # The requested cell (30.5, -40.5) is dry and the column comes from its
    # eastern neighbour; provenance must carry that neighbour's centre so
    # offset_km measures the real hop, not 0 to the dry cell.
    wet = (120, 140)                              # cell centre (30.5, -39.5)

    def fake_get_column(source, period, lat_idx, lon_idx, **kw):
        if (lat_idx, lon_idx) == wet:
            return (np.asarray(_Z), np.asarray([18.0, 16.0, 13.0, 8.0, 5.0]),
                    np.asarray([36.0, 36.1, 36.2, 35.5, 35.0]))
        return np.array([]), np.array([]), np.array([])

    monkeypatch.setattr(ss, '_get_column', fake_get_column)
    # The hop is past the 1° cell's 73.4 km half-diagonal at 30.5°N, so the
    # offset rule names the cell read and the km.
    with pytest.warns(ProvenanceWarning,
                      match=r'nearest wet 1° cell, centred 30\.50 N, '
                            r'39\.50 W, 95\.8 km'):
        profile = ss.fetch_ssp((30.5, -40.5))
    prov = profile.data_sources[0]
    assert prov.requested_point == (30.5, -40.5)
    assert prov.data_point == (30.5, -39.5)
    assert prov.offset_km == pytest.approx(95.8, abs=0.5)  # 1 deg lon at 30.5N
    # max_distance_km refuses the hop just below its 95.8 km and keeps it
    # just above.
    with pytest.raises(DataFetchError, match='past max_distance_km=95.7'):
        ss.fetch_ssp((30.5, -40.5), max_distance_km=95.7)
    with pytest.warns(ProvenanceWarning):
        kept = ss.fetch_ssp((30.5, -40.5), max_distance_km=95.9)
    assert kept.data_sources[0].data_point == (30.5, -39.5)


@pytest.mark.parametrize('who, call', [
    ('fetch_environment', lambda: ss._woa23_point(
        'opendap', (30.5, -40.5), date=None, formula='teos10',
        resolution='1.00', timeout=5.0, verbose=False)),
    ('fetch_environment', lambda: ss._woa23_transect(
        'opendap', (30.5, -40.5), (30.5, -40.4), n_points=2, max_points=1000,
        date=None, formula='teos10', resolution='1.00', timeout=5.0,
        verbose=False, seafloor=None)),
    ('fetch_environment', lambda: ss._fetch_ts_profile_backend(
        (30.5, -40.5), who='fetch_environment')),
    ('fetch_ssp_transect', lambda: ss.fetch_ssp_transect(
        (30.5, -40.5), (30.5, -40.4), n_points=2)),
])
def test_the_wet_cell_hop_names_the_function_called(monkeypatch, who, call):
    """The WOA23 hop notice of a column read for fetch_environment or
    fetch_ssp_transect names that function, not fetch_ssp, which the user
    did not call."""
    from uacpy.data import SOURCES
    wet = (120, 140)                              # cell centre (30.5, -39.5)

    def fake_get_column(source, period, lat_idx, lon_idx, **kw):
        if (lat_idx, lon_idx) == wet:
            return (np.asarray(_Z), np.asarray([18.0, 16.0, 13.0, 8.0, 5.0]),
                    np.asarray([36.0, 36.1, 36.2, 35.5, 35.0]))
        return np.array([]), np.array([]), np.array([])

    monkeypatch.setattr(ss, '_get_column', fake_get_column)
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point', lambda *a, **k: None)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        call()
    notes = [str(w.message) for w in rec
             if issubclass(w.category, ProvenanceWarning)
             and 'nearest wet 1° cell' in str(w.message)]
    assert notes
    assert all(f"{who}: {SOURCES['woa23'].name}" in m for m in notes), notes


def test_on_centre_request_stamps_zero_offset(monkeypatch):
    def fake_get_column(source, period, lat_idx, lon_idx, **kw):
        return (np.asarray(_Z), np.asarray([18.0, 16.0, 13.0, 8.0, 5.0]),
                np.asarray([36.0, 36.1, 36.2, 35.5, 35.0]))

    monkeypatch.setattr(ss, '_get_column', fake_get_column)
    prov = ss.fetch_ssp((30.5, -40.5)).data_sources[0]
    assert prov.data_point == (30.5, -40.5)
    assert prov.offset_km == 0.0


def test_land_cell_raises(monkeypatch):
    land = {
        ('t', 0): (_Z, [FILL] * 5),
        ('s', 0): (_Z, [FILL] * 5),
    }
    monkeypatch.setattr(ss, 'http_get', _make_fake_http(land))
    # A point GEBCO puts at sea (-1488 m), so WOA23's own empty column is
    # what refuses it.
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point',
                        lambda point, **kw: None)
    with pytest.raises(DataFetchError, match='no water-column'):
        ss.fetch_ssp((40.0, 2.0))


@pytest.mark.parametrize('fetch', ['fetch_ssp', 'fetch_ts_profile',
                                   'fetch_bottom'])
@pytest.mark.parametrize('elevation, refused', [(0.0, True), (39.0, True),
                                                (-1.0, False)])
def test_a_point_gebco_puts_on_land_is_refused_before_any_source(
        monkeypatch, fetch, elevation, refused):
    """Paris: fetch_ssp returned a WOA23 cell 226.7 km away and fetch_bottom
    a grain-size sample 223.3 km away, each with a warning only. A dry point
    has no water column, whatever the nearest wet cell holds."""
    from uacpy import data
    from uacpy.data import gebco_local

    class _Grid:
        def elevation(self, lat, lon):
            return elevation
    monkeypatch.setattr(gebco_local, '_grid', lambda: _Grid())
    from uacpy.data import environment as env_mod
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point',
                        _REAL_DRY_POINT_CHECK)
    monkeypatch.setattr(env_mod, '_refuse_a_dry_point', _REAL_DRY_POINT_CHECK)
    reached = []
    monkeypatch.setattr(ss, '_woa_cache_first',
                        lambda source, call: reached.append(source)
                        or ('ssp', 'local'))
    monkeypatch.setattr(ss, '_ssp_chain_fetch',
                        lambda *a, **kw: reached.append('chain')
                        or ('ssp', ('argo', 'opendap')))
    from uacpy.data import environment as env_mod
    sand = uacpy.BoundaryProperties.from_preset('sand')
    monkeypatch.setattr(env_mod, '_fetch_bottom',
                        lambda *a, **kw: reached.append('bottom')
                        or (sand, 'x'))
    call = lambda: getattr(data, fetch)((48.85, 2.35), source='local')
    if refused:
        with pytest.raises(DataFetchError,
                           match=rf'{fetch}: GEBCO reports land \(elevation '
                                 rf'{elevation:.0f} m\)'):
            call()
        assert reached == []
    else:
        call()
        assert len(reached) == 1


@pytest.mark.parametrize('spelling, reaches', [
    ('LOCAL', ('woa', 'local')), ('WOA23', ('woa', 'woa23')),
    ('AUTO', ('chain', 'auto')), (('ARGO', 'Woa23'), ('chain', ('argo', 'woa23'))),
])
def test_fetch_ssp_matches_source_ids_and_presets_in_any_case(
        monkeypatch, spelling, reaches):
    reached = []
    monkeypatch.setattr(ss, '_woa_cache_first',
                        lambda source, call: reached.append(('woa', source))
                        or ('ssp', 'local'))
    monkeypatch.setattr(ss, '_ssp_chain_fetch', lambda source, *a, **kw:
                        reached.append(('chain', source))
                        or ('ssp', ('argo', 'opendap')))
    uacpy.data.fetch_ssp((45.6, -6.2), month=7, source=spelling)
    assert reached == [reaches]


@pytest.mark.parametrize('preset', ['auto', 'local'])
def test_the_ssp_chain_resolves_a_preset_in_any_case(preset):
    assert ss._SSP_CHAIN.resolve(preset.upper()) == ss._SSP_CHAIN.resolve(preset)


@pytest.mark.parametrize('fetch', ['fetch_ssp', 'fetch_ts_profile'])
def test_a_misspelled_ssp_source_is_refused_before_the_dry_point_check(
        monkeypatch, fetch):
    checked = []
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point',
                        lambda point, **kw: checked.append(point))
    with pytest.raises(ConfigurationError, match='woa32'):
        getattr(uacpy.data, fetch)((45.6, -6.2), month=7, source='woa32')
    assert checked == []


@pytest.mark.parametrize('fetch, where', [
    ('fetch_ssp', ((45.6, -6.2),)),
    ('fetch_ssp_transect', ((45.6, -6.2), (45.8, -6.0)))])
def test_a_whole_valued_max_days_reaches_every_ssp_source_as_whole_days(
        monkeypatch, fetch, where):
    seen = []
    monkeypatch.setattr(ss, '_ssp_chain_fetch', lambda source, where, call,
                        request, **kw: seen.append(request['max_days'])
                        or ('ssp', ('argo', 'opendap')))
    getattr(uacpy.data, fetch)(*where, date='2024-07-01', source='argo',
                               max_days=15.0)
    assert seen == [15] and type(seen[0]) is int


@pytest.mark.parametrize('max_days, notices', [(5, 1), (None, 0)])
def test_a_max_days_woa23_does_not_read_is_announced(annual_http, max_days,
                                                     notices):
    """WOA23 is a climatology keyed on month: a max_days= it answers changed
    nothing and says so; left unset, nothing is announced."""
    with recorded_warnings() as caught:
        ss.fetch_ssp((30.5, -40.5), max_days=max_days)
    unused = [str(w.message) for w in caught if 'was not used' in str(w.message)]
    assert len(unused) == notices
    if notices:
        assert unused[0].startswith('fetch_ssp: max_days=5 was not used: '
                                    'WOA23 answered')


@pytest.mark.parametrize('fetch', ['fetch_ssp', 'fetch_ts_profile'])
def test_a_thredds_base_url_the_server_reads_is_not_announced(annual_http,
                                                              fetch):
    """With no installed grids THREDDS answers from base_url, so nothing is
    announced (the installed-grid side is test_data_offline's)."""
    with recorded_warnings() as caught:
        getattr(ss, fetch)((30.5, -40.5), base_url='https://mirror.invalid/w')
    assert not [w for w in caught if 'was not used' in str(w.message)]


@pytest.mark.parametrize('fetch, where', [
    ('fetch_ssp', ((45.6, -6.2),)),
    ('fetch_ssp_transect', ((45.6, -6.2), (45.8, -6.0)))])
def test_the_woa23_settings_another_source_does_not_read_are_announced(
        monkeypatch, fetch, where):
    """month, resolution, decade and base_url reach WOA23 only: each one
    given when Copernicus answers gives its own notice; one left unset none."""
    monkeypatch.setattr(ss, '_ssp_chain_fetch',
                        lambda *a, **kw: ('ssp', ('copernicus', 'opendap')))
    with recorded_warnings() as caught:
        getattr(uacpy.data, fetch)(*where, month=7, resolution='0.25',
                                   decade='A5B4', source='copernicus')
    unused = sorted(str(w.message).split(' was not used')[0]
                    for w in caught if 'was not used' in str(w.message))
    assert unused == [f"{fetch}: decade='A5B4'", f"{fetch}: month=7",
                      f"{fetch}: resolution='0.25'"]
    assert all('Copernicus answered' in str(w.message) for w in caught
               if 'was not used' in str(w.message))


@pytest.mark.parametrize('fetch', ['fetch_ssp', 'fetch_ssp_transect'])
def test_an_unknown_resolution_is_refused_whichever_source_answers(
        monkeypatch, fetch):
    reached = []
    monkeypatch.setattr(ss, '_ssp_chain_fetch',
                        lambda *a, **kw: reached.append(1)
                        or ('ssp', ('argo', 'opendap')))
    where = ((45.6, -6.2),) if fetch == 'fetch_ssp' else ((45.6, -6.2),
                                                          (45.8, -6.0))
    with pytest.raises(ConfigurationError,
                       match=rf"{fetch}: unknown resolution='0.5'"):
        getattr(uacpy.data, fetch)(*where, date='2024-07-01', source='argo',
                                   resolution='0.5')
    assert reached == []


@pytest.mark.parametrize('max_days', [1.5, -1, True])
def test_a_max_days_that_is_no_whole_number_is_refused_before_any_fetch(
        monkeypatch, max_days):
    checked = []
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point',
                        lambda point, **kw: checked.append(point))
    monkeypatch.setattr(ss, '_ssp_chain_fetch',
                        lambda *a, **kw: checked.append('chain'))
    with pytest.raises(ConfigurationError,
                       match='fetch_ssp: max_days must be a whole number'):
        uacpy.data.fetch_ssp((45.6, -6.2), date='2024-07-01', source='auto',
                             max_days=max_days)
    assert checked == []


def test_seafloor_truncation(monkeypatch):
    # Valid to 100 m, filled below → profile keeps 3 levels.
    cols = {
        ('t', 0): (_Z, [18.0, 16.0, 13.0, FILL, FILL]),
        ('s', 0): (_Z, [36.0, 36.1, 36.2, FILL, FILL]),
    }
    monkeypatch.setattr(ss, 'http_get', _make_fake_http(cols))
    profile = ss.fetch_ssp((30.5, -40.5))
    assert profile.depths.tolist() == [0.0, 50.0, 100.0]


def test_month_splices_annual_below_cap(monkeypatch):
    # Monthly fields cap at 1500 m; annual extends to 3000 m. Splice fires
    # because the July column reached the 1500 m cap (deeper water below).
    z_month = [0.0, 50.0, 1500.0]
    z_annual = [0.0, 50.0, 1500.0, 2000.0, 3000.0]
    cols = {
        ('t', 7): (z_month, [20.0, 17.0, 6.0]),
        ('s', 7): (z_month, [36.0, 36.1, 35.0]),
        ('t', 0): (z_annual, [18.0, 16.0, 5.0, 3.0, 2.0]),
        ('s', 0): (z_annual, [36.0, 36.1, 35.0, 34.9, 34.8]),
    }
    monkeypatch.setattr(ss, 'http_get', _make_fake_http(cols))
    profile = ss.fetch_ssp((30.5, -40.5), month=7)
    # Upper part from July, deep part appended from annual (>1500 m).
    assert profile.depths.tolist() == [0.0, 50.0, 1500.0, 2000.0, 3000.0]
    assert np.all(np.diff(profile.depths) > 0)
    # The record says which period lies where.
    (rec,) = profile.data_sources
    assert (rec.split_depth, rec.period_below) == (1500.0, 'annual mean')
    assert ('date month 07 (climatology) above 1500 m, annual mean below'
            in rec._fetch_line())


def test_month_no_splice_when_seafloor_above_cap(monkeypatch):
    # Shallow site: July column ends at 200 m (seafloor), below the 1500 m
    # cap, so no annual splice and no second fetch is needed.
    z_month = [0.0, 50.0, 200.0]
    cols = {
        ('t', 7): (z_month, [20.0, 17.0, 14.0]),
        ('s', 7): (z_month, [36.0, 36.1, 36.0]),
    }
    monkeypatch.setattr(ss, 'http_get', _make_fake_http(cols))
    profile = ss.fetch_ssp((30.5, -40.5), month=7)
    assert profile.depths.tolist() == [0.0, 50.0, 200.0]
    (rec,) = ss.fetch_ssp((30.5, -40.5), month=7).data_sources
    assert rec.split_depth is None and rec.period_below is None


def test_date_selects_month(monkeypatch):
    captured = {}
    real = _make_fake_http(_ANNUAL | {
        ('t', 6): (_Z, [19.0, 16.0, 13.0, 8.0, 5.0]),
        ('s', 6): (_Z, [36.0, 36.1, 36.2, 35.5, 35.0]),
    })

    def spy(url, *, timeout, verbose, source='data'):
        captured.setdefault('periods', set()).add(url.split('_')[2])
        return real(url, timeout=timeout, verbose=verbose, source=source)

    monkeypatch.setattr(ss, 'http_get', spy)
    ss.fetch_ssp((30.5, -40.5), date='2026-06-14')
    assert 't06' in captured['periods']  # June file requested


def test_date_and_month_mutually_exclusive():
    with pytest.raises(ConfigurationError, match='not both'):
        ss.fetch_ssp((0.0, 0.0), date='2026-01-01', month=3)


def test_bad_date_raises():
    with pytest.raises(ConfigurationError, match='parse date'):
        ss.fetch_ssp((0.0, 0.0), date='2026-13-99')


@pytest.mark.parametrize('bad', [0, 13, -1])
def test_bad_month_raises(bad):
    with pytest.raises(ConfigurationError, match='month'):
        ss.fetch_ssp((0.0, 0.0), month=bad)


def test_bad_formula_and_resolution_raise():
    with pytest.raises(ConfigurationError, match='formula'):
        ss.fetch_ssp((0.0, 0.0), formula='nope')
    with pytest.raises(ConfigurationError, match='resolution'):
        ss.fetch_ssp((0.0, 0.0), resolution='2.00')


def test_grid_index_and_lon_normalization():
    # 1° grid centres at X.5; lon given in [0,360] must normalize.
    i, j, lat_c, lon_c = ss._grid_index(30.5, 319.5, '1.00')  # 319.5 == -40.5
    assert (lat_c, lon_c) == (30.5, -40.5)
    assert (i, j) == (120, 139)


def test_depth_to_pressure_dbar():
    # ~1 dbar per metre, with the latitude/compressibility correction.
    from uacpy.core.acoustics.seawater import depth_to_pressure_dbar
    p = depth_to_pressure_dbar(np.array([0.0, 1000.0, 5000.0]), 30.0)
    assert p[0] == pytest.approx(0.0, abs=1e-6)
    assert 1000 < p[1] < 1020
    assert 5000 < p[2] < 5120


def test_fetch_ssp_transect_builds_2d(annual_http):
    ssp = ss.fetch_ssp_transect((0.0, 0.0), (1.0, 0.0), n_points=4)
    assert ssp.is_range_dependent
    assert ssp.sound_speed.shape == (len(_Z), 4)        # depths × columns
    assert ssp.ranges[0] == 0.0
    assert np.all(np.diff(ssp.ranges) > 0)       # increasing range axis
    # 1° latitude ≈ 111 km total transect length.
    assert ssp.ranges[-1] == pytest.approx(111_195.0, rel=1e-3)
    # Identical fixture columns → every range column equals the 1-D profile.
    assert np.allclose(ssp.sound_speed[:, 0], ssp.sound_speed[:, -1])


def test_assemble_range_dependent_reorders_unsorted_ranges():
    z = np.array([0.0, 100.0])
    cols = [SoundSpeedProfile(depths=z, sound_speed=np.array([[1500.0], [1510.0]])),
            SoundSpeedProfile(depths=z, sound_speed=np.array([[1490.0], [1500.0]])),
            SoundSpeedProfile(depths=z, sound_speed=np.array([[1480.0], [1490.0]]))]
    # Ranges supplied out of order: the result must come back ascending, with
    # each column following its range.
    ssp = ss._assemble_range_dependent(cols, [2000.0, 0.0, 1000.0])
    assert list(ssp.ranges) == [0.0, 1000.0, 2000.0]
    assert ssp.sound_speed[0, 0] == 1490.0              # the 0 m column
    assert ssp.sound_speed[0, 1] == 1480.0              # the 1000 m column
    assert ssp.sound_speed[0, 2] == 1500.0              # the 2000 m column


def test_assemble_range_dependent_refuses_a_range_dependent_column():
    """Stacking keeps one column per range, so a column holding several
    ranges would lose all but its first without a word."""
    z = np.array([0.0, 100.0])
    rd = SoundSpeedProfile(depths=z,
                           sound_speed=np.array([[1500.0, 1510.0],
                                                 [1490.0, 1480.0]]),
                           ranges=np.array([0.0, 1000.0]))
    one = SoundSpeedProfile(depths=z, sound_speed=np.array([[1500.0], [1490.0]]))
    with pytest.raises(ConfigurationError, match='column 0 has 2 range'):
        ss._assemble_range_dependent([rd, one], [0.0, 5000.0])


def test_the_default_extension_latitude_is_the_core_reference():
    """One source of truth: the default is core's constant itself, not a
    literal that agrees with it today."""
    import inspect
    from uacpy.core.acoustics.seawater import REFERENCE_LATITUDE
    for fn in (ss.extend_ssp_below_data, ss.extend_column_to_seafloor):
        default = inspect.signature(fn).parameters['latitude'].default
        assert default is REFERENCE_LATITUDE


def _provenance_columns():
    """Four columns whose provenance overlaps: two share ``copernicus``, one
    carries no records at all, and the last repeats a record already seen."""
    from uacpy.data.sources import SOURCES, DataProvenance
    p_c1 = DataProvenance(source=SOURCES['copernicus'],
                          requested_point=(30.0, -40.0))
    p_c2 = DataProvenance(source=SOURCES['copernicus'],
                          requested_point=(31.0, -40.0))
    p_w = DataProvenance(source=SOURCES['woa23'], requested_point=(32.0, -40.0))
    p_g = DataProvenance(source=SOURCES['gebco'])
    return [
        SoundSpeedProfile(depths=[0.0, 50.0, 100.0],
                          sound_speed=[1500.0, 1495.0, 1490.0],
                          data_sources=(p_c1, p_w)),
        SoundSpeedProfile(depths=[0.0, 120.0], sound_speed=[1501.0, 1488.0],
                          data_sources=(p_c2,)),
        SoundSpeedProfile(depths=[0.0, 80.0], sound_speed=[1502.0, 1492.0],
                          data_sources=()),
        SoundSpeedProfile(depths=[0.0, 90.0], sound_speed=[1503.0, 1491.0],
                          data_sources=(p_g, p_c1)),
    ]


def test_assemble_range_dependent_aggregates_through_the_carrier_deduper(
        monkeypatch):
    """The assembly reaches ``_provenance.dedupe_provenance`` — the
    module that declares itself the single home for this union — through
    ``SoundSpeedProfile.from_casts``, which stacks the columns, rather than
    re-deriving first-seen-order dedupe-by-source-id beside it.

    Monkeypatching the helper is what distinguishes delegation from a local
    copy: a re-implementation ignores the patch and returns the real union.
    """
    from uacpy.core import _provenance
    from uacpy.core import ssp as core_ssp
    from uacpy.data.sources import SOURCES, DataProvenance
    # A record no column carries, so the real union can never return it.
    sentinel = (DataProvenance(source=SOURCES['gmrt'],
                               requested_point=(89.0, 179.0)),)
    seen = {}

    def _spy(carriers, ranges=None):
        seen['carriers'] = list(carriers)
        seen['ranges'] = list(ranges)
        return sentinel

    # The name the stacking calls is the carrier deduper itself, not a copy.
    assert core_ssp.dedupe_provenance is _provenance.dedupe_provenance
    monkeypatch.setattr(core_ssp, 'dedupe_provenance', _spy)
    out = ss._assemble_range_dependent(_provenance_columns(),
                                       [3000.0, 0.0, 2000.0, 1000.0])
    assert tuple(out.data_sources) == sentinel
    # It is handed the columns in assembled (ascending-range) order, so the
    # first-seen record is the one from the nearest column.
    assert [c.depths.max() for c in seen['carriers']] == [120.0, 90.0, 80.0,
                                                          100.0]
    assert seen['ranges'] == [0.0, 1000.0, 2000.0, 3000.0]


def test_assemble_range_dependent_keeps_every_columns_record_at_its_range():
    """A transect's columns each keep their record, stamped with the
    column's range, in range order; only one source per dataset survived
    before, so columns 2-4 lost their offsets. A column without
    ``data_sources`` contributes none."""
    cols = _provenance_columns()
    out = ss._assemble_range_dependent(cols, [3000.0, 0.0, 2000.0, 1000.0])
    assert isinstance(out.data_sources, tuple)
    assert [(p.source.id, p.range) for p in out.data_sources] == [
        ('copernicus', 0.0), ('gebco', 1000.0), ('copernicus', 1000.0),
        ('copernicus', 3000.0), ('woa23', 3000.0)]
    assert out.data_sources[0].requested_point == (31.0, -40.0)
    # The same record carried by one column twice stays one record.
    again = ss._assemble_range_dependent([cols[0], cols[0]], [0.0, 10.0])
    assert [(p.source.id, p.range) for p in again.data_sources] == [
        ('copernicus', 0.0), ('woa23', 0.0), ('copernicus', 10.0),
        ('woa23', 10.0)]


def test_assemble_range_dependent_tolerates_a_column_without_provenance():
    """A column carrying no record (one a user built) is skipped, not an
    error."""
    bare = SoundSpeedProfile(depths=np.array([0.0, 10.0]),
                             sound_speed=np.array([1500.0, 1499.0]))
    cols = _provenance_columns()
    out = ss._assemble_range_dependent([cols[0], bare], [0.0, 100.0])
    assert [p.source.id for p in out.data_sources] == ['copernicus', 'woa23']


@pytest.mark.requires_network
def test_live_woa23_profile():
    try:
        profile = ss.fetch_ssp((30.5, -40.5))
    except DataFetchError as exc:
        pytest.skip(f"WOA23 OPeNDAP unreachable: {exc.message}")
    assert profile.depths[0] == 0.0
    assert profile.depths[-1] > 3000.0           # deep open ocean
    assert np.all((1440 < profile.sound_speed) & (profile.sound_speed < 1560))


def _column(depths, speeds):
    return SoundSpeedProfile(depths=np.asarray(depths, dtype=float),
                             sound_speed=np.asarray(speeds, dtype=float))


def _bathy(pairs):
    return Bathymetry.coerce(np.asarray(pairs, dtype=float))


def test_column_keeps_its_analysed_levels_under_a_shallower_seafloor():
    """A column reaching below its waypoint's seafloor comes back whole.

    Bathymetry is sampled far more finely than the SSP columns, so the
    seafloor between two waypoints is routinely deeper than at either: a
    column cut back to its own waypoint has lost samples the assembled field
    still interpolates through at those intermediate ranges.
    """
    col = _column([0.0, 1000.0, 3000.0, 4800.0],
                  [1540.0, 1484.0, 1516.0, 1540.8])
    out = ss.extend_column_to_seafloor(col, _bathy([[0.0, 3381.0],
                                                    [1.0e5, 3381.0]]), 0.0)
    assert out is col
    assert float(out.depths[-1]) == 4800.0
    assert float(out.sound_speed[-1, 0]) == pytest.approx(1540.8)


def test_column_extends_under_a_deeper_seafloor():
    col = _column([0.0, 1000.0, 5500.0], [1540.0, 1484.0, 1551.05])
    with pytest.warns(UserWarning, match='extrapolated'):
        out = ss.extend_column_to_seafloor(
            col, _bathy([[0.0, 8801.0], [1.0e5, 8801.0]]), 0.0, latitude=29.78)
    assert float(out.depths[-1]) == pytest.approx(8801.0)
    # TEOS-10 at 8801 m holding the column's own deepest T/S: 1611.68 m/s
    # (UNESCO, the former default, gave 1611.93 — its deep pressure bias).
    assert float(out.sound_speed[-1, 0]) == pytest.approx(1611.68, abs=0.05)


def test_transect_holds_no_cut_value_inside_the_water_column(monkeypatch):
    """Where the seafloor dips between two SSP waypoints, the assembled
    field carries the analysed deep sample there and goes on to the dip's
    own depth.

    The waypoint seafloors (3000 m) sit above the columns' deepest analysed
    level (4500 m) while the seafloor between them reaches 5200 m. Cutting
    each column at its waypoint leaves 1497 m/s flat-held from 3000 m down;
    the analysed value at 4500 m is 1530 m/s, and each column serves the
    stretch to the other, so it is extended to that stretch's 5200 m rather
    than held at 1530 m/s over its last 700 m.
    """
    deep_z = np.array([0.0, 1000.0, 3000.0, 4500.0])
    deep_c = np.array([1540.0, 1484.0, 1497.0, 1530.0])
    monkeypatch.setattr(ss, '_fetch_ssp_backend',
                        lambda point, **kw: _column(deep_z, deep_c))
    length = 111_195.0                       # 1 degree of latitude
    seafloor = _bathy([[0.0, 3000.0], [length / 2, 5200.0], [length, 3000.0]])
    with recorded_warnings():
        prof = ss.fetch_ssp_transect((0.0, 0.0), (1.0, 0.0), n_points=2,
                                     seafloor=seafloor)
    assert float(prof.depths[-1]) == pytest.approx(5200.0)
    mid = prof.eval(range=length / 2)
    c_4500 = float(np.interp(4500.0, mid.depths, mid.sound_speed[:, 0]))
    assert c_4500 == pytest.approx(1530.0, abs=1e-6), (
        f"{c_4500:.1f} m/s at 4500 m over a 5200 m seafloor — the analysed "
        f"1530.0 was cut and 1497.0 held in its place")
    # Each column is extended at its own latitude (0 and 1 degree).
    assert float(mid.sound_speed[-1, 0]) == pytest.approx(
        1530.0 + ss._deep_increment(1530.0, 4500.0, 5200.0, 0.5), abs=1e-3)


def test_operational_transect_keeps_its_levels_too(monkeypatch):
    """The Copernicus transect fetcher carries the same rule: a 3000 m column
    over a 500 m waypoint seafloor keeps all four of its levels."""
    import sys
    import types
    from uacpy.data import copernicus

    depths = [0.0, 100.0, 1000.0, 3000.0]

    class _DA:                       # minimal xarray.DataArray stand-in
        def __init__(self, values):
            self.values = np.asarray(values, dtype=float)

        def sel(self, **kwargs):
            return self

    class _DS:
        def __init__(self):
            self._vars = {'depth': _DA(depths),
                          'thetao': _DA([22.0, 15.0, 5.0, 3.0]),
                          'so': _DA([36.0, 36.2, 35.0, 34.9])}

        def __getitem__(self, key):
            return self._vars[key]

    fake = types.ModuleType('copernicusmarine')
    fake.open_dataset = lambda **kwargs: _DS()
    monkeypatch.setitem(sys.modules, 'copernicusmarine', fake)
    ssp = copernicus.fetch_ssp_transect_operational(
        (30.0, -40.0), (31.0, -40.0), date='2020-06-15', n_points=4,
        seafloor=_bathy([[0.0, 500.0], [2.0e5, 500.0]]))
    assert ssp.depths.tolist() == depths


class TestTheWetCellHopIsTheNearestToTheRequest:
    """A coastal request snaps to a dry WOA cell; the fallback must take the
    wet cell nearest the REQUESTED point. Ring order ties at d² = 1 break in
    file order and probe the meridional neighbour (111 km away at 44°N)
    before the zonal one (80 km), and never look at where inside the cell
    the request fell."""

    def test_the_zonal_neighbour_wins_when_it_is_nearer(self):
        from uacpy.data.sound_speed import _nearest_wet_column, _grid_index
        lat, lon = 43.8, 7.5
        lat_idx, lon_idx, _c_lat, _c_lon = _grid_index(lat, lon, '1.00')
        wet = {(lat_idx, lon_idx + 1), (lat_idx - 1, lon_idx)}   # (43.5, 8.5) and (42.5, 7.5)
        empty = np.array([])

        def fetch(i, j):
            if (i, j) in wet:
                return np.array([0.0, 10.0]), np.array([10.0, 9.0]), np.array([35.0, 35.0])
            return empty, empty, empty

        *_cols, i, j = _nearest_wet_column(fetch, lat_idx, lon_idx, '1.00',
                                           lat=lat, lon=lon)
        assert (i, j) == (lat_idx, lon_idx + 1)

    def test_a_fractional_month_is_refused_not_truncated(self):
        from uacpy.data.sound_speed import _resolve_period
        from uacpy.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match='integer month'):
            _resolve_period(None, 6.7)
        with pytest.raises(ConfigurationError, match='bool'):
            _resolve_period(None, True)
        assert _resolve_period(None, 6.0) == 6


class TestTheDeepExtensionUsesTheProfilesOwnFormula:
    def _profile(self, formula):
        from uacpy.core.ssp import SoundSpeedProfile
        return SoundSpeedProfile(depths=np.array([0.0, 5500.0]),
                                 sound_speed=np.array([1500.0, 1551.05]),
                                 formula=formula)

    def test_each_formula_extends_differently_and_none_means_teos10(self):
        """A literal profile carries no formula; its extension runs the
        package default, TEOS-10 — not UNESCO, whose pressure term is the
        0.6 m/s-high one below 3000 dbar."""
        from uacpy.data.sound_speed import extend_ssp_below_data
        deep = {f: float(np.asarray(extend_ssp_below_data(self._profile(f), 8800.0).sound_speed)[-1, 0])
                for f in ('unesco', 'delgrosso', 'teos10', None)}
        assert deep[None] == deep['teos10']
        assert abs(deep['delgrosso'] - deep['unesco']) > 0.1     # verifier: +0.33 m/s at 8.8 km
        # TEOS-10 continues the column with its own pressure term, which sits
        # with Del Grosso's, not UNESCO's, below 3000 dbar.
        assert abs(deep['teos10'] - deep['unesco']) > 0.1
        assert abs(deep['teos10'] - deep['delgrosso']) < 0.1

    def test_the_formula_survives_the_carrier_copies(self):
        ssp = self._profile('delgrosso')
        assert ssp.extend_to(6000.0).formula == 'delgrosso'
        assert ssp.copy().formula == 'delgrosso'


@pytest.mark.parametrize('formula', ['unesco', 'delgrosso', 'teos10'])
def test_extending_a_profile_keeps_its_formula(formula):
    """``extend_ssp_below_data`` rebuilds the carrier and has to restate
    ``formula``; dropping it made the *next* extension revert to UNESCO."""
    import warnings
    from uacpy.core.environment import SoundSpeedProfile
    from uacpy.data.sound_speed import extend_ssp_below_data
    ssp = SoundSpeedProfile(depths=[0.0, 1000.0, 5500.0],
                            sound_speed=[1540.0, 1485.0, 1551.05],
                            kind='measured', formula=formula)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert extend_ssp_below_data(ssp, 8800.0).formula == formula


def test_a_twice_extended_profile_stays_on_its_own_equation():
    """Two hops (column to seafloor, then assembled field to bathymetry) are
    routine. The rebuild dropped ``formula``, so hop two ran UNESCO over a Del
    Grosso column. The control re-stamps hop one's own output by hand, which is
    exactly what carrying the attribute does -- so the chained result has to
    equal it, and did not."""
    import warnings
    from uacpy.core.environment import SoundSpeedProfile
    from uacpy.data.sound_speed import extend_ssp_below_data
    ssp = SoundSpeedProfile(depths=[0.0, 1000.0, 5500.0],
                            sound_speed=[1540.0, 1485.0, 1551.05],
                            kind='measured', formula='delgrosso')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        once = extend_ssp_below_data(ssp, 8000.0)
        chained = extend_ssp_below_data(once, 9500.0)
        restamped = SoundSpeedProfile(depths=once.depths, sound_speed=once.sound_speed,
                                      kind='measured', formula='delgrosso')
        control = extend_ssp_below_data(restamped, 9500.0)
        stripped = SoundSpeedProfile(depths=once.depths, sound_speed=once.sound_speed,
                                     kind='measured', formula=None)
        unesco = extend_ssp_below_data(stripped, 9500.0)
    assert chained.formula == 'delgrosso'
    assert float(np.asarray(chained.sound_speed)[-1, 0]) == pytest.approx(
        float(np.asarray(control.sound_speed)[-1, 0]), abs=1e-9)
    # and the two equations really do disagree over this hop
    assert float(np.asarray(control.sound_speed)[-1, 0]) != pytest.approx(
        float(np.asarray(unesco.sound_speed)[-1, 0]), abs=1e-6)


def test_assembling_columns_keeps_a_formula_they_all_agree_on():
    from uacpy.core.environment import SoundSpeedProfile
    from uacpy.data.sound_speed import _assemble_range_dependent
    cols = [SoundSpeedProfile(depths=[0.0, 100.0], sound_speed=[1500.0, 1490.0],
                              kind='measured', formula='delgrosso')
            for _ in range(3)]
    assert _assemble_range_dependent(cols, [0.0, 1e3, 2e3]).formula == 'delgrosso'


def test_assembling_mixed_columns_keeps_no_formula():
    """A stack whose columns disagree has no single equation, so the assembled
    field carries none and a later extension falls back to UNESCO."""
    from uacpy.core.environment import SoundSpeedProfile
    from uacpy.data.sound_speed import _assemble_range_dependent
    cols = [SoundSpeedProfile(depths=[0.0, 100.0], sound_speed=[1500.0, 1490.0],
                              kind='measured', formula=f)
            for f in ('delgrosso', 'unesco', 'delgrosso')]
    assert _assemble_range_dependent(cols, [0.0, 1e3, 2e3]).formula is None


def test_every_ssp_route_defaults_to_teos10():
    """One default for the package: the TEOS-10 equation, valid from fresh
    to 42 g/kg and fitted to the deep-water sound-speed data, on every route
    that turns T/S into sound speed. UNESCO (Chen–Millero 1977 as published)
    stays available as the legacy choice with its documented +0.6 m/s deep
    bias; Del Grosso is undefined below 29 PSU and cannot be a default."""
    import inspect
    from uacpy.data import argo, copernicus, environment, sound_speed
    routes = [sound_speed.fetch_ssp, sound_speed.fetch_ssp_transect,
              argo.fetch_ssp_argo, copernicus.fetch_ssp_operational,
              copernicus.fetch_ssp_transect_operational,
              environment.fetch_environment]
    for fn in routes:
        assert inspect.signature(fn).parameters['formula'].default == 'teos10', fn



@pytest.mark.parametrize('grid, live, cache_only, warns', [
    ('absent', 'fails', False, True),        # nothing could answer
    ('absent', 'fails', True, True),         # cache-only: the live one is not asked
    ('absent', -800.0, False, False),        # OpenTopoData answered: at sea
    ('installed', None, True, False)])       # the grid answered: at sea
def test_a_dry_point_check_that_cannot_run_says_so(monkeypatch, grid, live,
                                                   cache_only, warns):
    """The check guards a fetch, so when no GEBCO grid is installed and
    OpenTopoData does not answer the fetch goes on — with one
    FallbackWarning naming why, not silently."""
    from uacpy.core.exceptions import FallbackWarning
    from uacpy.data import gebco_local
    from uacpy.tests.conftest import recorded_warnings

    class _Grid:
        def elevation(self, lat, lon):
            return -1200.0

    def absent():
        raise ConfigurationError("GEBCO cache not installed")

    def elevations(coords, **kw):
        if live == 'fails':
            raise DataFetchError("OpenTopoData unreachable")
        return np.array([live])
    monkeypatch.setattr(gebco_local, '_grid',
                        absent if grid == 'absent' else (lambda: _Grid()))
    monkeypatch.setattr(bathymetry, '_fetch_elevations', elevations)
    with recorded_warnings() as rec:
        _REAL_DRY_POINT_CHECK((45.6, -6.2), who='probe',
                              cache_only=cache_only)
    skipped = [w for w in rec if issubclass(w.category, FallbackWarning)
               and 'was not checked' in str(w.message)]
    assert len(skipped) == int(warns)
    if warns:
        assert ('cache-only' if cache_only else 'did not answer') in \
            str(skipped[0].message)


def test_a_dry_point_check_that_cannot_run_is_an_item_of_the_fetchs_notice(
        monkeypatch):
    """Inside a fetch the notice is one item of the call's one
    ProvenanceWarning (provenance_fallback), not a warning beside it."""
    from uacpy.core.exceptions import FallbackWarning, ProvenanceWarning
    from uacpy.data import gebco_local
    from uacpy.data._provenance_notice import one_provenance_notice
    from uacpy.tests.conftest import recorded_warnings

    def absent():
        raise ConfigurationError("GEBCO cache not installed")
    monkeypatch.setattr(gebco_local, '_grid', absent)

    @one_provenance_notice(subject='the probe data', record='probe.record')
    def probe():
        _REAL_DRY_POINT_CHECK((45.6, -6.2), who='probe', cache_only=True)

    with recorded_warnings() as rec:
        probe()
    assert not [w for w in rec if w.category is FallbackWarning]
    notes = [str(w.message) for w in rec if w.category is ProvenanceWarning]
    assert len(notes) == 1
    assert 'is dry was not checked (no GEBCO grid is installed' in notes[0]


# ── deepen_with_climatology: a cast continued by the WOA23 column ─────────


#: The point the cache builder's one WOA23 column stands at, and its levels.
_WOA_POINT = (30.5, -40.5)


@pytest.fixture
def woa_cache(tmp_path, monkeypatch):
    """An installed WOA23 cache holding one column (0-1000 m) at
    :data:`_WOA_POINT`, annual and March; no network is reachable."""
    pytest.importorskip('netCDF4')
    from uacpy.data import woa23_local
    from uacpy.tests._cache_builders import _write_woa
    root = tmp_path / 'woa_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    woa23_local._DATASETS.clear()
    _write_woa(root, periods=('00', '03'))
    monkeypatch.setattr(ss, 'http_get', _no_network)
    yield root
    woa23_local._DATASETS.clear()
    _cache.invalidate_grids()


def _no_network(*args, **kwargs):
    raise AssertionError('deepen_with_climatology reached the network')


def _cast(depths, speed=1530.0, formula=None):
    from uacpy.data.sources import SOURCES, DataProvenance
    return SoundSpeedProfile(
        depths=depths, sound_speed=[speed] * len(depths), formula=formula,
        data_sources=(DataProvenance(source=SOURCES['argo']),))


@pytest.mark.parametrize('fetch', ['fetch_ssp', 'fetch_ts_profile',
                                   'deepen_with_climatology'])
def test_a_point_fetch_folds_its_dry_point_and_cell_notes_into_one_notice(
        woa_cache, monkeypatch, fetch):
    """With no GEBCO grid installed a cache-only call cannot check whether
    the point is dry (one note), and the point's own WOA23 cell is empty so
    the nearest wet one answers (a second): the call gives one
    ProvenanceWarning listing both, named after the function called."""
    from uacpy.core.exceptions import FallbackWarning, ProvenanceWarning
    from uacpy.data import gebco_local

    def absent():
        raise ConfigurationError("GEBCO cache not installed")
    monkeypatch.setattr(gebco_local, '_grid', absent)
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point',
                        _REAL_DRY_POINT_CHECK)
    point = (31.2, -40.5)
    calls = {
        'fetch_ssp': lambda: ss.fetch_ssp(point, source='local'),
        'fetch_ts_profile': lambda: ss.fetch_ts_profile(point,
                                                        source='local'),
        'deepen_with_climatology': lambda: ss.deepen_with_climatology(
            _cast([0.0, 100.0, 200.0]), point, source='local'),
    }
    with recorded_warnings() as rec:
        calls[fetch]()
    assert not [w for w in rec if w.category is FallbackWarning]
    notes = [str(w.message) for w in rec if w.category is ProvenanceWarning]
    assert len(notes) == 1
    assert notes[0].startswith(f"{fetch}: 2 note(s) on where ")
    assert 'is dry was not checked' in notes[0]
    assert 'nearest wet' in notes[0]


class TestDeepenWithClimatology:

    def test_the_cast_hands_over_to_the_column_through_a_blend(
            self, woa_cache):
        """Above the blend the profile is the cast, below the cast it is the
        column, and in between the raised-cosine weight moves from one to
        the other; both records are cited."""
        cast = _cast([0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
        column = ss.fetch_ssp(_WOA_POINT, source='local')
        deep = uacpy.data.deepen_with_climatology(cast, _WOA_POINT,
                                                  source='local')
        z = np.asarray(deep.depths)
        c = np.asarray(deep.sound_speed)[:, 0]
        top = 600.0 - ss.CAST_BLEND
        assert np.all(c[z < top] == 1530.0)
        assert z[-1] == 1000.0
        assert c[-1] == np.asarray(column.sound_speed)[-1, 0]
        assert c[z == 600.0][0] == pytest.approx(
            np.interp(600.0, column.depths, np.asarray(column.sound_speed)[:, 0]))
        blend = (z > top) & (z < 600.0)
        under = np.interp(z[blend], column.depths,
                          np.asarray(column.sound_speed)[:, 0])
        assert blend.sum() >= 3
        assert np.all((c[blend] < 1530.0) & (c[blend] > under))
        assert [p.source.id for p in deep.data_sources] == ['argo', 'woa23']

    @pytest.mark.parametrize('end', ['top', 'bottom'])
    def test_the_blend_hands_over_without_a_gradient_kink(self, end):
        """The raised cosine has zero slope at both ends, so the blended
        profile leaves the cast with the cast's gradient and joins the
        column with the column's: no false turning depth for a ray model.
        A linear weight would add (c_col - c_cast)/span, 0.05 (m/s)/m here."""
        z_cast = np.arange(0.0, 601.0)
        z_col = np.arange(0.0, 1001.0)
        cast = SoundSpeedProfile(depths=z_cast,
                                 sound_speed=1530.0 - 0.01 * z_cast)
        column = SoundSpeedProfile(depths=z_col,
                                   sound_speed=1500.0 + 0.02 * z_col)
        out = ss._blend_cast_onto_column(cast, column)
        z = np.asarray(out.depths)
        c = np.asarray(out.sound_speed)[:, 0]
        top = 600.0 - ss.CAST_BLEND
        if end == 'top':
            i = int(np.flatnonzero(z == top)[0])
            slope, wanted = (c[i + 1] - c[i]) / (z[i + 1] - z[i]), -0.01
        else:
            i = int(np.flatnonzero(z == 600.0)[0])
            slope, wanted = (c[i] - c[i - 1]) / (z[i] - z[i - 1]), 0.02
        assert slope == pytest.approx(wanted, abs=1e-3)

    @pytest.mark.parametrize('cast_depth, deepened', [
        (999.0, True),      # one metre short of the column: it continues
        (1000.0, False),    # as deep as the column: nothing to add
    ])
    def test_a_cast_as_deep_as_the_column_comes_back_unchanged(
            self, woa_cache, cast_depth, deepened):
        cast = _cast([0.0, 500.0, cast_depth])
        deep = uacpy.data.deepen_with_climatology(cast, _WOA_POINT,
                                                  source='local')
        assert (deep is not cast) is deepened
        assert np.asarray(deep.depths)[-1] == 1000.0

    @pytest.mark.parametrize('cast_formula, formula, used', [
        (None, None, 'teos10'),              # no record: the package default
        ('mackenzie', None, 'mackenzie'),    # the cast's own equation
        ('mackenzie', 'unesco', 'unesco'),   # asked for explicitly
    ])
    def test_the_column_is_computed_with_the_casts_equation(
            self, woa_cache, cast_formula, formula, used):
        cast = _cast([0.0, 100.0], formula=cast_formula)
        deep = uacpy.data.deepen_with_climatology(
            cast, _WOA_POINT, source='local', formula=formula)
        column = ss.fetch_ssp(_WOA_POINT, source='local', formula=used)
        assert np.asarray(deep.sound_speed)[-1, 0] == \
            np.asarray(column.sound_speed)[-1, 0]
        assert deep.formula == cast.formula

    def test_the_request_reaches_the_climatology_fetch(self, monkeypatch):
        calls = []

        def record(point, **kw):
            calls.append((point, kw))
            return _cast([0.0, 3000.0], speed=1500.0)
        monkeypatch.setattr(ss, 'fetch_ssp', record)
        uacpy.data.deepen_with_climatology(
            _cast([0.0, 100.0]), (45.6, -6.2), date='2026-07-15',
            resolution='0.25', source='woa23', timeout=5.0,
            max_distance_km=12.5)
        (point, kw), = calls
        assert point == (45.6, -6.2)
        assert (kw['date'], kw['month'], kw['resolution'], kw['source'],
                kw['timeout'], kw['max_distance_km']) == (
            '2026-07-15', None, '0.25', 'woa23', 5.0, 12.5)

    def test_a_column_past_max_distance_km_is_refused(self, woa_cache):
        """The installed column stands at its cell centre, about 59 km
        from (30.9, -40.1): refused under that, read over it."""
        cast = _cast([0.0, 100.0])
        with pytest.raises(DataFetchError, match='past max_distance_km=50'):
            uacpy.data.deepen_with_climatology(cast, (30.9, -40.1),
                                               source='local',
                                               max_distance_km=50.0)
        deep = uacpy.data.deepen_with_climatology(cast, (30.9, -40.1),
                                                  source='local',
                                                  max_distance_km=70.0)
        assert deep.depths[-1] == 1000.0
        with pytest.raises(ConfigurationError,
                           match='^deepen_with_climatology: max_distance_km'):
            uacpy.data.deepen_with_climatology(cast, _WOA_POINT,
                                               source='local',
                                               max_distance_km=-1.0)

    @pytest.mark.parametrize('spelling', ['WOA23', 'Local'])
    def test_a_climatology_source_matches_in_any_case(self, monkeypatch,
                                                       spelling):
        calls = []

        def record(point, **kw):
            calls.append(kw['source'])
            return _cast([0.0, 3000.0], speed=1500.0)
        monkeypatch.setattr(ss, 'fetch_ssp', record)
        uacpy.data.deepen_with_climatology(
            _cast([0.0, 100.0]), (45.6, -6.2), month=7, source=spelling)
        assert calls == [spelling.lower()]

    def test_a_missing_climatology_is_raised_not_skipped(self, woa_cache):
        """Asked to deepen, a point with no installed column refuses rather
        than handing the cast back undeepened."""
        with pytest.raises(DataFetchError,
                           match='WOA23 has no water-column data'):
            uacpy.data.deepen_with_climatology(_cast([0.0, 100.0]),
                                               (-60.0, 100.0), source='local')

    @pytest.mark.parametrize('ssp, kwargs, match', [
        ([(0.0, 1500.0), (100.0, 1490.0)], {}, 'ssp is a list, not a '
                                               'SoundSpeedProfile'),
        (SoundSpeedProfile(depths=[0.0, 100.0],
                           sound_speed=[[1500.0, 1501.0], [1490.0, 1491.0]],
                           ranges=[0.0, 1000.0]), {},
         'ssp holds 2 range columns'),
        (SoundSpeedProfile(depths=[0.0, 100.0], sound_speed=[1500.0, 1490.0]),
         {'source': 'argo'}, "source='argo' is not a climatology source"),
    ])
    def test_what_is_not_one_cast_and_a_climatology_is_refused(
            self, ssp, kwargs, match):
        with pytest.raises(ConfigurationError,
                           match=f'^deepen_with_climatology: {match}'):
            uacpy.data.deepen_with_climatology(ssp, _WOA_POINT, **kwargs)
