"""Tests for the surface-metocean fetchers (wind, waves, sea surface).

The ERDDAP / Copernicus HTTP layers are stubbed with canned responses so these
run offline; ``requires_network`` tests hit the live services.
"""

import pathlib
import re
import urllib.parse
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

# fetch_wind answers in knots; the fake servers below speak NBS's m/s
from uacpy.core.units import mps_to_knots

import uacpy.data as data
from uacpy.data import _http
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data import (
    environment as env_mod, sea_surface, waves as waves_mod, wind_live,
    wind_local, ww3_live,
)
from uacpy.data.sources import SOURCES, DataProvenance
from uacpy.tests._cache_builders import _skip_or_fail
from uacpy.tests.conftest import recorded_warnings

_WIND_CSV = ("time,zlev,latitude,longitude,{var}\n"
             "UTC,m,degrees_north,degrees_east,m s-1\n"
             "2020-01-01T00:00:00Z,10.0,50.0,330.0,{v}\n")
_WW3_CSV = ("time,depth,latitude,longitude,Thgt\n"
            "UTC,m,degrees_north,degrees_east,m\n"
            "2020-01-01T00:00:00Z,0.0,50.0,0.0,{v}\n")


def _selectors(url):
    """(variable, [axis selector values]) from a griddap query URL."""
    query = urllib.parse.unquote(url.split('?', 1)[1])
    return query.split('[', 1)[0], re.findall(r'\[\(([^)]*)\)\]', query)


def _nbs_server(values):
    """Stub of the real ``noaacwBlendedWinds6hr`` griddap: only the variables
    in ``values`` exist, 4 axes (time, zlev, latitude, longitude), longitude
    axis [0.0, 359.75]."""
    def fake(url, *, timeout=60.0, verbose=False, source='data',
             user_agent='uacpy'):
        var, sel = _selectors(url)
        if var not in values:
            raise DataFetchError(
                f"HTTP 404: Query error: variable={var} wasn't found "
                f"in datasetID=noaacwBlendedWinds6hr.")
        if len(sel) != 4:
            raise DataFetchError(
                "HTTP 400: Query error: Constraint does not match the 4 axes "
                "[time][zlev][latitude][longitude].")
        lon = float(sel[3])
        if not 0.0 <= lon < 360.0:
            raise DataFetchError(
                f"HTTP 404: Query error: longitude={lon} is outside the axis "
                f"actual_range [0.0, 359.75].")
        return _WIND_CSV.format(var=var, v=values[var]).encode()
    return fake


def _ww3_server(v):
    """Stub of the real PacIOOS ``ww3_global`` griddap: variable ``Thgt`` with
    4 axes (time, depth, latitude, longitude), longitude axis [0.0, 359.5]."""
    def fake(url, *, timeout=60.0, verbose=False, source='data',
             user_agent='uacpy'):
        var, sel = _selectors(url)
        if var != 'Thgt':
            raise DataFetchError(
                f"HTTP 404: Query error: variable={var} wasn't found in "
                f"datasetID=ww3_global.")
        if len(sel) != 4:
            raise DataFetchError(
                "HTTP 400: Query error: Constraint does not match the 4 axes "
                "[time][depth][latitude][longitude].")
        lon = float(sel[3])
        if not 0.0 <= lon < 360.0:
            raise DataFetchError(
                f"HTTP 404: Query error: longitude={lon} is outside the axis "
                f"actual_range [0.0, 359.5].")
        return _WW3_CSV.format(v=v).encode()
    return fake


# ── wind (live NBS) ───────────────────────────────────────────────────────────

def test_fetch_wind_real_nbs_schema(monkeypatch):
    # The real dataset exposes only u_wind / v_wind → √(3² + 4²) = 5 m/s.
    monkeypatch.setattr(wind_live, 'http_get',
                        _nbs_server({'u_wind': 3.0, 'v_wind': 4.0}))
    assert wind_live.fetch_wind((50.0, 0.0), date='2020-01-01') == pytest.approx(mps_to_knots(5.0))


def test_fetch_wind_western_longitude(monkeypatch):
    # lon=-30 must be sent as 330 on the [0, 360) axis.
    monkeypatch.setattr(wind_live, 'http_get',
                        _nbs_server({'u_wind': 3.0, 'v_wind': 4.0}))
    assert wind_live.fetch_wind((45.0, -30.0), date='2020-01-15') == pytest.approx(mps_to_knots(5.0))


def test_fetch_wind_scalar_speed_tolerance(monkeypatch):
    # A host exposing a scalar speed variable is still honoured first.
    monkeypatch.setattr(wind_live, 'http_get', _nbs_server({'windspeed': 7.3}))
    assert wind_live.fetch_wind((50.0, 0.0), date='2020-01-01') == pytest.approx(mps_to_knots(7.3))


def test_fetch_wind_generic_uv_fallback(monkeypatch):
    monkeypatch.setattr(wind_live, 'http_get', _nbs_server({'u': 3.0, 'v': 4.0}))
    assert wind_live.fetch_wind((50.0, 0.0), date='2020-01-01') == pytest.approx(mps_to_knots(5.0))


def _cached_wind(monkeypatch, speed=6.0):
    """Stub the cached NBS climatology: ``speed`` m/s in a 0.25° cell over
    1991-2020."""
    from uacpy.data import wind_local
    monkeypatch.setattr(wind_local, 'wind_speed', lambda point, date: speed)
    monkeypatch.setattr(wind_local, 'wind_cell', lambda point: (50.125, 0.125))
    monkeypatch.setattr(wind_local, 'climatology_period',
                        lambda: '1991-2020 (climatology)')


@pytest.mark.parametrize('live_answers', [True, False])
def test_fetch_wind_auto_reads_live_else_the_climatology_with_its_offset(
        monkeypatch, live_answers):
    """source='auto': the live NBS wind for the date; when it gives none,
    the cached monthly climatology, with one ProvenanceWarning stating the
    time offset (the month's mean, not the day's)."""
    from uacpy.core.exceptions import ProvenanceWarning
    _cached_wind(monkeypatch)
    monkeypatch.setattr(wind_live, 'http_get', _nbs_server(
        {'u_wind': 3.0, 'v_wind': 4.0} if live_answers
        else {'u_wind': 'NaN', 'v_wind': 'NaN'}))
    with recorded_warnings() as caught:
        speed = wind_live.fetch_wind((50.0, 0.0), date='2020-07-15',
                                     source='auto')
    said = [str(w.message) for w in caught
            if issubclass(w.category, ProvenanceWarning)
            and 'NBS live gave no wind' in str(w.message)]
    if live_answers:
        assert speed == pytest.approx(mps_to_knots(5.0)) and not said
    else:
        assert speed == pytest.approx(mps_to_knots(6.0))
        assert len(said) == 1, said
        assert ('NBS live gave no wind for 2020-07-15' in said[0]
                and 'the month 07, 1991-2020 (climatology) mean' in said[0])


@pytest.mark.parametrize('live_answers', [True, False])
def test_the_wind_transect_takes_auto_as_fetch_wind_does(monkeypatch,
                                                         live_answers):
    """source='auto' on the transect: live NBS at each waypoint, else the
    cached climatology, the time offset stated in the call's one
    ProvenanceWarning."""
    from uacpy.core.exceptions import ProvenanceWarning
    _cached_wind(monkeypatch)
    monkeypatch.setattr(wind_live, 'http_get', _nbs_server(
        {'u_wind': 3.0, 'v_wind': 4.0} if live_answers
        else {'u_wind': 'NaN', 'v_wind': 'NaN'}))
    with recorded_warnings() as caught:
        track = wind_live.fetch_wind_transect(
            (50.0, 0.0), (50.0, 0.1), date='2020-07-15', n_points=2,
            source='auto')
    said = [str(w.message) for w in caught
            if issubclass(w.category, ProvenanceWarning)
            and 'NBS live gave no wind' in str(w.message)]
    want = mps_to_knots(5.0 if live_answers else 6.0)
    assert track.data.tolist() == pytest.approx([want, want])
    if live_answers:
        assert not said
    else:
        assert len(said) == 1, said
        assert ('fetch_wind_transect: NBS live gave no wind for 2020-07-15'
                in said[0])


def test_fetch_wind_auto_with_neither_source_raises(monkeypatch):
    from uacpy.data import wind_local

    def no_cache(point, date):
        raise ConfigurationError('NBS wind climatology not installed')
    monkeypatch.setattr(wind_local, 'wind_speed', no_cache)
    monkeypatch.setattr(wind_live, 'http_get',
                        _nbs_server({'u_wind': 'NaN', 'v_wind': 'NaN'}))
    with pytest.raises(DataFetchError, match='no wind'):
        wind_live.fetch_wind((50.0, 0.0), date='2020-07-15', source='auto')


def test_an_unreachable_nbs_server_is_asked_once(monkeypatch):
    """Every wind variable is its own request: a server that cannot be
    reached at all ends the search at the first, with the transport's own
    reason, instead of one retry line per variable name."""
    from uacpy.data._http import ServiceUnreachableError
    asked = []

    def unreachable(url, **kw):
        asked.append(url)
        raise ServiceUnreachableError("Could not reach coastwatch: timed out.")
    monkeypatch.setattr(wind_live, 'http_get', unreachable)
    with pytest.raises(ServiceUnreachableError, match='Could not reach'):
        wind_live.fetch_wind((50.0, 0.0), date='2020-01-01')
    assert len(asked) == 1


def test_fetch_wind_land_raises(monkeypatch):
    monkeypatch.setattr(wind_live, 'http_get',
                        _nbs_server({'u_wind': 'NaN', 'v_wind': 'NaN'}))
    with pytest.raises(DataFetchError, match='no wind'):
        wind_live.fetch_wind((50.0, 0.0), date='2020-01-01')


def test_fetch_wind_bad_source_raises():
    """Both public fetchers list the three sources they take; the per-point
    reader under them takes the two concrete ones."""
    three = r"wind source must be one of \('nbs', 'local', 'auto'\); got 'nope'"
    with pytest.raises(ConfigurationError, match=three) as caught:
        wind_live.fetch_wind((50.0, 0.0), date='2020-01-01', source='nope')
    assert "'auto' (live, then the climatology)" in caught.value.remediation
    with pytest.raises(ConfigurationError, match=three):
        wind_live.fetch_wind_transect((50.0, 0.0), (50.0, 0.1),
                                      date='2020-01-01', source='nope')
    with pytest.raises(ConfigurationError,
                       match=r"wind source must be one of \('nbs', 'local'\); "
                             r"got 'auto'"):
        wind_live._wind_at((50.0, 0.0), date='2020-01-01', source='auto')


def test_fetch_wind_names_the_live_source_by_its_catalogue_id(monkeypatch):
    """The id a provenance record carries is the id the fetcher takes; the
    transport ('erddap') is not a source name."""
    from uacpy.data.sources import SOURCES
    monkeypatch.setattr(wind_live, 'http_get',
                        _nbs_server({'u_wind': 3.0, 'v_wind': 4.0}))
    assert 'nbs' in SOURCES
    assert wind_live.fetch_wind((50.0, 0.0), date='2020-01-01',
                                source='nbs') == pytest.approx(mps_to_knots(5.0))
    with pytest.raises(ConfigurationError, match='wind source'):
        wind_live.fetch_wind((50.0, 0.0), date='2020-01-01', source='erddap')


def test_fetch_wind_transect(monkeypatch):
    monkeypatch.setattr(wind_live, 'http_get',
                        _nbs_server({'u_wind': 0.0, 'v_wind': 6.0}))
    track = wind_live.fetch_wind_transect(
        (50.0, 0.0), (50.5, 0.5), date='2020-01-01', n_points=3)
    assert track.data == pytest.approx([mps_to_knots(6.0)] * 3)
    assert track.ranges.shape == (3,)
    assert (track.lats[0], track.lons[0]) == (50.0, 0.0)
    # One record per waypoint, each with the step read.
    assert len(track.provenance) == 3
    assert {p.requested_date for p in track.provenance} == {'2020-01-01'}
    assert {p.data_date for p in track.provenance} == {'2020-01-01T00:00:00Z'}
    pytest.importorskip('xarray')
    ds = track.to_xarray()
    assert ds['data'].dims == ('range',)
    assert ds['data'].attrs['units'] == 'kn'
    assert ds['lat'].dims == ('range',)
    back = type(track).from_xarray(ds)
    assert back.data == pytest.approx([mps_to_knots(6.0)] * 3)
    assert back.quantity == 'wind_speed'


# ── wind (cached climatology) ─────────────────────────────────────────────────

@pytest.fixture
def wind_cache(tmp_path, monkeypatch):
    root = tmp_path / 'wind_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    wind_local._CLIM.clear()
    wdir = root / 'wind'; wdir.mkdir(parents=True)
    lat = np.linspace(-89.5, 89.5, 12)
    lon = np.linspace(-179.5, 179.5, 24)
    speed = np.full((12, lat.size, lon.size), np.nan)
    speed[2, 6, 12] = 8.5                        # March, near (0, 0)
    np.savez_compressed(wdir / wind_local.WIND_FILE, lat=lat, lon=lon,
                        speed=speed,
                        years=np.arange(1991, 2021, dtype=np.int32))
    return root


def test_wind_local_reads_climatology(wind_cache):
    # Nearest cell to (0.6, 0.6) in March is index (6, 12) = 8.5 m/s.
    assert wind_local.wind_speed((0.6, 0.6), date='2021-03-15') == pytest.approx(8.5)


def test_wind_local_land_raises(wind_cache):
    with pytest.raises(DataFetchError, match='land'):
        wind_local.wind_speed((0.6, 0.6), date='2021-07-15')   # July = NaN


def test_wind_local_missing_cache_names_flag(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    wind_local._CLIM.clear()
    with pytest.raises(ConfigurationError, match='install.sh --data wind'):
        wind_local.wind_speed((0.6, 0.6), date='2021-03-15')


def test_fetch_wind_local_dispatch(wind_cache):
    assert data.fetch_wind((0.6, 0.6), date='2021-03-15',
                           source='local') == pytest.approx(mps_to_knots(8.5))


def test_a_climatology_wind_transect_is_dated_by_its_month_and_period(
        wind_cache):
    """The cached climatology is not the day's wind: the transect's record
    says which month and reference period it read, as the point read's
    does."""
    track = data.fetch_wind_transect((0.6, 0.6), (0.7, 0.7), n_points=2,
                                     date='2021-03-15', source='local')
    assert [p.data_date for p in track.provenance] == \
        ['month 03, 1991-2020 (climatology)'] * 2
    assert [p.requested_date for p in track.provenance] == ['2021-03-15'] * 2
    _speed, point = wind_live._wind_at((0.6, 0.6), date='2021-03-15',
                                      source='local')
    assert point == track.provenance[0]


def test_an_auto_wind_transect_keeps_one_waypoint_per_climatology_cell(
        tmp_path, monkeypatch):
    # A 1° climatology with nodes at half degrees: 0.2 → 3.2 °E along the
    # equator crosses the cells of 0.5, 1.5, 2.5 and 3.5 °E.
    root = tmp_path / 'wind_1deg'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    wind_local._CLIM.clear()
    wdir = root / 'wind'; wdir.mkdir(parents=True)
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.linspace(-179.5, 179.5, 360)
    np.savez_compressed(wdir / wind_local.WIND_FILE, lat=lat, lon=lon,
                        speed=np.full((12, lat.size, lon.size), 8.5),
                        years=np.arange(1991, 2021, dtype=np.int32))
    track = data.fetch_wind_transect((0.0, 0.2), (0.0, 3.2), date='2021-03-15',
                                     n_points='auto', source='local')
    assert [p.data_point[1] for p in track.provenance] == \
        pytest.approx([0.5, 1.5, 2.5, 3.5])
    assert (track.lons[0], track.lons[-1]) == pytest.approx((0.2, 3.2))


def test_an_auto_wind_transect_on_the_live_service_is_refused(monkeypatch):
    calls = []
    monkeypatch.setattr(wind_live, 'http_get',
                        lambda *a, **k: calls.append(a))
    with pytest.raises(ConfigurationError, match="source='local'"):
        data.fetch_wind_transect((0.0, 0.2), (0.0, 3.2), date='2021-03-15',
                                 n_points='auto')
    assert calls == []


def test_the_wind_source_matches_in_any_case(wind_cache):
    assert data.fetch_wind((0.6, 0.6), date='2021-03-15',
                           source='LOCAL') == pytest.approx(mps_to_knots(8.5))
    track = data.fetch_wind_transect((0.6, 0.6), (0.7, 0.7), n_points=2,
                                     date='2021-03-15', source='Local')
    assert track.data == pytest.approx(mps_to_knots(8.5))


@pytest.mark.parametrize('spelling, order', [
    ('AUTO', ('waverys', 'ww3')), ('WW3', ('ww3',)),
    (('WAVERYS', 'Ww3'), ('waverys', 'ww3'))])
def test_the_wave_source_matches_in_any_case(monkeypatch, spelling, order):
    tried = []

    def record(src, backend, where, request, **kw):
        tried.append(src)
        raise DataFetchError('stubbed')
    monkeypatch.setattr(waves_mod._WAVE_CHAIN.__class__, 'fetch',
                        lambda self, *a, **kw: record(*a, **kw))
    with pytest.raises(DataFetchError, match='stubbed'):
        waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01', source=spelling)
    assert tuple(tried) == order


@pytest.mark.parametrize('fetch, spec, match', [
    ('fetch_waves', 'local', "fetch_waves: unknown wave source 'local'"),
    ('fetch_waves', ('ww3', 'nope'), "fetch_waves: unknown wave source 'nope'"),
    ('fetch_sea_surface', 'nope',
     "fetch_sea_surface: unknown sea surface source 'nope'"),
    ('fetch_sea_surface', ('auto', 'ww3'),
     "(?s)fetch_sea_surface: unknown sea surface source 'auto'.*pass it "
     "alone"),
])
def test_an_unknown_sea_state_source_is_refused_before_any_request(
        monkeypatch, fetch, spec, match):
    """Wave sources have no cached twin, so 'local' is no wave preset; the
    sea surface's own 'local' is the cached wind climatology."""
    monkeypatch.setattr(ww3_live, 'http_get',
                        lambda *a, **k: pytest.fail('a request was made'))
    module = waves_mod if fetch == 'fetch_waves' else sea_surface
    kw = {} if fetch == 'fetch_waves' else {'rmax': 5000.0}
    with pytest.raises(ConfigurationError, match=match):
        getattr(module, fetch)((50.0, 0.0), date='2020-01-01', source=spec,
                               **kw)


# ── waves ─────────────────────────────────────────────────────────────────────

def _ww3_hs(point):
    """The WaveWatch III wave height at ``point``, through fetch_waves."""
    return waves_mod.fetch_waves(point, date='2020-01-01', source='ww3').hs


def test_ww3_wave_height(monkeypatch):
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server(2.4))
    assert _ww3_hs((50.0, 0.0)) == pytest.approx(2.4)


def test_the_one_line_ww3_reader_is_gone():
    # fetch_waves(source='ww3').hs is the one spelling of a WW3 read.
    assert not hasattr(ww3_live, 'fetch_hs')


@pytest.mark.parametrize('value, answers', [(0.0, True), (-999.0, False)],
                         ids=['calm', 'negative-fill'])
def test_a_negative_wave_height_reads_as_no_value(monkeypatch, value, answers):
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server(value))
    if answers:
        assert _ww3_hs((50.0, 0.0)) == value
    else:
        with pytest.raises(DataFetchError, match='no wave height'):
            _ww3_hs((50.0, 0.0))


@pytest.mark.parametrize('value, answers', [(0.0, True), (-999.0, False)],
                         ids=['calm', 'negative-fill'])
def test_a_negative_scalar_wind_speed_reads_as_no_value(monkeypatch, value,
                                                        answers):
    monkeypatch.setattr(wind_live, 'http_get', _nbs_server({'windspeed': value}))
    if answers:
        assert wind_live.fetch_wind((50.0, 0.0), date='2020-01-01') == value
    else:
        with pytest.raises(DataFetchError, match='no wind speed'):
            wind_live.fetch_wind((50.0, 0.0), date='2020-01-01')


def test_ww3_western_longitude(monkeypatch):
    # lon=-158 must be sent as 202 on the [0, 360) axis.
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server(2.4))
    assert _ww3_hs((21.0, -158.0)) == pytest.approx(2.4)


def test_ww3_land_raises(monkeypatch):
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server('NaN'))
    with pytest.raises(DataFetchError, match='no wave height'):
        _ww3_hs((50.0, 0.0))


def test_ww3_network_failure_is_named_not_called_land(monkeypatch):
    def down(url, **kw):
        raise DataFetchError("Could not reach the host: timed out")
    monkeypatch.setattr(ww3_live, 'http_get', down)
    with pytest.raises(DataFetchError, match='timed out'):
        _ww3_hs((50.0, 0.0))


def _ww3_transport(monkeypatch, reply):
    """Every WaveWatch III request ends in ``reply`` (an exception to
    raise) below the real ``http_get``, with no waiting between retries."""
    def urlopen(request, timeout=None):
        raise reply(request.full_url)

    monkeypatch.setattr(_http.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(_http.time, 'sleep', lambda seconds: None)


def _no_such_host(url):
    import socket
    import urllib.error
    return urllib.error.URLError(socket.gaierror(
        socket.EAI_NONAME, 'Name or service not known'))


def _unavailable(url):
    import urllib.error
    return urllib.error.HTTPError(url, 503, 'Service Unavailable', {}, None)


def test_ww3_not_reached_on_any_variable_is_an_unreachable_service(
        monkeypatch):
    """Every variable request failing in transport says nothing about the
    point, so the error keeps the transport class."""
    _ww3_transport(monkeypatch, _no_such_host)
    with pytest.raises(_http.ServiceUnreachableError,
                       match='Could not resolve'):
        _ww3_hs((50.0, 0.0))


def test_ww3_unavailable_on_every_variable_keeps_the_status(monkeypatch):
    _ww3_transport(monkeypatch, _unavailable)
    with pytest.raises(DataFetchError, match='HTTP 503') as raised:
        _ww3_hs((50.0, 0.0))
    assert _http.unavailable_status(raised.value) == 503


def test_a_sea_surface_chain_names_an_unreachable_ww3(monkeypatch):
    """source=('ww3', 'nbs') with the WaveWatch III host down: the wind
    answers and the one notice says ww3 was skipped."""
    record = DataProvenance(source=SOURCES['nbs'], data_point=(50.0, 0.125),
                            data_date='2020-01-01T00:00:00Z',
                            requested_point=(50.0, 0.0),
                            requested_date='2020-01-01', point_kind='cell',
                            cell_size_deg=0.25)
    monkeypatch.setattr(wind_live, '_wind_at',
                        lambda point, **kw: (10.0, record))
    _ww3_transport(monkeypatch, _no_such_host)
    with recorded_warnings() as rec:
        alt = sea_surface.fetch_sea_surface(
            (50.0, 0.0), date='2020-01-01', rmax=5000.0, n_points=32,
            rng=np.random.default_rng(2), source=('ww3', 'nbs'))
    assert alt.data_sources == (record,)
    named = [w for w in rec if "'ww3'" in str(w.message)]
    assert len(named) == 1 and "'nbs'" in str(named[0].message)


def test_fetch_waves_auto_falls_to_ww3(monkeypatch):
    # Copernicus unavailable → 'auto' falls through to WW3.
    def no_copernicus(point, **kw):
        raise DataFetchError("no login")
    monkeypatch.setattr('uacpy.data.copernicus.fetch_waves_operational',
                        no_copernicus)
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server(1.8))
    out = waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01')
    assert type(out) is waves_mod.SeaStateRecord
    assert out.hs == pytest.approx(1.8) and out.tp is None
    assert out.provenance.source.id == 'ww3'
    assert out.provenance.requested_date == '2020-01-01'


@pytest.mark.parametrize('source, notices', [('ww3', 1), ('waverys', 0)])
def test_a_max_days_wavewatch_does_not_read_is_announced(monkeypatch, source,
                                                         notices):
    """WaveWatch III reads the field at date= itself, with no tolerance, so
    a max_days= it answers changed nothing and says so; WAVERYS reads it."""
    from uacpy.core.exceptions import FallbackWarning
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server(1.8))
    monkeypatch.setattr('uacpy.data.copernicus.fetch_waves_operational',
                        lambda point, **kw: _waves_record(1.2))
    with recorded_warnings() as caught:
        waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01', source=source,
                              max_days=5)
    unused = [w for w in caught if issubclass(w.category, FallbackWarning)
              and 'max_days=5 was not used' in str(w.message)]
    assert len(unused) == notices


_MIRROR = 'https://erddap.example.org/erddap/griddap'


def _recording(server, urls):
    """``server`` that also records every URL it is asked for."""
    def fake(url, **kw):
        urls.append(url)
        return server(url, **kw)
    return fake


@pytest.mark.parametrize('base_url, root', [
    (None, 'https://coastwatch.noaa.gov/erddap/griddap/'),
    (_MIRROR, _MIRROR + '/'), (_MIRROR + '/', _MIRROR + '/')])
def test_the_nbs_requests_go_to_base_url(monkeypatch, base_url, root):
    """``base_url=None`` reads the module constant; a mirror receives every
    request of the point and the transect fetch."""
    urls = []
    monkeypatch.setattr(wind_live, 'http_get', _recording(
        _nbs_server({'u_wind': 3.0, 'v_wind': 4.0}), urls))
    assert wind_live.fetch_wind((50.0, 0.0), date='2020-01-01',
                                base_url=base_url) == pytest.approx(
                                    mps_to_knots(5.0))
    wind_live.fetch_wind_transect((50.0, 0.0), (50.5, 0.5),
                                  date='2020-01-01', n_points=2,
                                  base_url=base_url)
    assert len(urls) == 6
    assert all(u.startswith(root + 'noaacwBlendedWinds6hr') for u in urls)


@pytest.mark.parametrize('fetch', ['fetch_wind', 'fetch_wind_transect'])
def test_a_base_url_the_cached_wind_does_not_read_is_refused(monkeypatch,
                                                              fetch):
    monkeypatch.setattr(wind_live, 'http_get',
                        lambda *a, **k: pytest.fail('a request was made'))
    ends = ((50.0, 0.0),) if fetch == 'fetch_wind' else ((50.0, 0.0),
                                                         (50.5, 0.5))
    with pytest.raises(ConfigurationError,
                       match=r"base_url= is the NBS ERDDAP griddap root"):
        getattr(wind_live, fetch)(*ends, date='2020-01-01', source='local',
                                  base_url=_MIRROR)


@pytest.mark.parametrize('base_url, root', [
    (None, 'https://pae-paha.pacioos.hawaii.edu/erddap/griddap/'),
    (_MIRROR, _MIRROR + '/')])
def test_the_wavewatch_request_goes_to_base_url(monkeypatch, base_url, root):
    urls = []
    monkeypatch.setattr(ww3_live, 'http_get',
                        _recording(_ww3_server(2.4), urls))
    out = waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01', source='ww3',
                                base_url=base_url)
    assert out.hs == pytest.approx(2.4)
    assert urls and all(u.startswith(root + 'ww3_global') for u in urls)


def test_a_base_url_no_wave_source_reads_is_refused(monkeypatch):
    monkeypatch.setattr('uacpy.data.copernicus.fetch_waves_operational',
                        lambda point, **kw: pytest.fail('a fetch was made'))
    with pytest.raises(ConfigurationError,
                       match=r"only source 'ww3' reads; source='waverys'"):
        waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01',
                              source='waverys', base_url=_MIRROR)


@pytest.mark.parametrize('copernicus, notices', [(True, 1), (False, 0)])
def test_a_base_url_waverys_answered_for_is_announced(monkeypatch,
                                                      copernicus, notices):
    """``'auto'`` reads WAVERYS first, which takes no base_url: when it
    answers, the mirror changed nothing and a notice says so."""
    from uacpy.core.exceptions import FallbackWarning

    def waverys(point, **kw):
        if not copernicus:
            raise DataFetchError("no login")
        return _waves_record(1.2)
    monkeypatch.setattr('uacpy.data.copernicus.fetch_waves_operational',
                        waverys)
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server(1.8))
    with recorded_warnings() as caught:
        waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01',
                              base_url=_MIRROR)
    unused = [w for w in caught if issubclass(w.category, FallbackWarning)
              and f"base_url={_MIRROR!r} was not used" in str(w.message)]
    assert len(unused) == notices


def test_the_sea_state_saves_and_loads_with_its_provenance(tmp_path):
    record = _waves_record(1.2, source='ww3')
    path = tmp_path / 'sea.npz'
    np.savez(path, **record.to_dict())
    back = waves_mod.SeaStateRecord.from_dict(dict(np.load(path,
                                                           allow_pickle=True)))
    assert float(back.hs) == 1.2 and float(back.tp) == 8.0
    assert back.provenance.source is record.provenance.source
    assert back.provenance.requested_date == '2020-01-01'


def test_fetch_waves_bad_source_raises():
    with pytest.raises(ConfigurationError, match='wave source'):
        waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01', source='nope')


def test_the_wave_source_tokens_are_the_catalogue_ids(monkeypatch):
    from uacpy.data import SOURCES
    assert waves_mod.WAVE_SOURCES == ('waverys', 'ww3')
    assert all(name in SOURCES for name in waves_mod.WAVE_SOURCES)
    record = _waves_record(1.2)
    monkeypatch.setattr('uacpy.data.copernicus.fetch_waves_operational',
                        lambda point, **kw: record)
    out = waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01',
                                source='waverys')
    assert out.provenance is record.provenance
    with pytest.raises(ConfigurationError, match="'copernicus'"):
        waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01',
                              source='copernicus')


@pytest.mark.parametrize('fetch', ['fetch_waves', 'fetch_sea_surface'])
def test_a_sea_state_fetch_gives_one_notice_named_after_the_call(monkeypatch,
                                                                 fetch):
    """One summary warning per fetch call, named after the function the user
    called, whatever backend gave each note."""
    import warnings
    from uacpy.core.exceptions import ProvenanceWarning
    from uacpy.data._provenance_notice import provenance_notice

    def noted(point, **kw):
        provenance_notice("fetch_waves_operational: the data come from a "
                          "neighbour cell. Pass max_distance_km= to refuse.")
        provenance_notice("fetch_waves_operational: the data are dated "
                          "2020-01-05. Pass max_days= to refuse.")
        return _waves_record(2.1)

    monkeypatch.setattr('uacpy.data.copernicus.fetch_waves_operational', noted)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        if fetch == 'fetch_waves':
            waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01',
                                  source='waverys')
        else:
            sea_surface.fetch_sea_surface(
                (50.0, 0.0), date='2020-01-01', rmax=5000.0, n_points=32,
                rng=np.random.default_rng(1), source='waverys')
    notices = [str(w.message) for w in rec
               if issubclass(w.category, ProvenanceWarning)]
    assert len(notices) == 1, notices
    assert notices[0].startswith(f'{fetch}: 2 note(s)')


def _waves_record(hs, source='waverys'):
    """What ``fetch_waves`` returns: the height and its provenance record."""
    from uacpy.data import SOURCES, DataProvenance
    return waves_mod.SeaStateRecord(
        hs=hs, tp=8.0, provenance=DataProvenance(source=SOURCES[source],
                                                 requested_point=(50.0, 0.0),
                                                 requested_date='2020-01-01'))


# ── sea surface ───────────────────────────────────────────────────────────────

def test_hs_to_pm_wind_answers_in_knots():
    # Inverts the Pierson-Moskowitz Hs = coeff·U² (U in m/s), so it must
    # round-trip against whatever coefficient the module carries, in knots.
    from uacpy.core.units import mps_to_knots
    for u in (5.0, 10.0, 18.0):
        hs = sea_surface._PM_HS_COEFF * u ** 2
        assert sea_surface.hs_to_pm_wind(hs) == pytest.approx(mps_to_knots(u))
    assert sea_surface.hs_to_pm_wind(-1.0) == 0.0        # clamped, not NaN


def test_the_pm_wind_of_a_wave_height_raises_that_height_in_generate_sea_surface():
    # The documented use: feed hs_to_pm_wind straight into the generator,
    # which takes knots; the realisations' mean 4·rms is the Hs asked for.
    from uacpy.core.altimetry import generate_sea_surface
    rng = np.random.default_rng(3)
    wind_kn = sea_surface.hs_to_pm_wind(2.0)
    hs = [4.0 * np.std(generate_sea_surface(20000.0, wind_kn, rng=rng)[:, 1])
          for _ in range(10)]
    assert np.mean(hs) == pytest.approx(2.0, rel=0.1)


def test_fetch_sea_surface_from_waves(monkeypatch):
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: _waves_record(2.1))
    alt = sea_surface.fetch_sea_surface(
        (50.0, 0.0), date='2020-01-01', rmax=5000.0, n_points=64,
        rng=np.random.default_rng(1))
    assert alt.data_sources[0].source.id == 'waverys'
    assert alt.ranges.shape == alt.heights.shape == (64,)
    assert np.all(np.isfinite(alt.heights))
    assert alt.ranges[0] == 0.0 and alt.ranges[-1] == pytest.approx(5000.0)


def test_fetch_sea_surface_wind_fallback(monkeypatch):
    """The wind answers, and the surface carries the reading's own record —
    the 0.25° cell read included, as fetch_wind_transect's records of the
    same reading do."""
    record = DataProvenance(source=SOURCES['nbs'], data_point=(50.0, 0.125),
                            data_date='2020-01-01T00:00:00Z',
                            requested_point=(50.0, 0.0),
                            requested_date='2020-01-01', point_kind='cell',
                            cell_size_deg=0.25)
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: (_ for _ in ()).throw(DataFetchError("no waves")))
    monkeypatch.setattr(wind_live, '_wind_at',
                        lambda point, **kw: (10.0, record))
    alt = sea_surface.fetch_sea_surface(
        (50.0, 0.0), date='2020-01-01', rmax=5000.0, n_points=32,
        rng=np.random.default_rng(2))
    assert alt.data_sources == (record,) and alt.ranges.size == 32


@pytest.mark.parametrize('max_days, notices', [(5, 1), (None, 0)])
def test_a_max_days_the_wind_does_not_read_is_announced(monkeypatch,
                                                        max_days, notices):
    """Only WAVERYS reads max_days; when the wind answers the sea surface,
    a max_days= given changed nothing and says so."""
    from uacpy.core.exceptions import FallbackWarning
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: (_ for _ in ()).throw(
                            DataFetchError("no waves")))
    monkeypatch.setattr(wind_live, '_wind_at', lambda point, **kw: (
        10.0, DataProvenance(source=SOURCES['nbs'],
                             requested_point=tuple(point))))
    with recorded_warnings() as caught:
        sea_surface.fetch_sea_surface(
            (50.0, 0.0), date='2020-01-01', rmax=5000.0, n_points=32,
            rng=np.random.default_rng(2), max_days=max_days)
    unused = [w for w in caught if issubclass(w.category, FallbackWarning)
              and 'max_days=5 was not used: the NBS wind answered'
              in str(w.message)]
    assert len(unused) == notices


def test_a_sea_surface_draws_from_the_generator_it_is_given(monkeypatch):
    """``rng=`` like every other drawing function: equal generators give
    equal surfaces, and the generator is the one drawn from."""
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: _waves_record(2.1))
    kw = dict(date='2020-01-01', rmax=5000.0, n_points=64)
    a = sea_surface.fetch_sea_surface((50.0, 0.0), rng=np.random.default_rng(9),
                                      **kw)
    b = sea_surface.fetch_sea_surface((50.0, 0.0), rng=np.random.default_rng(9),
                                      **kw)
    np.testing.assert_array_equal(a.heights, b.heights)
    shared = np.random.default_rng(9)
    first = sea_surface.fetch_sea_surface((50.0, 0.0), rng=shared, **kw)
    second = sea_surface.fetch_sea_surface((50.0, 0.0), rng=shared, **kw)
    np.testing.assert_array_equal(first.heights, a.heights)
    assert not np.array_equal(second.heights, first.heights)
    import inspect
    assert 'seed' not in inspect.signature(
        sea_surface.fetch_sea_surface).parameters


def test_fetch_sea_surface_returns_an_altimetry_carrying_its_provenance(
        monkeypatch):
    from uacpy.core.altimetry import Altimetry
    from uacpy.data import DataProvenance
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: _waves_record(2.0))
    alt = sea_surface.fetch_sea_surface(
        (50.0, 0.0), date='2020-01-01', rmax=5000.0, n_points=32,
        rng=np.random.default_rng(1))
    assert isinstance(alt, Altimetry)
    (prov,) = alt.data_sources
    assert isinstance(prov, DataProvenance)
    assert prov.source.id == 'waverys'
    assert prov.requested_date == '2020-01-01'
    assert alt.ranges[-1] == pytest.approx(5000.0)
    with pytest.raises(TypeError, match='max_range'):
        sea_surface.fetch_sea_surface(
            (50.0, 0.0), date='2020-01-01', max_range=5000.0)


def test_fetch_sea_surface_local_reads_the_cached_climatology(wind_cache,
                                                              monkeypatch):
    """source='local' must reach the installed wind grid without the network."""
    def boom(url, **kw):
        raise AssertionError(f"network call in a local sea-state fetch: {url}")

    monkeypatch.setattr(wind_live, 'http_get', boom)
    alt = sea_surface.fetch_sea_surface(
        (0.6, 0.6), date='2021-03-15', rmax=5000.0, n_points=32,
        rng=np.random.default_rng(3),
        source='local')
    assert alt.data_sources[0].source.id == 'nbs' and alt.ranges.size == 32


def test_fetch_sea_surface_auto_falls_back_to_the_climatology(wind_cache,
                                                              monkeypatch):
    """'auto' ends on the cached climatology when waves and live wind fail."""
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: (_ for _ in ()).throw(DataFetchError("no waves")))
    monkeypatch.setattr(
        wind_live, '_wind_speed',
        lambda *a, **kw: (_ for _ in ()).throw(DataFetchError("erddap down")))
    alt = sea_surface.fetch_sea_surface(
        (0.6, 0.6), date='2021-03-15', rmax=5000.0, n_points=32,
        rng=np.random.default_rng(4),
        source='auto')
    assert alt.data_sources[0].source.id == 'nbs' and alt.ranges.size == 32


def test_fetch_environment_altimetry_local(wind_cache, monkeypatch):
    """The installed wind climatology is reachable through fetch_environment."""
    def boom(url, **kw):
        raise AssertionError(f"network call in a local sea-state fetch: {url}")

    monkeypatch.setattr(wind_live, 'http_get', boom)
    env = env_mod.fetch_environment(
        (0.6, 0.6), bathymetry=2000.0, ssp=1500.0, date='2021-03-15',
        transect_to=(0.9, 0.9), altimetry_sources='local',
        altimetry_n_points=32, altimetry_rng=np.random.default_rng(5))
    assert [s.source.id for s in env.altimetry.data_sources] == ['nbs']
    (nbs,) = [s for s in env.data_sources if s.source.id == 'nbs']
    assert nbs.data_date == 'month 03, 1991-2020 (climatology)'
    assert nbs.requested_date == '2021-03-15'


def test_live_and_climatology_wind_provenance_differ(dated_wind_cache,
                                                     monkeypatch):
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: (_ for _ in ()).throw(DataFetchError("no waves")))
    monkeypatch.setattr(wind_live, '_wind_speed',
                        lambda *a, **kw: (7.0, None, '2021-03-15T00:00:00Z'))
    kw = dict(date='2021-03-15', rmax=5000.0, n_points=32,
              rng=np.random.default_rng(4))
    (live,) = sea_surface.fetch_sea_surface(
        (0.6, 0.6), source='nbs', **kw).data_sources
    (clim,) = sea_surface.fetch_sea_surface(
        (0.6, 0.6), source='local', **kw).data_sources
    assert live.source.id == clim.source.id == 'nbs'
    assert live.data_date == '2021-03-15T00:00:00Z'
    assert live.requested_date == '2021-03-15'
    assert clim.data_date == 'month 03, 2013-2022 (climatology)'


def test_a_live_wind_records_the_time_step_the_service_returned(monkeypatch):
    # The stub serves its 2020-01-01T00:00Z step whatever is asked: the
    # record names the step read, not the date requested.
    monkeypatch.setattr(wind_live, 'http_get',
                        _nbs_server({'u_wind': 3.0, 'v_wind': 4.0}))
    _speed, prov = wind_live._wind_at((50.0, 0.0), date='2020-01-02T18:00')
    assert prov.data_date == '2020-01-01T00:00:00Z'
    assert prov.requested_date == '2020-01-02'
    assert prov.offset_days == 1


def test_a_live_wave_height_records_the_time_step_the_service_returned(
        monkeypatch):
    monkeypatch.setattr(ww3_live, 'http_get', _ww3_server(2.4))
    _hs, prov = ww3_live._hs_at((50.0, 0.0), date='2020-01-02')
    assert prov.data_date == '2020-01-01T00:00:00Z'
    assert prov.requested_date == '2020-01-02'


# ── fetch_environment altimetry integration ───────────────────────────────────

def test_altimetry_requires_transect():
    with pytest.raises(ConfigurationError, match='requires transect_to'):
        env_mod.fetch_environment((50.0, 0.0), bathymetry=2000.0, ssp=1500.0,
                                  date='2020-01-01', altimetry_sources=('waverys', 'ww3'))


def test_altimetry_requires_date():
    with pytest.raises(ConfigurationError, match='needs date'):
        env_mod.fetch_environment((50.0, 0.0), bathymetry=2000.0, ssp=1500.0,
                                  transect_to=(50.5, 0.5), altimetry_sources=('waverys', 'ww3'))


def test_an_altimetry_literal_does_not_stand_in_for_a_missing_date():
    # altimetry= stands in for a sea state a dated request could not get; a
    # missing date= is the caller's input and is refused as without it.
    alt = np.column_stack([np.linspace(0.0, 5000.0, 10), np.zeros(10)])
    with pytest.raises(ConfigurationError, match='needs date'):
        env_mod.fetch_environment(
            (50.0, 0.0), bathymetry=2000.0, ssp=1500.0,
            transect_to=(50.5, 0.5), altimetry_sources=('waverys', 'ww3'),
            altimetry=alt)


def test_fetch_environment_altimetry(monkeypatch):
    # Literal bathy/ssp keep it offline; the sea-surface fetch is stubbed and its
    # provenance id must land in env.data_sources.
    alt = sea_surface._altimetry(
        np.column_stack([np.linspace(0, 5000, 10), np.zeros(10)]),
        DataProvenance(source=SOURCES['waverys'], requested_point=(50.0, 0.0),
                       requested_date='2020-01-01'))
    monkeypatch.setattr(sea_surface, 'fetch_sea_surface',
                        lambda point, **kw: alt)
    env = env_mod.fetch_environment(
        (50.0, 0.0), bathymetry=2000.0, ssp=1500.0, transect_to=(50.5, 0.5),
        date='2020-01-01', altimetry_sources=('waverys', 'ww3'))
    assert env.altimetry is not alt             # the environment's own copy
    assert np.array_equal(env.altimetry.heights, alt.heights)
    assert env.altimetry.data_sources == alt.data_sources
    assert 'waverys' in [s.source.id for s in env.data_sources]


@pytest.mark.requires_network
def test_live_nbs_wind():
    try:
        u = wind_live.fetch_wind((45.0, -30.0), date='2020-01-15')
    except DataFetchError as exc:
        _skip_or_fail(exc, 'NBS')
    assert 0.0 <= u < 120.0                  # knots


@pytest.mark.requires_network
def test_live_ww3_hs():
    # Operational feed = rolling recent window; western-hemisphere point.
    when = (datetime.now(timezone.utc) - timedelta(days=1)).strftime('%Y-%m-%d')
    try:
        hs = ww3_live.fetch_hs((21.0, -158.0), date=when)
    except DataFetchError as exc:
        _skip_or_fail(exc, 'WaveWatch III')
    assert 0.0 <= hs < 30.0


def _stub_waves(monkeypatch, hs):
    monkeypatch.setattr(waves_mod, 'fetch_waves',
                        lambda point, **kw: _waves_record(hs))


@pytest.mark.parametrize('rmax', [1e3, 1e4, 5e4, 1e5, 4.27e5])
def test_sea_surface_holds_its_wave_height_at_every_transect_length(
        rmax, monkeypatch):
    """The realization is sized from the sea state, so its significant wave
    height tracks the fetched one however long the transect is.

    With a fixed 500 samples the range step outgrows the Pierson-Moskowitz
    peak wavelength (64 m at U = 10 m/s) and the whole spectrum falls above
    Nyquist: the realized Hs was 86 % of the requested one over 10 km, 2.7 %
    over 50 km and numerically zero over 427 km — a silently flat sea.
    """
    hs = 2.1
    _stub_waves(monkeypatch, hs)
    alt = sea_surface.fetch_sea_surface(
        (50.0, 0.0), date='2020-01-01', rmax=rmax,
        rng=np.random.default_rng(7))
    assert alt.data_sources[0].source.id == 'waverys'
    assert alt.ranges[0] == 0.0 and alt.ranges[-1] == pytest.approx(rmax)
    # Hs = 4·rms for a Gaussian sea surface.
    assert 4.0 * np.std(alt.heights) == pytest.approx(hs, rel=0.1)
    # The step resolves the peak wavelength lambda_p = 2*pi*U^2/g.
    u = sea_surface._pm_wind_ms(hs)
    dx = rmax / (alt.ranges.size - 1)
    from uacpy.core.altimetry import SEA_SURFACE_SAMPLES_PER_PEAK
    from uacpy.core.constants import STANDARD_GRAVITY
    assert dx <= (2 * np.pi * u ** 2 / STANDARD_GRAVITY
                  / SEA_SURFACE_SAMPLES_PER_PEAK)


def test_sea_surface_keeps_the_historical_floor_on_a_short_transect(monkeypatch):
    # 1 km at U = 10 m/s needs only ~130 samples to resolve the peak; the
    # realization keeps the old fixed default as a floor so a short transect
    # does not come back coarser than it used to.
    _stub_waves(monkeypatch, 2.1)
    alt = sea_surface.fetch_sea_surface(
        (50.0, 0.0), date='2020-01-01', rmax=1000.0,
        rng=np.random.default_rng(1))
    from uacpy.core.altimetry import SEA_SURFACE_MIN_POINTS
    assert alt.ranges.size == SEA_SURFACE_MIN_POINTS


def test_pinned_n_points_too_coarse_to_resolve_the_peak_warns(monkeypatch):
    """A caller-pinned count that aliases the spectrum away warns, naming the
    step it produces and the count that would resolve the peak, instead of
    returning a flat surface silently."""
    _stub_waves(monkeypatch, 2.1)
    with pytest.warns(UserWarning, match=r'dx = 100\.2 m.*n_points >= 6\d{3}'):
        alt = sea_surface.fetch_sea_surface(
            (50.0, 0.0), date='2020-01-01', rmax=50000.0, n_points=500,
            rng=np.random.default_rng(1))
    assert alt.ranges.size == 500             # the pinned count is still honoured


def test_sea_surface_sizing_is_capped_and_warned_for_a_calm_long_transect(
        monkeypatch):
    # A near-calm sea has a short peak wavelength, so resolving it over a long
    # transect would ask for millions of samples: the count is capped and the
    # shortfall reported rather than allocated.
    _stub_waves(monkeypatch, 0.09)                       # U ~ 2 m/s
    with pytest.warns(UserWarning, match='cap'):
        alt = sea_surface.fetch_sea_surface(
            (50.0, 0.0), date='2020-01-01', rmax=4.27e5,
            rng=np.random.default_rng(1))
    from uacpy.core.altimetry import SEA_SURFACE_MAX_POINTS
    assert alt.ranges.size == SEA_SURFACE_MAX_POINTS


def test_empty_wave_source_raises_a_typed_error():
    with pytest.raises(ConfigurationError, match='No data source was tried'):
        waves_mod.fetch_waves((50.0, 0.0), date='2020-01-01', source=())


class _RecordingDataset:
    """netCDF stand-in with no data variable, so the reader raises mid-read."""

    def __init__(self):
        self.closed = False
        self.variables = {'latitude': np.array([0.5, 1.5]),
                          'longitude': np.array([0.5, 1.5]),
                          'lat': np.array([0.5, 1.5]),
                          'lon': np.array([0.5, 1.5])}

    def close(self):
        self.closed = True


@pytest.fixture
def dated_wind_cache(tmp_path, monkeypatch):
    """A wind cache that records its reference period."""
    root = tmp_path / 'dated_wind_cache'
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    wind_local._CLIM.clear()
    wdir = root / 'wind'
    wdir.mkdir(parents=True)
    lat = np.linspace(-89.5, 89.5, 12)
    lon = np.linspace(-179.5, 179.5, 24)
    speed = np.full((12, lat.size, lon.size), 8.5)
    np.savez_compressed(wdir / wind_local.WIND_FILE, lat=lat, lon=lon,
                        speed=speed,
                        years=np.arange(2013, 2023, dtype=np.int32))
    return root


def test_the_wind_cache_reports_the_period_it_was_built_over(dated_wind_cache):
    """The cache records the years it averaged, and reads them back."""
    assert wind_local.climatology_period() == '2013-2022 (climatology)'


def test_a_wind_cache_without_its_period_is_refused_as_unreadable(
        tmp_path, monkeypatch):
    """uacpy reads only the cache format it writes, which records the years
    averaged; a cache without them is refused with the reinstall hint."""
    from uacpy.data._cache import UnreadableCacheError
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    wind_local._CLIM.clear()
    wdir = tmp_path / 'wind'
    wdir.mkdir(parents=True)
    lat = np.linspace(-89.5, 89.5, 12)
    lon = np.linspace(-179.5, 179.5, 24)
    np.savez_compressed(wdir / wind_local.WIND_FILE, lat=lat, lon=lon,
                        speed=np.full((12, lat.size, lon.size), 8.5))
    with pytest.raises(UnreadableCacheError,
                       match=r'install\.sh --data wind'):
        wind_local.wind_speed((0.6, 0.6), date='2021-03-15')


def test_the_environment_provenance_carries_the_wind_vintage(dated_wind_cache,
                                                             monkeypatch):
    """The cached-climatology altimetry reaches ``env.data_sources`` dated by
    its month and the cache's recorded period."""
    monkeypatch.setattr(wind_live, 'http_get', lambda url, **kw: pytest.fail(
        f"network call in a local sea-state fetch: {url}"))
    env = env_mod.fetch_environment(
        (0.6, 0.6), bathymetry=2000.0, ssp=1500.0, date='2021-03-15',
        transect_to=(0.9, 0.9), altimetry_sources='local',
        altimetry_n_points=32, altimetry_rng=np.random.default_rng(5))
    (nbs,) = [s for s in env.data_sources if s.source.id == 'nbs']
    assert nbs.data_date == 'month 03, 2013-2022 (climatology)'


def _published_climatology_bytes(nlat=4, nlon=8, nmonth=12):
    """A file shaped like NCEI's published climatology, in memory."""
    import netCDF4

    ds = netCDF4.Dataset('clim.nc', 'w', diskless=True, persist=False,
                         memory=1 << 20)
    ds.createDimension('month', nmonth)
    ds.createDimension('zlev', 1)
    ds.createDimension('lat', nlat)
    ds.createDimension('lon', nlon)
    ds.createVariable('lat', 'f4', ('lat',))[:] = np.linspace(-80, 80, nlat)
    ds.createVariable('lon', 'f4', ('lon',))[:] = np.linspace(0, 315, nlon)
    speed = ds.createVariable('windspeed', 'f4',
                              ('month', 'zlev', 'lat', 'lon'))
    speed[:] = np.arange(nmonth)[:, None, None, None] * np.ones(
        (1, 1, nlat, nlon))
    ds.createVariable('u_wind', 'f4', ('month', 'zlev', 'lat', 'lon'))[:] = 1.0
    return ds.close()


def test_the_climatology_is_one_request_for_the_published_file(tmp_path,
                                                               monkeypatch):
    """One request for a file NOAA has already averaged: the cache is filled
    from :data:`NBS_CLIMATOLOGY_URL` and from nothing else."""
    blob = _published_climatology_bytes()
    asked = []

    def fake_curl(url, out, *, timeout, verbose):
        asked.append(url)
        pathlib.Path(out).write_bytes(blob)
        return True

    monkeypatch.setattr(_http, 'curl_download', fake_curl)
    out = wind_local.download_wind_db(cache_dir=str(tmp_path / 'c'),
                                      verbose=False)
    assert asked == [wind_local.NBS_CLIMATOLOGY_URL]
    with np.load(out) as cached:
        assert cached['speed'].shape == (12, 4, 8), "the zlev axis survived"
        assert cached['years'].tolist() == list(wind_local.NBS_CLIMATOLOGY_YEARS)
    assert not (tmp_path / 'c' / wind_local._NBS_RAW_FILE).exists(), (
        "the 237 MB download was kept beside the 28 MB it is kept for")


def test_the_climatology_downloads_through_urllib_without_curl(tmp_path,
                                                               monkeypatch):
    """A host without curl (``curl_download`` -> False) still builds the cache."""
    blob = _published_climatology_bytes()
    asked = []

    def fake_get(url, **kw):
        asked.append(url)
        return blob

    monkeypatch.setattr(_http, 'curl_download', lambda *a, **kw: False)
    monkeypatch.setattr(_http, 'http_get', fake_get)
    out = wind_local.download_wind_db(cache_dir=str(tmp_path / 'c'),
                                      verbose=False)
    assert asked == [wind_local.NBS_CLIMATOLOGY_URL]
    with np.load(out) as cached:
        assert cached['speed'].shape == (12, 4, 8)
    assert not (tmp_path / 'c' / wind_local._NBS_RAW_FILE).exists()


def test_a_climatology_file_netcdf_cannot_open_is_a_data_fetch_error(
        tmp_path, monkeypatch):
    """A file that begins like NetCDF-4 and is damaged past its first bytes
    reaches the reader: the typed error, and nothing in the cache."""
    damaged = b'\x89HDF\r\n\x1a\n' + bytes(120)
    monkeypatch.setattr(
        _http, 'curl_download',
        lambda url, out, **kw: (pathlib.Path(out).write_bytes(damaged),
                                True)[1])
    cache = tmp_path / 'c'
    with pytest.raises(DataFetchError, match='not a NetCDF file'):
        wind_local.download_wind_db(cache_dir=str(cache), verbose=False)
    assert [p.name for p in cache.rglob('*') if p.is_file()] == []


def test_the_published_climatology_reports_its_own_reference_period(
        tmp_path, monkeypatch):
    """``climatology_period`` reads the cache rather than assuming a default,
    so the WMO period the published file covers is what a result records."""
    blob = _published_climatology_bytes()
    monkeypatch.setattr(
        _http, 'curl_download',
        lambda url, out, **kw: (pathlib.Path(out).write_bytes(blob), True)[1])
    cache = tmp_path / 'c'
    wind_local.download_wind_db(cache_dir=str(cache), verbose=False)
    monkeypatch.setattr(wind_local._cache, 'require',
                        lambda name, *rest: cache.joinpath(*rest))
    wind_local._CLIM.clear()
    assert wind_local.climatology_period() == '1991-2020 (climatology)'


def test_the_two_surfaces_keep_their_own_prefixes():
    """`fetch_environment` describes two different objects that both live at
    the top of the water column, and their names used to cross over.

    The **ice boundary** is `surface`, `surface_sources`,
    `range_dependent_surface`, `surface_n_points`. The **wave realisation**
    is `altimetry`, `altimetry_sources` — and used to be
    `sea_surface_n_points`, `sea_surface_seed`, so the wave group changed its
    own prefix halfway and landed `sea_surface_n_points` next to a different
    object's `surface_n_points`. Reaching for the obvious name was accepted,
    did nothing to the waves, and warned about nothing.
    """
    import inspect
    from uacpy.data.environment import fetch_environment

    names = set(inspect.signature(fetch_environment).parameters)
    assert {'surface', 'surface_sources', 'range_dependent_surface',
            'surface_n_points'} <= names
    assert {'altimetry', 'altimetry_sources', 'altimetry_n_points',
            'altimetry_rng'} <= names
    crossover = {n for n in names if n.startswith('sea_surface')}
    assert not crossover, (
        f'{sorted(crossover)} uses a third prefix for the wave realisation, '
        f'which is spelled altimetry_* everywhere else in this signature')
