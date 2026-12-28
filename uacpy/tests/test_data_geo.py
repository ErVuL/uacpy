"""Tests for the shared geographic helpers (uacpy.data._geo,
uacpy.data.tracks) and the geodesy of uacpy.core.geo: coordinate pairs,
great-circle waypoints and midpoints, the bearing of a transect at a range,
dates."""

import numpy as np
import pytest

import uacpy
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.geo import _transect_bearings_deg, geodesic_waypoints


@pytest.mark.parametrize('valid, kept', [
    ([True, True, False, True], [0.0, 10.0]),     # cut at the first gap
    ([True, True, True, True], [0.0, 10.0, 20.0, 30.0]),
    ([False, True, True, True], [])])             # a land cell
def test_a_column_is_cut_at_its_first_invalid_level(valid, kept):
    from uacpy.data._geo import cut_at_first_invalid
    z = np.array([0.0, 10.0, 20.0, 30.0])
    (cut,) = cut_at_first_invalid(valid, z)
    assert cut.tolist() == kept


def test_a_value_is_read_at_the_level_nearest_the_mid_depth():
    from uacpy.data._geo import mid_depth, value_at_depth
    depths, values = [0.0, 500.0, 2000.0], [8.1, 8.0, 7.9]
    assert mid_depth(depths) == 1000.0
    assert value_at_depth(depths, values) == 8.0          # 500 m is nearest
    assert value_at_depth(depths, values, 1800.0) == 7.9


@pytest.mark.parametrize('bad', [2.7, '5', 1])
def test_a_max_points_that_is_no_whole_count_of_two_or_more_is_refused(bad):
    from uacpy.data._geo import checked_max_points
    with pytest.raises(ConfigurationError, match='max_points'):
        checked_max_points(bad, 'fetch_x')


@pytest.mark.parametrize('good', [2, 2.0, np.int64(1000)])
def test_a_whole_max_points_of_two_or_more_is_accepted(good):
    from uacpy.data._geo import checked_max_points
    assert checked_max_points(good, 'fetch_x') == int(good)


def _records(n):
    from uacpy.data import SOURCES, DataProvenance
    return tuple(DataProvenance(source=SOURCES['globsed'],
                                requested_point=(30.0 + i, -40.0),
                                data_point=(30.0 + i, -40.0))
                 for i in range(n))


def _track(provenance):
    from uacpy.data import AlongTrack
    return AlongTrack(ranges=[0.0, 1000.0], lats=[30.0, 31.0],
                      lons=[-40.0, -40.0], data=[500.0, 400.0], unit='m',
                      quantity='sediment_thickness', provenance=provenance)


def test_an_along_track_holds_one_record_per_waypoint():
    assert _track(_records(2)).provenance == _records(2)
    assert _track(()).provenance == () and _track(None).provenance == ()
    with pytest.raises(ConfigurationError, match='1 provenance records for 2'):
        _track(_records(1))
    with pytest.raises(ConfigurationError, match='not one record'):
        _track(_records(1)[0])


def test_the_per_waypoint_records_round_trip_through_every_writer(tmp_path):
    from uacpy.data import AlongTrack
    track = _track(_records(2))
    assert AlongTrack.from_dict(track.to_dict()).provenance == track.provenance
    pytest.importorskip('xarray')
    assert AlongTrack.from_xarray(track.to_xarray()).provenance == \
        track.provenance
    import xarray
    for engine, module in (('netcdf4', 'netCDF4'), ('h5netcdf', 'h5netcdf')):
        pytest.importorskip(module)
        path = tmp_path / f'track_{engine}.nc'
        track.to_netcdf(path, engine=engine)
        with xarray.open_dataset(path, engine=engine) as ds:
            assert AlongTrack.from_xarray(ds).provenance == track.provenance


def test_an_unset_max_points_budgets_auto_only():
    from uacpy.data._geo import (DEFAULT_MAX_TRANSECT_POINTS, auto_budget,
                                 checked_explicit_n_points,
                                 checked_max_points)
    assert checked_max_points(None, 'fetch_x') is None
    assert auto_budget(None) == DEFAULT_MAX_TRANSECT_POINTS
    assert auto_budget(40) == 40
    assert checked_explicit_n_points(5000, None, 'fetch_x') == 5000
    assert checked_explicit_n_points(40, 40, 'fetch_x') == 40
    with pytest.raises(ConfigurationError,
                       match=r'fetch_x: ssp_n_points=41 exceeds max_points=40'):
        checked_explicit_n_points(41, 40, 'fetch_x', name='ssp_n_points')
from uacpy.core.geo import as_coordinate, normalize_lon


@pytest.mark.parametrize('given,expected', [
    (0.0, 0.0),
    (-140.0, -140.0),
    (220.0, -140.0),     # 0–360 convention
    (360.0, 0.0),
    (180.0, -180.0),     # +180 wraps to -180
    (190.0, -170.0),     # just past dateline
    (-200.0, 160.0),
])
def test_normalize_lon(given, expected):
    assert normalize_lon(given) == pytest.approx(expected)


def test_as_coordinate_accepts_pairs():
    assert as_coordinate((43.2, 7.5)) == (43.2, 7.5)
    assert as_coordinate([1, 2]) == (1.0, 2.0)        # list, ints → floats


@pytest.mark.parametrize('bad', [43.2, (1.0,), (1, 2, 3), 'ab', None])
def test_as_coordinate_rejects_non_pairs(bad):
    with pytest.raises(ConfigurationError, match='coordinate pair'):
        as_coordinate(bad)


@pytest.mark.parametrize('bad', [
    (float('nan'), 0.0), (0.0, float('nan')),
    (float('inf'), 0.0), (0.0, float('-inf')),
])
def test_as_coordinate_rejects_non_finite(bad):
    # float() accepts NaN/inf, so without an explicit finiteness check they
    # reach a fetcher's grid-index arithmetic and surface there as a raw
    # "cannot convert float NaN to integer" far from the bad input.
    with pytest.raises(ConfigurationError, match='finite'):
        as_coordinate(bad)


@pytest.mark.parametrize('lat', [95.0, -91.0, 90.001])
def test_as_coordinate_rejects_out_of_range_latitude(lat):
    with pytest.raises(ConfigurationError, match=r'\[-90, 90\]'):
        as_coordinate((lat, 0.0))


@pytest.mark.parametrize('lon', [360.0, -360.0])
def test_as_coordinate_keeps_a_full_wrap_as_given(lon):
    assert as_coordinate((0.0, lon)) == (0.0, lon)


@pytest.mark.parametrize('lon', [360.001, -360.001])
def test_as_coordinate_refuses_a_longitude_past_a_full_wrap(lon):
    with pytest.raises(ConfigurationError,
                       match=r"here: longitude must be in \[-360, 360\]"):
        as_coordinate((0.0, lon), label="here")


def test_the_great_circle_midpoint_lies_on_the_path():
    from uacpy.core.geo import geodesic_waypoints, great_circle_midpoint
    start, end = (75.0, 0.0), (77.0, 40.0)
    lats, lons, _ = geodesic_waypoints(start, end, 3)
    assert great_circle_midpoint(start, end) == pytest.approx(
        (lats[1], lons[1]), abs=1e-12)
    assert great_circle_midpoint(start, start) == start


def test_the_great_circle_midpoint_refuses_antipodal_endpoints():
    from uacpy.core.geo import great_circle_midpoint
    with pytest.raises(ConfigurationError,
                       match="^great_circle_midpoint: .*antipodal") as excinfo:
        great_circle_midpoint((10.0, 20.0), (-10.0, -160.0))
    assert excinfo.value.code == 'transect.antipodal_endpoints'
    assert excinfo.value.parameter == 'end'


def test_as_coordinate_allows_unwrapped_longitude():
    # Longitude is cyclic and normalized downstream, so it is left as-is here.
    assert as_coordinate((0.0, 200.0)) == (0.0, 200.0)
    assert as_coordinate((-89.9, -181.0)) == (-89.9, -181.0)


def test_transect_length_pins_the_documented_geodesic():
    # Guide endpoints (48.2, -8.0) → (45.6, -6.2): the spherical haversine on
    # the shared EARTH_RADIUS (6 371 008.8 m) gives 319 797.92 m. The WGS84
    # ellipsoidal length is 319 906.6 m, 0.034 % longer — within the
    # documented few-parts-in-10³ spherical approximation.
    from uacpy.data.tracks import transect_length
    A, B = (48.2, -8.0), (45.6, -6.2)
    assert transect_length(A, B) == pytest.approx(319797.9, abs=0.05)
    assert transect_length(B, A) == transect_length(A, B)
    assert transect_length(A, A) == 0.0


def test_geodesic_waypoints_round_trip_the_endpoints():
    # First/last waypoints equal the requested endpoints, and the range axis
    # runs 0 → transect_length, strictly increasing.
    from uacpy.core.geo import geodesic_waypoints
    from uacpy.data.tracks import transect_length
    A, B = (48.2, -8.0), (45.6, -6.2)
    lats, lons, ranges = geodesic_waypoints(A, B, 7)
    assert (lats[0], lons[0]) == pytest.approx(A)
    assert (lats[-1], lons[-1]) == pytest.approx(B)
    assert ranges[0] == 0.0
    assert ranges[-1] == pytest.approx(transect_length(A, B))
    assert np.all(np.diff(ranges) > 0)


def test_every_public_sample_count_is_keyword_only():
    """One spelling for "sample N waypoints on the geodesic": ``n_points``
    and ``max_points`` are keyword-only on every public data function."""
    import inspect
    import uacpy.data as data
    checked = []
    for name in data.__all__:
        fn = getattr(data, name)
        if not callable(fn) or isinstance(fn, type):
            continue
        for arg in ('n_points', 'max_points'):
            param = inspect.signature(fn).parameters.get(arg)
            if param is not None:
                checked.append(name)
                assert param.kind is param.KEYWORD_ONLY, f"{name}({arg})"
    assert {'transect_waypoints', 'fetch_sediment_thickness_transect',
            'fetch_seabed_density_transect', 'fetch_wind_transect',
            'fetch_bottom_transect'} <= set(checked)


def test_the_public_transect_waypoints_are_the_fetchers_geodesic():
    import uacpy.data as data
    from uacpy.data.bathymetry import bathy_transect_sampling
    A, B = (48.2, -8.0), (45.6, -6.2)
    lats, lons, ranges = data.transect_waypoints(A, B, n_points=9)
    plan = bathy_transect_sampling(A, B, n_points=9)
    np.testing.assert_array_equal(lats, plan['lats'])
    np.testing.assert_array_equal(lons, plan['lons'])
    np.testing.assert_array_equal(ranges, plan['ranges'])
    assert data.transect_waypoints(A, B, n_points=2)[2][-1] == pytest.approx(
        data.transect_length(A, B))
    for bad in (1, 2.5, 'auto'):
        with pytest.raises(
                ConfigurationError,
                match='n_points must be >= 2|is not a sample count'):
            data.transect_waypoints(A, B, n_points=bad)


def test_env_max_range_matches_the_transect_length():
    # A bathymetry sampled on the A→B geodesic ranges makes env.max_range the
    # transect length, and env.transect carries the two endpoints.
    import uacpy
    from uacpy.core.geo import geodesic_waypoints
    from uacpy.data.tracks import transect_length
    A, B = (48.2, -8.0), (45.6, -6.2)
    _, _, ranges = geodesic_waypoints(A, B, 5)
    env = uacpy.Environment(
        bathymetry=np.column_stack([ranges, np.full(ranges.size, 4000.0)]),
        ssp=1500.0, transect=(A, B))
    assert env.range_max == pytest.approx(transect_length(A, B))
    assert env.transect == (A, B)


def test_geodesic_waypoints_rejects_antipodal_endpoints():
    # Antipodal endpoints are joined by infinitely many great circles, and the
    # slerp's 1/sin(ang) returned waypoints that did not lie on the ranges it
    # reported: (0, 0) → (0, 180) put waypoint 1 at 3921 km from the start
    # while ranges called it 5004 km.
    from uacpy.core.geo import geodesic_waypoints
    antipodal = [((0.0, 0.0), (0.0, 180.0)),
                 ((45.0, 10.0), (-45.0, -170.0)),
                 ((10.0, 20.0), (-10.0, -160.0))]
    for start, end in antipodal:
        with pytest.raises(ConfigurationError,
                           match='^geodesic_waypoints: .*antipodal'
                           ) as excinfo:
            geodesic_waypoints(start, end, 5)
        assert excinfo.value.code == 'transect.antipodal_endpoints'
        assert excinfo.value.parameter == 'end'


def test_geodesic_waypoints_refuses_coincident_endpoints():
    from uacpy.core.geo import geodesic_waypoints
    with pytest.raises(ConfigurationError,
                       match='^geodesic_waypoints: .*coincide') as excinfo:
        geodesic_waypoints((10.0, 20.0), (10.0, 20.0), 5)
    assert excinfo.value.code == 'transect.coincident_endpoints'
    assert excinfo.value.parameter == 'end'


@pytest.mark.parametrize('bad', [0, 1, -3, 2.5, 2.0, True, '5'])
def test_geodesic_waypoints_refuses_a_count_that_is_no_whole_two_or_more(bad):
    """Two waypoints are the fewest that define a path; an empty, a
    one-point, a fractional or a non-integer count is refused, not returned
    as empty arrays or numpy's TypeError."""
    from uacpy.core.geo import geodesic_waypoints
    with pytest.raises(ConfigurationError,
                       match=r'n_points must be an integer of at least 2'):
        geodesic_waypoints((43.0, 5.0), (43.5, 5.5), bad)
    assert geodesic_waypoints((43.0, 5.0), (43.5, 5.5),
                              np.int64(2))[2].size == 2


def test_geodesic_waypoints_hold_their_ranges_just_short_of_antipodal():
    # Outside the guard the waypoints must still sit on the ranges reported
    # for them, well inside the spherical model's own accuracy.
    from uacpy.core.geo import geodesic_waypoints, great_circle_km
    end = (0.0, 180.0 - np.degrees(1e-4))
    lats, lons, ranges = geodesic_waypoints((0.0, 0.0), end, 5)
    measured_m = great_circle_km(0.0, 0.0, lats, lons) * 1000.0
    assert np.allclose(measured_m, ranges, atol=1.0)


def test_parse_date_accepts_iso_and_objects():
    import datetime as dt
    from uacpy.core.geo import parse_date
    assert parse_date('2026-06-14') == dt.date(2026, 6, 14)
    assert parse_date('2026-06-14T12:30:00') == dt.date(2026, 6, 14)
    assert parse_date(dt.date(2026, 6, 14)) == dt.date(2026, 6, 14)
    assert parse_date(dt.datetime(2026, 6, 14, 5)) == dt.date(2026, 6, 14)
    assert parse_date(np.datetime64('2026-06-14T23:59')) == dt.date(2026, 6, 14)
    assert parse_date(np.datetime64('2026-06-14', 'ns')) == dt.date(2026, 6, 14)


@pytest.mark.parametrize('bad', ['2026-13-99', 'June 2026', '', 20260614, None,
                                 np.datetime64('NaT', 'D')])
def test_parse_date_rejects_bad(bad):
    from uacpy.core.geo import parse_date
    with pytest.raises(
            ConfigurationError,
            match='could not parse date|date is NaT|date must be an ISO-8601'):
        parse_date(bad)


# ── the bearing of a transect ──────────────────────────────────────────────

#: The transect of the pins: ~99.9 km east along latitude 45°, where the
#: meridians converge and the bearing of the great circle changes 0.9°.
START, END = (45.0, -5.0), (45.0, -3.73)


def _length():
    return uacpy.data.transect_length(START, END)


def _initial_bearing(p, q):
    """The initial great-circle bearing (degrees from north) from ``p`` to
    ``q``, the textbook spherical form."""
    lat1, lon1, lat2, lon2 = np.radians([*p, *q])
    d = lon2 - lon1
    return np.degrees(np.arctan2(
        np.sin(d) * np.cos(lat2),
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(d))) % 360.0


def test_the_bearing_of_the_pinned_transect_at_its_ends_and_middle():
    length = _length()
    start, middle, end = _transect_bearings_deg(
        START, END, [0.0, length / 2, length])
    assert start == pytest.approx(89.551, abs=5e-4)
    assert middle == pytest.approx(90.0, abs=1e-6)
    assert end == pytest.approx(90.449, abs=5e-4)


@pytest.mark.parametrize('start, end', [
    (START, END),
    ((10.0, 179.0), (12.0, -178.0)),
    ((80.0, 0.0), (80.0, 7.0)),
    ((89.9, 0.0), (89.9, 170.0))],
    ids=['mid_latitude', 'antimeridian', 'high_latitude', 'near_pole'])
def test_the_bearing_is_the_reverse_of_the_bearing_back_to_the_start(
        start, end):
    """Independent of the tangent-vector form: the bearing at a waypoint is
    the initial bearing from that waypoint to the start, turned half a
    circle."""
    lats, lons, ranges = geodesic_waypoints(start, end, 9)
    got = _transect_bearings_deg(start, end, ranges[1:])
    back = [(_initial_bearing((lat, lon), start) + 180.0) % 360.0
            for lat, lon in zip(lats[1:], lons[1:])]
    delta = (got - np.array(back) + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(delta, 0.0, atol=1e-6)
    assert _transect_bearings_deg(start, end, 0.0) == pytest.approx(
        _initial_bearing(start, end), abs=1e-6)


def test_at_a_pole_the_bearing_is_measured_against_the_zero_meridian():
    got = _transect_bearings_deg((80.0, 30.0), (90.0, 30.0),
                                 [0.0, 1.111949e6])
    assert got[0] == pytest.approx(0.0, abs=1e-6)
    assert np.isfinite(got).all() and 0.0 <= got[1] < 360.0


@pytest.mark.parametrize('start, end, bearing', [
    ((10.0, 20.0), (40.0, 20.0), 0.0),
    ((10.0, 20.0), (-40.0, 20.0), 180.0),
    ((0.0, 0.0), (0.0, 10.0), 90.0),
    ((0.0, 0.0), (0.0, -10.0), 270.0)])
def test_a_meridian_and_the_equator_keep_one_bearing(start, end, bearing):
    got = _transect_bearings_deg(start, end, np.linspace(0.0, 2e6, 7))
    np.testing.assert_allclose(got, bearing, atol=1e-9)
    assert got.min() >= 0.0 and got.max() < 360.0


def test_the_bearing_takes_any_shape_and_goes_on_past_the_end():
    ranges = np.array([[0.0, 5e4], [1e5, 3e5]])
    got = _transect_bearings_deg(START, END, ranges)
    assert got.shape == (2, 2)
    # Past the end of the transect the same great circle goes on, bending
    # toward the equator-ward side: the bearing keeps increasing.
    assert got[1, 1] > got[1, 0] > got[0, 0]


@pytest.mark.parametrize('end, code', [
    (START, 'transect.coincident_endpoints'),
    ((-45.0, 175.0), 'transect.antipodal_endpoints')])
def test_the_bearing_refuses_endpoints_that_define_no_great_circle(
        end, code):
    with pytest.raises(ConfigurationError) as excinfo:
        _transect_bearings_deg(START, end, [0.0])
    assert excinfo.value.code == code
    assert excinfo.value.parameter == 'transect'
    assert str(excinfo.value).startswith('_transect_bearings_deg:')


@pytest.mark.parametrize('bearing', [0.0, 37.0, 215.0, 359.0])
@pytest.mark.parametrize('point', [(56.9, -6.3), (-41.0, 179.99)])
def test_a_destination_lies_at_its_distance_and_bearing(point, bearing):
    end = uacpy.data.destination(point, bearing_deg=bearing, distance=6000.0)
    assert uacpy.data.transect_length(point, end) == pytest.approx(6000.0,
                                                                   abs=1e-3)
    turn = float(_transect_bearings_deg(point, end, 0.0)) - bearing
    assert (turn + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-4)
    assert -180.0 <= end[1] < 180.0


@pytest.mark.parametrize('bearing, distance, code', [
    (np.nan, 1.0, 'value.not_finite'), (0.0, -1.0, 'value.negative'),
    (0.0, np.inf, 'value.not_finite')])
def test_a_destination_refuses_what_is_no_bearing_or_distance(
        bearing, distance, code):
    with pytest.raises(ConfigurationError) as excinfo:
        uacpy.data.destination((56.9, -6.3), bearing_deg=bearing,
                               distance=distance)
    assert excinfo.value.code == code


def test_points_along_a_path_keep_their_spacing_through_a_turn():
    start = (56.9, -6.3)
    corner = uacpy.data.destination(start, bearing_deg=90.0, distance=250.0)
    end = uacpy.data.destination(corner, bearing_deg=0.0, distance=200.0)
    points = uacpy.data.points_along([start, corner, end], spacing=100.0)
    # 450 m of path: 0, 100 and 200 m on the first leg, then 50 and 150 m
    # past the corner.
    assert points.shape == (5, 2)
    np.testing.assert_allclose(points[0], start)
    assert [uacpy.data.transect_length(start, p) for p in points[1:3]] == (
        pytest.approx([100.0, 200.0], abs=1e-3))
    assert [uacpy.data.transect_length(corner, p) for p in points[3:]] == (
        pytest.approx([50.0, 150.0], abs=1e-3))


def test_points_along_a_path_reach_an_end_a_whole_spacing_away():
    start = (56.9, -6.3)
    end = uacpy.data.destination(start, bearing_deg=30.0, distance=400.0)
    points = uacpy.data.points_along([start, end], spacing=100.0)
    assert len(points) == 5
    np.testing.assert_allclose(points[-1], end, atol=1e-9)


def test_points_along_pass_over_a_point_given_twice():
    path = [(56.9, -6.3), (56.92, -6.3), (56.93, -6.2)]
    np.testing.assert_allclose(
        uacpy.data.points_along([path[0], *path], spacing=100.0),
        uacpy.data.points_along(path, spacing=100.0))


def test_points_along_a_long_path_do_not_repeat_its_end():
    end = uacpy.data.destination((0.0, 0.0), bearing_deg=90.0,
                                 distance=2_000_000.6)
    points = uacpy.data.points_along([(0.0, 0.0), end], spacing=1.0)
    assert len(points) == 2_000_001


@pytest.mark.parametrize('path, spacing, code', [
    ([(56.9, -6.3)], 10.0, 'points.too_few'),
    (5.0, 10.0, 'points.wrong_shape'),
    ([(56.9, -6.3), (56.9, -6.3)], 10.0, 'transect.coincident_endpoints'),
    ([(56.9, -6.3), (57.0, -6.3)], 0.0, 'value.not_positive')])
def test_points_along_refuses_what_is_no_path_or_spacing(path, spacing,
                                                         code):
    with pytest.raises(ConfigurationError) as excinfo:
        uacpy.data.points_along(path, spacing=spacing)
    assert excinfo.value.code == code
