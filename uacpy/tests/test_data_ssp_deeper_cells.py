"""Tests for a fetched WOA23 profile whose cell ends above the seafloor.

On a continental slope the 1° cell holding the point can be a shelf cell,
its column ending in the upper thermocline, while the seafloor at the point
lies kilometres below. The fetch continues such a column with the levels of
the nearest cells that hold deeper ones, blended in at the join, and extends
along the pressure term only below the deepest level any nearby cell has.

The grids are synthetic, on the real WOA23 standard levels, read through
both backends: NetCDF files in a temporary cache, and canned DAP ``.ascii``
replies under the THREDDS reader.
"""

import numpy as np
import pytest

from uacpy.core.acoustics.seawater import sound_speed_at_depth
from uacpy.core.environment import Bathymetry, SoundSpeedProfile
from uacpy.core.exceptions import ProvenanceWarning
from uacpy.data import _cache, environment as env_mod
from uacpy.data import sound_speed as ss
from uacpy.tests.conftest import recorded_warnings

#: The WOA23 standard levels: 102 annual to 5500 m, the 57 down to 1500 m
#: monthly.
ANNUAL_Z = np.concatenate([np.arange(0, 100, 5), np.arange(100, 500, 25),
                           np.arange(500, 2000, 50),
                           np.arange(2000, 5501, 100)]).astype(float)
MONTHLY_Z = ANNUAL_Z[ANNUAL_Z <= 1500.0]

#: A point on a slope, 2084 m of water, and the 1° cells around it: its own
#: (a shelf cell), the shelf cell east of it (the nearest neighbour, 69.0 km),
#: and the deep cells south (70.5 km) and south-east (85.4 km).
POINT = (47.1, -6.2)
SEAFLOOR = 2084.0
OWN, EAST, SOUTH, SOUTH_EAST = (137, 173), (137, 174), (136, 173), (136, 174)
#: A deep cell two cells south of the point's own (179 km): the outer ring.
FAR_SOUTH = (135, 173)
JULY = '2020-07-15'
FILL = 9.96921e36


def _temperature(z, *, shelf=False, july=False, annual=False, warmer=0.0):
    """A thermocline cooling from 11.5 °C to 2.5 °C at depth. ``shelf``
    moves the upper water by a few tenths, ``july`` warms the surface,
    ``annual`` marks the annual field 0.2 °C up so a level read from it is
    told from a monthly one, ``warmer`` marks a whole cell."""
    t = 2.5 + 9.0 * np.exp(-z / 1200.0) + warmer
    if shelf:
        t = t + 0.4 * np.exp(-z / 50.0) - 0.1
    if july:
        t = t + 3.0 * np.exp(-z / 30.0)
    if annual:
        t = t + 0.2
    return t


def _salinity(z):
    return 35.0 + 0.5 * np.exp(-z / 800.0)


def _cell(deepest, **kind):
    """``{period: (z, t, s)}`` of one cell reaching ``deepest`` (m): the
    annual field and July, as float32 like the files."""
    out = {}
    for period, axis in ((0, ANNUAL_Z), (7, MONTHLY_Z)):
        z = axis[axis <= deepest]
        t = _temperature(z, july=period == 7, annual=period == 0, **kind)
        out[period] = (z, t.astype(np.float32).astype(float),
                       _salinity(z).astype(np.float32).astype(float))
    return out


def _slope(**cells):
    """The grid of the slope: the point's own shelf cell (175 m), the shelf
    cell east of it (150 m) and the deep cells south and south-east (4000 m,
    the south-east one 1 °C warmer); ``cells`` replaces or removes (``None``)
    any of them."""
    grid = {OWN: _cell(175.0, shelf=True), EAST: _cell(150.0, shelf=True),
            SOUTH: _cell(4000.0), SOUTH_EAST: _cell(4000.0, warmer=1.0)}
    names = {'own': OWN, 'east': EAST, 'south': SOUTH,
             'south_east': SOUTH_EAST, 'far_south': FAR_SOUTH}
    for name, cell in cells.items():
        if cell is None:
            grid.pop(names[name], None)
        else:
            grid[names[name]] = cell
    return grid


def _column(cell, period):
    """The full-depth ``(z, t, s)`` a fetch reads from ``cell``: the period's
    column, a July one that reaches 1500 m continued by the annual below."""
    z, t, s = cell[period]
    if period and z[-1] >= 1500.0:
        z_a, t_a, s_a = cell[0]
        below = z_a > z[-1]
        z, t, s = (np.concatenate([a, b[below]])
                   for a, b in ((z, z_a), (t, t_a), (s, s_a)))
    return z, t, s


def _speed(cell, period, *, formula='teos10', latitude=POINT[0]):
    """``(z, c)`` of ``cell``'s column under the site's latitude."""
    z, t, s = _column(cell, period)
    return z, np.asarray(sound_speed_at_depth(
        t, s, z, formula=formula, latitude=latitude), dtype=float)


# ── the two backends ──────────────────────────────────────────────────────

def _install_local(grid, tmp_path, monkeypatch):
    """Write ``grid`` as the installed 1° WOA23 files; no network."""
    netCDF4 = pytest.importorskip('netCDF4')
    from uacpy.data import woa23_local
    root = tmp_path / 'data_cache'
    (root / 'woa23').mkdir(parents=True)
    for period, axis in ((0, ANNUAL_Z), (7, MONTHLY_Z)):
        for var, index in (('t', 1), ('s', 2)):
            ds = netCDF4.Dataset(
                root / 'woa23' / f'woa23_decav_{var}{period:02d}_01.nc', 'w')
            for name, size in (('time', 1), ('depth', axis.size),
                               ('lat', 180), ('lon', 360)):
                ds.createDimension(name, size)
            ds.createVariable('depth', 'f4', ('depth',))[:] = axis
            values = ds.createVariable(
                f'{var}_an', 'f4', ('time', 'depth', 'lat', 'lon'),
                fill_value=FILL, zlib=True)
            for (i, j), cell in grid.items():
                column = cell[period]
                values[0, :column[0].size, i, j] = column[index]
            ds.close()
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    woa23_local.close()

    def no_network(*args, **kwargs):
        raise AssertionError('a cached fetch reached the network')

    monkeypatch.setattr(ss, 'http_get', no_network)
    return 'local'


def _install_live(grid, tmp_path, monkeypatch):
    """Serve ``grid`` as NCEI THREDDS does, with no installed files."""
    import re
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'no_cache'))
    _cache.invalidate_grids()
    rule = '-' * 45

    def http_get(url, *, timeout, verbose, source='data'):
        name = url.split('/')[-1]
        var, period = re.match(r'woa23_decav_([ts])(\d\d)_01', name).groups()
        axis = ANNUAL_Z if int(period) == 0 else MONTHLY_Z
        if '.ascii?depth' in url:
            return '\n'.join([
                'Dataset {', f'    Float32 depth[depth = {axis.size}];',
                '} file;', rule, f'depth[{axis.size}]',
                ', '.join(str(v) for v in axis)]).encode()
        i, j = map(int, re.search(r'\]\[(\d+)\]\[(\d+)\]$', url).groups())
        values = np.full(axis.size, FILL)
        if (i, j) in grid:
            column = grid[(i, j)][int(period)]
            values[:column[0].size] = column[1 if var == 't' else 2]
        rows = [f'[0][{k}][0], {v!r}' for k, v in enumerate(values.tolist())]
        return '\n'.join(['Dataset {', '} file;', rule,
                          f'{var}_an.{var}_an[1][{axis.size}][1][1]',
                          *rows, '']).encode()

    monkeypatch.setattr(ss, 'http_get', http_get)
    return 'woa23'


@pytest.fixture(autouse=True)
def _no_live_dry_point_check(monkeypatch):
    """The fetchers first ask whether the point is dry, from the GEBCO grid
    or else OpenTopoData; these tests are about the column behind that
    check, so it never reaches the network."""
    from uacpy.data import bathymetry
    noop = lambda point, **kw: None                            # noqa: E731
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point', noop)
    monkeypatch.setattr(env_mod, '_refuse_a_dry_point', noop)


@pytest.fixture(autouse=True)
def _fresh_memos():
    from uacpy.data import woa23_local
    _cache.invalidate_grids()
    yield
    woa23_local.close()
    _cache.invalidate_grids()


@pytest.fixture(params=['installed-grid', 'thredds'])
def woa(request, tmp_path, monkeypatch):
    """``install(grid)`` puts ``grid`` behind one WOA23 backend and returns
    the ``ssp_sources`` value that reads it; each test runs on both."""
    install = (_install_local if request.param == 'installed-grid'
               else _install_live)
    return lambda grid: install(grid, tmp_path, monkeypatch)


def _fetch(source, *, seafloor=SEAFLOOR, date=JULY, **kwargs):
    """``(z, c, ssp, warnings)`` of ``fetch_environment`` at the slope
    point over a literal ``seafloor``."""
    with recorded_warnings() as rec:
        env = env_mod.fetch_environment(
            POINT, date=date, bathymetry=seafloor, ssp_sources=source,
            bottom='sand', **kwargs)
    ssp = env.ssp
    return (np.asarray(ssp.depths, dtype=float),
            np.asarray(ssp.sound_speed, dtype=float)[:, 0], ssp, rec)


def _cells(ssp):
    return [(p.source.id, p.data_point, p.from_neighbour_cell)
            for p in ssp.data_sources]


def _pressure_extended(c_deepest, z_deepest, seafloor=SEAFLOOR):
    return c_deepest + ss._deep_increment(c_deepest, z_deepest, seafloor,
                                          POINT[0])


# ── the slope point ───────────────────────────────────────────────────────

def test_below_its_shelf_cell_the_profile_is_the_nearest_deeper_cells(woa):
    """The point's cell ends at 175 m over 2084 m of water. From 175 m down
    the profile is the south cell's column (July to 1500 m, the annual mean
    below), not the 175 m temperature carried down under pressure, which
    runs 20 m/s fast at this seafloor."""
    grid = _slope()
    z, c, ssp, _ = _fetch(woa(grid))
    z_deep, c_deep = _speed(grid[SOUTH], 7)
    assert z[-1] == SEAFLOOR
    below = (z >= 175.0) & (z <= 2000.0)
    assert below.sum() == 44
    np.testing.assert_allclose(c[below], np.interp(z[below], z_deep, c_deep),
                               atol=1e-3)
    assert set(z[below]) <= set(z_deep)
    assert c[-1] == pytest.approx(np.interp(SEAFLOOR, z_deep, c_deep),
                                  abs=1e-3)
    z_own, c_own = _speed(grid[OWN], 7)
    assert _pressure_extended(c_own[-1], 175.0) - c[-1] > 20.0
    assert ssp.formula == 'teos10'


def test_the_join_carries_no_step(woa):
    """At the own column's deepest level the profile has reached the deeper
    cell's value, so the step to the next level is that cell's own."""
    grid = _slope()
    z, c, _, _ = _fetch(woa(grid))
    z_deep, c_deep = _speed(grid[SOUTH], 7)
    at_join = c[z == 175.0][0]
    assert at_join == pytest.approx(np.interp(175.0, z_deep, c_deep),
                                    abs=1e-3)
    around = (z >= 125.0) & (z <= 250.0)
    assert np.max(np.abs(np.diff(c[around]))) < 0.5


def test_above_the_join_the_own_column_blends_into_the_deeper_one(woa):
    """The surface value is the point's own cell's; over the column's
    deepest 500 m (all 175 m of this one) a raised-cosine weight moves the
    profile to the deeper cell's column."""
    grid = _slope()
    z, c, _, _ = _fetch(woa(grid))
    z_own, c_own = _speed(grid[OWN], 7)
    z_deep, c_deep = _speed(grid[SOUTH], 7)
    upper = z <= 175.0
    assert list(z[upper]) == list(z_own)
    weight = 0.5 * (1.0 - np.cos(np.pi * z_own / 175.0))
    blended = (1.0 - weight) * c_own + weight * np.interp(z_own, z_deep,
                                                          c_deep)
    np.testing.assert_allclose(c[upper], blended, atol=1e-3)
    assert c[0] == pytest.approx(c_own[0], abs=1e-3)


def test_both_cells_are_cited_and_the_notice_names_the_deeper_one(woa):
    _, _, ssp, rec = _fetch(woa(_slope()))
    assert _cells(ssp) == [('woa23', (47.5, -6.5), False),
                           ('woa23', (46.5, -6.5), True)]
    own, deep = ssp.data_sources
    assert own.split_depth is None
    assert (deep.split_depth, deep.period_below) == (1500.0, 'annual mean')
    assert deep.offset_km == pytest.approx(70.5, abs=0.1)
    assert deep.requested_point == POINT
    (notice,) = rec
    assert notice.category is ProvenanceWarning
    text = str(notice.message)
    assert '46.50 N, 6.50 W' in text and 'below 175 m' in text
    assert 'extrapolated' not in text


def test_the_annual_mean_is_continued_the_same_way(woa):
    grid = _slope()
    z, c, ssp, _ = _fetch(woa(grid), date=None)
    z_deep, c_deep = _speed(grid[SOUTH], 0)
    below = (z >= 175.0) & (z <= 2000.0)
    np.testing.assert_allclose(c[below], np.interp(z[below], z_deep, c_deep),
                               atol=1e-3)
    assert [p.split_depth for p in ssp.data_sources] == [None, None]


def test_the_deeper_cells_speeds_use_the_profiles_equation(woa):
    """UNESCO sits 0.4 m/s above TEOS-10 at 2000 m: the level taken from
    the deeper cell carries the equation the fetch was asked for."""
    grid = _slope()
    z, c, ssp, _ = _fetch(woa(grid), formula='unesco')
    z_deep, c_deep = _speed(grid[SOUTH], 7, formula='unesco')
    assert ssp.formula == 'unesco'
    assert c[z == 2000.0][0] == pytest.approx(c_deep[z_deep == 2000.0][0],
                                              abs=1e-3)
    teos10 = _speed(grid[SOUTH], 7)[1][z_deep == 2000.0][0]
    assert c[z == 2000.0][0] - teos10 > 0.2


# ── which cell, and how far down ──────────────────────────────────────────

def _cells_read(monkeypatch, *, failing=None):
    """The grid cells every column read asks for. ``failing`` maps a cell to
    the error its reads raise."""
    read = []
    real = ss._get_column

    def spy(source, period, lat_idx, lon_idx, **kwargs):
        read.append((lat_idx, lon_idx))
        if failing and (lat_idx, lon_idx) in failing:
            raise failing[(lat_idx, lon_idx)]
        return real(source, period, lat_idx, lon_idx, **kwargs)

    monkeypatch.setattr(ss, '_get_column', spy)
    return read


def test_the_search_stops_at_the_first_cell_that_agrees(woa, monkeypatch):
    """Cells are read nearest first, and the search ends at the first one
    that holds deeper levels in the same water: the east cell (too shallow)
    and the south cell (it agrees) are read, the other twenty-two are not."""
    source = woa(_slope())
    read = _cells_read(monkeypatch)
    _, _, ssp, _ = _fetch(source)
    assert set(read) == {OWN, EAST, SOUTH}
    assert [cell for _, cell, _ in _cells(ssp)] == [(47.5, -6.5),
                                                    (46.5, -6.5)]


def test_the_outer_ring_is_searched_when_no_adjacent_cell_agrees(
        woa, monkeypatch):
    """Both adjacent deep cells hold other water (2.6 and 1.0 °C warmer);
    a cell two away agrees, and supplies the levels."""
    grid = _slope(south=_cell(4000.0, warmer=2.6), far_south=_cell(4000.0))
    source = woa(grid)
    read = _cells_read(monkeypatch)
    z, c, ssp, _ = _fetch(source)
    z_far, c_far = _speed(grid[FAR_SOUTH], 7)
    assert _cells(ssp) == [('woa23', (47.5, -6.5), False),
                           ('woa23', (45.5, -6.5), True)]
    below = (z >= 175.0) & (z <= 2000.0)
    np.testing.assert_allclose(c[below], np.interp(z[below], z_far, c_far),
                               atol=1e-3)
    assert {SOUTH, SOUTH_EAST, FAR_SOUTH} <= set(read)


def test_an_adjacent_cell_that_agrees_keeps_the_search_off_the_outer_ring(
        woa, monkeypatch):
    grid = _slope(south=_cell(4000.0, warmer=2.6),
                  south_east=_cell(4000.0), far_south=_cell(4000.0))
    source = woa(grid)
    read = _cells_read(monkeypatch)
    _, _, ssp, _ = _fetch(source)
    assert [cell for _, cell, _ in _cells(ssp)] == [(47.5, -6.5),
                                                    (46.5, -5.5)]
    assert FAR_SOUTH not in read


def test_with_no_cell_in_agreement_the_closest_water_is_taken(woa):
    """Neither deep cell agrees with the column (2.6 and 1.2 °C warmer):
    the one that differs least supplies the levels, though it is farther."""
    grid = _slope(south=_cell(4000.0, warmer=2.6),
                  south_east=_cell(4000.0, warmer=1.2))
    _, _, ssp, _ = _fetch(woa(grid))
    assert [cell for _, cell, _ in _cells(ssp)] == [(47.5, -6.5),
                                                    (46.5, -5.5)]


def test_a_cell_that_cannot_be_read_is_passed_over_and_named(woa,
                                                              monkeypatch):
    """One failing read does not fail the fetch: the south cell's column
    cannot be read, so the next cell supplies the levels and the notice
    names the cell passed over."""
    from uacpy.core.exceptions import DataFetchError
    grid = _slope(south_east=_cell(4000.0))
    source = woa(grid)
    _cells_read(monkeypatch, failing={
        SOUTH: DataFetchError('Request failed: HTTP 500.')})
    z, c, ssp, rec = _fetch(source)
    z_next, c_next = _speed(grid[SOUTH_EAST], 7)
    assert [cell for _, cell, _ in _cells(ssp)] == [(47.5, -6.5),
                                                    (46.5, -5.5)]
    below = (z >= 175.0) & (z <= 2000.0)
    np.testing.assert_allclose(c[below], np.interp(z[below], z_next, c_next),
                               atol=1e-3)
    (notice,) = rec
    assert notice.category is ProvenanceWarning
    assert 'could not be read' in str(notice.message)
    assert '46.50 N, 6.50 W' in str(notice.message)


def test_a_service_that_reads_no_neighbour_at_all_fails_the_fetch(
        woa, monkeypatch):
    """With the service gone after the point's own column, no neighbour can
    be read: the fetch raises the transport error rather than return the
    column extended under pressure as if no deeper cell existed."""
    from uacpy.data._http import ServiceUnreachableError
    source = woa(_slope())
    down = ServiceUnreachableError('Could not reach the server.')
    _cells_read(monkeypatch, failing={
        cell: down for cell in (EAST, SOUTH, SOUTH_EAST)}
        | {(137 + di, 173 + dj): down
           for di in range(-2, 3) for dj in range(-2, 3) if (di, dj) != (0, 0)})
    with pytest.raises(ServiceUnreachableError, match='Could not reach'):
        _fetch(source)


def test_the_nearest_cell_that_reaches_deeper_supplies_the_levels(woa):
    """The east cell is the nearest neighbour but ends above the own column,
    so it is passed over; the south cell is nearer than the (warmer)
    south-east one and supplies every deeper level."""
    grid = _slope()
    z, c, ssp, _ = _fetch(woa(grid))
    z_far, c_far = _speed(grid[SOUTH_EAST], 7)
    assert [cell for _, cell, _ in _cells(ssp)] == [(47.5, -6.5),
                                                    (46.5, -6.5)]
    assert c[z == 1000.0][0] < c_far[z_far == 1000.0][0] - 1.0


def test_a_farther_cell_supplies_what_the_nearer_one_lacks(woa):
    """The south cell ends at 1000 m, the south-east one reaches the
    seafloor: 175-1000 m come from the south cell, and it hands over to the
    south-east one through the same blend, over its deepest 500 m."""
    grid = _slope(south=_cell(1000.0))
    z, c, ssp, rec = _fetch(woa(grid))
    z_near, c_near = _speed(grid[SOUTH], 7)
    z_far, c_far = _speed(grid[SOUTH_EAST], 7)
    assert _cells(ssp) == [('woa23', (47.5, -6.5), False),
                           ('woa23', (46.5, -6.5), True),
                           ('woa23', (46.5, -5.5), True)]
    near = (z >= 175.0) & (z <= 500.0)
    np.testing.assert_allclose(c[near], np.interp(z[near], z_near, c_near),
                               atol=1e-3)
    far = (z >= 1000.0) & (z <= 2000.0)
    np.testing.assert_allclose(c[far], np.interp(z[far], z_far, c_far),
                               atol=1e-3)
    handing_over = (z > 500.0) & (z < 1000.0)
    lo = np.interp(z[handing_over], z_near, c_near)
    hi = np.interp(z[handing_over], z_far, c_far)
    assert np.all((c[handing_over] > lo) & (c[handing_over] < hi))
    assert z[-1] == SEAFLOOR
    (notice,) = rec
    assert 'extrapolated' not in str(notice.message)


def test_a_cell_holding_other_water_is_passed_over_for_one_that_agrees(woa):
    """The south cell is the nearest deeper one but 2.6 °C warmer at the
    column's own deepest levels, as a basin across a sill is; the south-east
    cell agrees with them. The agreeing cell supplies the deeper levels."""
    grid = _slope(south=_cell(4000.0, warmer=2.6),
                  south_east=_cell(4000.0))
    z, c, ssp, _ = _fetch(woa(grid))
    z_agreeing, c_agreeing = _speed(grid[SOUTH_EAST], 7)
    assert _cells(ssp) == [('woa23', (47.5, -6.5), False),
                           ('woa23', (46.5, -5.5), True)]
    below = (z >= 175.0) & (z <= 2000.0)
    np.testing.assert_allclose(
        c[below], np.interp(z[below], z_agreeing, c_agreeing), atol=1e-3)


def test_cells_that_agree_alike_are_told_apart_by_distance(woa):
    """The south-east cell matches the column's deepest levels to the
    hundredth of a degree and the nearer south cell to a tenth: both are
    the same water, so the nearer one supplies the levels."""
    grid = _slope(south_east=_cell(4000.0, warmer=-0.1))
    _, _, ssp, _ = _fetch(woa(grid))
    assert [cell for _, cell, _ in _cells(ssp)] == [(47.5, -6.5),
                                                    (46.5, -6.5)]


def test_a_later_join_blends_no_higher_than_the_join_before_it(woa):
    """The south cell supplies two levels (200 and 225 m) and the south-east
    one the rest. The second join blends over 175-225 m only, so down to
    the first join the profile is what the south cell alone made it."""
    grid = _slope(south=_cell(225.0))
    z, c, ssp, _ = _fetch(woa(grid))
    z_own, c_own = _speed(grid[OWN], 7)
    z_near, c_near = _speed(grid[SOUTH], 7)
    z_far, c_far = _speed(grid[SOUTH_EAST], 7)
    assert [cell for _, cell, _ in _cells(ssp)] == [
        (47.5, -6.5), (46.5, -6.5), (46.5, -5.5)]
    weight = 0.5 * (1.0 - np.cos(np.pi * z_own / 175.0))
    first_join = (1.0 - weight) * c_own + weight * np.interp(z_own, z_near,
                                                             c_near)
    np.testing.assert_allclose(c[z <= 175.0], first_join, atol=1e-3)
    assert c[z == 200.0][0] == pytest.approx(
        0.5 * (c_near[z_near == 200.0][0] + c_far[z_far == 200.0][0]),
        abs=1e-3)
    assert c[z == 225.0][0] == pytest.approx(c_far[z_far == 225.0][0],
                                             abs=1e-3)


def test_below_the_deepest_nearby_level_the_pressure_term_extends(woa):
    """No cell within reach goes below 1000 m: the south cell supplies
    175-1000 m and the last 1084 m are extended from its deepest level,
    which the notice says beside the cell."""
    grid = _slope(south=_cell(1000.0), south_east=None)
    z, c, ssp, rec = _fetch(woa(grid))
    z_near, c_near = _speed(grid[SOUTH], 7)
    assert list(z[-2:]) == [1000.0, SEAFLOOR]
    assert c[-2] == pytest.approx(c_near[-1], abs=1e-3)
    assert c[-1] == pytest.approx(_pressure_extended(c_near[-1], 1000.0),
                                  abs=1e-3)
    assert len(ssp.data_sources) == 2
    (notice,) = rec
    text = str(notice.message)
    assert '46.50 N, 6.50 W' in text and 'extrapolated the last 1084 m' in text


def test_with_no_deeper_cell_nearby_the_own_column_is_extended(woa):
    grid = _slope(south=None, south_east=None)
    z, c, ssp, rec = _fetch(woa(grid))
    z_own, c_own = _speed(grid[OWN], 7)
    assert list(z) == list(z_own) + [SEAFLOOR]
    np.testing.assert_allclose(c[:-1], c_own, atol=1e-3)
    assert c[-1] == pytest.approx(_pressure_extended(c_own[-1], 175.0),
                                  abs=1e-3)
    assert _cells(ssp) == [('woa23', (47.5, -6.5), False)]
    (notice,) = rec
    assert 'extrapolated the last 1909 m' in str(notice.message)


def test_a_cell_past_max_distance_km_is_not_read(woa):
    """The own cell's centre is 50 km from the point and the south cell's
    70.5 km: under max_distance_km=60 the deeper levels are not taken (the
    limit is on where data may come from, not a refusal of the own column),
    and the profile is extended instead."""
    grid = _slope()
    z, c, ssp, _ = _fetch(woa(grid), max_distance_km=60.0)
    z_own, c_own = _speed(grid[OWN], 7)
    assert _cells(ssp) == [('woa23', (47.5, -6.5), False)]
    assert c[-1] == pytest.approx(_pressure_extended(c_own[-1], 175.0),
                                  abs=1e-3)


@pytest.mark.parametrize('seafloor, cells, warned', [
    (225.0, 1, False),      # within the extension's 50 m tolerance
    (226.0, 2, True),       # just past it: the deeper cell joins
])
def test_a_column_within_the_extension_tolerance_reads_no_other_cell(
        woa, seafloor, cells, warned):
    grid = _slope()
    z, c, ssp, rec = _fetch(woa(grid), seafloor=seafloor)
    assert z[-1] == seafloor
    assert len(ssp.data_sources) == cells
    assert bool(rec) is warned
    if cells == 2:
        z_deep, c_deep = _speed(grid[SOUTH], 7)
        assert c[-1] == pytest.approx(np.interp(seafloor, z_deep, c_deep),
                                      abs=1e-3)


def test_a_column_on_the_deepest_standard_level_reads_no_other_cell(
        woa, monkeypatch):
    """Below 5500 m WOA23 holds no level in any cell, so a trench column is
    extended without a neighbour being read."""
    grid = _slope(own=_cell(5500.0), south=_cell(5500.0))
    source = woa(grid)
    read = _cells_read(monkeypatch)
    z, c, ssp, _ = _fetch(source, seafloor=8801.0)
    z_own, c_own = _speed(grid[OWN], 7)
    assert set(read) == {OWN}
    assert list(z[-2:]) == [5500.0, 8801.0]
    assert c[-1] == pytest.approx(
        _pressure_extended(c_own[-1], 5500.0, 8801.0), abs=1e-3)
    assert len(ssp.data_sources) == 1


def test_a_search_on_the_server_reads_each_files_depth_axis_once(
        tmp_path, monkeypatch):
    """Ranking the neighbouring cells reads many columns of the same two
    files (the month and the annual mean); the depth axis they share is
    asked for once per file, not once per column."""
    source = _install_live(_slope(), tmp_path, monkeypatch)
    served = ss.http_get
    axes = []

    def http_get(url, **kwargs):
        if '.ascii?depth' in url:
            axes.append(url.split('/')[-1].split('.nc')[0])
        return served(url, **kwargs)

    monkeypatch.setattr(ss, 'http_get', http_get)
    _fetch(source)
    assert sorted(axes) == ['woa23_decav_t00_01', 'woa23_decav_t07_01']


def test_a_fetch_with_no_seafloor_returns_the_cells_own_column(
        woa, monkeypatch):
    """fetch_ssp knows no seafloor: the column ends where its cell does."""
    grid = _slope()
    source = woa(grid)
    read = _cells_read(monkeypatch)
    with recorded_warnings() as rec:
        ssp = ss.fetch_ssp(POINT, date=JULY, source=source)
    assert set(read) == {OWN}
    assert float(ssp.depths[-1]) == 175.0
    assert len(ssp.data_sources) == 1
    assert list(rec) == []


def test_a_service_unavailable_for_every_neighbour_fails_the_fetch(
        woa, monkeypatch):
    """The server answers 503 through every retry once the point's own
    column is read. The search stops after the adjacent ring (eight cells,
    not twenty-four) and the fetch raises the error carrying that status,
    which a source chain names; it does not return the 175 m column to be
    extended under pressure as if no deeper cell existed."""
    import urllib.error
    from uacpy.core.exceptions import DataFetchError
    from uacpy.data._http import unavailable_status
    source = woa(_slope())
    try:
        raise urllib.error.HTTPError('http://thredds.test', 503,
                                     'Service Unavailable', {}, None)
    except urllib.error.HTTPError as reply:
        unavailable = DataFetchError('Request failed: HTTP 503.')
        unavailable.__cause__ = reply
    neighbours = {(OWN[0] + di, OWN[1] + dj)
                  for di in range(-2, 3) for dj in range(-2, 3)} - {OWN}
    read = _cells_read(monkeypatch,
                       failing=dict.fromkeys(neighbours, unavailable))
    with pytest.raises(DataFetchError, match='HTTP 503') as raised:
        _fetch(source)
    assert unavailable_status(raised.value) == 503
    adjacent = {cell for cell in neighbours
                if max(abs(cell[0] - OWN[0]), abs(cell[1] - OWN[1])) == 1}
    assert sorted(cell for cell in read if cell != OWN) == sorted(adjacent)


def test_an_unavailable_server_is_asked_once_per_adjacent_cell(
        tmp_path, monkeypatch):
    """On the server the same outage costs one request per adjacent cell
    (the depth axis is already known), eight in all, before the fetch
    fails."""
    import re
    import urllib.error
    from uacpy.core.exceptions import DataFetchError
    source = _install_live(_slope(), tmp_path, monkeypatch)
    served = ss.http_get
    refused = []

    def http_get(url, **kwargs):
        cell = re.search(r'\]\[(\d+)\]\[(\d+)\]$', url)
        if cell and tuple(map(int, cell.groups())) != OWN:
            refused.append(url)
            try:
                raise urllib.error.HTTPError(url, 503, 'Service Unavailable',
                                             {}, None)
            except urllib.error.HTTPError as reply:
                raise DataFetchError('Request failed: HTTP 503.') from reply
        return served(url, **kwargs)

    monkeypatch.setattr(ss, 'http_get', http_get)
    with pytest.raises(DataFetchError, match='HTTP 503'):
        _fetch(source)
    assert len(refused) == 8


# ── the transect and the Argo cast ────────────────────────────────────────

#: A track down the slope, from the point south into the deep cell.
_END = (46.6, -6.2)
_LENGTH = 55_597.0


def test_a_transect_column_is_continued_as_the_point_profile_is(woa):
    """The first column of a range-dependent profile stands at the slope
    point: down to its local seafloor it is the profile the point fetch
    gives, the deeper cell's levels included."""
    grid = _slope()
    source = woa(grid)
    z_point, c_point, _, _ = _fetch(source)
    with recorded_warnings():
        env = env_mod.fetch_environment(
            POINT, transect_to=_END, date=JULY, ssp_sources=source,
            bathymetry=[[0.0, SEAFLOOR], [_LENGTH, 3000.0]], bottom='sand')
    ssp = env.ssp
    assert ssp.sound_speed.shape[1] == 2 and float(ssp.ranges[0]) == 0.0
    z = np.asarray(ssp.depths, dtype=float)
    column = np.asarray(ssp.sound_speed, dtype=float)[:, 0]
    water = z <= 2000.0
    np.testing.assert_allclose(
        column[water], np.interp(z[water], z_point, c_point), atol=1e-3)
    at_start = [(p.data_point, p.from_neighbour_cell)
                for p in ssp.data_sources if p.range == 0.0]
    assert at_start == [((47.5, -6.5), False), ((46.5, -6.5), True)]


def test_fetch_ssp_transect_continues_a_column_under_its_seafloor(woa):
    grid = _slope()
    source = woa(grid)
    seafloor = Bathymetry.coerce(np.array([[0.0, SEAFLOOR],
                                           [_LENGTH, 3000.0]]))
    with recorded_warnings() as rec:
        ssp = ss.fetch_ssp_transect(POINT, _END, date=JULY, source=source,
                                    seafloor=seafloor)
    z_deep, c_deep = _speed(grid[SOUTH], 7)
    z = np.asarray(ssp.depths, dtype=float)
    column = np.asarray(ssp.sound_speed, dtype=float)[:, 0]
    below = (z >= 175.0) & (z <= 2000.0)
    np.testing.assert_allclose(
        column[below], np.interp(z[below], z_deep, c_deep), atol=1e-3)
    (notice,) = rec
    assert notice.category is ProvenanceWarning
    assert 'below 175 m' in str(notice.message)


def test_a_short_argo_cast_joins_the_continued_column(woa, monkeypatch):
    """A cast ending at 600 m over the shelf cell: the WOA23 column it
    hands over to is the continued one, so below the cast the profile is
    the deeper cell's column rather than the cast extended under pressure."""
    from uacpy.data import argo
    from uacpy.data.sources import SOURCES, DataProvenance
    grid = _slope()
    cast = SoundSpeedProfile(
        depths=[5.0, 200.0, 400.0, 600.0], sound_speed=[1500.0] * 4,
        kind='measured', formula='teos10',
        data_sources=(DataProvenance(source=SOURCES['argo']),))
    monkeypatch.setattr(argo, 'fetch_ssp_argo', lambda point, **kw: cast)
    woa(grid)
    with recorded_warnings():
        env = env_mod.fetch_environment(
            POINT, date=JULY, bathymetry=SEAFLOOR, ssp_sources='argo',
            bottom='sand')
    z = np.asarray(env.ssp.depths, dtype=float)
    c = np.asarray(env.ssp.sound_speed, dtype=float)[:, 0]
    z_deep, c_deep = _speed(grid[SOUTH], 7)
    below = (z >= 600.0) & (z <= 2000.0)
    assert below.sum() >= 20
    np.testing.assert_allclose(c[below], np.interp(z[below], z_deep, c_deep),
                               atol=1e-3)
    assert [p.source.id for p in env.ssp.data_sources] == [
        'argo', 'woa23', 'woa23']


# ── a transect that starts on the shelf ───────────────────────────────────

#: A track from the shelf cell down the slope into the south cell: 120 m of
#: water under the first column, 3000 m under the second, 111 km on.
_SHELF_START = (47.6, -6.2)
_SLOPE_LENGTH = 111_195.0
_SLOPE = [[0.0, 120.0], [40_000.0, 150.0], [70_000.0, 2000.0],
          [_SLOPE_LENGTH, 3000.0]]


def _shelf_transect(source, **kwargs):
    """``(z, columns, ssp, warnings)`` of the range-dependent profile along
    the slope track."""
    with recorded_warnings() as rec:
        env = env_mod.fetch_environment(
            _SHELF_START, transect_to=_END, date=JULY, ssp_sources=source,
            bathymetry=_SLOPE, bottom='sand', **kwargs)
    ssp = env.ssp
    assert [float(r) for r in ssp.ranges] == pytest.approx(
        [0.0, _SLOPE_LENGTH], abs=50.0)
    return (np.asarray(ssp.depths, dtype=float),
            np.asarray(ssp.sound_speed, dtype=float), ssp, rec)


def test_a_shelf_column_reaches_the_deepest_seafloor_before_the_next_one(
        woa):
    """The first column stands over 120 m of water and its cell ends at
    175 m, but the profile between it and the next column is interpolated
    from both down to 3000 m: it is continued from the deeper cell to that
    depth, so the water over the slope is not interpolated from a held
    value."""
    grid = _slope()
    z, columns, ssp, _ = _shelf_transect(woa(grid))
    z_deep, c_deep = _speed(grid[SOUTH], 7, latitude=_SHELF_START[0])
    below = (z >= 175.0) & (z <= 3000.0)
    assert below.sum() >= 50
    np.testing.assert_allclose(
        columns[below, 0], np.interp(z[below], z_deep, c_deep), atol=1e-3)
    assert np.ptp(columns[below, 0]) > 5.0
    at_start = [(p.data_point, p.from_neighbour_cell)
                for p in ssp.data_sources if p.range == 0.0]
    assert at_start == [((47.5, -6.5), False), ((46.5, -6.5), True)]


@pytest.mark.parametrize('range, depth', [
    (60_000.0, 1300.0), (80_000.0, 2000.0), (100_000.0, 2700.0)])
def test_the_profile_over_the_slope_is_the_deep_water_there(woa, range,
                                                           depth):
    """Between the shelf column and the deep one the interpolated sound
    speed near the seabed is the deep cell's, to the 0.01 m/s the two
    columns' latitudes differ by."""
    grid = _slope()
    _, _, ssp, _ = _shelf_transect(woa(grid))
    z_deep, c_deep = _speed(grid[SOUTH], 7, latitude=46.6)
    with recorded_warnings():
        got = float(ssp.sound_speed_at(depth, range=range)[0])
    assert got == pytest.approx(np.interp(depth, z_deep, c_deep), abs=0.02)


def test_a_shelf_column_with_no_cell_in_reach_is_extended_not_held(woa):
    """Under max_distance_km=60 no deeper cell may be read for the first
    column: it is extended along the pressure term to the 3000 m the track
    reaches before the next column, and the notice says so."""
    grid = _slope()
    z, columns, _, rec = _shelf_transect(woa(grid), max_distance_km=60.0)
    z_own, c_own = _speed(grid[OWN], 7, latitude=_SHELF_START[0])
    expected = c_own[-1] + ss._deep_increment(c_own[-1], 175.0, 3000.0,
                                              _SHELF_START[0])
    assert columns[z == 3000.0, 0][0] == pytest.approx(expected, abs=1e-3)
    (notice,) = rec
    assert 'extrapolated the last 2825 m' in str(notice.message)


def test_fetch_ssp_transect_continues_a_shelf_column_down_the_slope(woa):
    grid = _slope()
    source = woa(grid)
    seafloor = Bathymetry.coerce(np.array(_SLOPE))
    with recorded_warnings():
        ssp = ss.fetch_ssp_transect(_SHELF_START, _END, date=JULY,
                                    source=source, seafloor=seafloor)
    z_deep, c_deep = _speed(grid[SOUTH], 7, latitude=_SHELF_START[0])
    z = np.asarray(ssp.depths, dtype=float)
    column = np.asarray(ssp.sound_speed, dtype=float)[:, 0]
    below = (z >= 175.0) & (z <= 3000.0)
    np.testing.assert_allclose(
        column[below], np.interp(z[below], z_deep, c_deep), atol=1e-3)
