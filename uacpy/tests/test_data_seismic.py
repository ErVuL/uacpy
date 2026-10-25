"""Tests for the low-frequency seabed backends: GlobSed + CRUST1.0.

Builds a tiny synthetic ``$UACPY_DATA_CACHE`` (1° GlobSed grid + a uniform-ocean
CRUST1.0 column) so the thickness reader and the layered-elastic bottom builder
run fully offline. Skipped where netCDF4 (the grid dependency) is unavailable.
"""

import io
import re
import tarfile
import threading
import warnings

import numpy as np
import hashlib

import pytest

from uacpy.data import _cache

netCDF4 = pytest.importorskip('netCDF4')

from uacpy.core.environment import SeabedColumn, Bottom
from uacpy.core.exceptions import ConfigurationError, DataFetchError
from uacpy.data import crust1_local, environment, globsed_local
from uacpy.data import _http
from uacpy.tests._cache_builders import _write_crust1, _write_globsed
from uacpy.tests.conftest import recorded_warnings


@pytest.fixture(scope='module')
def _seis_root(tmp_path_factory):
    root = tmp_path_factory.mktemp('seis_cache')
    _write_globsed(root, marked_cells=True)
    _write_crust1(root, marked_cells=True)
    return root


@pytest.fixture
def cache(_seis_root, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(_seis_root))
    _cache.invalidate_grids()
    crust1_local._model.memo.clear()
    return _seis_root


# ── GlobSed ──────────────────────────────────────────────────────────────────

def test_globsed_thickness(cache):
    assert globsed_local.fetch_sediment_thickness((30.0, -40.0)) == 500.0


def test_globsed_no_data_raises(cache):
    with pytest.raises(DataFetchError, match='no sediment thickness'):
        globsed_local.fetch_sediment_thickness((-90.0, -180.0))   # the NaN cell


def test_globsed_transect(cache):
    track = globsed_local.fetch_sediment_thickness_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=3)
    r, thk = track.ranges, track.data
    assert (track.quantity, track.unit) == ('sediment_thickness', 'm')
    assert r.shape == (3,) and thk.shape == (3,) and np.allclose(thk, 500.0)
    # One record per waypoint: the 1° node each read, 30, 30.5 → 31 (the tie
    # rounds to even) and 31 N, with its own offset from its waypoint.
    assert [p.data_point for p in track.provenance] == \
        [(30.0, -40.0), (30.0, -40.0), (31.0, -40.0)]
    assert [p.offset_km for p in track.provenance] == \
        pytest.approx([0.0, 55.6, 0.0], abs=0.1)
    from uacpy.data import provenance_table
    pytest.importorskip('pandas')
    assert len(provenance_table(track)) == 3


def test_an_auto_globsed_transect_keeps_one_waypoint_per_node(cache):
    # 30 → 33 N along a meridian on the 1° gridline nodes: the nodes of 30,
    # 31, 32 and 33 N, the ends anchored to the transect's endpoints.
    track = globsed_local.fetch_sediment_thickness_transect(
        (30.0, -40.0), (33.0, -40.0), n_points='auto')
    assert [p.data_point[0] for p in track.provenance] == \
        [30.0, 31.0, 32.0, 33.0]
    assert (track.lats[0], track.lats[-1]) == pytest.approx((30.0, 33.0))
    assert track.ranges[0] == 0.0
    with pytest.raises(ConfigurationError, match='n_points=4 exceeds'):
        globsed_local.fetch_sediment_thickness_transect(
            (30.0, -40.0), (33.0, -40.0), n_points=4, max_points=3)


def test_globsed_0_360_longitude_wraps(cache):
    # (-20, 200) and (-20, -160) are the same physical point; a [0, 360)
    # longitude must wrap onto the stored [-180, 180] gridline axis rather
    # than clip to the +180 edge column.
    assert globsed_local.fetch_sediment_thickness((-20.0, 200.0)) == 149.0
    assert globsed_local.fetch_sediment_thickness((-20.0, -160.0)) == 149.0


def test_globsed_plus_180_reads_minus_180_column(cache):
    # Both meridian ends are stored on the gridline axis; +180 resolves to the
    # -180 column (identical values in the real product; distinct here so the
    # test observes which column was read).
    assert globsed_local.fetch_sediment_thickness((30.0, -180.0)) == 77.0
    assert globsed_local.fetch_sediment_thickness((30.0, 180.0)) == 77.0


# ── CRUST1.0 ─────────────────────────────────────────────────────────────────

def test_crust1_profile(cache):
    p = crust1_local.fetch_crust1_profile((30.0, -40.0))
    assert p.water_depth == 4000.0
    assert p.sediment_thickness == 1000.0
    assert float(np.sum(p.thickness[[n.endswith('sed')
                                     for n in p.layer_names]])) == 1000.0


def test_crust1_profile_is_one_row_per_layer(cache):
    pytest.importorskip('pandas')
    p = crust1_local.fetch_crust1_profile((30.0, -40.0))
    frame = p.to_dataframe()
    assert list(frame.columns) == ['layer', 'thickness', 'sound_speed',
                                   'shear_speed', 'density']
    assert frame['layer'].tolist() == list(p.layer_names)
    assert frame['sound_speed'].iloc[0] == 2000.0       # 2.0 km/s → m/s
    assert frame['shear_speed'].iloc[0] == 600.0


def test_crust1_bottom_layered_elastic(cache):
    b = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    assert isinstance(b, SeabedColumn)
    assert b.layers[0].sound_speed == 2000.0       # 2.0 km/s → m/s
    assert b.layers[0].shear_speed == 600.0        # 0.6 km/s → m/s (elastic)
    assert b.halfspace.sound_speed == 5000.0       # upper crystalline crust


def test_crust1_fluid_option(cache):
    b = crust1_local.fetch_bottom_crust1((30.0, -40.0), elastic=False)
    assert all(layer.shear_speed == 0 for layer in b.layers)
    assert b.halfspace.shear_speed == 0


def test_crust1_thickness_rescale(cache):
    b = crust1_local.fetch_bottom_crust1((30.0, -40.0), sediment_thickness=2000.0)
    assert b.total_thickness() == pytest.approx(2000.0)
    assert b.sediment_thickness_source is None      # explicit, not GlobSed


def test_crust1_uses_globsed_by_default(cache):
    # GlobSed (500 m here) rescales CRUST1.0's native 1000 m column by default,
    # and the bottom records that GlobSed supplied the thickness.
    b = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    assert b.total_thickness() == pytest.approx(500.0)
    assert b.sediment_thickness_source == 'globsed'


def test_crust1_globsed_zero_thickness_yields_bare_rock(cache):
    # A genuine GlobSed 0.0 (bare basement) wins over CRUST1.0's own sediment
    # column: the bottom is bare rock, and the stamp still names GlobSed as
    # the thickness source.
    b = crust1_local.fetch_bottom_crust1((10.0, 10.0))
    assert b.sediment_thickness_source == 'globsed'
    assert all(layer.sound_speed >= 5000.0 for layer in b.layers)  # crust, not sediment
    assert b.halfspace.sound_speed == 6500.0        # middle crystalline crust


def test_crust1_zero_sediment_column_warns_and_is_not_stamped_globsed(cache):
    """On a column where CRUST1.0 has no sediment layers there are no sediment
    Vp/Vs/ρ to rescale, so a positive GlobSed thickness cannot be applied: the
    discard is said out loud — naming the thickness, the cell and the reason —
    and the stamp reads ``'globsed-ignored'``, not the ``'globsed'`` it used to
    claim while ignoring GlobSed."""
    with pytest.warns(UserWarning, match='no sediment layers') as rec:
        b = crust1_local.fetch_bottom_crust1((82.5, -56.5))
    assert b.sediment_thickness_source == 'globsed-ignored'
    assert b.layers[0].sound_speed == 5000.0        # upper crystalline crust
    assert b.halfspace.sound_speed == 6500.0        # middle crystalline crust
    msg = next(str(w.message) for w in rec
               if 'no sediment layers' in str(w.message))
    assert '500' in msg and '82.50' in msg and '-56.50' in msg


def test_crust1_zero_sediment_column_warns_on_an_explicit_thickness_too(cache):
    """An explicit ``sediment_thickness`` is discarded on a zero-sediment
    column for the same reason as a GlobSed value, and just as audibly; the
    stamp stays ``None`` (the value never came from GlobSed)."""
    with pytest.warns(UserWarning, match='no sediment layers') as rec:
        b = crust1_local.fetch_bottom_crust1((82.5, -56.5),
                                             sediment_thickness=200.0)
    assert b.sediment_thickness_source is None
    assert b.layers[0].sound_speed == 5000.0
    assert '200' in next(str(w.message) for w in rec
                         if 'no sediment layers' in str(w.message))


def test_crust1_zero_sediment_column_is_quiet_below_the_layer_threshold(cache):
    """Below ``_MIN_SEDIMENT_M`` the answer is bare rock on any column, so
    nothing is discarded by the zero-sediment branch and the notice stays
    quiet — the far side of the threshold the warning fires on."""
    with recorded_warnings() as rec:
        b = crust1_local.fetch_bottom_crust1(
            (82.5, -56.5), sediment_thickness=crust1_local._MIN_SEDIMENT_M / 2)
    assert not [w for w in rec if 'no sediment layers' in str(w.message)]
    assert b.layers[0].sound_speed == 5000.0


def test_crust1_sediment_bearing_column_does_not_warn_about_discards(cache):
    """The discard notice belongs to zero-sediment columns only: a normal cell
    rescales to GlobSed silently (bar the licence notice) and keeps the
    ``'globsed'`` stamp."""
    with recorded_warnings() as rec:
        b = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    assert b.sediment_thickness_source == 'globsed'
    assert not [w for w in rec if 'no sediment layers' in str(w.message)]


def test_crust1_globsed_fallback_keeps_native(cache):
    # Where GlobSed has no value, CRUST1.0's own thickness is kept (no marker).
    b = crust1_local.fetch_bottom_crust1((-90.0, -180.0))   # GlobSed NaN cell
    assert b.total_thickness() == pytest.approx(1000.0)
    assert b.sediment_thickness_source is None


def _cache_with_an_unreadable_globsed(root):
    """CRUST1.0 beside a GlobSed file whose thickness variable is missing."""
    _write_crust1(root, marked_cells=True)
    gdir = root / 'globsed'; gdir.mkdir(parents=True, exist_ok=True)
    ds = netCDF4.Dataset(gdir / 'GlobSed-v3.nc', 'w')
    ds.createDimension('lat', 181); ds.createDimension('lon', 361)
    ds.createVariable('lat', 'f8', ('lat',))[:] = np.linspace(-90, 90, 181)
    ds.createVariable('lon', 'f8', ('lon',))[:] = np.linspace(-180, 180, 361)
    ds.createVariable('thickness', 'f4', ('lat', 'lon'))[:] = 500.0
    ds.close()


def test_a_globsed_grid_missing_its_variable_is_an_unreadable_cache(
        tmp_path, monkeypatch):
    _cache_with_an_unreadable_globsed(tmp_path)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    _cache.invalidate_grids()
    with pytest.raises(_cache.UnreadableCacheError, match="missing an expected"):
        globsed_local.fetch_sediment_thickness((30.0, -40.0))


def test_an_unreadable_globsed_is_announced_and_the_native_column_kept(
        tmp_path, monkeypatch):
    from uacpy.core.exceptions import FallbackWarning
    _cache_with_an_unreadable_globsed(tmp_path)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    _cache.invalidate_grids()
    crust1_local._model.memo.clear()
    with recorded_warnings() as caught:
        b = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    assert b.total_thickness() == pytest.approx(1000.0)     # CRUST1.0's own
    assert b.sediment_thickness_source is None
    assert [w for w in caught if issubclass(w.category, FallbackWarning)
            and 'GlobSed grid cannot be read' in str(w.message)]


def test_an_uninstalled_globsed_keeps_the_native_column_quietly(
        tmp_path, monkeypatch):
    from uacpy.core.exceptions import FallbackWarning
    _write_crust1(tmp_path, marked_cells=True)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path))
    _cache.invalidate_grids()
    crust1_local._model.memo.clear()
    with recorded_warnings() as caught:
        b = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    assert b.total_thickness() == pytest.approx(1000.0)
    assert not [w for w in caught if issubclass(w.category, FallbackWarning)
                and 'GlobSed' in str(w.message)]


def test_crust1_use_globsed_false(cache):
    b = crust1_local.fetch_bottom_crust1((30.0, -40.0), use_globsed=False)
    assert b.total_thickness() == pytest.approx(1000.0)
    assert b.sediment_thickness_source is None


def test_crust1_transect(cache):
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=3)
    assert isinstance(rdl, Bottom)
    assert len(rdl.columns) == 3 and rdl.ranges[0] == 0.0
    assert rdl.sediment_thickness_source == 'globsed'   # GlobSed applied per point


def test_crust1_transect_over_zero_sediment_cells_warns_once_with_a_count(
        cache):
    """A transect whose waypoints all sit on a zero-sediment column gives
    one discard warning counting them, not one per waypoint."""
    with recorded_warnings() as rec:
        crust1_local.fetch_bottom_crust1_transect(
            (82.5, -56.8), (82.5, -56.2), n_points=3)
    said = [str(w.message) for w in rec
            if 'no sediment layers' in str(w.message)]
    assert len(said) == 1 and 'at 3 of 3 waypoints' in said[0]


def _land_north_of(monkeypatch, lat_min):
    """Make every CRUST1.0 cell at or north of ``lat_min`` dry land."""
    column = crust1_local._column

    def fake(lat, lon):
        bnds, vp, vs, rho = column(lat, lon)
        if lat >= lat_min:
            bnds = np.array(bnds, dtype=float)
            bnds[1] = 0.2                   # water base above sea level
        return bnds, vp, vs, rho
    monkeypatch.setattr(crust1_local, '_column', fake)


def test_crust1_transect_fills_a_land_waypoint_from_its_neighbour(
        cache, monkeypatch):
    _land_north_of(monkeypatch, 30.9)
    with pytest.warns(UserWarning, match='1 of 3 transect waypoints'):
        rdl = crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), n_points=3)
    assert len(rdl.columns) == 3
    assert rdl.columns[2] is not rdl.columns[1]
    assert (rdl.columns[2].total_thickness()
            == rdl.columns[1].total_thickness())
    # The filled column's records name its own waypoint, so its offset is the
    # distance to the 30-31°N cell it took; the source column's are untouched.
    from uacpy.core.geo import great_circle_km
    filled = rdl.columns[2].halfspace.data_sources
    assert [r.requested_point for r in filled] == pytest.approx(
        [(31.0, -40.0)] * len(filled))
    crust1 = filled[0]
    assert crust1.source.id == 'crust1' and crust1.from_neighbour_cell is True
    assert crust1.data_point == (30.5, -39.5)
    assert crust1.offset_km == pytest.approx(
        great_circle_km(31.0, -40.0, 30.5, -39.5))
    source = rdl.columns[1].halfspace.data_sources[0]
    assert source.requested_point == pytest.approx((30.5, -40.0))
    assert source.from_neighbour_cell is False


def test_crust1_transect_raises_a_waypoint_read_error_rather_than_filling(
        cache, monkeypatch):
    column = crust1_local._column

    def failing(lat, lon):
        if lat >= 30.9:
            raise DataFetchError("Cached crust1 data is present but unreadable.")
        return column(lat, lon)
    monkeypatch.setattr(crust1_local, '_column', failing)
    with recorded_warnings() as caught:
        with pytest.raises(DataFetchError, match='unreadable'):
            crust1_local.fetch_bottom_crust1_transect(
                (30.0, -40.0), (31.0, -40.0), n_points=3)
    assert not [w for w in caught if 'transect waypoints' in str(w.message)]


def test_crust1_transect_all_land_raises(cache, monkeypatch):
    _land_north_of(monkeypatch, -90.0)
    with pytest.raises(DataFetchError, match='anywhere along the transect'):
        crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), n_points=3)


def test_crust1_transect_all_water_fills_nothing(cache):
    with recorded_warnings() as caught:
        crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), n_points=3)
    assert not [w for w in caught if 'transect waypoints' in str(w.message)]


@pytest.mark.parametrize("point, shape", [
    ((30.0, -40.0), 'sediment over basement'),
    ((10.0, 10.0), 'bare rock'),        # the other column shape the builder makes
])
def test_crust1_roughness_lands_on_the_seafloor_interface(cache, point, shape):
    """``SedimentLayer.roughness`` is the interface at the *top* of its layer,
    so the seafloor is the first layer's. Every other bottom fetcher takes
    ``roughness=``; these two claim signature parity with them."""
    assert crust1_local.fetch_bottom_crust1(point).layers[0].roughness == 0.0
    rough = crust1_local.fetch_bottom_crust1(point, roughness=0.5)
    assert rough.layers[0].roughness == pytest.approx(0.5), shape


def test_crust1_roughness_is_the_top_interface_not_the_deepest(cache):
    """The cached fixture's columns are single-layer, where the seafloor and
    the deepest interface are the same object. A column with three sediment
    layers separates them: only the topmost one is the water/seabed
    interface."""
    n = crust1_local._MID_CRYST + 2
    boundaries = np.array([0.0, -0.3, -0.9, -1.8, -6.0, -12.0, -20.0, -30.0])[:n]
    column = crust1_local._layered_from_column(
        boundaries, np.linspace(1.8, 7.0, n), np.linspace(0.5, 4.0, n),
        np.linspace(1.7, 3.0, n), sediment_attenuation=0.5,
        basement_attenuation=0.1, elastic=True, sediment_thickness=None,
        roughness=0.5)
    assert len(column.layers) > 1, "the synthetic column collapsed to one layer"
    assert [layer.roughness for layer in column.layers] == [0.5] + [0.0] * (
        len(column.layers) - 1)


def test_crust1_roughness_leaves_the_geoacoustics_alone(cache):
    """The knob is an interface property; it must not move Vp, Vs, ρ or the
    sediment column."""
    plain = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    rough = crust1_local.fetch_bottom_crust1((30.0, -40.0), roughness=0.5)
    assert ([(l.thickness, l.sound_speed, l.density, l.shear_speed)
             for l in rough.layers]
            == [(l.thickness, l.sound_speed, l.density, l.shear_speed)
                for l in plain.layers])
    assert rough.halfspace.sound_speed == plain.halfspace.sound_speed
    assert rough.total_thickness() == pytest.approx(plain.total_thickness())


def test_crust1_transect_carries_roughness_to_every_waypoint(cache):
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=3, roughness=0.5)
    assert [c.layers[0].roughness for c in rdl.columns] == [0.5, 0.5, 0.5]
    plain = crust1_local.fetch_bottom_crust1_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=3)
    assert [c.layers[0].roughness for c in plain.columns] == [0.0, 0.0, 0.0]


def test_every_bottom_fetcher_takes_a_roughness_argument():
    """The parity ``fetch_bottom_crust1``'s docstring claims with the network
    bottom fetchers, checked across the package-level dispatchers and every
    provider's point and transect fetcher."""
    import inspect

    import uacpy.data as data
    from uacpy.data import environment

    fetchers = [data.fetch_bottom, data.fetch_bottom_transect]
    for provider in environment._BOTTOM_PROVIDERS:
        for cached in ((True, False) if provider.has_cached_variant else (None,)):
            pair = (provider.resolve(cached) if cached is not None
                    else provider.resolve())
            fetchers.extend(pair)
    # A transect sampled from a point fetcher passes its options to it.
    fetchers = [getattr(fn, 'point_fetcher', fn) for fn in fetchers]
    missing = [getattr(fn, '__name__', repr(fn)) for fn in fetchers
               if 'roughness' not in inspect.signature(fn).parameters]
    assert missing == []


@pytest.mark.parametrize('module_name, name, ignored', [
    ('uacpy.data.crust1_local', 'fetch_bottom_crust1',
     ('timeout', 'water_sound_speed')),
    ('uacpy.data.crust1_local', 'fetch_bottom_crust1_transect',
     ('timeout', 'verbose', 'water_sound_speed')),
    ('uacpy.data.diesing_local', 'fetch_bottom_diesing', ('timeout',)),
    ('uacpy.data.graw_local', 'fetch_bottom_graw', ('timeout', 'verbose')),
    ('uacpy.data.emodnet_local', 'fetch_bottom_emodnet_local', ('timeout',)),
    ('uacpy.data.sediment_db', 'fetch_bottom_grainsize',
     ('timeout', 'verbose')),
])
def test_an_offline_seabed_backend_takes_no_setting_it_would_ignore(
        module_name, name, ignored):
    """An offline backend reads no network and CRUST1.0 converts no grain
    size, so these keywords would change nothing; the bottom chain hands
    each backend only what it takes."""
    import importlib
    import inspect
    params = inspect.signature(
        getattr(importlib.import_module(module_name), name)).parameters
    assert not set(ignored) & set(params)


def test_crust1_transect_accepts_max_points(cache):
    # environment._fetch_bottom forwards max_points to every transect bottom
    # fetcher; crust1's takes it as the others do: an explicit n_points at or
    # below it is used as given, one above it refused naming both.
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=3, max_points=3)
    assert isinstance(rdl, Bottom)
    assert len(rdl.columns) == 3
    with pytest.raises(ConfigurationError,
                       match=r'n_points=4 exceeds max_points=3'):
        crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), n_points=4, max_points=3)


def _crust1_cells_read(bottom):
    """The 1° cells (floor lat, floor lon) a CRUST1.0 transect's columns
    read, from their 'crust1' records."""
    return [tuple(int(np.floor(v)) for v in col.halfspace.data_sources[0]
                  .data_point) for col in bottom.columns]


@pytest.mark.parametrize('use_globsed, n_columns', [(False, 4), (True, 8)])
def test_crust1_auto_transect_keeps_the_waypoints_bracketing_each_change(
        cache, use_globsed, n_columns):
    """'auto' probes the budget and keeps the two waypoints around each
    change of cell (at 31°N) and, with GlobSed, of its 1° node (nearest
    node: at 30.5 and 31.5°N in this cache), endpoints anchored."""
    from uacpy.core.geo import geodesic_waypoints
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (30.2, -40.0), (31.8, -40.0), n_points='auto',
        use_globsed=use_globsed)
    assert len(rdl.columns) == n_columns
    cells = _crust1_cells_read(rdl)
    first_31 = cells.index((31, -40))
    assert cells[:first_31] == [(30, -40)] * first_31
    _, _, probe_ranges = geodesic_waypoints((30.2, -40.0), (31.8, -40.0),
                                            1000)
    step = float(probe_ranges[1] - probe_ranges[0])
    assert rdl.ranges[first_31] - rdl.ranges[first_31 - 1] == pytest.approx(
        step)


def test_crust1_auto_transect_reads_every_cell_an_oblique_track_crosses(
        cache):
    """(60, -30) → (62, 0) crosses tens of 1° cells, more than one per
    degree of arc: every cell the probe crosses is read."""
    from uacpy.core.geo import geodesic_waypoints
    lats, lons, _ = geodesic_waypoints((60.0, -30.0), (62.0, 0.0), 1000)
    crossed = {(int(np.floor(la)), int(np.floor(lo)))
               for la, lo in zip(lats, lons)}
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (60.0, -30.0), (62.0, 0.0), n_points='auto', use_globsed=False)
    assert set(_crust1_cells_read(rdl)) == crossed
    assert len(crossed) > 30


def test_crust1_auto_transect_takes_its_budget(cache):
    """max_points is the probe: 4 waypoints over a meridian crossing the
    31° line keep all 4 (two runs of two)."""
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (30.2, -40.0), (31.8, -40.0), n_points='auto', max_points=4,
        use_globsed=False)
    assert _crust1_cells_read(rdl) == [(30, -40), (30, -40), (31, -40),
                                       (31, -40)]


def test_a_crust1_column_reads_its_globsed_node_once(cache, monkeypatch):
    """The thickness and the column's 'globsed' record come from one
    offset-rule pass, so a far node gives one note, not two."""
    from uacpy.data import globsed_local
    calls = []

    def counted(original):
        def wrapper(*args, **kwargs):
            calls.append(kwargs.get('who'))
            return original(*args, **kwargs)
        return wrapper
    monkeypatch.setattr(globsed_local, 'globsed_node',
                        counted(globsed_local.globsed_node))
    monkeypatch.setattr(crust1_local, 'globsed_node',
                        counted(crust1_local.globsed_node))
    bottom = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    assert bottom.sediment_thickness_source == 'globsed'
    assert calls == ['fetch_bottom_crust1']


def test_crust1_transect_without_max_points_is_uncapped(cache):
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=7)
    assert len(rdl.columns) == 7


def test_an_unset_crust1_count_takes_six_waypoints_within_the_budget(cache):
    for max_points, expected in ((None, 6), (3, 3)):
        rdl = crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), max_points=max_points)
        assert len(rdl.columns) == expected


def test_crust1_transect_rejects_max_points_below_two(cache):
    with pytest.raises(ConfigurationError, match='max_points'):
        crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), n_points=6, max_points=1)


def test_crust1_emits_commercial_warning(cache):
    # CRUST1.0 is non-commercial (no formal licence); the low-level fetcher must
    # warn so a direct caller is never silent, and the transect fetcher must
    # warn exactly once (not once per waypoint).
    with pytest.warns(UserWarning, match='commercial'):
        crust1_local.fetch_bottom_crust1((30.0, -40.0))
    with recorded_warnings() as caught:
        crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), n_points=4)
    commercial = [w for w in caught
                  if issubclass(w.category, UserWarning)
                  and 'commercial' in str(w.message)]
    assert len(commercial) == 1


@pytest.mark.parametrize('speed, notices', [(1480.0, 1), (None, 0)])
def test_a_water_sound_speed_crust1_does_not_use_is_announced(cache, speed,
                                                              notices):
    """CRUST1.0 carries measured layer speeds and converts no grain size,
    so a water_sound_speed= it answers changed nothing: one FallbackWarning
    says so; without the argument there is nothing to announce."""
    from uacpy.core.exceptions import FallbackWarning
    from uacpy.data import fetch_bottom
    with recorded_warnings() as caught:
        fetch_bottom((30.0, -40.0), source='crust1', depth=3000.0,
                     water_sound_speed=speed)
    unused = [w for w in caught if issubclass(w.category, FallbackWarning)
              and f'water_sound_speed={speed} was not used'
              in str(w.message)]
    assert len(unused) == notices


@pytest.mark.parametrize('kw, expected', [
    ({'model': 'apl-uw', 'depth': 3000.0},
     ["fetch_bottom: depth=3000.0", "fetch_bottom: model='apl-uw'"]),
    ({'hamilton_fit': 'abyssal-plain'},
     ["fetch_bottom: hamilton_fit='abyssal-plain'"]),
    ({'water_density': 1.0233}, ["fetch_bottom: water_density=1.0233"]),
    ({}, []),
])
def test_the_settings_crust1_does_not_read_are_announced(cache, monkeypatch,
                                                         kw, expected):
    """CRUST1.0 converts no grain size and is not depth-driven: a model,
    hamilton_fit or depth given when it answers changed nothing (the depth
    only stood in for the dry-point lookup), one notice each."""
    from uacpy.core.exceptions import FallbackWarning
    from uacpy.data import fetch_bottom
    monkeypatch.setattr(environment, '_refuse_a_dry_point',
                        lambda point, **kw: None)
    with recorded_warnings() as caught:
        fetch_bottom((30.0, -40.0), source='crust1',
                     **{'depth': None, **kw})
    unused = sorted(str(w.message).split(' was not used')[0] for w in caught
                    if issubclass(w.category, FallbackWarning)
                    and 'was not used' in str(w.message))
    assert unused == expected


def test_a_crust1_environment_lists_the_licence_once(cache):
    """The CRUST1.0 fetcher and fetch_environment's catalogue check give the
    one licence wording, so the call's single summary lists it once."""
    from uacpy.core.exceptions import ProvenanceWarning
    from uacpy.data import fetch_environment
    with recorded_warnings() as caught:
        env = fetch_environment((30.0, -40.0), bathymetry=3000.0, ssp=1500.0,
                                bottom_sources='crust1')
    assert 'crust1' in [p.source.id for p in env.data_sources]
    (notice,) = [str(w.message) for w in caught
                 if issubclass(w.category, ProvenanceWarning)]
    assert notice.count('does not permit commercial use') == 1


@pytest.mark.parametrize('read', [
    lambda: crust1_local.fetch_crust1_profile((30.0, -40.0)),
    lambda: crust1_local.fetch_bottom_crust1((30.0, -40.0)),
    lambda: crust1_local.fetch_bottom_crust1_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=3),
    lambda: environment.fetch_bottom((30.0, -40.0), source='crust1'),
    lambda: environment.fetch_bottom_transect(
        (30.0, -40.0), (31.0, -40.0), n_points=3, source='crust1'),
], ids=['fetch_crust1_profile', 'fetch_bottom_crust1',
        'fetch_bottom_crust1_transect', 'fetch_bottom', 'fetch_bottom_transect'])
def test_every_public_crust1_reader_warns_that_it_is_non_commercial(
        cache, monkeypatch, read):
    from uacpy.core.exceptions import ProvenanceWarning
    # fetch_bottom first asks whether the point is wet; this cache holds no
    # GEBCO grid, so that lookup would go to OpenTopoData.
    monkeypatch.setattr(environment, '_refuse_a_dry_point',
                        lambda point, **kw: None)
    with recorded_warnings() as caught:
        read()
    assert [w for w in caught if issubclass(w.category, ProvenanceWarning)
            and 'commercial' in str(w.message)]


def test_crust1_transect_opens_no_process_global_filter_window(cache):
    # The transect buys its once-per-fetch notice from the non-warning builder,
    # not from a ``warnings.catch_warnings()`` window: ``warnings.filters`` is
    # process-global, so such a window mutes every thread for as long as it is
    # held.
    opened = []
    real_catch_warnings = warnings.catch_warnings

    class _CountingCatchWarnings(real_catch_warnings):
        def __enter__(self):
            opened.append(1)
            return super().__enter__()

    warnings.catch_warnings = _CountingCatchWarnings
    try:
        crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (31.0, -40.0), n_points=3)
    finally:
        warnings.catch_warnings = real_catch_warnings
    assert opened == []


def test_crust1_transect_lets_another_thread_raise_the_same_notice(cache):
    # The transect runs on one thread while another raises the very notice the
    # transect wants quiet for its own waypoints. Only that thread's copy may
    # be silenced. The probe is released from inside a waypoint build, so no
    # timing decides the outcome.
    inside_a_waypoint = threading.Event()
    probe_raised = threading.Event()
    delivered = []
    real_builder = crust1_local._bottom_at_point

    def releasing_builder(*args, **kwargs):
        inside_a_waypoint.set()
        probe_raised.wait(30.0)
        return real_builder(*args, **kwargs)

    def run_the_transect():
        try:
            crust1_local.fetch_bottom_crust1_transect(
                (30.0, -40.0), (31.0, -40.0), n_points=3)
        finally:
            inside_a_waypoint.set()

    with warnings.catch_warnings():
        warnings.simplefilter('always')
        warnings.showwarning = (
            lambda message, *a, **k: delivered.append(str(message)))
        crust1_local._bottom_at_point = releasing_builder
        try:
            worker = threading.Thread(target=run_the_transect)
            worker.start()
            assert inside_a_waypoint.wait(30.0)
            before = delivered.count(crust1_local._COMMERCIAL_WARNING)
            warnings.warn(crust1_local._COMMERCIAL_WARNING, UserWarning)
            after = delivered.count(crust1_local._COMMERCIAL_WARNING)
            probe_raised.set()
            worker.join(30.0)
        finally:
            crust1_local._bottom_at_point = real_builder
    assert not worker.is_alive()
    assert before == 1                  # the transect's own, raised once
    assert after == 2                   # and this thread's, not swallowed
    assert delivered.count(crust1_local._COMMERCIAL_WARNING) == 2


def test_crust1_missing_cache_names_flag(tmp_path, monkeypatch):
    monkeypatch.setenv('UACPY_DATA_CACHE', str(tmp_path / 'empty'))
    crust1_local._model.memo.clear()
    with pytest.raises(ConfigurationError, match='install.sh --data crust1'):
        crust1_local.fetch_bottom_crust1((30.0, -40.0))


# ── downloads (mocked) ───────────────────────────────────────────────────────

def test_globsed_download(tmp_path, monkeypatch):
    src = tmp_path / 'src.nc'
    ds = netCDF4.Dataset(src, 'w')
    ds.createDimension('lat', 2); ds.createDimension('lon', 2)
    ds.createVariable('lat', 'f8', ('lat',))[:] = [0, 1]
    ds.createVariable('lon', 'f8', ('lon',))[:] = [0, 1]
    ds.createVariable('z', 'f4', ('lat', 'lon'))[:] = 1.0
    ds.close()
    blob = src.read_bytes()
    # Force the urllib fallback (no real curl to NCEI) and mock the fetch.
    # GlobSed and Graw share ``_http.download_grid_file``, so the transport
    # seam is that module's, not the backend's.
    monkeypatch.setattr(_http, 'curl_download', lambda *a, **k: False)
    monkeypatch.setattr(_http, 'http_get', lambda url, **kw: blob)
    out = globsed_local.download_globsed_db(cache_dir=str(tmp_path / 'o'))
    assert out.exists() and out.name == 'GlobSed-v3.nc'


def test_graw_download(tmp_path, monkeypatch):
    """The Graw grid runs the same shared fetch flow as GlobSed, and keeps its
    own file name and log wording."""
    from uacpy.data import graw_local
    src = tmp_path / 'graw_src.nc'
    ds = netCDF4.Dataset(src, 'w')
    ds.createDimension('lat', 2)
    ds.createDimension('lon', 2)
    ds.createVariable('lat', 'f8', ('lat',))[:] = [0, 1]
    ds.createVariable('lon', 'f8', ('lon',))[:] = [0, 1]
    ds.createVariable('z', 'f4', ('lat', 'lon'))[:] = 1.8
    ds.close()
    blob = src.read_bytes()
    monkeypatch.setattr(_http, 'curl_download', lambda *a, **k: False)
    monkeypatch.setattr(_http, 'http_get', lambda url, **kw: blob)
    out = graw_local.download_graw_db(cache_dir=str(tmp_path / 'g'))
    assert out.exists() and out.name == graw_local.GRAW_FILE


def test_crust1_download(tmp_path, monkeypatch):
    buf = io.BytesIO()
    blob = b'0 0 0 0 0 0 0 0 0\n'
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name in ('crust1.bnds', 'crust1.vp', 'crust1.vs', 'crust1.rho'):
            info = tarfile.TarInfo(name); info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))
    # The transport is what this exercises, so the digests move to the stand-in
    # rows: with the published ones in place the download would be refused,
    # which is the subject of its own test below.
    monkeypatch.setattr(crust1_local, 'CRUST1_MD5',
                        {name: hashlib.md5(blob).hexdigest()
                         for name in crust1_local.CRUST1_MD5})
    monkeypatch.setattr(crust1_local, 'http_get',
                        lambda url, **kw: buf.getvalue())
    out = crust1_local.download_crust1_db(cache_dir=str(tmp_path / 'o'))
    assert (out / 'crust1.bnds').exists()


def test_globsed_interrupted_curl_no_final_file(tmp_path, monkeypatch):
    """A curl killed mid-transfer must not poison the cache with a truncated
    grid at the final path."""
    from pathlib import Path
    dest = tmp_path / 'o'

    def fake_run(cmd, **kw):
        Path(cmd[cmd.index('-o') + 1]).write_bytes(b'truncated')
        raise KeyboardInterrupt

    monkeypatch.setattr(_http.shutil, 'which', lambda n: '/usr/bin/curl')
    monkeypatch.setattr(_http.subprocess, 'run', fake_run)
    with pytest.raises(KeyboardInterrupt):
        globsed_local.download_globsed_db(cache_dir=str(dest))
    assert not (dest / globsed_local.GLOBSED_FILE).exists()


def test_crust1_compressional_attenuation_follows_coa_table_1_3(cache):
    # CRUST1.0 carries no Q: the sediment layers take 0.6 dB/λ, the median of
    # COA Table 1.3's unconsolidated rows (clay 0.2, silt 1.0, sand 0.8,
    # gravel 0.6, moraine 0.4); the basement 0.1, basalt's and limestone's.
    assert np.median([0.2, 1.0, 0.8, 0.6, 0.4]) == 0.6
    bottom = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    assert [layer.attenuation for layer in bottom.layers] == \
        pytest.approx([0.6] * len(bottom.layers))
    assert bottom.halfspace.attenuation == pytest.approx(0.1)


def test_crust1_shear_attenuation_follows_coa_table_1_3(cache):
    """Computational Ocean Acoustics Table 1.3 gives α_p / α_s in dB per
    wavelength: clay 0.2/1.0, silt 1.0/1.5, sand 0.8/2.5, gravel 0.6/1.5,
    basalt 0.1/0.2. Shear loss is 1.5 to 5 times the compressional value in
    every unconsolidated sediment, so reusing the compressional default for
    both understated it by a factor of 3 in the sediment and 2 in the
    basement."""
    assert crust1_local.DEFAULT_SEDIMENT_SHEAR_ATTENUATION == 1.5
    assert crust1_local.DEFAULT_BASEMENT_SHEAR_ATTENUATION == 0.2
    bottom = crust1_local.fetch_bottom_crust1((30.0, -40.0))
    for layer in bottom.layers:
        if layer.shear_speed > 0:
            assert layer.shear_attenuation == pytest.approx(1.5)
            assert layer.shear_attenuation > layer.attenuation
    assert bottom.halfspace.shear_attenuation == pytest.approx(0.2)
    assert (bottom.halfspace.shear_attenuation
            > bottom.halfspace.attenuation)


def test_crust1_shear_attenuation_is_a_public_keyword(cache):
    """Both new defaults are overridable at the point and transect fetchers."""
    bottom = crust1_local.fetch_bottom_crust1(
        (30.0, -40.0), sediment_shear_attenuation=0.9,
        basement_shear_attenuation=0.05)
    assert bottom.layers[0].shear_attenuation == pytest.approx(0.9)
    assert bottom.halfspace.shear_attenuation == pytest.approx(0.05)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rd = crust1_local.fetch_bottom_crust1_transect(
            (30.0, -40.0), (30.5, -40.0), n_points=2,
            sediment_shear_attenuation=0.9, basement_shear_attenuation=0.05)
    column = rd.columns[0] if hasattr(rd, 'columns') else rd
    layers = getattr(column, 'layers', None) or rd.layers
    assert layers[0].shear_attenuation == pytest.approx(0.9)


def test_a_non_elastic_crust1_column_carries_no_shear_loss(cache):
    """``elastic=False`` drops Vs, and a fluid layer must carry no shear
    attenuation whatever the default says."""
    bottom = crust1_local.fetch_bottom_crust1((30.0, -40.0), elastic=False)
    for layer in bottom.layers:
        assert layer.shear_speed == 0.0
        assert layer.shear_attenuation == 0.0
    assert bottom.halfspace.shear_attenuation == 0.0


def test_crust1_fetches_from_the_url_it_is_given(tmp_path, monkeypatch):
    """The address is an argument, so a mirror or a locally served file
    reaches the same reader.

    The published tarball sits on a personal academic page: every path under
    that host answers 403 while the host itself serves 200, which no retry
    inside this package can do anything about.
    """
    import io as _io
    import tarfile as _tarfile

    from uacpy.data import crust1_local

    grids = {'crust1.bnds': b'0.0\n', 'crust1.vp': b'6.0\n',
             'crust1.vs': b'3.5\n', 'crust1.rho': b'2.7\n'}
    monkeypatch.setattr(crust1_local, 'CRUST1_MD5',
                        {name: hashlib.md5(body).hexdigest()
                         for name, body in grids.items()})
    buffer = _io.BytesIO()
    with _tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for name, body in grids.items():
            info = _tarfile.TarInfo(f'crust1.0/{name}')
            info.size = len(body)
            archive.addfile(info, _io.BytesIO(body))
    blob = buffer.getvalue()

    asked = []

    def fake_get(url, **kwargs):
        asked.append(url)
        return blob

    monkeypatch.setattr(_http, 'http_get', fake_get)
    monkeypatch.setattr(crust1_local, 'http_get', fake_get)
    mirror = 'https://mirror.invalid/crust1.0.tar.gz'
    out = crust1_local.download_crust1_db(cache_dir=str(tmp_path / 'c'),
                                          url=mirror)
    assert asked == [mirror], (
        f"the mirror was ignored; fetched {asked} instead")
    assert sorted(p.name for p in out.iterdir()) == sorted(grids)


def test_crust1_asks_the_published_address_before_any_mirror(tmp_path,
                                                            monkeypatch):
    """The publisher is asked before any mirror.

    A mirror is a fallback rather than a replacement, and the order is what
    says so: a restored publisher is used again without an edit here.
    """
    from uacpy.data import crust1_local

    asked = []

    def fake_get(url, **kwargs):
        asked.append(url)
        raise DataFetchError('stop here', remediation='')

    monkeypatch.setattr(crust1_local, 'http_get', fake_get)
    with pytest.raises(DataFetchError, match='any known address'):
        crust1_local.download_crust1_db(cache_dir=str(tmp_path / 'c'))
    assert asked[0] == crust1_local.CRUST1_URL
    assert asked[1:] == list(crust1_local.CRUST1_MIRROR_URLS)


def _crust1_tarball(bodies):
    """A CRUST1.0-shaped tar.gz carrying ``bodies`` as its four grids."""
    import io as _io
    import tarfile as _tarfile

    buffer = _io.BytesIO()
    with _tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for name, body in bodies.items():
            info = _tarfile.TarInfo(f'crust1.0/{name}')
            info.size = len(body)
            archive.addfile(info, _io.BytesIO(body))
    return buffer.getvalue()


def test_crust1_falls_back_to_a_mirror_when_the_publisher_does_not_answer(
        tmp_path, monkeypatch):
    """Every path under ``igppweb.ucsd.edu`` answers 403, so the published
    address alone fetches nothing and the mirror carries the download."""
    from uacpy.data import crust1_local

    bodies = {name: b'1.0\n' for name in crust1_local.CRUST1_MD5}
    digests = {name: hashlib.md5(body).hexdigest()
               for name, body in bodies.items()}
    monkeypatch.setattr(crust1_local, 'CRUST1_MD5', digests)

    def fake_get(url, **kwargs):
        if url == crust1_local.CRUST1_URL:
            raise DataFetchError('HTTP 403 Forbidden', remediation='')
        return _crust1_tarball(bodies)

    monkeypatch.setattr(crust1_local, 'http_get', fake_get)
    out = crust1_local.download_crust1_db(cache_dir=str(tmp_path / 'c'))
    assert sorted(p.name for p in out.iterdir()) == sorted(bodies)


def test_a_digest_mismatch_names_the_address_that_served_the_archive(
        tmp_path, monkeypatch):
    """The publisher did not answer and a mirror served a wrong grid: the
    refusal names the mirror, the address to avoid."""
    from uacpy.data import crust1_local

    def fake_get(url, **kwargs):
        if url == crust1_local.CRUST1_URL:
            raise DataFetchError('HTTP 403 Forbidden', remediation='')
        return _crust1_tarball({name: b'1.0\n'
                                for name in crust1_local.CRUST1_MD5})

    monkeypatch.setattr(crust1_local, 'http_get', fake_get)
    mirror = crust1_local.CRUST1_MIRROR_URLS[0]
    with pytest.raises(DataFetchError,
                       match=rf"from {re.escape(mirror)} is not the "
                             rf"published grid"):
        crust1_local.download_crust1_db(cache_dir=str(tmp_path / 'c'))


def test_a_grid_that_is_not_the_published_one_is_refused(tmp_path,
                                                         monkeypatch):
    """The digests are what decide whether a download is CRUST1.0.

    Nothing verified that before, so any mirror could have served anything.
    A tampered grid must not reach the cache — and neither must the three
    beside it that happen to be right, which is why the check runs over the
    whole archive before a single file is written.
    """
    from uacpy.data import crust1_local

    bodies = {name: b'1.0\n' for name in crust1_local.CRUST1_MD5}
    digests = {name: hashlib.md5(body).hexdigest()
               for name, body in bodies.items()}
    monkeypatch.setattr(crust1_local, 'CRUST1_MD5', digests)
    bodies['crust1.vp'] = b'9.9\n'          # not what the digest says

    monkeypatch.setattr(crust1_local, 'http_get',
                        lambda url, **kw: _crust1_tarball(bodies))
    dest = tmp_path / 'c'
    with pytest.raises(DataFetchError, match='is not the published grid'):
        crust1_local.download_crust1_db(cache_dir=str(dest))
    written = list((dest / 'crust1').glob('crust1.*')) if dest.exists() else []
    assert not written, f"a refused archive still wrote {written}"


# ── Land cells ───────────────────────────────────────────────────────────────
def _crust1_cache_with_cell(tmp_path, monkeypatch, lat, lon, water_base_km):
    """A fresh CRUST1.0 cache whose cell at ``(lat, lon)`` has its water-layer
    base at ``water_base_km`` (positive up: +0.54 is 540 m of ground above sea
    level, 0.0 is a coastline, -0.01 is 10 m of water)."""
    root = tmp_path / 'land_cache'
    _write_crust1(root)
    bnds = root / 'crust1' / 'crust1.bnds'
    lines = bnds.read_text().splitlines()
    idx = (89 - int(np.floor(lat))) * 360 + int(np.floor(lon)) + 180
    top = max(water_base_km, 0.0)
    lines[idx] = ' '.join('%g' % v for v in
                          [top, water_base_km, water_base_km,
                           water_base_km - 1, water_base_km - 1,
                           water_base_km - 1, -10, -20, -30])
    bnds.write_text('\n'.join(lines) + '\n')
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    crust1_local._model.memo.clear()
    return root


@pytest.mark.parametrize('water_base_km', [0.54, 0.0])
def test_crust1_refuses_a_cell_with_no_water_layer(
        tmp_path, monkeypatch, water_base_km):
    """A land cell (water_depth = -540) and a coastline cell (0) both
    raise, with the bathymetry fetchers' remediation, instead of returning a
    seabed column for ground that has none."""
    _crust1_cache_with_cell(tmp_path, monkeypatch, 45.0, 5.0, water_base_km)
    profile = crust1_local.fetch_crust1_profile((45.0, 5.0))
    assert profile.water_depth == pytest.approx(-water_base_km * 1000.0)
    with pytest.raises(DataFetchError, match='no water layer') as info:
        crust1_local.fetch_bottom_crust1((45.0, 5.0))
    assert 'offshore point' in info.value.remediation
    assert 'supply a bottom directly' in info.value.remediation


def test_crust1_builds_the_shallowest_wet_cell(tmp_path, monkeypatch):
    """10 m of water is the other side of the guard: the column builds."""
    _crust1_cache_with_cell(tmp_path, monkeypatch, 45.0, 5.0, -0.01)
    b = crust1_local.fetch_bottom_crust1((45.0, 5.0), use_globsed=False)
    assert b.total_thickness() == pytest.approx(1000.0)


def test_crust1_transect_fills_a_land_cell_from_the_nearest_water(
        tmp_path, monkeypatch):
    _crust1_cache_with_cell(tmp_path, monkeypatch, 45.0, 5.0, 0.54)
    with pytest.warns(UserWarning, match='1 of 3 transect waypoints'):
        rdl = crust1_local.fetch_bottom_crust1_transect(
            (44.5, 4.5), (45.5, 5.5), n_points=3, use_globsed=False)
    assert len(rdl.ranges) == 3
    # The same transect over water builds every waypoint.
    _crust1_cache_with_cell(tmp_path / 'wet', monkeypatch, 45.0, 5.0, -4.0)
    rdl = crust1_local.fetch_bottom_crust1_transect(
        (44.5, 4.5), (45.5, 5.5), n_points=3, use_globsed=False)
    assert len(rdl.ranges) == 3
