"""Tests for the order of the seabed chains ('auto', 'local') with water
depth.

EMODnet's Folk classes describe shelf sediments: its "Mud to muddy Sand"
class, which is nearly all of what it maps below the shelf break, converts to
a silt (ϕ = 5, speed ratio 1.06) where the deep-sea sources give clay and
ooze (ratio 1.00 and below). So beyond the shelf limit a preset chain asks
the Diesing deep-sea lithology map first, a value read at the point itself,
then its other sources, and EMODnet only ahead of the last-resort rule; on
the shelf, with no depth known, and for sources the caller names, the order
is the one written.

The data are synthetic: an EMODnet "Mud to muddy Sand" polygon over the test
points, a silty-clay grain-size sample at each, and a lithology map reading
clay wherever it is installed.
"""

import socket
import urllib.error

import numpy as np
import pytest

pytest.importorskip('shapely')

import uacpy.data as data
from uacpy.data import _cache, emodnet_local, sediment_db
from uacpy.data import environment as env_mod
from uacpy.tests.conftest import recorded_warnings

#: A deep site on the Biscay slope and a second one 0.5° south of it, both
#: inside the polygon, each with a grain-size sample on it.
SITE, SOUTH = (46.5, -6.5), (46.0, -6.5)
LENGTH = 55_597.0                      # SITE to SOUTH, m
SHELF, DEEP = 72.0, 4644.0             # water depths, m
#: Grain sizes (ϕ) of the polygon's class, of the samples and of the
#: lithology map's clay.
MUD_PHI, SAMPLE_PHI, CLAY_PHI = 5.0, 8.5, 9.0


@pytest.fixture(autouse=True)
def _no_live_dry_point_check(monkeypatch):
    """The bottom fetchers first ask whether the point is dry, from the
    GEBCO grid or else OpenTopoData; these tests are about the chain behind
    that check, so it never reaches the network."""
    from uacpy.data import bathymetry
    noop = lambda point, **kw: None                            # noqa: E731
    monkeypatch.setattr(bathymetry, '_refuse_a_dry_point', noop)
    monkeypatch.setattr(env_mod, '_refuse_a_dry_point', noop)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every live host is unreachable, at once and with no retry: only the
    installed data can answer."""
    from uacpy.data import _http

    def urlopen(request, timeout=None):
        raise urllib.error.URLError(socket.gaierror(
            socket.EAI_NONAME, 'Name or service not known'))

    monkeypatch.setattr(_http.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(_http.shutil, 'which', lambda name: None)


def _write_emodnet(root):
    """One Folk class 1 ("Mud to muddy Sand") polygon, 45-48 N, 8-5 W."""
    import shapely
    wkb = shapely.to_wkb(shapely.geometry.box(-8.0, 45.0, -5.0, 48.0))
    (root / 'emodnet').mkdir(parents=True)
    np.savez_compressed(root / 'emodnet' / emodnet_local.INDEX_FILE,
                        codes=np.asarray([1], dtype=np.int32),
                        wkb=np.frombuffer(wkb, dtype=np.uint8),
                        offsets=np.asarray([0, len(wkb)], dtype=np.int64))


def _write_samples(root):
    (root / 'sediment').mkdir(parents=True)
    (root / 'sediment' / 'grainsize.csv').write_text(
        'latitude,longitude,mean_phi\n'
        + ''.join(f'{lat},{lon},{SAMPLE_PHI}\n' for lat, lon in (SITE, SOUTH)))


def _cache_with(tmp_path, monkeypatch, *writers):
    root = tmp_path / 'data_cache'
    root.mkdir()
    for write in writers:
        write(root)
    monkeypatch.setenv('UACPY_DATA_CACHE', str(root))
    _cache.invalidate_grids()
    emodnet_local._index.memo.clear()
    sediment_db._samples.memo.clear()
    return root


@pytest.fixture
def both(tmp_path, monkeypatch):
    """The polygon and the samples installed."""
    yield _cache_with(tmp_path, monkeypatch, _write_emodnet, _write_samples)
    _cache.invalidate_grids()


@pytest.fixture
def polygons_only(tmp_path, monkeypatch):
    """EMODnet installed alone."""
    yield _cache_with(tmp_path, monkeypatch, _write_emodnet)
    _cache.invalidate_grids()


@pytest.fixture
def lithology(monkeypatch):
    """The Diesing lithology map installed, reading clay (class 2) at every
    point; ``lithology['code'] = None`` leaves it with no value anywhere, as
    over water it does not map."""
    from uacpy.data import diesing_local
    state = {'code': 2}

    def class_code(lat, lon):
        return None if state['code'] is None else (state['code'], (lat, lon))

    monkeypatch.setattr(diesing_local, '_class_code', class_code)
    monkeypatch.setattr(diesing_local, '_model',
                        lambda: {'sx': 1.0e4, 'sy': 1.0e4})
    return state


def _seabed(depth, sources, **kwargs):
    """``(source ids, half-space, warnings)`` of the seabed fetch_environment
    gives at :data:`SITE` under ``depth`` metres of 1500 m/s water."""
    with recorded_warnings() as rec:
        env = data.fetch_environment(SITE, bathymetry=depth, ssp=1500.0,
                                     bottom_sources=sources, **kwargs)
    halfspace = env.bottom.columns[0].halfspace
    return [p.source.id for p in env.data_sources], halfspace, rec


# ── at a point ────────────────────────────────────────────────────────────

@pytest.mark.parametrize('preset', ['local', 'auto'])
def test_beyond_the_shelf_a_preset_asks_the_lithology_map_first(
        both, lithology, preset):
    """4644 m of water over a "Mud to muddy Sand" polygon, with a sample on
    the point: the lithology map answers with its clay, a speed ratio at or
    below 1.04 where the polygon's silt is 1.06, and the environment's
    records name the source."""
    ids, seabed, rec = _seabed(DEEP, preset)
    assert ids == ['diesing']
    assert seabed.grain_size_phi == CLAY_PHI
    assert seabed.sound_speed / 1500.0 <= 1.04
    assert list(rec) == []


@pytest.mark.parametrize('preset', ['local', 'auto'])
def test_a_sample_answers_beyond_the_shelf_where_the_map_has_no_value(
        both, lithology, preset):
    lithology['code'] = None
    ids, seabed, rec = _seabed(DEEP, preset)
    assert ids == ['grainsize']
    assert seabed.grain_size_phi == SAMPLE_PHI
    assert seabed.sound_speed / 1500.0 <= 1.04
    assert list(rec) == []


@pytest.mark.parametrize('preset', ['local', 'auto'])
def test_on_the_shelf_a_preset_asks_emodnet_first(both, lithology, preset):
    ids, seabed, _ = _seabed(SHELF, preset)
    assert ids == ['emodnet']
    assert seabed.grain_size_phi == MUD_PHI


@pytest.mark.parametrize('depth, answers', [
    (200.0, 'emodnet'), (200.5, 'diesing')])
def test_the_order_turns_at_the_shelf_limit(both, lithology, depth, answers):
    """The limit is the 200 m the shelf is taken to end at, itself still
    shelf."""
    assert env_mod._SHELF_LIMIT_DEPTH == 200.0
    ids, _, _ = _seabed(depth, 'local')
    assert ids == [answers]


@pytest.mark.parametrize('preset', ['local', 'auto'])
def test_emodnet_answers_beyond_the_shelf_when_it_alone_is_installed(
        polygons_only, preset):
    """EMODnet is passed over for the other sources, not dropped: with no
    lithology map and no sample installed it answers before the depth and
    latitude rule does."""
    ids, seabed, _ = _seabed(DEEP, preset)
    assert ids == ['emodnet']
    assert seabed.grain_size_phi == MUD_PHI


@pytest.mark.parametrize('sources', [
    'emodnet',
    ('emodnet', 'grainsize'),
    ('emodnet', 'grainsize', 'diesing', 'mars', 'pelagic'),
], ids=['one-id', 'a-sequence', 'the-auto-chain-written-out'])
def test_sources_the_caller_names_are_tried_as_given(both, lithology,
                                                     sources):
    """Only the presets follow the depth: an order the caller wrote is the
    caller's, even when it spells the 'auto' chain."""
    ids, seabed, _ = _seabed(DEEP, sources)
    assert ids == ['emodnet']
    assert seabed.grain_size_phi == MUD_PHI


def test_the_preset_orders_beyond_the_shelf():
    """Beyond the shelf the lithology map moves to the head of a preset and
    EMODnet behind every source but the last one, which stays the depth and
    latitude rule; the sources between them keep their order."""
    auto, _ = env_mod._bottom_order('auto')
    local, _ = env_mod._bottom_order('local')
    assert env_mod._order_at_depth(auto, DEEP) == (
        'diesing', 'grainsize', 'mars', 'emodnet', 'pelagic')
    assert env_mod._order_at_depth(local, DEEP) == (
        'diesing', 'grainsize', 'emodnet', 'pelagic')
    for depth in (None, SHELF, 200.0):
        assert env_mod._order_at_depth(auto, depth) == auto
        assert env_mod._order_at_depth(local, depth) == local


# ── fetch_bottom: the depth is the caller's to give ───────────────────────

def test_fetch_bottom_with_no_depth_keeps_the_written_order(both, lithology):
    """A standalone fetch knows no water depth, so the chain is the one
    documented for the shelf."""
    seabed = data.fetch_bottom(SITE, source='local')
    assert [p.source.id for p in seabed.data_sources] == ['emodnet']


def test_fetch_bottom_orders_a_preset_by_the_depth_it_is_given(both,
                                                               lithology):
    """A given depth is read by the preset's order, so it is not announced
    as unused when another source than the depth-driven one answers."""
    with recorded_warnings() as rec:
        seabed = data.fetch_bottom(SITE, source='local', depth=DEEP)
    assert [p.source.id for p in seabed.data_sources] == ['diesing']
    assert [w for w in rec if 'depth=' in str(w.message)] == []


def test_fetch_bottom_announces_a_depth_no_named_source_reads(both):
    from uacpy.core.exceptions import FallbackWarning
    with recorded_warnings() as rec:
        seabed = data.fetch_bottom(SITE, source=('emodnet', 'grainsize'),
                                   depth=DEEP)
    assert [p.source.id for p in seabed.data_sources] == ['emodnet']
    unused = [w for w in rec if 'depth=' in str(w.message)]
    assert len(unused) == 1 and unused[0].category is FallbackWarning


# ── along a transect: each waypoint by its own depth ──────────────────────

def _column_sources(bottom):
    return [[p.source.id for p in column.halfspace.data_sources]
            for column in bottom.columns]


def test_a_transect_orders_the_chain_at_each_waypoint_by_its_own_depth(
        both, lithology):
    """The track runs from the shelf (72 m) to deep water (4644 m) inside
    one polygon: the shelf waypoint takes the polygon's class and the deep
    one the lithology map's clay, and the bottom cites both sources."""
    with recorded_warnings():
        env = data.fetch_environment(
            SITE, transect_to=SOUTH, ssp=1500.0, bottom_sources='local',
            bathymetry=[[0.0, SHELF], [LENGTH, DEEP]], bottom_n_points=2)
    assert _column_sources(env.bottom) == [['emodnet'], ['diesing']]
    assert [c.halfspace.grain_size_phi for c in env.bottom.columns] == [
        MUD_PHI, CLAY_PHI]
    assert sorted({p.source.id for p in env.bottom.data_sources}) == [
        'diesing', 'emodnet']


def test_fetch_bottom_transect_takes_the_depth_along_the_track(both,
                                                               lithology):
    depths = {SITE: SHELF, SOUTH: DEEP}

    def depth(lat, lon):
        return depths[(round(lat, 6), round(lon, 6))]

    with recorded_warnings():
        ordered = data.fetch_bottom_transect(SITE, SOUTH, source='local',
                                             n_points=2, depth=depth)
        unknown = data.fetch_bottom_transect(SITE, SOUTH, source='local',
                                             n_points=2)
    assert _column_sources(ordered) == [['emodnet'], ['diesing']]
    assert _column_sources(unknown) == [['emodnet'], ['emodnet']]
