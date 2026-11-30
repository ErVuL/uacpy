"""Tests for the pelagic open-ocean sediment fallback (uacpy.data.pelagic)."""

import numpy as np
import pytest

from uacpy.core.environment import BoundaryProperties, Bottom
from uacpy.data import fetch_bottom_transect, pelagic
from uacpy.data.sediment import transect_fetcher


@pytest.mark.parametrize('depth, lat, litho', [
    (5500.0, 0.0, 'pelagic clay'),      # abyssal below the CCD, low latitude
    (3000.0, 10.0, 'calcareous ooze'),  # above the CCD, low–mid latitude
    (2000.0, 65.0, 'diatom ooze'),      # high-latitude siliceous belt
    (6000.0, -60.0, 'diatom ooze'),     # Southern Ocean wins over depth
])
def test_lithology_zones(depth, lat, litho):
    assert pelagic.pelagic_lithology(depth, lat) == litho


def test_grain_size_matches_lithology():
    assert pelagic.pelagic_grain_size(5500.0, 0.0) == 9.0      # clay
    assert pelagic.pelagic_grain_size(3000.0, 0.0) == 7.5      # calcareous


@pytest.mark.parametrize('lon, litho', [
    (175.0, 'diatom ooze'),     # western Bering Sea
    (-175.0, 'diatom ooze'),    # eastern Bering Sea (sector crosses 180°)
    (145.0, 'diatom ooze'),     # Sea of Okhotsk
    (-140.0, 'diatom ooze'),    # Gulf of Alaska
    (-30.0, 'calcareous ooze'),  # subpolar North Atlantic: carbonate, not silica
    (5.0, 'calcareous ooze'),    # Norwegian Sea
])
def test_northern_siliceous_belt_is_pacific_only(lon, litho):
    """Regression: Berger's northern siliceous belt is the subarctic Pacific;
    applied symmetrically it misclassified the North Atlantic as diatom ooze."""
    assert pelagic.pelagic_lithology(2000.0, 55.0, lon) == litho
    # The Southern Ocean belt stays circumglobal.
    assert pelagic.pelagic_lithology(2000.0, -55.0, lon) == 'diatom ooze'


def test_fetch_bottom_belt_is_pacific_only_in_the_north():
    pacific = pelagic.fetch_bottom_pelagic((55.0, -175.0), depth=2000.0)
    atlantic = pelagic.fetch_bottom_pelagic((55.0, -30.0), depth=2000.0)
    assert pacific.grain_size_phi == 9.0     # diatom ooze
    assert atlantic.grain_size_phi == 7.5    # calcareous ooze, not diatom


def test_fetch_bottom_with_explicit_depth():
    bp = pelagic.fetch_bottom_pelagic((0.0, -150.0), depth=5500.0)
    assert isinstance(bp, BoundaryProperties)
    assert bp.acoustic_type == 'half-space'
    assert bp.grain_size_phi == 9.0


def test_fetch_bottom_fetches_depth(monkeypatch):
    monkeypatch.setattr(pelagic, '_water_depth',
                        lambda *a, **k: (3000.0, 'api'))
    bp = pelagic.fetch_bottom_pelagic((10.0, 20.0))
    assert bp.grain_size_phi == 7.5                            # calcareous (above CCD)


def test_transect_classifies_each_waypoint_from_its_own_cell():
    # 30°W meridian, waypoints (-60, -30), (-30, -30), (0, -30). The depth
    # callable returns 3000 m south of 15°S and 5000 m north of it, so the
    # three waypoints span three provinces: Southern Ocean siliceous belt →
    # diatom ooze (ϕ 9.0), above-CCD mid-latitude → calcareous ooze (ϕ 7.5),
    # below-CCD equator → pelagic clay (ϕ 9.0).
    def depth(la, lo):
        return 5000.0 if la > -15.0 else 3000.0

    assert [pelagic.pelagic_lithology(depth(la, -30.0), la, -30.0)
            for la in (-60.0, -30.0, 0.0)] == \
        ['diatom ooze', 'calcareous ooze', 'pelagic clay']
    rdb = fetch_bottom_transect((-60.0, -30.0), (0.0, -30.0),
                                source='pelagic', n_points=3, depth=depth)
    assert isinstance(rdb, Bottom)
    assert rdb.ranges.shape == (3,) and rdb.ranges[0] == 0.0
    assert np.all(np.diff(rdb.ranges) > 0)
    # Each column carries its own waypoint's lithology → ϕ → Hamilton c_p. The
    # expectation is computed from that same conversion, so what it pins is the
    # routing rather than a remembered speed.
    expected = [BoundaryProperties.from_grain_size(phi).sound_speed
                for phi in (9.0, 7.5, 9.0)]
    assert rdb.halfspace_sound_speed.tolist() == pytest.approx(expected)
    # The two ϕ 9.0 ends agree and the ϕ 7.5 middle stands apart from them,
    # which is what separates a per-waypoint lookup from one lithology applied
    # to the whole transect. A derived expectation alone would also be met by a
    # conversion that returned the same speed for every grain size.
    assert rdb.halfspace_sound_speed[0] == rdb.halfspace_sound_speed[2]
    assert rdb.halfspace_sound_speed[1] != rdb.halfspace_sound_speed[0]


def test_the_settings_a_pelagic_seabed_reads_give_no_notice():
    """The pelagic rule is depth-driven and converts a grain size, so a
    depth and a model given to it are used, point and transect alike."""
    import warnings
    from uacpy.data import fetch_bottom
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fetch_bottom((0.0, -30.0), source='pelagic', depth=5000.0,
                     model='hamilton', hamilton_fit='abyssal-plain')
        fetch_bottom_transect((-60.0, -30.0), (0.0, -30.0), source='pelagic',
                              n_points=3, depth=lambda la, lo: 4000.0,
                              model='apl-uw')
    assert not [w for w in caught if 'was not used' in str(w.message)]


def test_the_depth_fetch_carries_a_finite_default_timeout(monkeypatch):
    seen = []

    def _depth(point, timeout, verbose, cache_only):
        seen.append(timeout)
        return 3000.0, 'api'

    monkeypatch.setattr(pelagic, '_water_depth', _depth)
    pelagic.fetch_bottom_pelagic((10.0, 20.0))
    transect_fetcher(pelagic.fetch_bottom_pelagic, 'pelagic model')(
        (10.0, 20.0), (11.0, 20.0), n_points=2)
    assert seen and all(t == 30.0 for t in seen)
