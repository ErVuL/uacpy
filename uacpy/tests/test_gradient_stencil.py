"""``Receiver.with_gradient_stencil``: the five-point finite-difference
stencil it lays around each sensor position, one axis at a time, so that a
derivation of particle velocity from a modelled pressure field has the
samples a centred difference needs at each sensor and the two on one side a
second-order one-sided difference needs at a boundary; the points it leaves
out above the surface and at or before the source axis; and its refusals.
"""

import re

import numpy as np
import pytest

from uacpy.core.deck_limits import DECK_DEPTH_RESOLUTION, DECK_RANGE_RESOLUTION
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.receiver import Receiver

#: The five stencil offsets in units of the spacing.
OFFSETS = np.arange(-2, 3)


def test_each_axis_gets_five_points_per_position():
    one = Receiver(depths=[50.0], ranges=[3000.0]).with_gradient_stencil(
        depth_spacing=0.03, range_spacing=0.05)
    np.testing.assert_allclose(one.depths, 50.0 + 0.03 * OFFSETS)
    np.testing.assert_allclose(one.ranges, 3000.0 + 0.05 * OFFSETS)

    sensors = Receiver(depths=[40.0, 50.0, 60.0], ranges=[1000.0, 3000.0])
    grid = sensors.with_gradient_stencil(depth_spacing=0.03,
                                         range_spacing=0.05)
    np.testing.assert_allclose(
        grid.depths, np.sort((sensors.depths[:, None]
                              + 0.03 * OFFSETS).ravel()))
    np.testing.assert_allclose(
        grid.ranges, np.sort((sensors.ranges[:, None]
                              + 0.05 * OFFSETS).ravel()))
    # The sensors themselves are on the grid exactly, so a derivation can
    # collapse the stencil run back to them by value.
    assert np.isin(sensors.depths, grid.depths).all()
    assert np.isin(sensors.ranges, grid.ranges).all()


def test_none_leaves_an_axis_as_given():
    sensors = Receiver(depths=[40.0, 50.0, 60.0],
                       ranges=np.linspace(100.0, 1000.0, 10))

    depths_only = sensors.with_gradient_stencil(depth_spacing=0.03,
                                                range_spacing=None)
    assert depths_only.n_depths == 15
    np.testing.assert_array_equal(depths_only.ranges, sensors.ranges)

    ranges_only = sensors.with_gradient_stencil(depth_spacing=None,
                                                range_spacing=0.05)
    np.testing.assert_array_equal(ranges_only.depths, sensors.depths)
    assert ranges_only.n_ranges == 50


def test_points_above_the_surface_and_at_or_before_the_source_axis_are_dropped():
    near = Receiver(depths=[0.04], ranges=[0.04]).with_gradient_stencil(
        depth_spacing=0.03, range_spacing=0.03)
    # -0.02 m is above the surface and -0.02 m in range is behind the source.
    np.testing.assert_allclose(near.depths, [0.01, 0.04, 0.07, 0.10])
    np.testing.assert_allclose(near.ranges, [0.01, 0.04, 0.07, 0.10])

    edge = Receiver(depths=[0.06], ranges=[0.06]).with_gradient_stencil(
        depth_spacing=0.03, range_spacing=0.03)
    # The surface is a depth the field has; 0 m in range is the source axis,
    # where it is singular.
    np.testing.assert_allclose(edge.depths, [0.0, 0.03, 0.06, 0.09, 0.12])
    np.testing.assert_allclose(edge.ranges, [0.03, 0.06, 0.09, 0.12])


def test_a_given_position_at_depth_or_range_zero_is_kept():
    grid = Receiver(depths=[0.0], ranges=[0.0]).with_gradient_stencil(
        depth_spacing=0.03, range_spacing=0.03)
    np.testing.assert_allclose(grid.depths, [0.0, 0.03, 0.06])
    np.testing.assert_allclose(grid.ranges, [0.0, 0.03, 0.06])


def test_an_added_range_the_decks_print_on_the_source_axis_is_dropped():
    grid = Receiver(depths=[0.0302], ranges=[0.0302]).with_gradient_stencil(
        depth_spacing=0.03, range_spacing=0.03)
    # 0.0002 m is within the 1 mm range resolution of the source axis, so
    # the decks print it as 0 m; in depth it is a step the decks write.
    np.testing.assert_allclose(grid.ranges, [0.0302, 0.0602, 0.0902])
    np.testing.assert_allclose(grid.depths, [0.0002, 0.0302, 0.0602, 0.0902])


def test_stencils_that_meet_share_their_outer_point():
    # 4h apart: the outer points coincide, though rounding computes them
    # apart by an ulp; the grid keeps the point once.
    grid = Receiver(depths=[50.0, 50.12],
                    ranges=[3000.0, 3000.2]).with_gradient_stencil(
        depth_spacing=0.03, range_spacing=0.05)
    assert (grid.n_depths, grid.n_ranges) == (9, 9)
    np.testing.assert_allclose(np.diff(grid.depths), 0.03)
    np.testing.assert_allclose(np.diff(grid.ranges), 0.05)

    # A fine spacing deep down: the rounding of 10 km is larger than a
    # millionth of the spacing, and the point is still kept once.
    deep = Receiver(depths=[10000.0, 10000.0 + 4 * 1.5e-6],
                    ranges=[3000.0]).with_gradient_stencil(
        depth_spacing=1.5e-6, range_spacing=None)
    assert deep.n_depths == 9


@pytest.mark.parametrize('axes, spacings, parameter, first, second', [
    (dict(depths=[50.0, 50.1], ranges=[3000.0]),
     dict(depth_spacing=0.03, range_spacing=None),
     'depth_spacing', '50.0 m', '50.1 m'),
    (dict(depths=[50.0], ranges=[1000.0, 2000.0, 2000.15]),
     dict(depth_spacing=None, range_spacing=0.05),
     'range_spacing', '2000.0 m', '2000.15 m'),
])
def test_overlapping_stencils_are_refused(axes, spacings, parameter, first,
                                          second):
    with pytest.raises(ConfigurationError) as excinfo:
        Receiver(**axes).with_gradient_stencil(**spacings)
    assert excinfo.value.code == 'stencil.overlap'
    assert excinfo.value.parameter == parameter
    assert first in str(excinfo.value) and second in str(excinfo.value)


@pytest.mark.parametrize('axes, spacings, parameter', [
    (dict(depths=[50.0], ranges=[3000.0, 3000.2005]),
     dict(depth_spacing=None, range_spacing=0.05), 'range_spacing'),
    (dict(depths=[50.0, 50.1200005], ranges=[3000.0]),
     dict(depth_spacing=0.03, range_spacing=None), 'depth_spacing'),
])
def test_stencils_whose_outer_points_the_decks_cannot_tell_apart_are_refused(
        axes, spacings, parameter):
    # Just over 4h apart: the outer points are distinct, but by less than
    # the resolution the decks print the axis at.
    with pytest.raises(ConfigurationError) as excinfo:
        Receiver(**axes).with_gradient_stencil(**spacings)
    assert excinfo.value.code == 'stencil.overlap'
    assert excinfo.value.parameter == parameter


@pytest.mark.parametrize('axes, parameter, spacing', [
    (dict(depths=[50.0, 50.1066666666], ranges=[3000.0]),
     'depth_spacing', 0.03),
    (dict(depths=[50.0], ranges=[3000.0, 3000.2005]), 'range_spacing', 0.05),
])
def test_the_spacing_an_overlap_refusal_suggests_is_accepted(axes, parameter,
                                                             spacing):
    sensors = Receiver(**axes)
    spacings = dict(depth_spacing=None, range_spacing=None)
    with pytest.raises(ConfigurationError) as excinfo:
        sensors.with_gradient_stencil(**{**spacings, parameter: spacing})
    assert excinfo.value.code == 'stencil.overlap'
    suggested = float(re.search(r'at most (\S+) m',
                                excinfo.value.remediation).group(1))
    assert suggested < spacing
    grid = sensors.with_gradient_stencil(**{**spacings, parameter: suggested})
    assert grid.n_depths * grid.n_ranges == 10


def test_an_overlap_refusal_suggests_no_spacing_the_resolution_refuses():
    # 3 mm apart: a range spacing that keeps the two stencils apart would
    # be under the 1 mm range resolution.
    with pytest.raises(ConfigurationError) as excinfo:
        Receiver(depths=[50.0], ranges=[3000.0, 3000.003]
                 ).with_gradient_stencil(depth_spacing=None,
                                         range_spacing=0.002)
    assert excinfo.value.code == 'stencil.overlap'
    assert 'at most' not in excinfo.value.remediation
    assert 'separate runs' in excinfo.value.remediation


@pytest.mark.parametrize('parameter, spacing', [
    ('range_spacing', 0.5 * DECK_RANGE_RESOLUTION),
    ('range_spacing', DECK_RANGE_RESOLUTION),
    ('depth_spacing', 0.5 * DECK_DEPTH_RESOLUTION),
    ('depth_spacing', DECK_DEPTH_RESOLUTION),
])
def test_a_range_spacing_below_the_deck_resolution_is_refused(parameter,
                                                              spacing):
    # At the resolution itself too: the constructor wants every step to be
    # more than it.
    spacings = dict(depth_spacing=None, range_spacing=None)
    with pytest.raises(ConfigurationError) as excinfo:
        Receiver(depths=[50.0], ranges=[3000.0]).with_gradient_stencil(
            **{**spacings, parameter: spacing})
    assert excinfo.value.code == 'stencil.below_resolution'
    assert excinfo.value.parameter == parameter


def test_each_axis_is_held_to_its_own_resolution():
    # A depth spacing finer than the range resolution is still a step the
    # depth axis can write.
    fine = Receiver(depths=[50.0], ranges=[3000.0]).with_gradient_stencil(
        depth_spacing=0.1 * DECK_RANGE_RESOLUTION, range_spacing=None)
    assert fine.n_depths == 5


@pytest.mark.parametrize('parameter', ['depth_spacing', 'range_spacing'])
@pytest.mark.parametrize('spacing, code', [
    (0.0, 'value.not_positive'),
    (-0.03, 'value.not_positive'),
    (np.nan, 'value.not_finite'),
    (np.inf, 'value.not_finite'),
])
def test_a_non_positive_spacing_is_refused(parameter, spacing, code):
    spacings = dict(depth_spacing=None, range_spacing=None)
    spacings[parameter] = spacing
    with pytest.raises(ConfigurationError) as excinfo:
        Receiver(depths=[50.0], ranges=[3000.0]).with_gradient_stencil(
            **spacings)
    assert excinfo.value.code == code
    assert excinfo.value.parameter == parameter


def test_the_receiver_returned_is_a_new_receiver_and_the_original_is_unchanged():
    sensors = Receiver(depths=[40.0, 50.0, 60.0], ranges=[3000.0])
    depths, ranges = sensors.depths.copy(), sensors.ranges.copy()

    grid = sensors.with_gradient_stencil(depth_spacing=0.03,
                                         range_spacing=0.05)
    assert isinstance(grid, Receiver) and grid is not sensors
    np.testing.assert_array_equal(sensors.depths, depths)
    np.testing.assert_array_equal(sensors.ranges, ranges)

    # An axis kept as given is a copy, not the original's array.
    kept = sensors.with_gradient_stencil(depth_spacing=None,
                                         range_spacing=None)
    assert kept is not sensors
    assert not np.shares_memory(kept.depths, sensors.depths)
    assert not np.shares_memory(kept.ranges, sensors.ranges)
    np.testing.assert_array_equal(kept.depths, depths)
