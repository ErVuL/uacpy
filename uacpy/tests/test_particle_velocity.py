"""Particle velocity and acoustic intensity from a complex pressure grid.

``TestArrayLevel`` pins the array-level functions of
``uacpy.core.acoustics.velocity``: Euler's equation in uacpy's
``exp(+iωt)`` convention, ``v = (i/(ωρ))·∇p``, with the gradient taken by
the finite-difference stencil rule (central where both neighbours are in
the cell's medium, one-sided second order at a medium edge, two-point
first order where only one neighbour is left, NaN where none is), the
warning the public function gives for a first-order cell, the stencil
record the field-level derivation reads, and the two intensity products.
The length, the angles and the energy densities of a vector are
``VectorField`` methods, pinned in ``test_vector_field.py``.

``TestDerivation`` pins :meth:`Field.particle_velocity`: what it refuses,
the media and density it reads off the environment cell by cell, the
``receiver=`` collapse, the axes it keeps, a removed delay, and the
stencil-spacing warning. ``TestClosedForms`` checks it against the
velocities of the closed-form fields of :mod:`uacpy.analytic`, each within
the stencil's own error at the spacing used.
"""

import re

import numpy as np
import pytest
from scipy.special import hankel2

import uacpy
from uacpy.acoustics import (complex_intensity, instantaneous_intensity,
                              particle_velocity)
from uacpy.analytic import free_field, ideal_waveguide, lloyd_mirror, pekeris
from uacpy.core.acoustics.velocity import _particle_velocity
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.results import Field, SoundSpeeds, VectorField
from uacpy.core.run_settings import RunMode, RunSettings
from uacpy.tests.conftest import recorded_warnings

#: Water: m/s; the density as the functions take it (g/cm³) and as the
#: physics reads it (kg/m³).
C, RHO_G, RHO = 1500.0, 1.027, 1027.0


def _plane_wave(ranges, depths, frequency):
    """``exp(-ikr)`` on a ``(depth, range)`` grid, the same on every row."""
    k = 2.0 * np.pi * frequency / C
    row = np.exp(-1j * k * np.asarray(ranges))
    return np.tile(row, (len(depths), 1))


def _stencil(pressure, depths, ranges, frequency=100.0, density=RHO_G,
             medium=None):
    return _particle_velocity(pressure, depths=depths, ranges=ranges,
                              frequency=frequency, density=density,
                              medium=medium, who='test')


class TestArrayLevel:

    def test_plane_wave_velocity_is_p_over_rho_c_to_the_central_stencil_factor(
            self):
        frequency = 1500.0
        wavelength = C / frequency
        k = 2.0 * np.pi / wavelength
        h = wavelength / 50.0
        ranges = 100.0 + h * np.arange(21)
        depths = np.array([10.0, 11.0, 12.0])
        p = _plane_wave(ranges, depths, frequency)

        v_r, v_z = particle_velocity(p, depths=depths, ranges=ranges,
                                     frequency=frequency, density=RHO_G)

        expected = p / (RHO * C) * np.sin(k * h) / (k * h)
        np.testing.assert_allclose(v_r[:, 1:-1], expected[:, 1:-1],
                                   rtol=1e-12, atol=0)
        # The same pressure on every row: no depth gradient, to rounding.
        np.testing.assert_allclose(v_z, 0.0,
                                   atol=1e-12 * np.abs(v_r).max())
        assert v_r.dtype == v_z.dtype == np.complex128
        assert v_r.shape == v_z.shape == p.shape

    def test_point_source_radial_velocity_matches_butler_sherman(self):
        frequency = 1500.0
        wavelength = C / frequency
        k = 2.0 * np.pi / wavelength
        h = wavelength / 100.0
        source_depth, z0, r0 = 20.0, 50.0, 40.0
        depths = z0 + h * np.array([-1.0, 0.0, 1.0])
        ranges = r0 + h * np.array([-1.0, 0.0, 1.0])
        dz, rr = np.meshgrid(depths - source_depth, ranges, indexing='ij')
        slant = np.hypot(rr, dz)
        p = np.exp(-1j * k * slant) / slant

        v_r, v_z = particle_velocity(p, depths=depths, ranges=ranges,
                                     frequency=frequency, density=RHO_G)

        # Butler & Sherman §13.3.5 in exp(jωt): v_R = p/(ρc)(1 + 1/(jkR)),
        # along the line from the source, so down where the cell is deeper.
        R = slant[1, 1]
        v_slant = p[1, 1] / (RHO * C) * (1.0 + 1.0 / (1j * k * R))
        expected_r = v_slant * r0 / R
        expected_z = v_slant * (z0 - source_depth) / R
        assert abs(v_r[1, 1] - expected_r) <= 1e-3 * abs(expected_r)
        assert abs(v_z[1, 1] - expected_z) <= 1e-3 * abs(expected_z)

    def test_central_formula_is_exact_on_a_quadratic_with_uneven_spacing(
            self):
        a, b, c = 0.4 - 1.2j, 2.0 + 0.5j, -0.7 + 0.3j
        ranges = np.array([0.7, 1.0, 1.7])        # h1 = 0.3, h2 = 0.7
        depths = np.array([30.0])
        p = (a + b * ranges + c * ranges ** 2)[None, :]
        frequency, density = 250.0, 1.03          # g/cm³

        v_r, v_z, stencil = _stencil(p, depths, ranges, frequency, density)

        slope = b + 2.0 * c * ranges
        expected = 1j / (2.0 * np.pi * frequency * 1030.0) * slope
        # The middle cell is central; the two edges are one-sided second
        # order, which a quadratic leaves exact as well.
        np.testing.assert_allclose(v_r[0], expected, rtol=1e-12, atol=0)
        record = stencil['range']
        assert record['formula'].dtype == np.int8
        assert record['formula'][0].tolist() == [3, 2, 3]
        h1, h2 = 0.3, 0.7
        np.testing.assert_allclose(record['offsets'][0, 1], [-h1, 0.0, h2],
                                   rtol=1e-12)
        np.testing.assert_allclose(
            record['weights'][0, 1],
            [-h2 / (h1 * (h1 + h2)), (h2 - h1) / (h1 * h2),
             h1 / (h2 * (h1 + h2))], rtol=1e-12)
        np.testing.assert_allclose(record['spacing_max'][0], [1.0, h2, 1.0],
                                   rtol=1e-12)
        # One depth: no depth difference anywhere.
        assert np.all(np.isnan(v_z))
        assert np.all(stencil['depth']['formula'] == 0)
        assert np.all(np.isnan(stencil['depth']['spacing_max']))

    def test_one_sided_formula_converges_at_second_order(self):
        frequency = 1500.0
        wavelength = C / frequency
        depths = np.array([5.0])

        def edge_errors(h):
            ranges = 100.0 + h * np.arange(5)
            p = _plane_wave(ranges, depths, frequency)
            v_r, _, stencil = _stencil(p, depths, ranges, frequency)
            assert stencil['range']['formula'][0, 0] == 3
            assert stencil['range']['formula'][0, -1] == 3
            exact = p[0] / (RHO * C)
            return np.abs(v_r[0, [0, -1]] - exact[[0, -1]])

        ratio = edge_errors(wavelength / 50.0) / edge_errors(wavelength
                                                             / 100.0)
        assert np.all((3.6 < ratio) & (ratio < 4.4)), ratio

    def test_differences_never_cross_a_medium_label(self):
        depths = np.arange(10.0)                  # 1 m apart
        ranges = np.array([100.0, 101.0])
        upper, lower = 1.0 + 2.0j, -3.0 + 0.5j    # dp/dz in each medium
        interface = 4.5
        profile = np.where(depths <= interface, upper * depths,
                           upper * interface + lower * (depths - interface))
        p = np.tile(profile[:, None], (1, 2))
        medium = np.tile((depths > interface).astype(int)[:, None], (1, 2))
        frequency = 300.0
        factor = 1j / (2.0 * np.pi * frequency * RHO)

        _, v_z, stencil = _stencil(p, depths, ranges, frequency,
                                   medium=medium)

        np.testing.assert_allclose(v_z[4], factor * upper, rtol=1e-12)
        np.testing.assert_allclose(v_z[5], factor * lower, rtol=1e-12)
        assert stencil['depth']['formula'][[4, 5], 0].tolist() == [3, 3]
        # One medium: the same cells difference across the slope change.
        _, v_z_one, _ = _stencil(p, depths, ranges, frequency)
        assert not np.allclose(v_z_one[4], factor * upper)

    def test_a_nan_neighbour_makes_the_stencil_one_sided_and_a_lone_cell_nan(
            self):
        frequency = 1500.0
        h = 0.02
        ranges = 50.0 + h * np.arange(10)
        depths = np.array([5.0])
        p = _plane_wave(ranges, depths, frequency)
        p[0, [3, 6, 8]] = np.nan

        v_r, _, stencil = _stencil(p, depths, ranges, frequency)

        record = stencil['range']
        # 2: NaN at 3, so one-sided back; 4, 5: a two-sample run between
        # NaNs, two-point; 7 and 9: no usable neighbour, NaN.
        assert record['formula'][0].tolist() == [3, 2, 3, 0, 1, 1, 0, 0, 0, 0]
        assert np.all(np.isnan(v_r[0, [3, 6, 7, 8, 9]]))
        factor = 1j / (2.0 * np.pi * frequency * RHO)
        backward = (p[0, 0] - 4.0 * p[0, 1] + 3.0 * p[0, 2]) / (2.0 * h)
        np.testing.assert_allclose(v_r[0, 2], factor * backward, rtol=1e-12)
        two_point = (p[0, 5] - p[0, 4]) / h
        np.testing.assert_allclose(v_r[0, 4], factor * two_point, rtol=1e-12)
        np.testing.assert_allclose(record['offsets'][0, 2], [-2 * h, -h, 0.0],
                                   rtol=1e-12)
        np.testing.assert_allclose(record['weights'][0, 4],
                                   [-1.0 / h, 1.0 / h, 0.0], rtol=1e-12)
        np.testing.assert_allclose(record['spacing_max'][0, [2, 4]],
                                   [2 * h, h], rtol=1e-12)
        assert np.all(np.isnan(record['spacing_max'][0, [3, 6, 7, 8, 9]]))
        assert np.all(record['weights'][0, 7] == 0.0)
        assert np.isnan(p[0, 3])                  # the input is not touched

    def test_a_sample_missing_from_one_leading_slice_drops_out_of_every_slice(
            self):
        frequency = 1500.0
        h = 0.02
        ranges = 50.0 + h * np.arange(6)
        depths = np.array([5.0])
        row = _plane_wave(ranges, depths, frequency)[0]
        p = np.stack([row, 2.0 * row])[:, None, :]    # (2 slices, 1, 6)
        p[0, 0, 3] = np.nan                           # missing from slice 0

        v_r, _, stencil = _stencil(p, depths, ranges, frequency)

        # One stencil for both slices: cell 3 is NaN in each, and cell 2
        # differences backward in each, though slice 1 holds sample 3.
        assert stencil['range']['formula'][0].tolist() == [3, 2, 3, 0, 1, 1]
        assert np.all(np.isnan(v_r[:, 0, 3]))
        factor = 1j / (2.0 * np.pi * frequency * RHO)
        for s in range(2):
            backward = (p[s, 0, 0] - 4.0 * p[s, 0, 1]
                        + 3.0 * p[s, 0, 2]) / (2.0 * h)
            np.testing.assert_allclose(v_r[s, 0, 2], factor * backward,
                                       rtol=1e-12)

    def test_a_two_point_difference_warns_once_and_second_order_cells_do_not(
            self):
        frequency = 1500.0
        ranges = 50.0 + 0.02 * np.arange(10)
        depths = np.array([5.0, 5.5])
        p = _plane_wave(ranges, depths, frequency)
        p[:, [3, 6, 8]] = np.nan      # cells 4 and 5 keep one neighbour

        with recorded_warnings() as rec:
            particle_velocity(p, depths=depths, ranges=ranges,
                              frequency=frequency, density=RHO_G)
        found = [w for w in rec if issubclass(w.category, NumericsWarning)]
        assert len(found) == 1
        message = str(found[0].message)
        # 2 rows x cells 4, 5 along range; 2 rows x 7 finite cells along
        # depth, which has two samples.
        assert '4 cell(s) along range and 14 cell(s) along depth' in message
        assert 'k·h/2' in message
        assert found[0].filename == __file__

        # The private twin leaves the warning to its caller.
        with recorded_warnings() as rec:
            _stencil(p, depths, ranges, frequency)
        assert not [w for w in rec
                    if issubclass(w.category, NumericsWarning)]

        # Central and one-sided cells only: no warning.
        grid = _plane_wave(ranges, np.array([5.0, 5.5, 6.0]), frequency)
        with recorded_warnings() as rec:
            particle_velocity(grid, depths=[5.0, 5.5, 6.0], ranges=ranges,
                              frequency=frequency, density=RHO_G)
        assert not [w for w in rec
                    if issubclass(w.category, NumericsWarning)]

    def test_density_per_cell_scales_the_velocity(self):
        frequency = 400.0
        k = 2.0 * np.pi * frequency / C
        depths = np.array([10.0, 10.5, 11.0, 11.5])
        ranges = 200.0 + 0.25 * np.arange(6)
        zz, rr = np.meshgrid(depths, ranges, indexing='ij')
        p = np.exp(-1j * k * (0.8 * rr + 0.6 * zz))
        density = np.linspace(1.0, 2.0, p.size).reshape(p.shape)   # g/cm³

        v_r, v_z = particle_velocity(p, depths=depths, ranges=ranges,
                                     frequency=frequency, density=density)
        unit_r, unit_z = particle_velocity(p, depths=depths, ranges=ranges,
                                           frequency=frequency, density=1.0)

        np.testing.assert_allclose(v_r, unit_r / density, rtol=1e-12)
        np.testing.assert_allclose(v_z, unit_z / density, rtol=1e-12)

    def test_frequency_array_broadcasts_over_leading_axes(self):
        frequencies = np.array([100.0, 200.0, 400.0])
        depths = np.array([10.0, 10.5, 11.0])
        ranges = 200.0 + 0.25 * np.arange(5)
        zz, rr = np.meshgrid(depths, ranges, indexing='ij')
        rng = np.random.default_rng(3)
        p = (rng.standard_normal((2, 3, 3, 5))
             + 1j * rng.standard_normal((2, 3, 3, 5))) * np.exp(-0.1j * rr)

        v_r, v_z = particle_velocity(
            p, depths=depths, ranges=ranges,
            frequency=frequencies[:, None, None], density=RHO_G)

        assert v_r.shape == v_z.shape == p.shape
        for i in range(2):
            for j, f in enumerate(frequencies):
                one_r, one_z = particle_velocity(
                    p[i, j], depths=depths, ranges=ranges, frequency=f,
                    density=RHO_G)
                np.testing.assert_allclose(v_r[i, j], one_r, rtol=1e-12)
                np.testing.assert_allclose(v_z[i, j], one_z, rtol=1e-12)

    @pytest.mark.parametrize('frequency', [0.0, -50.0,
                                           np.array([[[100.0]], [[0.0]]])],
                             ids=['zero', 'negative', 'one_zero_bin'])
    def test_a_non_positive_frequency_is_refused(self, frequency):
        p = np.ones((2, 3, 4), dtype=complex)
        with pytest.raises(ConfigurationError) as excinfo:
            particle_velocity(p, depths=[1.0, 2.0, 3.0],
                              ranges=[10.0, 11.0, 12.0, 13.0],
                              frequency=frequency, density=RHO_G)
        assert excinfo.value.code == 'velocity.frequency_not_positive'
        assert excinfo.value.parameter == 'frequency'

    @pytest.mark.parametrize('change, parameter', [
        ({'depths': [1.0, 2.0]}, 'depths'),
        ({'ranges': [10.0, 11.0, 12.0, 13.0, 14.0]}, 'ranges'),
        ({'density': np.full((4, 3), RHO_G)}, 'density'),
        ({'medium': np.zeros((3, 5), dtype=int)}, 'medium'),
        ({'frequency': np.full(4, 100.0)}, 'frequency'),
        ({'pressure': np.ones(4, dtype=complex)}, 'pressure'),
    ], ids=['depths', 'ranges', 'density', 'medium', 'frequency_per_range',
            'pressure_1d'])
    def test_mismatched_axis_lengths_are_refused(self, change, parameter):
        arguments = {'pressure': np.ones((3, 4), dtype=complex),
                     'depths': [1.0, 2.0, 3.0],
                     'ranges': [10.0, 11.0, 12.0, 13.0],
                     'frequency': 100.0, 'density': RHO_G, 'medium': None}
        arguments.update(change)
        pressure = arguments.pop('pressure')
        with pytest.raises(ConfigurationError) as excinfo:
            particle_velocity(pressure, **arguments)
        assert excinfo.value.code == 'velocity.shape_mismatch'
        assert excinfo.value.parameter == parameter

    def test_density_is_in_g_per_cm3_and_converted_for_the_physics(self):
        frequency = 300.0
        ranges = np.array([10.0, 10.5, 11.0])
        depths = np.array([4.0])
        p = np.array([[0.0, 1.0, 2.0]], dtype=complex)    # dp/dr = 2 Pa/m

        v_r, _ = particle_velocity(p, depths=depths, ranges=ranges,
                                   frequency=frequency, density=RHO_G)

        np.testing.assert_allclose(
            v_r[0], 2.0j / (2.0 * np.pi * frequency * RHO), rtol=1e-12)

    @pytest.mark.parametrize('density, remedy', [
        (1027.0, 'density=1.027'),
        (np.full((1, 3), 1027.0), 'density / 1000'),
    ], ids=['scalar', 'per_cell'])
    def test_a_density_in_kg_per_m3_is_refused(self, density, remedy):
        p = np.ones((1, 3), dtype=complex)
        with pytest.raises(ConfigurationError) as excinfo:
            particle_velocity(p, depths=[4.0], ranges=[10.0, 10.5, 11.0],
                              frequency=300.0, density=density)
        assert excinfo.value.code == 'velocity.density_units'
        assert excinfo.value.parameter == 'density'
        assert remedy in excinfo.value.remediation

    @pytest.mark.parametrize('medium', [
        np.array([[0.0, 0.0, np.nan]]),
        np.array([[0.0, 0.5, 1.0]]),
        np.array([[True, True, False]]),
        np.array([['water', 'water', 'sand']]),
    ], ids=['nan', 'fraction', 'bool', 'text'])
    def test_medium_labels_that_are_not_integers_are_refused(self, medium):
        p = np.ones((1, 3), dtype=complex)
        with pytest.raises(ConfigurationError) as excinfo:
            particle_velocity(p, depths=[4.0], ranges=[10.0, 10.5, 11.0],
                              frequency=300.0, density=RHO_G, medium=medium)
        assert excinfo.value.code == 'velocity.medium_labels'
        assert excinfo.value.parameter == 'medium'

    def test_whole_number_float_labels_read_as_their_integers(self):
        depths = np.arange(6.0)
        ranges = np.array([10.0, 10.5, 11.0])
        zz, rr = np.meshgrid(depths, ranges, indexing='ij')
        p = np.exp(-0.3j * zz) * np.exp(-0.2j * rr)
        labels = (zz > 2.5).astype(int)
        as_int = particle_velocity(p, depths=depths, ranges=ranges,
                                   frequency=300.0, density=RHO_G,
                                   medium=labels)
        as_float = particle_velocity(p, depths=depths, ranges=ranges,
                                     frequency=300.0, density=RHO_G,
                                     medium=labels.astype(float))
        for a, b in zip(as_int, as_float):
            np.testing.assert_array_equal(a, b)

    def test_complex_intensity_is_half_p_conj_v(self):
        rng = np.random.default_rng(7)
        p = rng.standard_normal((3, 4)) + 1j * rng.standard_normal((3, 4))
        v = rng.standard_normal((3, 4)) + 1j * rng.standard_normal((3, 4))
        assert np.array_equal(complex_intensity(p, v), 0.5 * p * np.conj(v))
        # A plane wave of amplitude A: purely active, |A|²/(2ρc).
        amplitude = 3.0 - 4.0j
        plane = amplitude * np.exp(-1j * np.linspace(0.0, 6.0, 7))
        intensity = complex_intensity(plane, plane / (RHO * C))
        np.testing.assert_allclose(intensity.real,
                                   abs(amplitude) ** 2 / (2.0 * RHO * C),
                                   rtol=1e-12)
        np.testing.assert_allclose(intensity.imag, 0.0, atol=1e-18)

    def test_instantaneous_intensity_refuses_complex_traces(self):
        rng = np.random.default_rng(11)
        p = rng.standard_normal(16)
        v = rng.standard_normal(16)
        assert np.array_equal(instantaneous_intensity(p, v), p * v)
        for name, args in (('pressure', (p + 0j, v)),
                           ('velocity', (p, v + 1j))):
            with pytest.raises(ConfigurationError) as excinfo:
                instantaneous_intensity(*args)
            assert excinfo.value.code == 'intensity.complex_trace'
            assert excinfo.value.parameter == name


# ── Field.particle_velocity ─────────────────────────────────────────────────

def _level_error(err):
    """The level error (dB) a relative gradient error can make either way,
    ``max(20·log10(1 + err), −20·log10(1 − err))``: what the derivation's
    warnings hold to 0.5 dB, the deficit ``20·log10(sin(kh)/kh)`` of a
    central difference included."""
    err = np.asarray(err, dtype=float)
    return np.maximum(20.0 * np.log10(1.0 + err),
                      -20.0 * np.log10(1.0 - err))


def _central_error(kh):
    """``1 − sin(kh)/kh``, the even central formula's relative error on
    ``exp(ikx)``: Sauer (*Numerical Analysis*, §5.1) gives the formula, and
    its closed form on ``exp(ikx)``, ``ik·sin(kh)/(kh)``, gives the
    identity."""
    return 1.0 - np.sin(kh) / kh


def _deep_water():
    """Isovelocity water far deeper than every grid it is used with, so the
    whole grid is one medium at the water's density."""
    return uacpy.Environment(bathymetry=5000.0, ssp=C)


def _source(depths=(40.0,), frequencies=(1000.0,)):
    return uacpy.Source(depths=list(depths), frequencies=list(frequencies))


def _stencil_grid(sensors, frequency, fraction=50.0):
    """``sensors`` within the five-point stencil of spacing λ/``fraction``
    at ``frequency``, and that spacing."""
    h = C / frequency / fraction
    return (sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h),
            h)


def _cells(grid, sensors):
    """The ``np.ix_`` index of the sensors' cells on ``grid``: the stencil
    keeps each sensor position on the axes exactly."""
    return np.ix_(np.searchsorted(grid.depths, sensors.depths),
                  np.searchsorted(grid.ranges, sensors.ranges))


def _spherical_velocity(depths, ranges, source_depth, frequency):
    """``(v_r, v_z, |v_R|)`` of ``p = exp(−ikR)/R`` on a ``(depth, range)``
    grid. Butler & Sherman, *Transducers and Arrays for Underwater Sound*,
    §13.3.5 (``exp(jωt)``, uacpy's convention): ``v_R = p/(ρc)·(1 + 1/(ikR))``
    along the line from the source, projected on the range and on the
    depth (down) axis."""
    k = 2.0 * np.pi * frequency / C
    dz, rr = np.meshgrid(np.asarray(depths, dtype=float) - source_depth,
                         np.asarray(ranges, dtype=float), indexing='ij')
    slant = np.hypot(rr, dz)
    p = np.exp(-1j * k * slant) / slant
    v = p / (RHO * C) * (1.0 + 1.0 / (1j * k * slant))
    return v * rr / slant, v * dz / slant, np.abs(v)


def _grid3():
    return uacpy.Receiver(depths=[49.0, 50.0, 51.0],
                          ranges=[999.0, 1000.0, 1001.0])


def _broadband():
    return free_field(_source(frequencies=(100.0, 200.0)), _grid3(),
                      sound_speed=C)


def _time_trace():
    grid = _grid3()
    return Field(data=np.zeros((3, 3, 8)),
                 coords={'depth': grid.depths, 'range': grid.ranges,
                         'time': np.arange(8) * 1e-3})


def _paired_grid():
    # Bellhop's irregular grid: one depth per range on aux_coords.
    return Field(data=np.ones(3, dtype=complex),
                 coords={'range': np.array([999.0, 1000.0, 1001.0])},
                 aux_coords={'receiver_depth': ('range', [49.0, 50.0, 51.0])},
                 frequencies=[100.0], phase_reference='travelling_wave')


def _no_frequency():
    grid = _grid3()
    return Field(data=np.ones((3, 3), dtype=complex),
                 coords={'depth': grid.depths, 'range': grid.ranges},
                 phase_reference='travelling_wave')


def _decreasing_depths():
    H = _broadband()
    return H.replace(coords={**H.coords, 'depth': H.coords['depth'][::-1]})


def _zero_hertz_bin():
    H = _broadband()
    return H.replace(coords={**H.coords,
                             'frequency': np.array([0.0, 200.0])})


def _resampled():
    H = _broadband()
    return H.resample_to(depths=H.depths, ranges=H.ranges)


def _elastic_floor(depth):
    return uacpy.Environment(
        bathymetry=depth, ssp=C,
        bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.8,
                                        shear_speed=400.0))


_REFUSALS = [
    pytest.param(lambda: (_time_trace(), _deep_water(), None),
                 'velocity.time_domain', 'coords', id='a real time trace'),
    pytest.param(lambda: (_broadband().replace(kind='received_spectrum',
                                               unit='Pa·s',
                                               sample_rate=1000.0),
                          _deep_water(), None),
                 'velocity.received_spectrum', 'kind',
                 id='a received spectrum'),
    pytest.param(lambda: (_broadband().to_dB(), _deep_water(), None),
                 'velocity.no_phase', 'data', id='a TL map'),
    pytest.param(lambda: (_broadband().replace(kind='velocity_radial',
                                               unit='m/s'),
                          _deep_water(), None),
                 'velocity.no_phase', 'kind', id='a velocity component'),
    pytest.param(lambda: (_paired_grid(), _deep_water(), None),
                 'velocity.paired_grid', 'coords', id='a paired grid'),
    pytest.param(lambda: (free_field(_source(), uacpy.Receiver(
                              depths=[50.0], ranges=[999.0, 1000.0, 1001.0]),
                              sound_speed=C), _deep_water(), None),
                 'velocity.axis_too_short', 'coords', id='one depth'),
    pytest.param(lambda: (_broadband().at(range=1000.0), _deep_water(),
                          None),
                 'velocity.axis_too_short', 'coords', id='no range axis'),
    pytest.param(lambda: (_decreasing_depths(), _deep_water(), None),
                 'axis.not_increasing', 'coords', id='a decreasing depth'),
    pytest.param(lambda: (_no_frequency(), _deep_water(), None),
                 'velocity.no_frequency', 'frequencies',
                 id='no frequency'),
    pytest.param(lambda: (_broadband(), None, None),
                 'velocity.not_an_environment', 'env', id='no environment'),
    pytest.param(lambda: (_broadband(), _elastic_floor(50.5), None),
                 'velocity.elastic_medium', 'env', id='an elastic seabed'),
    pytest.param(lambda: (_broadband(), _deep_water(), _grid3().depths),
                 'velocity.not_a_receiver', 'receiver',
                 id='an array for a receiver'),
    pytest.param(lambda: (_broadband(), _deep_water(),
                          uacpy.Receiver(depths=[50.5], ranges=[1000.0])),
                 'velocity.receiver_off_grid', 'receiver',
                 id='a receiver between samples'),
    pytest.param(lambda: (_zero_hertz_bin(), _deep_water(), None),
                 'velocity.frequency_not_positive', 'frequency',
                 id='a 0 Hz bin'),
    pytest.param(lambda: (_resampled(), _deep_water(), None),
                 'velocity.resampled_field', 'resampled',
                 id='a field uacpy resampled'),
]


def _one_sided_error(kh):
    """``|Σ w·exp(ik·offset)/(ik) − 1|`` of the even one-sided formula
    ``(−3, 4, −1)/(2h)`` on ``(0, h, 2h)`` (Sauer, *Numerical Analysis*,
    §5.1, Exercise 8)."""
    x = np.asarray(kh, dtype=float)
    return np.abs((-3.0 + 4.0 * np.exp(1j * x) - np.exp(2j * x))
                  / (2j * x) - 1.0)


def _numerics(record):
    return [str(w.message) for w in record
            if issubclass(w.category, NumericsWarning)]


class TestDerivation:

    @pytest.mark.parametrize('case, code, parameter', _REFUSALS)
    def test_each_refusal_is_raised_with_its_code(self, case, code,
                                                  parameter):
        field, env, receiver = case()
        with pytest.raises(ConfigurationError) as excinfo:
            field.particle_velocity(env, receiver=receiver)
        assert excinfo.value.code == code
        assert excinfo.value.parameter == parameter

    def test_a_resampled_field_is_refused_and_a_cut_one_is_not(self):
        """Resampled samples are uacpy's interpolant, whose derivative no
        check bounds, so the derivation refuses them and names the route:
        derive on the run's grid, then resample the vector's parts. Cutting
        keeps the run's samples, so a cut field gives the velocity the
        field it was cut from gives at the same cells."""
        sensor = uacpy.Receiver(depths=[50.0], ranges=[1000.0])
        # Two sensors' stencils, so a window to the first is a real cut.
        grid, h = _stencil_grid(uacpy.Receiver(depths=[50.0],
                                               ranges=[1000.0, 1100.0]),
                                1000.0)
        H = free_field(_source(frequencies=(800.0, 1000.0)), grid,
                       sound_speed=C)
        moved = H.resample_to(depths=H.depths, ranges=H.ranges)
        with pytest.raises(ConfigurationError) as excinfo:
            moved.particle_velocity(_deep_water(), receiver=sensor)
        assert excinfo.value.code == 'velocity.resampled_field'
        assert excinfo.value.parameter == 'resampled'
        assert "'linear'" in excinfo.value.message
        remedy = excinfo.value.remediation
        assert 'before resample_to' in remedy
        assert '.radial.resample_to(' in remedy
        whole = H.particle_velocity(_deep_water(),
                                    receiver=sensor).radial.data
        cut = H.window(range=(1000.0 - 3 * h, 1000.0 + 3 * h))
        assert cut.ranges.size < H.ranges.size and cut.resampled is None
        for part, expected in (
                (cut, whole),
                (H.at(frequency=1000.0), whole[..., 1]),
                (H.isel(frequency=0), whole[..., 0])):
            np.testing.assert_allclose(
                part.particle_velocity(_deep_water(),
                                       receiver=sensor).radial.data,
                expected, rtol=1e-12)

    def test_receiver_collapse_equals_the_full_grid_at_those_cells(self):
        sensors = uacpy.Receiver(depths=[30.0, 50.0], ranges=[500.0, 1000.0])
        grid, _ = _stencil_grid(sensors, 1000.0)
        H = free_field(_source(frequencies=(800.0, 1000.0)), grid,
                       sound_speed=C)

        full = H.particle_velocity(_deep_water())
        collapsed = H.particle_velocity(_deep_water(), receiver=sensors)
        # A sensor a hair off its sample, within the axis tolerance, is that
        # sample.
        nudged = H.particle_velocity(_deep_water(), receiver=uacpy.Receiver(
            depths=sensors.depths + 1e-9, ranges=sensors.ranges - 1e-9))

        assert isinstance(collapsed, VectorField)
        assert collapsed.axes == ['depth', 'range', 'frequency']
        np.testing.assert_array_equal(collapsed.coords['depth'],
                                      sensors.depths)
        np.testing.assert_array_equal(collapsed.coords['range'],
                                      sensors.ranges)
        rows, cols = _cells(grid, sensors)
        for name in ('pressure', 'radial', 'vertical'):
            np.testing.assert_array_equal(
                collapsed.parts[name].data,
                full.parts[name].data[rows, cols, :])
            np.testing.assert_array_equal(nudged.parts[name].data,
                                          collapsed.parts[name].data)
        np.testing.assert_array_equal(collapsed.pressure.data,
                                      H.data[rows, cols, :])

    def test_a_coarse_grid_warns_with_the_dB_error_and_the_spacing_that_fixes_it(
            self):
        frequency = 1000.0
        k = 2.0 * np.pi * frequency / C
        # kh = 0.5: the central formula is within 0.5 dB there (0.36 dB),
        # the one-sided one at the grid's edges is not (0.74 dB).
        h = 0.5 / k
        steps = h * np.arange(-2.0, 3.0)
        grid = uacpy.Receiver(depths=50.0 + steps, ranges=1000.0 + steps)
        H = free_field(_source(frequencies=(frequency,)), grid,
                       sound_speed=C)
        assert _level_error(_central_error(0.5)) < 0.5

        with recorded_warnings() as record:
            H.particle_velocity(_deep_water())

        messages = _numerics(record)
        assert len(messages) == 1, messages
        message = messages[0]
        worst = _level_error(_one_sided_error(k * h))
        stated = float(re.search(r'reaches ([0-9.]+) dB', message).group(1))
        assert stated == pytest.approx(worst, abs=0.01)
        # The 16 edge cells of the 5 × 5 grid take a one-sided formula.
        assert '16 of 25 cells' in message
        assert f'{h:.3g} m' in message
        remedy = re.search(r'with_gradient_stencil\(depth_spacing=([0-9.e-]+)'
                           r', range_spacing=([0-9.e-]+)\)', message)
        assert remedy.group(1) == remedy.group(2)
        fix = float(remedy.group(1))
        # It meets 0.5 dB even where the stencil is one-sided, and is not
        # much finer than the largest spacing that does.
        assert _level_error(_one_sided_error(k * fix)) <= 0.5
        assert _level_error(_one_sided_error(k * fix * 1.1)) > 0.5

    @pytest.mark.parametrize('kh, warns', [(0.580, False), (0.590, True)])
    def test_a_central_cell_warns_where_sin_kh_over_kh_is_half_a_dB_low(
            self, kh, warns):
        # The deficit 20·log10(sin(kh)/kh) reaches −0.5 dB at kh = 0.584;
        # read as 20·log10(1 + err) the threshold would sit at kh = 0.602
        # and kh = 0.59 would pass as 0.48 dB.
        assert bool(_level_error(_central_error(kh)) > 0.5) == warns
        assert 20.0 * np.log10(1.0 + _central_error(0.590)) < 0.5
        frequency = 1000.0
        h = kh / (2.0 * np.pi * frequency / C)
        steps = h * np.arange(-2.0, 3.0)
        grid = uacpy.Receiver(depths=50.0 + steps, ranges=1000.0 + steps)
        H = free_field(_source(frequencies=(frequency,)), grid,
                       sound_speed=C)
        # The middle cell, central on both axes.
        sensor = uacpy.Receiver(depths=[grid.depths[2]],
                                ranges=[grid.ranges[2]])

        with recorded_warnings() as record:
            H.particle_velocity(_deep_water(), receiver=sensor)

        assert len(_numerics(record)) == (1 if warns else 0), \
            _numerics(record)

    def test_a_one_sided_cell_in_one_slice_alone_warns(self):
        # kh = 0.5 on the inner 3 × 3 cells: central everywhere in the whole
        # bin (0.36 dB, silent), one-sided at the cell beside a sample one
        # other bin is missing (0.74 dB). Two bins miss one sample each, so
        # two cells warn, from two groups of slices.
        frequencies = (998.0, 999.0, 1000.0)
        h = 0.5 / (2.0 * np.pi * max(frequencies) / C)
        steps = h * np.arange(-2.0, 3.0)
        grid = uacpy.Receiver(depths=50.0 + steps, ranges=1000.0 + steps)
        H = free_field(_source(frequencies=frequencies), grid, sound_speed=C)
        data = H.data.copy()
        data[2, 0, 0] = np.nan          # cell (2, 1) one-sided in range
        data[0, 2, 1] = np.nan          # cell (1, 2) one-sided in depth
        inner = uacpy.Receiver(depths=grid.depths[1:4],
                               ranges=grid.ranges[1:4])

        with recorded_warnings() as record:
            H.replace(data=data).particle_velocity(_deep_water(),
                                                   receiver=inner)

        messages = _numerics(record)
        assert len(messages) == 1, messages
        assert '2 of 9 cells' in messages[0]

    def test_a_lambda_over_fifty_stencil_does_not_warn(self):
        sensors = uacpy.Receiver(depths=[0.0, 50.0], ranges=[300.0, 1000.0])
        grid, _ = _stencil_grid(sensors, 1000.0)
        H = lloyd_mirror(_source(frequencies=(1000.0,)), grid, sound_speed=C)

        with recorded_warnings() as record:
            H.particle_velocity(_deep_water(), receiver=sensors)

        assert _numerics(record) == []

    def test_a_two_point_cell_warns_with_its_first_order_error(self):
        # Two depths: only the two-point difference along depth.
        frequency = 1000.0
        k = 2.0 * np.pi * frequency / C
        h = C / frequency / 50.0
        grid = uacpy.Receiver(depths=[50.0, 50.0 + h],
                              ranges=1000.0 + h * np.arange(5))
        H = free_field(_source(frequencies=(frequency,)), grid,
                       sound_speed=C)

        with recorded_warnings() as record:
            H.particle_velocity(_deep_water())

        messages = [m for m in _numerics(record) if 'two-point' in m]
        assert len(messages) == 1, _numerics(record)
        assert '10 cell(s) along depth' in messages[0]
        assert f'{k * h / 2.0:.2g}' in messages[0]

    def test_a_removed_delay_is_restored_before_differentiating(self):
        sensors = uacpy.Receiver(depths=[30.0], ranges=[1000.0])
        grid, _ = _stencil_grid(sensors, 1100.0)
        H = free_field(_source(frequencies=(900.0, 1000.0, 1100.0)), grid,
                       sound_speed=C)
        advanced = H.remove_delay(0.01).remove_delay(sound_speed=C)

        vs = H.particle_velocity(_deep_water())
        vs_advanced = advanced.particle_velocity(_deep_water())

        # The parts carry the record, and are the velocity of the true H
        # advanced by it: ∂/∂r of the advanced H alone would add the
        # derivative of its per-range phase.
        expected = vs.remove_delay(0.01).remove_delay(sound_speed=C)
        for name in ('pressure', 'radial', 'vertical'):
            part = vs_advanced.parts[name]
            assert part.removed_delay == advanced.removed_delay
            np.testing.assert_allclose(part.data, expected.parts[name].data,
                                       rtol=1e-9)
        # On one frequency, pinned, the delay is restored the same way.
        one = advanced.at(frequency=1000.0).particle_velocity(_deep_water())
        np.testing.assert_allclose(
            one.radial.data, vs_advanced.at(frequency=1000.0).radial.data,
            rtol=1e-9)

    def test_source_depth_and_frequency_axes_are_kept_and_each_bin_uses_its_omega(
            self):
        frequencies = (500.0, 1000.0, 1500.0)
        sensors = uacpy.Receiver(depths=[20.0, 70.0], ranges=[400.0, 900.0])
        grid, h = _stencil_grid(sensors, max(frequencies))
        H = free_field(_source(depths=(30.0, 60.0), frequencies=frequencies),
                       grid, sound_speed=C)
        assert H.axes == ['source_depth', 'depth', 'range', 'frequency']

        vs = H.particle_velocity(_deep_water(), receiver=sensors)

        assert vs.axes == ['source_depth', 'depth', 'range', 'frequency']
        for i, source_depth in enumerate((30.0, 60.0)):
            for j, frequency in enumerate(frequencies):
                v_r, v_z, scale = _spherical_velocity(
                    sensors.depths, sensors.ranges, source_depth, frequency)
                kh = 2.0 * np.pi * frequency / C * h
                bound = 1.1 * kh ** 2 / 6.0 * scale
                assert np.all(np.abs(vs.radial.data[i, :, :, j] - v_r)
                              <= bound)
                assert np.all(np.abs(vs.vertical.data[i, :, :, j] - v_z)
                              <= bound)

    def test_each_slice_is_differentiated_around_its_own_missing_samples(
            self):
        # A bin with no value anywhere (a normal-mode run's no-mode bin)
        # and a sample missing from one bin only leave the other bins'
        # stencils as they are.
        sensors = uacpy.Receiver(depths=[50.0], ranges=[1000.0])
        grid, _ = _stencil_grid(sensors, 1500.0)
        H = free_field(_source(frequencies=(500.0, 1000.0, 1500.0)), grid,
                       sound_speed=C)
        data = H.data.copy()
        data[..., 1] = np.nan
        data[2, 1, 2] = np.nan
        holed = H.replace(data=data)

        vs = holed.particle_velocity(_deep_water())

        whole = H.particle_velocity(_deep_water())
        third = holed.at(frequency=1500.0).particle_velocity(_deep_water())
        for name in ('radial', 'vertical'):
            got = vs.parts[name].data
            np.testing.assert_array_equal(got[..., 0],
                                          whole.parts[name].data[..., 0])
            assert np.all(np.isnan(got[..., 1]))
            np.testing.assert_array_equal(got[..., 2],
                                          third.parts[name].data)
        assert np.isnan(vs.radial.data[2, 1, 2])
        assert np.isfinite(vs.radial.data[2, 2, 2])

    def test_a_pinned_frequency_supplies_omega(self):
        sensors = uacpy.Receiver(depths=[60.0], ranges=[700.0])
        grid, h = _stencil_grid(sensors, 1000.0)
        H = free_field(_source(frequencies=(500.0, 1000.0)), grid,
                       sound_speed=C)

        one = H.at(frequency=1000.0)
        assert 'frequency' not in one.coords
        vs = one.particle_velocity(_deep_water(), receiver=sensors)

        v_r, v_z, scale = _spherical_velocity(sensors.depths, sensors.ranges,
                                              40.0, 1000.0)
        bound = 1.1 * (2.0 * np.pi * 1000.0 / C * h) ** 2 / 6.0 * scale
        assert np.all(np.abs(vs.radial.data - v_r) <= bound)
        assert np.all(np.abs(vs.vertical.data - v_z) <= bound)
        assert vs.radial.pinned == {'frequency': 1000.0}
        both = H.particle_velocity(_deep_water(), receiver=sensors)
        np.testing.assert_allclose(vs.radial.data,
                                   both.at(frequency=1000.0).radial.data,
                                   rtol=1e-12)

    def test_density_below_the_seafloor_comes_from_the_seabed_at_that_range(
            self):
        # Seafloor 48 m + 4 m/km: 49 m at 250 m and 51 m at 750 m, so those
        # two cells sit on it and belong to the water. Column 0 (nearest
        # below 500 m): a 10 m layer at 1.6 g/cm³ over 1.9 g/cm³; column 1:
        # a half-space at 2.1 g/cm³.
        layer = uacpy.SedimentLayer(10.0, sound_speed=1650.0, density=1.6)
        columns = [uacpy.SeabedColumn(
                       layers=[layer],
                       halfspace=uacpy.BoundaryProperties(sound_speed=1800.0,
                                                          density=1.9)),
                   uacpy.SeabedColumn(
                       layers=[],
                       halfspace=uacpy.BoundaryProperties(sound_speed=1900.0,
                                                          density=2.1))]
        env = uacpy.Environment(
            bathymetry=[(0.0, 48.0), (1000.0, 52.0)], ssp=C,
            bottom=uacpy.Bottom.from_columns(columns, ranges=[0.0, 1000.0]))
        depths = np.arange(40.0, 71.0)
        ranges = np.array([250.0, 260.0, 280.0, 750.0, 760.0, 780.0])
        # A pressure linear in depth and range: every second-order formula
        # takes its gradient exactly, so only the density shapes v.
        a, b, c = 1.0 + 0.5j, 0.2 - 0.1j, 0.01 + 0.03j
        Z, R = np.meshgrid(depths, ranges, indexing='ij')
        frequency = 50.0
        H = Field(data=a + b * Z + c * R,
                  coords={'depth': depths, 'range': ranges},
                  frequencies=[frequency], phase_reference='travelling_wave')

        with recorded_warnings():
            vs = H.particle_velocity(env)

        density = np.empty(Z.shape)
        for (i, j), z in np.ndenumerate(Z):
            r = R[i, j]
            seafloor = 48.0 + 4.0 * r / 1000.0
            if z <= seafloor:
                density[i, j] = env.water_density
            elif r < 500.0:
                density[i, j] = 1.6 if z <= seafloor + 10.0 else 1.9
            else:
                density[i, j] = 2.1
        assert density[depths == 49.0, 0] == env.water_density
        assert density[depths == 51.0, 3] == env.water_density
        omega_rho = 2.0 * np.pi * frequency * density * 1000.0
        np.testing.assert_allclose(vs.vertical.data, 1j * b / omega_rho,
                                   rtol=1e-9)
        np.testing.assert_allclose(vs.radial.data, 1j * c / omega_rho,
                                   rtol=1e-9)

    def test_masked_cells_in_an_elastic_seabed_are_left_out_not_refused(
            self):
        # No pressure below the seafloor: the elastic seabed holds no cell
        # to differentiate, and the water above keeps its velocity.
        env = _elastic_floor(50.5)
        H = _broadband().mask_below_seafloor(env.bathymetry)

        vs = H.particle_velocity(env)

        assert np.all(np.isnan(vs.radial.data[2]))
        assert np.all(np.isfinite(vs.radial.data[:2]))
        assert np.all(np.isfinite(vs.vertical.data[:2]))

    def test_an_elastic_seabed_off_the_output_cells_is_not_refused(self):
        # The sensors are in the water; the grid's elastic cells below them
        # enter no difference of theirs (another medium).
        sensors = uacpy.Receiver(depths=[49.0, 50.0], ranges=[1000.0])
        vs = _broadband().particle_velocity(_elastic_floor(50.5),
                                            receiver=sensors)
        assert np.all(np.isfinite(vs.vertical.data))

    def test_a_basement_with_no_geoacoustics_holds_no_velocity(self):
        # Below a rigid seafloor the field is not modelled: those cells are
        # NaN whatever the pressure array holds there.
        env = uacpy.Environment(
            bathymetry=50.5, ssp=C,
            bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
        vs = _broadband().particle_velocity(env)
        assert np.all(np.isnan(vs.radial.data[2]))
        assert np.all(np.isnan(vs.vertical.data[2]))
        assert np.all(np.isfinite(vs.radial.data[:2]))

    def test_a_cell_with_no_neighbour_in_its_medium_warns_that_it_has_no_velocity(
            self):
        # A 1 m layer under 50.5 m of water holds one depth sample, 51 m:
        # its pressure is there, its v_z has no sample of the layer to come
        # from. Along range the layer continues, so v_r does.
        env = uacpy.Environment(
            bathymetry=50.5, ssp=C,
            bottom=uacpy.SeabedColumn(
                layers=[uacpy.SedimentLayer(1.0, sound_speed=1650.0,
                                            density=1.6)],
                halfspace=uacpy.BoundaryProperties(sound_speed=1800.0,
                                                   density=1.9)))
        grid = uacpy.Receiver(depths=np.arange(48.0, 55.0),
                              ranges=[999.0, 1000.0, 1001.0])
        H = free_field(_source(frequencies=(10.0,)), grid, sound_speed=C)

        with recorded_warnings() as record:
            vs = H.particle_velocity(env)

        layer = list(grid.depths).index(51.0)
        assert np.all(np.isnan(vs.vertical.data[layer]))
        assert np.all(np.isfinite(vs.radial.data[layer]))
        assert np.all(np.isfinite(np.delete(vs.vertical.data, layer, 0)))
        messages = [m for m in _numerics(record) if 'no velocity' in m]
        assert len(messages) == 1, _numerics(record)
        assert '3 cell(s) hold a pressure' in messages[0]
        assert '3 along depth' in messages[0]
        assert 'with_gradient_stencil' in messages[0]
        # A cell with no pressure (masked, or in no medium) is not one.
        with recorded_warnings() as record:
            H.mask_below_seafloor(env.bathymetry).particle_velocity(env)
        assert not [m for m in _numerics(record) if 'no velocity' in m]

    def test_no_difference_crosses_a_rough_sea_surface(self):
        # The surface stands 0.75 m up at 250 m and 0.75 m down at 750 m
        # (η = 1.5 m − 3 m/km): the cells above it hold a value no
        # difference may read (1e6 here), and get no velocity.
        env = uacpy.Environment(
            bathymetry=50.0, ssp=C,
            altimetry=[(0.0, 1.5), (1000.0, -1.5)])
        depths = np.arange(-2.0, 11.0)
        ranges = np.array([250.0, 260.0, 280.0, 750.0, 760.0, 780.0])
        a, b, c = 1.0 + 0.5j, 0.2 - 0.1j, 0.01 + 0.03j
        Z, R = np.meshgrid(depths, ranges, indexing='ij')
        surface = -(1.5 - 3.0 * R / 1000.0)
        air = Z < surface
        data = np.where(air, 1e6 + 0j, a + b * Z + c * R)
        frequency = 5.0
        H = Field(data=data, coords={'depth': depths, 'range': ranges},
                  frequencies=[frequency], phase_reference='travelling_wave')

        with recorded_warnings():
            vs = H.particle_velocity(env)

        assert air[depths == -1.0, :3].all() and not air[depths == 0.0,
                                                         :3].any()
        assert air[depths == 0.0, 3:].all()
        euler = 1j / (2.0 * np.pi * frequency * env.water_density * 1000.0)
        for part, slope in ((vs.vertical, b), (vs.radial, c)):
            assert np.all(np.isnan(part.data[air]))
            np.testing.assert_allclose(part.data[~air], euler * slope,
                                       rtol=1e-9)
        # A flat surface is the same rule at η = 0: the cells at negative
        # depth are above it, the one at 0 m is on it, in the water.
        linear = H.replace(data=np.where(Z < 0.0, 1e6 + 0j,
                                         a + b * Z + c * R))
        with recorded_warnings():
            flat = linear.particle_velocity(uacpy.Environment(
                bathymetry=50.0, ssp=C))
        above = Z < 0.0
        for part, slope in ((flat.vertical, b), (flat.radial, c)):
            assert np.all(np.isnan(part.data[above]))
            np.testing.assert_allclose(part.data[~above], euler * slope,
                                       rtol=1e-9)

    def test_the_parts_carry_the_fields_identity_and_run_settings(self):
        sensors = uacpy.Receiver(depths=[50.0], ranges=[1000.0])
        grid, _ = _stencil_grid(sensors, 1000.0)
        settings = RunSettings(model='Test', run_mode=RunMode.BROADBAND,
                               frequencies=np.array([900.0, 1000.0]),
                               source_depths=np.array([40.0]))
        H = free_field(_source(frequencies=(900.0, 1000.0)), grid,
                       sound_speed=C).replace(
            model='Test', run_mode='broadband', run_settings=settings,
            speeds=SoundSpeeds(surface=C), metadata={'note': 'kept'})

        vs = H.particle_velocity(_deep_water(), receiver=sensors)

        assert vs.frame == 'cylindrical'
        assert list(vs.parts) == ['pressure', 'radial', 'vertical']
        kinds = {name: (part.kind, part.unit)
                 for name, part in vs.parts.items()}
        assert kinds == {'pressure': ('pressure', 'Pa'),
                         'radial': ('velocity_radial', 'm/s'),
                         'vertical': ('velocity_vertical', 'm/s')}
        for part in vs.parts.values():
            assert part.run_settings is settings
            assert (part.model, part.run_mode) == ('Test', 'broadband')
            np.testing.assert_array_equal(part.frequencies, H.frequencies)
            np.testing.assert_array_equal(part.source_depths,
                                          H.source_depths)
            assert part.phase_reference == H.phase_reference
            assert part.speeds == H.speeds
            assert part.metadata == {**H.metadata}
        assert vs.run_settings is settings


class TestClosedForms:

    def test_free_field_matches_the_spherical_wave_velocity(self):
        frequency = 1000.0
        sensors = uacpy.Receiver(depths=[10.0, 45.0, 90.0],
                                 ranges=[50.0, 400.0, 2000.0])
        grid, h = _stencil_grid(sensors, frequency)
        H = free_field(_source(frequencies=(frequency,)), grid,
                       sound_speed=C)

        vs = H.particle_velocity(_deep_water(), receiver=sensors)

        v_r, v_z, scale = _spherical_velocity(sensors.depths, sensors.ranges,
                                              40.0, frequency)
        # The central formula's own error at λ/50: 1 − sin(kh)/kh ≈ (kh)²/6,
        # 0.26 %.
        bound = 1.1 * (2.0 * np.pi * frequency / C * h) ** 2 / 6.0 * scale
        assert np.all(np.abs(vs.radial.data - v_r) <= bound)
        assert np.all(np.abs(vs.vertical.data - v_z) <= bound)

    def test_lloyd_mirror_matches_the_sum_of_the_two_spherical_velocities(
            self):
        frequency = 1000.0
        source_depth = 40.0
        sensors = uacpy.Receiver(depths=[0.0, 25.0, 80.0],
                                 ranges=[100.0, 1500.0])
        grid, h = _stencil_grid(sensors, frequency)
        H = lloyd_mirror(_source(depths=(source_depth,),
                                 frequencies=(frequency,)),
                         grid, sound_speed=C)

        vs = H.particle_velocity(_deep_water(), receiver=sensors)

        # The image at −z_s, of opposite sign.
        r1, z1, s1 = _spherical_velocity(sensors.depths, sensors.ranges,
                                         source_depth, frequency)
        r2, z2, s2 = _spherical_velocity(sensors.depths, sensors.ranges,
                                         -source_depth, frequency)
        # One-sided at the surface sensor: its error is twice the central
        # one, (kh)²/3; measured against the two terms' magnitudes, since
        # the sum interferes.
        bound = 1.1 * (2.0 * np.pi * frequency / C * h) ** 2 / 3.0 * (s1 + s2)
        assert np.all(np.abs(vs.radial.data - (r1 - r2)) <= bound)
        assert np.all(np.abs(vs.vertical.data - (z1 - z2)) <= bound)

    def test_ideal_waveguide_matches_the_modal_derivatives(self):
        """The oracle is its own mode sum, not the closed form's: the modes
        of a pressure-release surface over a rigid bottom, ``sin(k_z z)``
        with ``k_z = (m − ½)π/D`` (Jensen et al., *Computational Ocean
        Acoustics*, eq. 2.150), normalised to ``∫ψ²/ρ dz = 1``, summed as
        ``p = (−iπ/ρ) Σ ψ(z_s) ψ(z) H0⁽²⁾(k_r r)`` (JKPS eq. 5.13 in
        ``exp(+iωt)``, times the 1 m reference 4π) with every propagating
        mode and the evanescent ones down to ``exp(−|k_r| r) = 1e-30`` at
        the nearest range of the grid. The closed form keeps fewer
        evanescent modes (down to 1e-12 there); what it leaves out is below
        1e-12 of the field at the sensors, far under the tolerance."""
        depth, frequency, source_depth = 100.0, 150.0, 37.0
        env = uacpy.Environment(
            bathymetry=depth, ssp=C,
            bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
        # On the surface, in the water and on the rigid bottom; the stencil
        # points below the bottom are NaN in the closed form.
        sensors = uacpy.Receiver(depths=[0.0, 52.3, depth],
                                 ranges=[500.0, 2000.0])
        grid, h = _stencil_grid(sensors, frequency)
        H = ideal_waveguide(env, _source(depths=(source_depth,),
                                         frequencies=(frequency,)), grid)

        vs = H.particle_velocity(env, receiver=sensors)

        k = 2.0 * np.pi * frequency / C
        decay = -np.log(1e-30) / grid.ranges.min()
        n = int(np.ceil(np.sqrt(k ** 2 + decay ** 2) * depth / np.pi + 0.5))
        kz = (np.arange(1, n + 1) - 0.5) * np.pi / depth
        # Real for a propagating mode; −i|k_r| for an evanescent one, where
        # H0⁽²⁾(k_r r) ~ exp(−i k_r r) decays.
        kr = np.conj(np.sqrt((k ** 2 - kz ** 2).astype(complex)))
        rho = env.water_density
        amp = np.sqrt(2.0 * rho / depth)
        z = sensors.depths[:, None, None]
        r = sensors.ranges[None, :, None]
        # With dH0/dx = −H1 for Hankel functions of either kind (Jacobsen
        # & Juhl, *Fundamentals of General Linear Acoustics*, App. C) and
        # d sin(k_z z)/dz = k_z cos(k_z z).
        prefactor = -1j * np.pi / rho * amp * np.sin(kz * source_depth)
        dp_dr = (prefactor * amp * np.sin(kz * z)
                 * (-kr * hankel2(1, kr * r)))
        dp_dz = (prefactor * amp * kz * np.cos(kz * z)
                 * hankel2(0, kr * r))
        euler = 1j / (2.0 * np.pi * frequency * rho * 1000.0)
        # Each mode's term within the one-sided formula's error (kh)²/3 of
        # its own amplitude: along range the mode's depth factor carries
        # through, along depth its derivative's amplitude k_z·amp is the
        # scale (v_z is 0 on the rigid bottom, its error is not).
        tolerance = 1.2 * (k * h) ** 2 / 3.0
        scale_z = np.abs(euler * prefactor * amp * kz
                         * hankel2(0, kr * r)).sum(-1)
        assert np.all(np.abs(vs.radial.data - euler * dp_dr.sum(-1))
                      <= tolerance * np.abs(euler * dp_dr).sum(-1))
        assert np.all(np.abs(vs.vertical.data - euler * dp_dz.sum(-1))
                      <= tolerance * scale_z)

    def test_pekeris_vertical_velocity_is_continuous_across_the_seafloor(
            self):
        depth, frequency = 100.0, 100.0
        rho_b = 1.5
        env = uacpy.Environment(
            bathymetry=depth, ssp=C,
            bottom=uacpy.BoundaryProperties(sound_speed=1700.0,
                                            density=rho_b, attenuation=0.0))
        h = C / frequency / 200.0
        # Four depths down to the seafloor in the water (the cell on it is
        # the water's) and three below it in the half-space.
        depths = depth + h * np.arange(-3.0, 4.0)
        grid = uacpy.Receiver(depths=depths,
                              ranges=2000.0 + h * np.arange(-2.0, 3.0))
        H = pekeris(env, _source(depths=(25.0,), frequencies=(frequency,)),
                    grid)

        vs = H.particle_velocity(env)

        v_z = vs.vertical.data[:, 2]
        above = v_z[3]
        # The half-space's velocity extrapolated to the seafloor from its
        # three samples, D + h, D + 2h, D + 3h.
        below = 3.0 * v_z[4] - 3.0 * v_z[5] + v_z[6]
        assert abs(below - above) <= 1e-3 * abs(above)
        # While ∂p/∂z jumps by ρ_b/ρ_w (Jensen et al., *Computational Ocean
        # Acoustics*, eq. 5.290): the derivation's gradient on each side,
        # v_z·ωρ/i with that side's density, at the seafloor.
        omega = 2.0 * np.pi * frequency
        dp_above = above * omega * env.water_density * 1000.0 / 1j
        dp_below = below * omega * rho_b * 1000.0 / 1j
        ratio = rho_b / env.water_density
        assert abs(dp_below / dp_above - ratio) <= 1e-3 * ratio
        # Each side's is that side's pressure gradient: the derivation took
        # the water's density above the seafloor and the half-space's below.
        p = H.data[:, 2]
        np.testing.assert_allclose(
            dp_above, (3.0 * p[3] - 4.0 * p[2] + p[1]) / (2.0 * h),
            rtol=1e-9)
        np.testing.assert_allclose(
            v_z[4] * omega * rho_b * 1000.0 / 1j,
            (-3.0 * p[4] + 4.0 * p[5] - p[6]) / (2.0 * h), rtol=1e-9)

    def test_a_plane_wave_region_has_impedance_rho_c(self):
        frequency = 1000.0
        sensors = uacpy.Receiver(depths=[40.0], ranges=[5000.0, 8000.0])
        grid, h = _stencil_grid(sensors, frequency)
        H = free_field(_source(frequencies=(frequency,)), grid,
                       sound_speed=C)

        vs = H.particle_velocity(_deep_water(), receiver=sensors)

        k = 2.0 * np.pi * frequency / C
        impedance = vs.pressure.data / (RHO * C * vs.radial.data)
        # 1/(1 + 1/(ikR)) → 1 for kR ≫ 1, within the stencil's own error.
        bound = 1.1 * (k * h) ** 2 / 6.0 + 1.0 / (k * sensors.ranges.min())
        assert np.all(np.abs(impedance - 1.0) <= bound)

    def test_vertical_velocity_is_positive_downward(self):
        frequency = 1000.0
        source_depth = 100.0
        sensors = uacpy.Receiver(depths=[50.0, 150.0], ranges=[300.0])
        grid, _ = _stencil_grid(sensors, frequency)
        H = free_field(_source(depths=(source_depth,),
                               frequencies=(frequency,)), grid, sound_speed=C)

        vs = H.particle_velocity(_deep_water(), receiver=sensors)

        # The power flows away from the source: up (negative) at the sensor
        # above it, down (positive) at the one below.
        flux = (vs.pressure.data * np.conj(vs.vertical.data)).real[:, 0]
        assert flux[0] < 0.0 < flux[1]
        # In phase with p/(ρc) times the direction cosine, here ±1/√(1+36).
        cosine = (vs.vertical.data / (vs.pressure.data / (RHO * C)))[:, 0]
        expected = np.array([-50.0, 50.0]) / np.hypot(50.0, 300.0)
        np.testing.assert_allclose(cosine.real, expected, rtol=1e-2)

    def test_a_cardioid_from_the_velocity_peaks_toward_the_source(self):
        """The beamforming recipe of the results guide: with
        d = [p, ρc·v_x, ρc·v_y, ρc·v_z] and the weights [1/2, -u/2], the
        scan peaks at the source's azimuth (the radial direction's bearing
        plus 180°) and declination (positive down), so the sign of the
        velocity derivation is pinned by where the beam points."""
        frequency, bearing = 1000.0, 35.0
        sensors = uacpy.Receiver(depths=[50.0], ranges=[300.0])
        grid, _ = _stencil_grid(sensors, frequency)
        H = free_field(_source(depths=(100.0,), frequencies=(frequency,)),
                       grid, sound_speed=C)

        vs = H.particle_velocity(_deep_water(), receiver=sensors)

        xyz = vs.to_sensor_axes(bearing_deg=bearing)
        d = np.array([xyz.pressure.data.item(),
                      *(RHO * C * part.data.item()
                        for part in (xyz.x, xyz.y, xyz.z))])
        azimuth = np.radians(np.arange(0.0, 360.0))[:, None]
        declination = np.radians(np.arange(-90.0, 91.0))[None, :]
        look = np.stack([np.cos(declination) * np.cos(azimuth),
                         np.cos(declination) * np.sin(azimuth),
                         np.sin(declination) + 0.0 * azimuth], axis=-1)
        power = np.abs(0.5 * d[0] - 0.5 * (look @ d[1:])) ** 2
        peak_az, peak_dec = np.unravel_index(np.argmax(power), power.shape)

        assert peak_az == (bearing + 180.0) % 360.0
        assert abs((peak_dec - 90) - np.degrees(np.arctan2(50.0, 300.0))) <= 1.0
