"""MultimodalPE: its field against other solutions of the same waveguide, its
grid, its refusals and notices, and the files it exchanges with the solver."""

import warnings

import numpy as np
import pytest

import uacpy
from uacpy import (BoundaryProperties, Environment, MultimodalPE, RAM, Receiver,
                   RunMode, Scooter, SeabedColumn, SedimentLayer, Source)
from uacpy.core.constants import DEFAULT_WATER_DENSITY
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   FileFormatError, NumericsWarning,
                                   UnsupportedFeatureError)
from uacpy.io import read_multimodal_pe_output, write_multimodal_pe_input

SAND = BoundaryProperties(sound_speed=1700.0, density=1.8, attenuation=0.5)


def _guide(**kwargs):
    return Environment(**{'bathymetry': 100.0, 'ssp': 1500.0, 'bottom': SAND,
                          **kwargs})


def _slope():
    return _guide(bathymetry=[(0.0, 100.0), (4000.0, 60.0)])


def _source(**kwargs):
    return Source(**{'depths': 30.0, 'frequencies': 100.0, **kwargs})


def _receiver(depths=(20.0, 40.0, 55.0), ranges=None):
    return Receiver(depths=np.asarray(depths, float),
                    ranges=np.linspace(1000.0, 4000.0, 61)
                    if ranges is None else ranges)


def _difference(field, reference):
    """RMS complex difference over the RMS of ``reference``."""
    a, b = np.asarray(field.data), np.asarray(reference.data)
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# --- the field -------------------------------------------------------------

@pytest.mark.requires_binary
@pytest.mark.parametrize('bottom', [
    SAND,
    SeabedColumn(layers=[SedimentLayer(thickness=10.0, sound_speed=1550.0,
                                       density=1.5, attenuation=0.3)],
                 halfspace=BoundaryProperties(sound_speed=1900.0, density=2.0,
                                              attenuation=0.2)),
], ids=['half-space', 'layered'])
def test_a_flat_guide_matches_the_wavenumber_integral(bottom):
    env, source, receiver = _guide(bottom=bottom), _source(), _receiver()
    assert _difference(MultimodalPE().run(env, source, receiver),
                       Scooter().run(env, source, receiver)) < 0.01


@pytest.mark.requires_binary
def test_water_absorption_matches_the_wavenumber_integral():
    env = _guide(absorption=uacpy.ConstantAbsorption(0.01))
    source, receiver = _source(frequencies=500.0), _receiver()
    assert _difference(MultimodalPE().run(env, source, receiver),
                       Scooter().run(env, source, receiver)) < 0.02


@pytest.mark.requires_binary
@pytest.mark.slow
def test_a_slope_matches_a_fine_ram():
    env, source = _slope(), _source()
    receiver = _receiver(ranges=np.linspace(1000.0, 4000.0, 31))
    ram = RAM(backend='mpirams', dr=2.0, dz=0.1).run(env, source, receiver)
    field = MultimodalPE().run(env, source, receiver)
    assert _difference(field, ram) < 0.08
    level = 20 * np.log10(np.linalg.norm(field.data) / np.linalg.norm(ram.data))
    assert abs(level) < 0.4


@pytest.mark.requires_binary
def test_the_march_reproduces_the_modes_of_an_unchanging_guide():
    """A seabed that changes by nothing audible forces the march; its field
    is the one of the range-independent run."""
    source, receiver = _source(), _receiver()
    marched = _guide(bathymetry=[(0.0, 100.0), (2000.0, 100.001),
                                 (4000.0, 100.0)])
    assert _difference(MultimodalPE(dr=20.0).run(marched, source, receiver),
                       MultimodalPE().run(_guide(), source, receiver)) < 0.01


@pytest.mark.requires_binary
def test_a_receiver_inside_a_step_reads_the_field_of_a_finer_march():
    env, source = _slope(), _source()
    receiver = _receiver(ranges=np.array([1003.7, 2011.3, 3333.3]))
    fine = MultimodalPE(dr=5.0).run(env, source, receiver)
    assert _difference(MultimodalPE(dr=10.0).run(env, source, receiver),
                       fine) < 0.03


@pytest.mark.requires_binary
@pytest.mark.parametrize('aim', [15.0, -25.0])
def test_a_directional_source_matches_the_direct_and_surface_paths(aim):
    """Water below the water: the field is the direct path and its surface
    image, each at the level the pattern has at its own angle (positive
    down). A pattern read upside down is off by more than its own level."""
    water = BoundaryProperties(sound_speed=1500.0, attenuation=0.0,
                               density=DEFAULT_WATER_DENSITY)
    env = Environment(bathymetry=1400.0, ssp=1500.0, bottom=water)
    angles = np.linspace(-90.0, 90.0, 361)
    level = 20 * np.log10(np.exp(-((angles - aim) / 30.0)**2) + 1e-3)
    source = Source(depths=400.0, frequencies=60.0,
                    beam_pattern=np.column_stack([angles, level]))
    z, r, k = np.linspace(50.0, 1350.0, 40), 2000.0, 2 * np.pi * 60 / 1500
    field = MultimodalPE().run(env, source,
                               Receiver(depths=z, ranges=np.array([r])))

    def path(drop):
        slant = np.hypot(r, drop)
        gain = 10**(np.interp(np.degrees(np.arctan2(drop, r)), angles, level)
                    / 20)
        return gain * np.exp(-1j * k * slant) / slant

    exact = (path(z - 400.0) - path(-(z + 400.0)))[:, None]
    error = np.linalg.norm(np.asarray(field.data) - exact)
    assert error / np.linalg.norm(exact) < 0.03


@pytest.mark.requires_binary
def test_a_time_series_matches_the_wavenumber_integral():
    rate = 1000.0
    t = np.arange(0.0, 0.05, 1 / rate)
    pulse = np.sin(2 * np.pi * 100 * t) * np.hanning(t.size)
    receiver = _receiver(depths=(20.0, 60.0), ranges=np.array([1500.0]))
    traces = [model.run(_guide(), Source(depths=30.0), receiver,
                        run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
                        sample_rate=rate, output_duration=1.5)
              for model in (MultimodalPE(), Scooter())]
    assert _difference(*traces) < 0.02


@pytest.mark.requires_binary
def test_a_band_is_one_solve_per_frequency():
    env, receiver = _slope(), _receiver(ranges=np.array([1000.0, 3000.0]))
    model = MultimodalPE(dr=20.0, zmax=250.0, n_basis=120, c0=1600.0)
    band = model.run(env, _source(frequencies=[80.0, 120.0]), receiver)
    for frequency in (80.0, 120.0):
        single = model.run(env, _source(frequencies=frequency), receiver)
        assert _difference(band.at(frequency=frequency), single) < 1e-3


# --- the grid --------------------------------------------------------------

@pytest.mark.requires_binary
def test_pinned_knobs_reach_the_grid_unchanged():
    model = MultimodalPE(n_basis=90, dr=25.0, zmax=170.0)
    grid, = model.run_settings(_slope(), _source(), _receiver()).engine.grids
    assert (grid.n_basis, grid.dr, grid.zmax) == (90, 25.0, 170.0)


@pytest.mark.requires_binary
def test_an_unchanging_environment_takes_one_step_and_says_so():
    model = MultimodalPE(dr=25.0)
    with pytest.warns(FallbackWarning, match='not used'):
        grid, = model.run_settings(_guide(), _source(),
                                   _receiver()).engine.grids
    assert grid.n_steps * grid.dr >= 4000.0


@pytest.mark.requires_binary
def test_a_receiver_in_the_absorbing_layer_is_nan():
    receiver = _receiver(depths=(50.0, 150.0), ranges=np.array([2000.0]))
    with pytest.warns(NumericsWarning, match='absorbing layer'):
        field = MultimodalPE(zmax=200.0).run(_guide(), _source(), receiver)
    assert np.isfinite(field.data[0]).all() and np.isnan(field.data[1]).all()


@pytest.mark.requires_binary
@pytest.mark.parametrize('knobs, bound', [
    ({'damp_evanescent': False}, 3e-2),
    ({'absorber_strength': 20.0}, 1e-3),
    ({'absorber_width_wavelengths': 6.0}, 1e-3),
])
def test_the_step_and_absorber_knobs_reach_the_solver(knobs, bound):
    """Each moves the field of a 100 to 80 m slope, and by little: the
    steep waves an undamped step keeps are the largest share."""
    env = _guide(bathymetry=[(0.0, 100.0), (4000.0, 80.0)])
    receiver = _receiver(depths=(20.0, 50.0, 70.0))
    reference = MultimodalPE().run(env, _source(), receiver).data
    changed = MultimodalPE(**knobs).run(env, _source(), receiver).data
    misfit = np.linalg.norm(changed - reference) / np.linalg.norm(reference)
    assert 0.0 < misfit < bound


# --- refusals and notices --------------------------------------------------

@pytest.mark.requires_binary
@pytest.mark.parametrize('knobs, code', [
    ({'n_pade': 100}, 'pade.above_bound'),
    ({'angle_max_deg': 95.0}, 'angle.out_of_range'),
    ({'n_basis': 0}, 'knob.not_a_whole_count'),
    ({'dr': -1.0}, 'knob.not_positive'),
    ({'zmax': np.nan}, 'knob.not_finite'),
    ({'absorber_strength': 0.0}, 'knob.not_positive'),
])
def test_a_knob_out_of_range_is_refused(knobs, code):
    with pytest.raises(ConfigurationError) as caught:
        MultimodalPE(**knobs)
    assert caught.value.code == code


@pytest.mark.requires_binary
def test_a_domain_that_ends_in_the_water_is_refused():
    with pytest.raises(ConfigurationError) as caught:
        MultimodalPE(zmax=80.0).run(_guide(), _source(), _receiver())
    assert caught.value.code == 'zmax.above_the_media'


@pytest.mark.requires_binary
@pytest.mark.parametrize('kind', ['vacuum', 'rigid'])
def test_a_seabed_without_a_medium_is_refused(kind):
    env = _guide(bottom=BoundaryProperties(acoustic_type=kind))
    with pytest.raises(UnsupportedFeatureError) as caught:
        MultimodalPE().run(env, _source(), _receiver())
    assert caught.value.code == 'feature.unsupported'


@pytest.mark.requires_binary
@pytest.mark.parametrize('env, dropped', [
    (dict(altimetry=[(0.0, 0.0), (1500.0, 2.0), (4000.0, 0.0)]), 'altimetry'),
    (dict(bottom=BoundaryProperties(
        sound_speed=2400.0, density=2.0, attenuation=0.2, shear_speed=1000.0,
        shear_attenuation=0.2)), 'elastic'),
])
def test_what_the_solver_cannot_represent_is_dropped_with_a_notice(
        env, dropped):
    with pytest.warns(FallbackWarning, match=dropped):
        MultimodalPE().run_settings(_guide(**env), _source(), _receiver())


# --- the files -------------------------------------------------------------

@pytest.mark.requires_binary
def test_the_files_of_a_run_read_back(tmp_path):
    receiver = _receiver(ranges=np.array([0.0, 2000.0]))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        field = MultimodalPE(work_dir=tmp_path).run(
            _guide(), _source(), receiver)
    out = read_multimodal_pe_output(field.metadata['out_file'])
    assert out.frequency == 100.0
    np.testing.assert_array_equal(out.depths, receiver.depths)
    np.testing.assert_array_equal(out.ranges, receiver.ranges)
    np.testing.assert_allclose(out.pressure[:, 1], field.data[:, 1])
    assert (out.pressure[:, 0] == 0).all() and np.isnan(field.data[:, 0]).all()


@pytest.mark.parametrize('size', [4, 12, 100])
def test_a_truncated_output_is_a_format_error(tmp_path, size):
    path = tmp_path / 'multimodal_pe.out'
    whole = (np.array([2, 3, 10], '=i4').tobytes()
             + np.zeros(1 + 2 + 3 + 12, '=f8').tobytes())
    path.write_bytes(whole)
    assert read_multimodal_pe_output(path).pressure.shape == (2, 3)
    path.write_bytes(whole[:size])
    with pytest.raises(FileFormatError):
        read_multimodal_pe_output(path)


def test_a_deck_without_a_medium_at_the_first_step_is_refused(tmp_path):
    deck = dict(frequency=100.0, c0=1600.0, source_depth=50.0,
                absorber_top=118.0, absorber_width=34.0, absorber_strength=30.0,
                n_basis=60, n_pade=8, numerator_degree=7,
                dr=5000.0, n_steps=1, xi_band=(-0.6, 0.14),
                receiver_depths=[50.0], receiver_ranges=[5000.0])
    layer = dict(top=0.0, bottom=118.0, density=1.0,
                 profile=[(0.0, 1500.0, 0.0)])
    for media in ([], [(2, [layer])]):
        with pytest.raises(ConfigurationError):
            write_multimodal_pe_input(tmp_path / 'deck', media=media, **deck)
