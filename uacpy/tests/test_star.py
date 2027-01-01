"""STAR: its field against other solutions, closed forms and refined runs of
its own, its mesh, its refusals and notices, and the files it exchanges with
the solver."""

import subprocess
import warnings

import numpy as np
import pytest

import uacpy
from uacpy import (STAR, Bottom, BoundaryProperties, Environment, Kraken,
                   Receiver, RunMode, Scooter, SeabedColumn, SedimentLayer,
                   SoundSpeedProfile, Source)
from uacpy.core.constants import DEFAULT_WATER_DENSITY
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   FileFormatError, ModelExecutionError,
                                   NumericsWarning, UnsupportedFeatureError)
from uacpy.io import read_star_output, write_star_input

SAND = BoundaryProperties(sound_speed=1700.0, density=1.8, attenuation=0.5)
ROCK = BoundaryProperties(sound_speed=3000.0, density=2.2, attenuation=0.1,
                          shear_speed=1700.0, shear_attenuation=0.2)
ICE = BoundaryProperties(sound_speed=3500.0, density=0.9, attenuation=0.3,
                         shear_speed=1800.0, shear_attenuation=1.0)
LAYERS = SeabedColumn(
    layers=[SedimentLayer(thickness=10.0, sound_speed=1550.0, density=1.5,
                          attenuation=0.3),
            SedimentLayer(thickness=15.0, sound_speed=1800.0, density=1.9,
                          attenuation=0.3)],
    halfspace=BoundaryProperties(sound_speed=2200.0, density=2.2,
                                 attenuation=0.2))


def _guide(**kwargs):
    return Environment(**{'bathymetry': 100.0, 'ssp': 1500.0, 'bottom': SAND,
                          **kwargs})


def _source(**kwargs):
    return Source(**{'depths': 30.0, 'frequencies': 50.0, **kwargs})


def _receiver(depths=(20.0, 40.0, 55.0), ranges=None):
    return Receiver(depths=np.asarray(depths, float),
                    ranges=np.linspace(500.0, 3000.0, 51)
                    if ranges is None else ranges)


def _difference(field, reference):
    """RMS complex difference over the RMS of ``reference``."""
    a, b = np.asarray(field.data), np.asarray(reference.data)
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# --- the field -------------------------------------------------------------

@pytest.mark.requires_binary
@pytest.mark.parametrize('bottom', [SAND, LAYERS], ids=['half-space', 'layered'])
def test_a_flat_guide_matches_the_wavenumber_integral(bottom):
    env, source, receiver = _guide(bottom=bottom), _source(), _receiver()
    assert _difference(STAR().run(env, source, receiver),
                       Scooter().run(env, source, receiver)) < 0.01


@pytest.mark.requires_binary
def test_water_absorption_matches_the_wavenumber_integral():
    env = _guide(absorption=uacpy.ConstantAbsorption(0.01))
    source, receiver = _source(frequencies=200.0), _receiver()
    assert _difference(STAR().run(env, source, receiver),
                       Scooter().run(env, source, receiver)) < 0.02


@pytest.mark.requires_binary
def test_a_rigid_sea_surface_matches_the_wavenumber_integral():
    env = _guide(surface=BoundaryProperties(acoustic_type='rigid'))
    source, receiver = _source(), _receiver()
    assert _difference(STAR().run(env, source, receiver),
                       Scooter().run(env, source, receiver)) < 0.02


@pytest.mark.requires_oases
def test_an_elastic_seabed_matches_the_wavenumber_integral():
    env, source, receiver = _guide(bottom=ROCK), _source(), _receiver()
    assert _difference(STAR().run(env, source, receiver),
                       uacpy.OASP().run(env, source, receiver)) < 0.03


@pytest.mark.requires_binary
def test_a_thin_cover_of_water_is_no_cover():
    """A cover of the water's own medium moves the sea surface up by its
    thickness; a cover of ice does not leave the field of open water."""
    water = BoundaryProperties(sound_speed=1500.0, attenuation=0.0,
                               density=DEFAULT_WATER_DENSITY)
    source, receiver = _source(), _receiver()
    open_water, wet, icy = (model.run(env, source, receiver) for model, env in (
        (STAR(), _guide()), (STAR(ice_thickness=3.0), _guide(surface=water)),
        (STAR(ice_thickness=3.0), _guide(surface=ICE))))
    assert _difference(wet, open_water) < 1e-3
    assert _difference(icy, open_water) > 0.05


@pytest.mark.requires_binary
@pytest.mark.parametrize('model, changes, on, inside', [
    (STAR, dict(bottom=ROCK), 100.0, 99.99),
    (STAR, dict(bottom=BoundaryProperties(acoustic_type='rigid')),
     100.0, 99.99),
    (lambda: STAR(ice_thickness=3.0), dict(surface=ICE), 3.0, 3.01),
], ids=['over rock', 'over a rigid floor', 'under ice'])
def test_a_receiver_on_an_interface_is_in_the_water(model, changes, on, inside):
    env = _guide(bathymetry=[(0.0, 100.0), (5000.0, 100.0)], **changes)
    pressure = np.asarray(model().run(env, _source(), _receiver(
        sorted((on, inside)), np.linspace(500.0, 3000.0, 151))).data)
    assert np.abs(pressure[0] - pressure[1]).max() < 0.02 * np.abs(
        pressure[1]).max()


@pytest.mark.requires_binary
@pytest.mark.parametrize('layers', [[], [SedimentLayer(
    thickness=0.2, sound_speed=2700.0, density=2.4, attenuation=0.1,
    shear_speed=1100.0, shear_attenuation=0.2)]],
    ids=['bare', 'thin solid layer'])
def test_a_steep_wall_matches_a_vertical_one(layers):
    """A wall three wavelengths tall and 1 cm wide, against two flat seabeds
    that meet at it, the deep water given as a layer."""
    bottom = SeabedColumn(layers=layers, halfspace=SAND)
    deep = SedimentLayer(thickness=50.0, sound_speed=1500.0,
                         density=DEFAULT_WATER_DENSITY, attenuation=0.0)
    vertical = _guide(bathymetry=50.0, bottom=Bottom(
        ranges=np.array([999.0, 1001.0]),
        columns=[SeabedColumn(layers=[deep, *layers], halfspace=SAND), bottom]))
    wall = _guide(bathymetry=[(0.0, 100.0), (999.995, 100.0),
                              (1000.005, 50.0), (2000.0, 50.0)], bottom=bottom)
    source = _source(frequencies=100.0)
    receiver = _receiver((10.0, 25.0, 40.0), np.linspace(50.0, 1990.0, 80))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        field = STAR().run(wall, source, receiver)
    assert _difference(field, STAR().run(vertical, source, receiver)) < 0.003
    assert [w.category for w in caught] == [FallbackWarning] * len(layers)


@pytest.mark.requires_binary
def test_a_directional_source_matches_the_direct_and_surface_paths():
    """Water below the water: the field is the direct path and its surface
    image, each at the level the pattern has at its own angle (positive
    down)."""
    water = BoundaryProperties(sound_speed=1500.0, attenuation=0.0,
                               density=DEFAULT_WATER_DENSITY)
    env = Environment(bathymetry=700.0, ssp=1500.0, bottom=water)
    angles = np.linspace(-90.0, 90.0, 361)
    level = 20 * np.log10(np.exp(-((angles - 15.0) / 30.0)**2) + 1e-3)
    source = Source(depths=200.0, frequencies=60.0,
                    beam_pattern=np.column_stack([angles, level]))
    z, r, k = np.linspace(50.0, 650.0, 30), 1000.0, 2 * np.pi * 60 / 1500
    field = STAR().run(env, source, Receiver(depths=z, ranges=np.array([r])))

    def path(drop):
        slant = np.hypot(r, drop)
        gain = 10**(np.interp(np.degrees(np.arctan2(drop, r)), angles, level)
                    / 20)
        return gain * np.exp(-1j * k * slant) / slant

    exact = (path(z - 200.0) - path(-(z + 200.0)))[:, None]
    error = np.linalg.norm(np.asarray(field.data) - exact)
    assert error / np.linalg.norm(exact) < 0.03


@pytest.mark.requires_binary
def test_a_wall_sends_the_sound_back():
    """A rock face across the guide: in front of it the field holds standing
    waves that the open guide does not, where the last receiver lies beyond
    the face and so takes it into the domain."""
    wall = _guide(bathymetry=[(0.0, 100.0), (2000.0, 100.0), (2001.0, 15.0),
                              (4000.0, 15.0)], bottom=ROCK)
    source = _source()
    before = np.arange(1500.0, 1960.0, 3.0)
    receiver = _receiver((8.0, 12.0), np.append(before, 2500.0))
    level = [STAR().run(env, source, receiver).dB[:, :-1]
             for env in (wall, _guide(bottom=ROCK))]
    ripple = [np.std(np.diff(x, axis=1)) for x in level]
    assert ripple[0] > 3 * ripple[1]


#: Two ends, at 1800 m, of a guide 60 m deep over a rigid floor that carries one
#: mode at 10 Hz: a floor that rises to 20 m and water too fast for the mode.
_ENDS = {
    'step': {'ssp': 1500.0,
             'bathymetry': [(0.0, 60.0), (1800.0, 60.0), (1800.01, 20.0),
                            (3000.0, 20.0)]},
    'front': {'bathymetry': 60.0,
              'ssp': SoundSpeedProfile(
                  depths=[0.0, 60.0], ranges=[0.0, 1800.0, 1801.0, 3000.0],
                  sound_speed=np.array([[1500.0, 1500.0, 2600.0, 2600.0]] * 2))}}


@pytest.mark.requires_binary
@pytest.mark.parametrize('end', _ENDS)
@pytest.mark.parametrize('behind_source', ['open', 'axis'])
def test_an_echo_leaves_behind_the_source_or_passes_through_it(
        behind_source, end):
    """One mode, and none past the end of the guide, so all of it comes
    back: a wave H1 out and H2 in, of equal amplitudes. Through
    the axis the echo goes out again and adds to the direct wave; open behind
    the source, the wave that leaves is that of the flat guide."""
    from scipy.special import hankel1, hankel2
    source = _source(depths=55.0, frequencies=10.0)
    ranges = np.linspace(700.0, 1300.0, 61)
    receiver = _receiver([55.0], np.append(ranges, 2500.0))
    flat = Environment(bathymetry=60.0, ssp=1500.0,
                       bottom=BoundaryProperties(acoustic_type='rigid'))
    k = np.sqrt((2 * np.pi * 10.0 / 1500.0)**2 - (np.pi / 120.0)**2)

    def outward_inward(field):
        pressure = np.asarray(field.data)[0, :-1]
        waves = np.column_stack([hankel2(0, k * ranges), hankel1(0, k * ranges)])
        return np.linalg.lstsq(waves, pressure, rcond=None)[0]

    direct, nothing = outward_inward(STAR().run(flat, source, receiver))
    ended = Environment(bottom=flat.bottom, **_ENDS[end])
    out, back = outward_inward(
        STAR(behind_source=behind_source).run(ended, source, receiver))
    assert abs(nothing) < 1e-3 * abs(direct)
    assert abs(back) == pytest.approx(abs(out), rel=0.01)
    expected = direct if behind_source == 'open' else direct + back
    assert abs(out - expected) < 0.01 * abs(direct)


@pytest.mark.requires_binary
def test_a_flat_guide_is_the_same_whatever_lies_behind_the_source():
    source, receiver = _source(), _receiver(
        ranges=np.array([5.0, 20.0, 100.0, 1000.0, 3000.0]))
    fields = [STAR(behind_source=behind).run(_guide(bottom=ROCK), source,
                                             receiver)
              for behind in ('open', 'axis')]
    assert _difference(*fields) < 1e-4


@pytest.mark.requires_binary
def test_a_front_between_equal_slabs_is_felt():
    """Sound speeds given every 100 m, one of them faster at mid-depth, at a
    frequency whose slabs are equal on both sides of it."""
    ranges, depths = np.arange(0.0, 10001.0, 100.0), [0.0, 40.0, 60.0, 100.0]
    even = np.repeat([[1505.0], [1503.0], [1501.0], [1500.0]], ranges.size, axis=1)
    front = even.copy()
    front[1:3, 22] += 15.0, 20.0
    source = _source(frequencies=53.9)
    receiver = _receiver(ranges=np.linspace(5000.0, 10000.0, 101))
    fields = [STAR().run(_guide(ssp=SoundSpeedProfile(
        depths=depths, ranges=ranges, sound_speed=speed)), source, receiver)
        for speed in (front, even)]
    assert _difference(*fields) > 0.1


def _everything():
    """Every feature at once: a sound speed, a sea surface, a seafloor and
    a stack of layers that all change with range."""
    x = np.linspace(0.0, 3000.0, 61)
    return Environment(
        bathymetry=[(0.0, 100.0), (1000.0, 70.0), (1000.5, 85.0),
                    (3000.0, 60.0)],
        altimetry=np.column_stack([x, 1.5 * np.sin(x / 40.0)]),
        ssp=SoundSpeedProfile(
            depths=[0.0, 40.0, 100.0], ranges=[0.0, 1500.0, 3000.0],
            sound_speed=[[1510.0, 1505.0, 1500.0], [1500.0, 1490.0, 1495.0],
                         [1495.0, 1485.0, 1490.0]]),
        bottom=Bottom(ranges=np.array([0.0, 1500.0, 3000.0]), columns=[
            LAYERS, LAYERS, SeabedColumn(layers=[], halfspace=ROCK)]))


@pytest.mark.requires_binary
def test_an_environment_with_everything_is_converged_at_the_defaults():
    env, source = _everything(), _source()
    receiver = _receiver((10.0, 30.0, 50.0))
    fine = STAR(elements_per_wavelength=1.5, tolerance=1e-7)
    assert _difference(STAR().run(env, source, receiver),
                       fine.run(env, source, receiver)) < 0.02


@pytest.mark.requires_binary
@pytest.mark.parametrize('model, env, frequency', [
    (STAR, _everything(), 200.0),
    (lambda: STAR(ice_thickness=2.0), _guide(surface=ICE, bottom=ROCK), 150.0)],
    ids=['everything', 'ice over rock'])
def test_a_cuda_device_gives_the_field_of_the_processor(
        monkeypatch, model, env, frequency):
    source, receiver = _source(frequencies=frequency), _receiver()
    model = model()
    on_device = model.run(env, source, receiver)
    if on_device.backend != 'star-cuda':
        pytest.skip('no CUDA device, or STAR built without it')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    on_processor = model.run(env, source, receiver)
    assert on_processor.backend == 'star'
    assert _difference(on_device, on_processor) < 1e-3


@pytest.mark.requires_binary
def test_a_cliff_in_soft_elastic_sediment_is_solved():
    """Slow shear waves and vertical steps: the iterations stall and the
    elimination takes over."""
    mud = BoundaryProperties(sound_speed=1600.0, density=1.6, attenuation=0.2,
                             shear_speed=250.0, shear_attenuation=0.5)
    env = _guide(bottom=mud, bathymetry=[
        (0.0, 100.0), (1000.0, 100.0), (1000.01, 80.0), (1050.0, 80.0),
        (1050.01, 100.0), (3000.0, 100.0)])
    source, receiver = _source(frequencies=25.0), _receiver()
    assert _difference(STAR().run(env, source, receiver),
                       STAR(elements_per_wavelength=1.4).run(
                           env, source, receiver)) < 0.02


@pytest.mark.requires_binary
def test_a_hundred_kilometres_match_the_normal_modes():
    source = _source(frequencies=25.0)
    receiver = _receiver(ranges=np.linspace(99e3, 100e3, 41))
    level = [model.run(_guide(), source, receiver).dB
             for model in (STAR(), Kraken())]
    assert np.median(np.abs(level[0] - level[1])) < 0.05


@pytest.mark.requires_binary
def test_a_time_series_matches_the_wavenumber_integral():
    rate = 500.0
    t = np.arange(0.0, 0.1, 1 / rate)
    pulse = np.sin(2 * np.pi * 50 * t) * np.hanning(t.size)
    receiver = _receiver(depths=(20.0, 60.0), ranges=np.array([900.0]))
    traces = [model.run(_guide(), Source(depths=30.0), receiver,
                        run_mode=RunMode.TIME_SERIES, source_waveform=pulse,
                        sample_rate=rate, output_duration=1.0)
              for model in (STAR(), Scooter())]
    assert _difference(*traces) < 0.03


@pytest.mark.requires_binary
def test_a_band_is_one_solve_per_frequency():
    env, receiver = _guide(), _receiver(ranges=np.array([1000.0, 3000.0]))
    band = STAR().run(env, _source(frequencies=[40.0, 60.0]), receiver)
    for frequency in (40.0, 60.0):
        single = STAR().run(env, _source(frequencies=frequency), receiver)
        assert _difference(band.at(frequency=frequency), single) < 1e-6


# --- the mesh --------------------------------------------------------------

@pytest.mark.requires_binary
def test_the_elements_shrink_with_the_range_in_wavelengths():
    def grid(ranges, **knobs):
        return STAR(**knobs).run_settings(
            _guide(), _source(), _receiver(ranges=ranges)).engine.grids[0]
    near, far = grid(np.array([1e3])), grid(np.array([500e3]))
    assert near.elements_per_wavelength == 1.0
    assert 1.0 < far.elements_per_wavelength < 1.5
    pinned = grid(np.array([500e3]), elements_per_wavelength=2.0, c_low=1200.0)
    assert (pinned.elements_per_wavelength, pinned.c_low) == (2.0, 1200.0)
    assert pinned.n_slabs > far.n_slabs


@pytest.mark.requires_binary
def test_an_interface_wave_sets_the_slabs_only_where_the_source_excites_it():
    def c_low(depth):
        return STAR().run_settings(_guide(bottom=ROCK), _source(depths=depth),
                                   _receiver()).engine.grids[0].c_low
    assert c_low(95.0) < 1400.0
    assert c_low(5.0) > c_low(95.0)


@pytest.mark.requires_binary
def test_a_default_run_gives_no_notice():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        STAR().run(_everything(), _source(), _receiver((10.0, 30.0)))


# --- refusals and notices --------------------------------------------------

@pytest.mark.requires_binary
@pytest.mark.parametrize('knobs, code', [
    ({'ice_thickness': 0.0}, 'knob.not_positive'),
    ({'elements_per_wavelength': -1.0}, 'knob.not_positive'),
    ({'c_low': np.nan}, 'knob.not_finite'),
    ({'tolerance': 0.0}, 'knob.not_positive'),
    ({'behind_source': 'wall'}, 'choice.unknown'),
])
def test_a_knob_out_of_range_is_refused(knobs, code):
    with pytest.raises(ConfigurationError) as caught:
        STAR(**knobs)
    assert caught.value.code == code


@pytest.mark.requires_binary
@pytest.mark.parametrize('knobs, code', [
    ({}, 'ice.no_thickness'),
    ({'ice_thickness': 100.0}, 'ice.reaches_the_seafloor'),
])
def test_a_cover_without_a_usable_thickness_is_refused(knobs, code):
    with pytest.raises(ConfigurationError) as caught:
        STAR(**knobs).run(_guide(surface=ICE), _source(), _receiver())
    assert caught.value.code == code


def _floors(*kinds):
    return Bottom(ranges=np.array([0.0, 1000.0]), columns=[
        SeabedColumn(layers=[], halfspace=kind) for kind in kinds])


@pytest.mark.requires_binary
@pytest.mark.parametrize('changes, source', [
    (dict(bottom=_floors(SAND, BoundaryProperties(acoustic_type='rigid'))),
     {}),
    (dict(bottom=SeabedColumn(layers=[SedimentLayer(
        thickness=20.0, sound_speed=2000.0, density=2.0, attenuation=0.1,
        shear_speed=900.0)], halfspace=ROCK)), dict(depths=110.0)),
    (dict(bottom=BoundaryProperties(
        acoustic_type='file', reflection_file='seabed.brc')), {}),
], ids=['floors-of-two-kinds', 'source-in-a-solid', 'reflection-table'])
def test_what_the_solver_has_no_form_for_is_refused(changes, source):
    with pytest.raises(UnsupportedFeatureError) as caught:
        STAR().run(_guide(**changes), _source(**source), _receiver())
    assert caught.value.code == 'feature.unsupported'


@pytest.mark.requires_binary
@pytest.mark.parametrize('bathymetry, nearest', [
    ([(0.0, 100.0), (3000.0, 90.0)], 100.0),
    ([(0.0, 100.0), (2300.0, 100.0), (2300.01, 40.0), (3000.0, 40.0)], 2350.0),
], ids=['slope', 'wall'])
def test_a_range_solved_in_sections_is_announced(monkeypatch, bathymetry, nearest):
    """On little memory the range is cut; the echo of a wall is lost to the
    sections before its own, and the field past the wall stays."""
    from uacpy.models.star import _model
    env = _guide(bottom=BoundaryProperties(acoustic_type='rigid'),
                 bathymetry=bathymetry)
    source = _source(frequencies=100.0)
    receiver = _receiver((20.0, 35.0), np.linspace(nearest, 3000.0, 51))
    whole = STAR().run(env, source, receiver)
    monkeypatch.setattr(_model, 'available_memory_bytes', lambda: 3e6)
    with pytest.warns(NumericsWarning, match='sections'):
        cut = STAR().run(env, source, receiver)
    assert _difference(cut, whole) < 0.01


@pytest.mark.requires_binary
def test_an_ice_thickness_over_open_water_is_announced():
    with pytest.warns(FallbackWarning, match='ice_thickness is not used'):
        STAR(ice_thickness=2.0).run_settings(_guide(), _source(), _receiver())


@pytest.mark.requires_binary
def test_a_beam_too_near_the_surface_to_form_is_announced():
    angles = np.linspace(-90.0, 90.0, 181)
    beam = np.column_stack([angles, -40.0 * np.abs(np.sin(np.radians(angles)))])
    with pytest.warns(NumericsWarning, match='beam pattern is formed'):
        STAR().run_settings(_guide(), _source(depths=3.0, beam_pattern=beam),
                            _receiver())


# --- the files -------------------------------------------------------------

def _write(path, **changes):
    arrays = dict(
        frequency=50.0, order=8, ranges=np.linspace(0.0, 600.0, 21),
        depths=np.tile([0.0, 30.0, 60.0], (21, 1)),
        kinds=np.full((20, 2), 2), materials=np.zeros((20, 2), int),
        media=[dict(density=1.0, sound_speed=1500.0)], n_absorber=0,
        floor='rigid', near_slabs=10, source_depths=[20.0],
        receiver_depths=[10.0, 90.0], receiver_ranges=[300.0, 500.0])
    write_star_input(path, **{**arrays, **changes})


@pytest.mark.requires_binary
def test_the_files_of_a_run_read_back(tmp_path):
    receiver = _receiver(ranges=np.array([1000.0, 2000.0]))
    field = STAR(work_dir=tmp_path).run(_guide(), _source(), receiver)
    out = read_star_output(field.metadata['out_file'])
    assert out.frequency == 50.0 and out.n_sections == 1
    assert 0.0 < out.residual <= 2e-5
    np.testing.assert_allclose(out.pressure, field.data)


@pytest.mark.requires_binary
def test_a_receiver_outside_the_media_is_nan(tmp_path):
    _write(tmp_path / 'star.in')
    exe = STAR()._exe
    subprocess.run([str(exe)], cwd=tmp_path, check=True, capture_output=True)
    pressure = read_star_output(tmp_path / 'star.out').pressure
    assert np.isfinite(pressure[0]).all() and np.isnan(pressure[1]).all()


@pytest.mark.requires_binary
def test_a_deck_the_solver_cannot_read_stops_it(tmp_path, monkeypatch):
    from uacpy.models.star import _model
    monkeypatch.setattr(_model, 'write_star_input',
                        lambda path, **arrays: path.write_bytes(b'no deck'))
    with pytest.raises(ModelExecutionError, match='star error'):
        STAR().run(_guide(), _source(), _receiver())


@pytest.mark.parametrize('size', [4, 40])
def test_a_truncated_output_is_refused(tmp_path, size):
    path = tmp_path / 'star.out'
    path.write_bytes(np.array([1, 2, 3, 1, 0], 'i4').tobytes()
                     + bytes(max(0, size - 20)))
    path.write_bytes(path.read_bytes()[:size])
    with pytest.raises(FileFormatError):
        read_star_output(path)
