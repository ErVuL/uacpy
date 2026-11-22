"""Particle velocity from each engine's own pressure field, against the
analytic Pekeris velocity.

A Pekeris waveguide (100 m of 1500 m/s water over a lossless 1700 m/s,
1.5 g/cm³ half-space, the seabed :func:`uacpy.analytic.pekeris` takes), a
source at 25 m and a 3-sensor vertical array at 5 km, each engine run on the
array's gradient stencil at 100 and 400 Hz, the velocity derived with
:meth:`Field.particle_velocity` on the environment the engine ran on
(``model.projected_environment``). The oracle is the analytic pressure on
the same stencil, derived the same way, so the stencil's own error cancels
and what is left is the engine's: its field error, and what its record
says limits the derivative (its interpolation cell, the error of the
positions it labels, the precision of its stored delays), which the
derivation warns about.

Where the derivation is silent, each velocity component's error is held
to the derivation's own measure, the local velocity scale: RMS over the
sensors of the symmetric dB of ``|v − v_ref|/|v_ref|``, ``|v_ref|`` the
magnitude of the reference velocity vector at the sensor, at most the
engine's own pressure error (against ``|p_ref|``) plus ``TARGET_DB``. The
error is complex, so a phase error between ``v`` and ``p``, the
intensity's concern, does not escape it. A component much weaker than the
vector (``v_z`` here, in near-horizontal propagation) can be further off
relative to its own size; that is not what the target measures. The array
sits at 5 km and at depths clear of the nulls of every component: the
trapped-mode sum the oracle is leaves out the continuous spectrum, which
the full-spectrum engines model and which at 2 km still moves the vertical
velocity more than the pressure (Scooter, 400 Hz: 1.0 dB on ``v_z``
against 0.4 dB on ``p``, both against their own size, measured).

The beam sum (Bellhop, Gaussian or hat beams alike) carries a larger error
into the vertical structure of its field than into its level, with no
bound its record can state: the record marks its depth derivative
unreliable, and every Bellhop derivation warns once that ``v_z`` is. Its
vertical part is held to the derivation's
convergence: the same field differentiated over twice the spacing gives
the same ``v_z``, to ``CONVERGED_DB`` where it is smooth (a hat beam's
piecewise-linear amplitude and a field built from arrivals, ``BROADBAND``,
are expected to move more, with what they measure) and to ``TARGET_DB``
everywhere. The PE's (RAM's) vertical part is held to the target and to
the same convergence. A Collins RAM backend resamples its field in range
with modulus and phase apart, which no bound covers: its range stencil is
flagged off the ranges it wrote, and silent on them.
"""

import functools
import re
import warnings

import numpy as np
import pytest

from uacpy import Receiver, Source
from uacpy.analytic import pekeris
from uacpy.core.exceptions import ExecutableNotFoundError, NumericsWarning
from uacpy.models import RAM, Bellhop, Kraken, RunMode, Scooter
from uacpy.models.oases import OASP
from uacpy.tests.conftest import make_pekeris, recorded_warnings

pytestmark = [pytest.mark.requires_binary, pytest.mark.slow]

#: Water sound speed (m/s); the seabed is the lossless half-space the
#: analytic Pekeris field needs.
C = 1500.0
ENV = make_pekeris(name='velocity-pekeris', sound_speed=1700.0, density=1.5,
                   attenuation=0.0)
SOURCE_DEPTH = 25.0
RANGE = 5000.0
FREQUENCIES = (100.0, 400.0)

#: Sensor depths (m) per frequency, every component more than 13 dB above
#: its local null at 5 km.
SENSOR_DEPTHS = {100.0: (6.4, 37.3, 54.1), 400.0: (30.5, 33.0, 65.7)}

#: Stencil spacings (m) per frequency: lambda/50.
DEPTH_SPACING = {100.0: 0.3, 400.0: 0.075}
RANGE_SPACING = {100.0: 0.3, 400.0: 0.075}

#: A depth spacing well inside the default mode-solver mesh (lambda/20).
FINE_DEPTH_SPACING = {100.0: 0.03, 400.0: 0.01}

#: mpiramS refuses ranges closer than MPIRAMS_RANGE_TOL (0.1 m), more than
#: lambda/50 at 400 Hz; 0.5 m is over the stencil's own limit there
#: (kh = 0.84), so that bin takes 0.2 m.
MPIRAMS_RANGE_SPACING = {100.0: 0.5, 400.0: 0.2}

TARGET_DB = 0.5
NULL_CLEARANCE_DB = 10.0

#: How far (dB, RMS) the velocity of one field may move between spacings h
#: and 2h: the centred formula's own error at 2h, under 0.06 dB here.
CONVERGED_DB = 0.1

PARTS = ('pressure', 'radial', 'vertical')


def _level(values):
    """The level (dB) of each sensor's value, in sensor order."""
    return 20.0 * np.log10(np.abs(np.asarray(values).reshape(-1)))


def _sensors(frequency):
    return Receiver(depths=list(SENSOR_DEPTHS[frequency]), ranges=[RANGE])


def _source(frequency):
    return Source(depths=[SOURCE_DEPTH], frequencies=[frequency])


def _stencil(frequency, *, depth_spacing=None, range_spacing=None):
    return _sensors(frequency).with_gradient_stencil(
        depth_spacing=depth_spacing or DEPTH_SPACING[frequency],
        range_spacing=range_spacing or RANGE_SPACING[frequency])


def _dense_range_grid(frequency):
    """OASP's grid: the sensors' depth stencil over a uniform range axis
    about them, the deck's only range form."""
    step = RANGE_SPACING[frequency]
    sensors = Receiver(depths=list(SENSOR_DEPTHS[frequency]),
                       ranges=list(RANGE + step * np.arange(-3.0, 4.0)))
    return sensors.with_gradient_stencil(
        depth_spacing=DEPTH_SPACING[frequency], range_spacing=None)


def _run(model, frequency, grid, run_mode=RunMode.COHERENT_TL):
    """``(field, environment the engine ran on)`` of one run on ``grid``;
    the engine's own notices are not what these tests read."""
    kwargs = ({'frequencies': np.array([frequency])}
              if run_mode is RunMode.BROADBAND else {})
    source = _source(frequency)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            field = model.run(ENV, source, grid, run_mode, **kwargs)
            env = model.projected_environment(ENV, source, grid, run_mode,
                                              **kwargs)
    except ExecutableNotFoundError as error:
        pytest.skip(str(error))
    return field, env


def _derive(field, env, frequency):
    """The velocity on the sensors and the derivation's NumericsWarnings."""
    with recorded_warnings() as record:
        velocity = field.particle_velocity(env, receiver=_sensors(frequency))
    return velocity, [str(w.message) for w in record
                      if issubclass(w.category, NumericsWarning)]


def _oracle(grid, frequency):
    """The analytic Pekeris velocity on the sensors, from its pressure on
    ``grid`` and the same derivation."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pekeris(ENV, _source(frequency), grid).particle_velocity(
            ENV, receiver=_sensors(frequency))


@functools.lru_cache(maxsize=None)
def _clear_of_nulls(frequency):
    """``{part: mask over the sensors}``: those whose analytic level is
    more than NULL_CLEARANCE_DB above the least level within half a
    wavelength of them in depth (their local null)."""
    step = C / frequency / 50.0
    clear = {part: [] for part in PARTS}
    for depth in SENSOR_DEPTHS[frequency]:
        line = depth + step * np.arange(-25.0, 26.0)
        line = line[line > step]
        grid = Receiver(depths=list(line),
                        ranges=list(RANGE + step * np.arange(-2.0, 3.0)))
        centre = int(np.argmin(np.abs(line - depth)))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            velocity = pekeris(ENV, _source(frequency), grid
                               ).particle_velocity(ENV)
        for part in PARTS:
            level = _level(velocity.parts[part].data[:, 2])
            clear[part].append(level[centre] - level.min()
                               > NULL_CLEARANCE_DB)
    return {part: np.array(mask) for part, mask in clear.items()}


def _symmetric_dB(error):
    """The level error (dB) a relative error can make either way,
    ``max(20·log10(1 + e), −20·log10(1 − e))``, unbounded from 1 on."""
    error = np.asarray(error, dtype=float)
    deficit = np.full(error.shape, np.inf)
    below = error < 1.0
    deficit[below] = -20.0 * np.log10(1.0 - error[below])
    return np.maximum(20.0 * np.log10(1.0 + error), deficit)


def _errors(velocity, oracle):
    """``{part: RMS over the sensors of the symmetric dB of
    |x − x_ref| / scale}``: for a velocity component the scale is the
    magnitude of the reference velocity vector at the sensor,
    ``sqrt(|v_r|² + |v_z|²)``, the target's measure; for the pressure its
    own magnitude. The error is complex, phase included."""
    exact = {part: np.ravel(oracle.parts[part].data) for part in PARTS}
    vector = np.hypot(np.abs(exact['radial']), np.abs(exact['vertical']))
    out = {}
    for part in PARTS:
        read = np.ravel(velocity.parts[part].data)
        scale = np.abs(exact[part]) if part == 'pressure' else vector
        error = _symmetric_dB(np.abs(read - exact[part]) / scale)
        out[part] = float(np.sqrt(np.mean(error ** 2)))
    return out


def _assert_within_target(velocity, oracle, parts):
    """Each of ``parts`` is within the target of the reference velocity
    vector's magnitude, past the engine's own pressure error."""
    errors = _errors(velocity, oracle)
    for part in parts:
        assert errors[part] <= errors['pressure'] + TARGET_DB, (
            f"{part} error: {errors[part]:.3f} dB of |v_ref| against the "
            f"pressure's {errors['pressure']:.3f} dB")


def _assert_level_within_target(velocity, oracle, frequency, parts):
    """Each of ``parts``'s level error against its own size (RMS over the
    sensors clear of its nulls) is within the target past the pressure's:
    the measure for an engine whose complex pressure error is so large
    (Bellhop at 5 km, its phase) that the complex one holds whatever the
    velocity."""
    clear = _clear_of_nulls(frequency)
    error = {}
    for part in PARTS:
        moved = (_level(velocity.parts[part].data)
                 - _level(oracle.parts[part].data))[clear[part]]
        error[part] = float(np.sqrt(np.mean(moved ** 2)))
    for part in parts:
        assert error[part] <= error['pressure'] + TARGET_DB, (
            f"{part} level error: {error[part]:.3f} dB against the "
            f"pressure's {error['pressure']:.3f} dB")


def _assert_converged(field, env, frequency, part, within=CONVERGED_DB):
    """``part`` of ``field``'s velocity moves by at most ``within`` (dB,
    RMS over the sensors clear of its nulls) over twice the depth spacing:
    the sensors' depth stencil cut to every other sample."""
    depths = field.coords['depth']
    step = DEPTH_SPACING[frequency]
    wanted = (np.array(SENSOR_DEPTHS[frequency])[:, None]
              + step * np.array([-2.0, 0.0, 2.0])[None, :]).reshape(-1)
    keep = np.flatnonzero(np.any(np.isclose(
        depths[:, None], wanted[None, :], rtol=0.0, atol=1e-3 * step),
        axis=1))
    assert keep.size == wanted.size
    axis = list(field.coords).index('depth')
    coarse = field.replace(data=np.take(field.data, keep, axis=axis),
                           coords={**field.coords, 'depth': depths[keep]})
    fine, _ = _derive(field, env, frequency)
    wide, _ = _derive(coarse, env, frequency)
    clear = _clear_of_nulls(frequency)[part]
    moved = (_level(fine.parts[part].data)
             - _level(wide.parts[part].data))[clear]
    assert np.sqrt(np.mean(moved ** 2)) <= within, moved


# ── normal modes and wavenumber integration ─────────────────────────────────

_FIELD_ENGINES = [
    pytest.param(lambda: Kraken(verbose=False), id='kraken'),
    pytest.param(lambda: Scooter(verbose=False), id='scooter'),
    pytest.param(lambda: OASP(verbose=False), id='oasp',
                 marks=pytest.mark.requires_oases),
]


@pytest.mark.parametrize('frequency', FREQUENCIES)
@pytest.mark.parametrize('factory', _FIELD_ENGINES)
def test_modal_and_wavenumber_engines_give_the_analytic_velocity_silently(
        factory, frequency):
    model = factory()
    # The default mode-solver mesh, 20 points per wavelength: a lambda/50
    # stencil spans most of a cell, where the chord-slope error stays
    # within the target. OASP takes a uniform range axis, and computes the
    # field at each depth it is given, which its deck writes to 1 µm.
    grid = (_dense_range_grid(frequency) if isinstance(model, OASP)
            else _stencil(frequency))
    field, env = _run(model, frequency, grid)

    velocity, messages = _derive(field, env, frequency)

    assert messages == []
    _assert_within_target(velocity, _oracle(grid, frequency),
                          ('radial', 'vertical'))


@pytest.mark.parametrize('frequency', FREQUENCIES)
@pytest.mark.parametrize('engine', [Kraken, Scooter], ids=['kraken',
                                                           'scooter'])
def test_a_stencil_inside_the_mode_mesh_warns_with_the_n_mesh_that_silences_it(
        engine, frequency):
    # A stencil far finer than the default lambda/20 mesh reads nearly its
    # chord slope (up to about 1.3 dB at the worst place of the sensors in
    # a cell).
    grid = _stencil(frequency, depth_spacing=FINE_DEPTH_SPACING[frequency])
    field, env = _run(engine(verbose=False), frequency, grid)

    _, messages = _derive(field, env, frequency)

    message, = messages
    assert 'interpolated the field between its own samples' in message
    count = int(re.search(r'n_mesh=(\d+)', message).group(1))
    # About 56 points per wavelength over the 100 m of water.
    assert count == int(np.ceil(100.0 * 2.0 * np.pi * frequency / C
                                / (2.0 * (1.0 - 10.0 ** (-TARGET_DB / 20.0)))))

    field, env = _run(engine(verbose=False, n_mesh=count), frequency, grid)
    velocity, messages = _derive(field, env, frequency)

    assert messages == []
    _assert_within_target(velocity, _oracle(grid, frequency),
                          ('radial', 'vertical'))


@pytest.mark.parametrize('engine', [Kraken, Scooter], ids=['kraken',
                                                           'scooter'])
def test_a_band_names_the_n_mesh_to_pass_and_passing_it_silences_the_check(
        engine):
    # The docs' recipe: 150-250 Hz with a lambda/50 stencil at 250 Hz,
    # 0.12 m, on the default mesh, sized at the deck's frequency line
    # (200 Hz, the source's). The stencil is finer than lambda/50 at the
    # lower bins, where the default mesh warns (0.75 dB at 150 Hz). The
    # count named is the one to pass at that line, not the 250 Hz count
    # (937) to be scaled by hand.
    band = np.linspace(150.0, 250.0, 101)
    sensors = Receiver(depths=[40.0, 50.0, 60.0], ranges=[3000.0])
    grid = sensors.with_gradient_stencil(depth_spacing=0.12,
                                         range_spacing=0.12)
    source = Source(depths=25.0, frequencies=200.0)

    def derive(model):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                field = model.run(ENV, source, grid, RunMode.BROADBAND,
                                  frequencies=band)
                env = model.projected_environment(
                    ENV, source, grid, RunMode.BROADBAND, frequencies=band)
        except ExecutableNotFoundError as error:
            pytest.skip(str(error))
        with recorded_warnings() as record:
            field.particle_velocity(env, receiver=sensors)
        return [str(w.message) for w in record
                if issubclass(w.category, NumericsWarning)]

    message, = derive(engine(verbose=False))
    assert 'at 150 Hz' in message
    count = int(re.search(r'needs n_mesh=(\d+)', message).group(1))
    assert count == 750
    assert derive(engine(verbose=False, n_mesh=count)) == []


@pytest.mark.parametrize('frequency', FREQUENCIES)
def test_a_seafloor_sensor_warns_and_the_n_mesh_named_silences_it(frequency):
    # A sensor on the seafloor takes the one-sided formula (the water's,
    # from above), which reads up to twice the chord-slope error of the
    # default lambda/20 mesh (k·H, not k·H/2), and the check says so,
    # naming twice the centred count. Where the mesh puts its nodes here,
    # v_z is 0.18 / 0.15 dB off against |v_ref| at 100 / 400 Hz (0.87 /
    # 0.66 dB against its own size, measured); the bound is the worst over
    # where they fall. Run at that count, the derivation is silent and v_z
    # within 0.003 dB of |v_ref|.
    sensors = Receiver(depths=[SENSOR_DEPTHS[frequency][1], 100.0],
                       ranges=[RANGE])
    grid = sensors.with_gradient_stencil(
        depth_spacing=DEPTH_SPACING[frequency],
        range_spacing=RANGE_SPACING[frequency])
    field, env = _run(Kraken(verbose=False), frequency, grid)

    with recorded_warnings() as record:
        field.particle_velocity(env, receiver=sensors)
    message, = [str(w.message) for w in record
                if issubclass(w.category, NumericsWarning)]
    assert 'one-sided formula' in message
    count = int(re.search(r'n_mesh=(\d+)', message).group(1))
    assert count == int(np.ceil(100.0 * 2.0 * 2.0 * np.pi * frequency / C
                                / (2.0 * (1.0 - 10.0 ** (-TARGET_DB / 20.0)))))

    field, env = _run(Kraken(verbose=False, n_mesh=count), frequency, grid)
    with recorded_warnings() as record:
        velocity = field.particle_velocity(env, receiver=sensors)
    assert not [w for w in record if issubclass(w.category, NumericsWarning)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        exact = pekeris(ENV, _source(frequency), grid).particle_velocity(
            ENV, receiver=sensors)
    on_floor = {part: (np.ravel(velocity.parts[part].data)[1],
                       np.ravel(exact.parts[part].data)[1]) for part in PARTS}
    vector = np.hypot(abs(on_floor['radial'][1]), abs(on_floor['vertical'][1]))
    errors = {part: abs(read - true) / (abs(true) if part == 'pressure'
                                        else vector)
              for part, (read, true) in on_floor.items()}
    assert _symmetric_dB(errors['vertical']) <= (
        _symmetric_dB(errors['pressure']) + TARGET_DB)


# ── beams ───────────────────────────────────────────────────────────────────

_BEAM_CASES = [
    pytest.param(beam_type, run_mode, frequency,
                 id=f"{beam_type}-{run_mode.name.lower()}-{frequency:g}")
    for beam_type in ('G', 'B')
    for run_mode in (RunMode.COHERENT_TL, RunMode.BROADBAND)
    for frequency in FREQUENCIES]

#: The beam cases whose v_z moves by more than CONVERGED_DB between
#: lambda/50 and lambda/25 on one field (measured, RMS): hat beams'
#: piecewise-linear amplitude, and fields built from arrivals.
_ROUGH_BEAMS = {('G', RunMode.COHERENT_TL, 100.0): 0.105,
                ('G', RunMode.BROADBAND, 100.0): 0.165,
                ('G', RunMode.BROADBAND, 400.0): 0.171,
                ('B', RunMode.BROADBAND, 400.0): 0.117}


def _run_bellhop(beam_type, run_mode, frequency):
    """The Fortran build, whose beam sum is deterministic."""
    grid = _stencil(frequency)
    return (*_run(Bellhop(verbose=False, backend='fortran',
                          beam_type=beam_type), frequency, grid, run_mode),
            grid)


@pytest.mark.parametrize('beam_type, run_mode, frequency', _BEAM_CASES)
def test_bellhop_velocity_warns_of_its_vertical_part_its_radial_within_target(
        beam_type, run_mode, frequency):
    # Hat beams ('G') and Gaussian ones ('B') alike carry the beam sum's
    # error in the vertical structure into v_z (2.5 to 4.5 dB against
    # |v_ref|, measured), whatever the stencil spacing: no beam type is a
    # remedy for it, and the record says so in the one warning the
    # derivation gives. The other engines' runs above and below derive
    # with no warning at all, so none of them gives it. Their complex
    # pressure error at 5 km is 4 to 6 dB, and unbounded for hat beams at
    # 100 Hz (a relative error over 1), so the complex measure would hold
    # whatever v_r is there: v_r is also held in level against its own
    # size, past the pressure's level error (margins +0.43 to +0.77 dB,
    # measured).
    field, env, grid = _run_bellhop(beam_type, run_mode, frequency)

    velocity, messages = _derive(field, env, frequency)

    message, = messages
    assert message.startswith('Field.particle_velocity: the velocity along '
                              'depth (v_z) of this field is unreliable')
    assert '2.5–4.5 dB' in message and 'Kraken, Scooter or OASP' in message
    oracle = _oracle(grid, frequency)
    _assert_within_target(velocity, oracle, ('radial',))
    _assert_level_within_target(velocity, oracle, frequency, ('radial',))


@pytest.mark.parametrize('beam_type, run_mode, frequency', [
    pytest.param(*case.values, id=case.id, marks=pytest.mark.xfail(
        strict=True, reason=f"v_z moves {_ROUGH_BEAMS[tuple(case.values)]} "
                            f"dB RMS between lambda/50 and lambda/25"))
    if tuple(case.values) in _ROUGH_BEAMS else case
    for case in _BEAM_CASES])
def test_bellhop_vertical_velocity_does_not_move_with_the_spacing(
        beam_type, run_mode, frequency):
    field, env, _ = _run_bellhop(beam_type, run_mode, frequency)
    _assert_converged(field, env, frequency, 'vertical')


@pytest.mark.parametrize('beam_type, run_mode, frequency', _BEAM_CASES)
def test_bellhop_vertical_velocity_moves_with_the_spacing_within_the_target(
        beam_type, run_mode, frequency):
    # The rough beam cases move by more than CONVERGED_DB (the strict xfail
    # above), but no beam case moves by more than the target: the derivation
    # converges on every field, and v_z's error is the beam sum's.
    field, env, _ = _run_bellhop(beam_type, run_mode, frequency)
    _assert_converged(field, env, frequency, 'vertical', within=TARGET_DB)


def test_a_bellhop_broadband_stencil_under_its_floor_warns():
    # Arrival delays stored in single precision: at 5 km a 1 mm depth and
    # 2 mm range stencil reads a gradient noise over the target. The
    # coherent TL field on the same grid is the binary's own value.
    frequency = 400.0
    grid = _stencil(frequency, depth_spacing=0.001, range_spacing=0.002)
    model = Bellhop(verbose=False, backend='fortran')

    field, env = _run(model, frequency, grid, RunMode.BROADBAND)
    _, messages = _derive(field, env, frequency)

    message, = [m for m in messages if 'unreliable' not in m]
    assert 'single precision' in message
    spacing = float(re.search(r'at least ([0-9.]+) m', message).group(1))
    # eps·R/h, its worst at the centred cells, within the target: about
    # 5 mm at 5 km.
    assert 2.0 ** -24 * RANGE / spacing <= (
        1.0 - 10.0 ** (-TARGET_DB / 20.0))

    field, env = _run(model, frequency, grid)
    unreliable, = _derive(field, env, frequency)[1]
    assert 'unreliable' in unreliable


# ── parabolic equation ──────────────────────────────────────────────────────

@pytest.mark.parametrize('frequency', FREQUENCIES)
def test_mpirams_warns_on_its_depth_grid_and_is_silent_on_the_dz_it_names(
        frequency):
    # mpiramS marches to every range it is given, here with a 0.5 m range
    # stencil (0.2 m at 400 Hz) it lands on exactly, so range carries no
    # error; in depth it interpolates the field between the depths of its
    # dz grid, lambda/15 at 100 Hz.
    grid = _stencil(frequency,
                    range_spacing=MPIRAMS_RANGE_SPACING[frequency])
    field, env = _run(RAM(verbose=False, backend='mpirams'), frequency, grid)
    _, messages = _derive(field, env, frequency)
    model = RAM(verbose=False, backend='mpirams')
    if frequency == 100.0:
        message, = messages
        assert 'RAM(dz=' in message and 'depth_decimation' in message
        dz = float(re.search(r'RAM\(dz=([0-9.]+)', message).group(1))
        model = RAM(verbose=False, backend='mpirams', dz=dz)
        field, env = _run(model, frequency, grid)
    else:
        assert messages == []

    velocity, messages = _derive(field, env, frequency)

    assert messages == []
    _assert_within_target(velocity, _oracle(grid, frequency),
                          ('radial', 'vertical'))
    _assert_converged(field, env, frequency, 'vertical')


@pytest.mark.parametrize('frequency', FREQUENCIES)
def test_ramgeo_flags_a_range_stencil_off_its_written_ranges_naming_mpirams(
        frequency):
    # ramgeo interpolates its complex field in depth, and the dz pinned
    # here meets the linear bound: depth is silent and v_z within the
    # target. In range it writes every dr·ndr (its automatic dr, off the
    # sensors' lattice) and resamples its envelope modulus and phase apart:
    # the sensors are off those ranges and get the one warning, with no
    # figure, which leads with mpiramS. At 100 Hz 5 km is within the default
    # 20000 records (max_output_ranges) of the 0.3 m spacings, so RAM(dr=0.3)
    # on that lattice is offered too; at 400 Hz the 0.075 m spacing needs a
    # ceiling raised to the 66 669 records the remedy names, and is under
    # the 0.1 m mpiramS takes, which the remedy says.
    dz = 0.26 if frequency == 100.0 else 0.066
    grid = _stencil(frequency)
    field, env = _run(RAM(verbose=False, backend='ramgeo', dz=dz), frequency,
                      grid)

    velocity, messages = _derive(field, env, frequency)

    message, = messages
    assert 'resampled the field in a way the derivation cannot bound' in (
        message)
    assert 'no figure is given for the pressure and v_z of 3 of 3 cells' in (
        message)
    assert 'In depth' not in message
    assert "run backend='mpirams'" in message
    if frequency == 100.0:
        assert 'RAM(dr=0.3), or a dr that divides 0.3 m' in message
    else:
        assert 'RAM(dr=0.075, max_output_ranges=66669)' in message
        assert 'with a range spacing of at least 0.1 m' in message
    _assert_within_target(velocity, _oracle(grid, frequency),
                          ('vertical',))
    _assert_converged(field, env, frequency, 'vertical')


#: The remedy followed at 100 Hz: RAM(dr=h) with the sensors at 1500 m, a
#: whole multiple of h = 0.3 m (λ/50). Every receiver range of the run is
#: then a whole number of dr, and the stride divides their common step
#: (ndr 1): the stencil lies on the written ranges. The trapped-mode
#: oracle is off at 1.5 km (it leaves out what still reaches that far), so
#: Kraken's field on the same stencil is the reference.
_ON_LATTICE = dict(frequency=100.0, step=0.3, range=1500.0)


def _on_lattice_run(model, depths, depth_spacing):
    """``model`` run at 100 Hz on ``depths`` at the on-lattice range, and
    the sensors: ``(field, env, sensors)``."""
    sensors = Receiver(depths=list(depths), ranges=[_ON_LATTICE['range']])
    grid = sensors.with_gradient_stencil(
        depth_spacing=depth_spacing, range_spacing=_ON_LATTICE['step'])
    field, env = _run(model, _ON_LATTICE['frequency'], grid)
    return field, env, sensors


def _velocity_on(field, env, sensors):
    with recorded_warnings() as record:
        velocity = field.particle_velocity(env, receiver=sensors)
    return velocity, [str(w.message) for w in record
                      if issubclass(w.category, NumericsWarning)]


def test_ramgeo_on_its_written_ranges_is_silent_and_within_the_target():
    # A range stencil on the ranges ramgeo wrote reads its own samples, so
    # v_r carries no error from the resampling: the derivation is silent,
    # and both components are within the target of Kraken's velocity.
    depths = SENSOR_DEPTHS[100.0]
    ramgeo = RAM(verbose=False, backend='ramgeo', dz=0.26,
                 dr=_ON_LATTICE['step'])
    field, env, sensors = _on_lattice_run(ramgeo, depths, 0.3)
    # Off that lattice the automatic stride would be 5.
    assert int(_ON_LATTICE['range'] / _ON_LATTICE['step'] / 1000.0) == 5
    grid = field.run_settings.engine.grids[0]
    assert (grid.dr, grid.ndr) == (_ON_LATTICE['step'], 1)

    velocity, messages = _velocity_on(field, env, sensors)

    assert messages == []
    reference = _velocity_on(*_on_lattice_run(Kraken(verbose=False), depths,
                                              0.3))[0]
    _assert_within_target(velocity, reference,
                          ('radial', 'vertical'))


@pytest.mark.parametrize('depth', [0.0, 0.3])
def test_ramgeo_sensors_at_and_one_step_below_the_sea_surface_are_silent(
        depth):
    # At the sea surface (a one-sided depth stencil) and one depth step
    # below it (a centred one reaching the surface), on the written ranges,
    # the linear bound of the complex depth interpolation holds at this dz
    # and the derivation is silent; v_z does not move with the depth
    # spacing.
    ramgeo = RAM(verbose=False, backend='ramgeo', dz=0.26,
                 dr=_ON_LATTICE['step'])
    vertical = []
    for spacing in (0.3, 0.15):
        field, env, sensors = _on_lattice_run(ramgeo, [depth], spacing)
        velocity, messages = _velocity_on(field, env, sensors)
        if spacing == 0.3:
            assert messages == []
        vertical.append(float(_level(velocity.vertical.data)[0]))
    assert abs(vertical[0] - vertical[1]) <= CONVERGED_DB
