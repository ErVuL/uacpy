"""``EngineSettings._derivative_limits``: what each engine's run record says
limits a finite-difference derivative of the pressure field on the grid
that engine ran, beyond the stencil's own error — the cells it interpolated
the field across at each frequency of the field (Kraken and Scooter in
depth, the RAM backends in depth and the Collins ones in range), the error
of the positions mpiramS labels its samples with, and the single precision
of the Bellhop arrival delays a BROADBAND field is synthesised from —
and how :meth:`Field.particle_velocity` holds each of them to its 0.5 dB
target, one warning per limit with the knob value that meets it.
Hand-built records, no binaries.
"""

import dataclasses
import re

import numpy as np
import pytest

from uacpy import Receiver, Source
from uacpy.analytic import free_field
from uacpy.core.environment import SeabedColumn, SedimentLayer
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.run_settings import (
    EngineSettings, RunMode, RunSettings, _DerivativeLimits,
)
from uacpy.io.oalib_writer import at_mesh_count
from uacpy.models.bellhop._settings import BellhopSettings
from uacpy.models.kraken._settings import (
    KrakenLaunch, KrakenSettings,
)
from uacpy.models.ram._mpirams import MPIRAMS_RANGE_TOL
from uacpy.models.ram._settings import (
    RamGrid, RamSettings,
)
from uacpy.models.scooter._settings import ScooterSettings
from uacpy.tests.conftest import (
    make_halfspace, make_pekeris, recorded_warnings,
)

#: The depths and ranges (m) of the field the derivative is taken from;
#: only mpiramS reads them (its ranges).
DEPTHS = np.linspace(10.0, 90.0, 9)
RANGES = np.linspace(1000.0, 5000.0, 5)

#: The frequency (Hz) of the narrowband records below.
F0 = np.array([150.0])


def _layered_env(shear_speed=0.0):
    """100 m of 1500 m/s water over a 20 m, 1700 m/s layer (shear
    ``shear_speed``) and a 1 m, 1800 m/s one, over a half-space."""
    return make_pekeris(bottom=SeabedColumn(
        layers=[SedimentLayer(thickness=20.0, sound_speed=1700.0,
                              density=1.8, attenuation=0.2,
                              shear_speed=shear_speed,
                              shear_attenuation=0.5 if shear_speed else 0.0),
                SedimentLayer(thickness=1.0, sound_speed=1800.0,
                              density=1.9, attenuation=0.2)],
        halfspace=make_halfspace(2000.0)))


def _kraken_launch(**overrides):
    fields = dict(deck_frequency=150.0, marched_frequencies=None,
                  tabulation_depths=np.linspace(0.0, 100.0, 11),
                  profile_ranges=None, c_low=0.0, c_high=(1785.0,),
                  rmax=5000.0, n_mesh=0, field_option='RA C')
    fields.update(overrides)
    return KrakenLaunch(**fields)


def _kraken(*launches, **overrides):
    fields = dict(backend='kraken', backend_origin='test', interp_ssp='linear',
                  route='field', c_low_origin='test', c_high_origin='test',
                  rmax_origin='test', mode_points_per_meter=1.5,
                  mode_coupling='none', n_modes=None, evaluated_depths=None,
                  receiver_keep=None,
                  launches=launches or (_kraken_launch(),))
    fields.update(overrides)
    return KrakenSettings(**fields)


def _scooter(**overrides):
    fields = dict(c_low=1350.0, c_low_origin='test', c_high=1e9,
                  c_high_origin='test', rmax=10000.0, rmax_factor=2.0,
                  rmax_factor_origin='test', n_mesh=0, interp_ssp='linear',
                  mesh_reference_frequency=150.0, deck_max_frequency=150.0,
                  n_wavenumbers=4000, taper=0.0, peak_memory_bytes=1000)
    fields.update(overrides)
    return ScooterSettings(**fields)


def _ram_grid(**overrides):
    fields = dict(frequency=100.0, dr=5.0, dz=0.25, zmax=300.0,
                  n_depth_points=1200)
    fields.update(overrides)
    return RamGrid(**fields)


def _ram(backend, *grids, depth_decimation=1, receiver_ranges=RANGES,
         max_output_ranges=20000):
    return RamSettings(
        backend=backend, backend_origin='test', c0=1500.0, c0_origin='test',
        fc=None, q_factor=None, record_duration=None, bandwidth=None, df=None,
        marched_frequencies=np.array([g.frequency for g in grids]),
        requested_frequencies=None, zmax_frequency=100.0,
        stability_range=None, grids=grids,
        receiver_ranges=np.asarray(receiver_ranges, dtype=float),
        knobs={'depth_decimation': depth_decimation,
               'max_output_ranges': max_output_ranges})


def _bellhop(run_type):
    return BellhopSettings(
        backend='fortran', executable=None, run_type=run_type, fc=100.0,
        fc_origin='the source frequency', beam_type='hat', n_beams=0, launch_angles_deg=(-80.0, 80.0),
        ray_step=2.0, ray_step_origin='test', z_box=120.0,
        z_box_origin='test', r_box=6000.0, r_box_origin='test',
        interp_ssp='linear', interp_bathymetry=None, interp_altimetry=None,
        beam_width_type=None, beam_curvature=None, eps_multiplier=None,
        r_loop=None, n_image=None, ib_win=None, deck_ranges=None,
        range_trim=None, band_origin=None, pulse_samples=None, bounce=None,
        bounce_origin=None, bounce_c_low=None, bounce_c_high=None,
        bounce_rmax=None)


def _depth_cells(limits):
    """``{(lower, upper): cells}`` of the depth intervals of ``limits``, the
    cells a list with one entry per frequency, every interval named for
    ``n_mesh``."""
    assert {knob for axis, *_bounds, knob in limits.interpolation} == {
        'n_mesh'}
    assert {axis for axis, *_rest in limits.interpolation} == {'depth'}
    return {(lower, upper): list(cells)
            for _axis, lower, upper, cells, _knob in limits.interpolation}


# ── Kraken ──────────────────────────────────────────────────────────────────

def test_kraken_default_mesh_reports_a_twenty_points_per_wavelength_cell():
    # 150 Hz in 1500 m/s water: lambda = 10 m, and AT's automatic count
    # max(int(20 * 100 * 150 / 1500), 10) = 200 puts the cell at lambda/20.
    limits = _kraken()._derivative_limits(make_pekeris(), DEPTHS, RANGES, F0)
    assert isinstance(limits, _DerivativeLimits)
    assert limits.interpolation == (('depth', 0.0, 100.0, (0.5,), 'n_mesh'),)
    assert dict(limits.position_error) == {}
    assert limits.delay_precision is None

    # INT rounds the count down, so the cell is never finer than lambda/20:
    # 160 Hz asks for 213.3 points and gets 213.
    coarse = _kraken(_kraken_launch(deck_frequency=160.0))
    (_axis, _lo, _hi, (cell,), _knob), = coarse._derivative_limits(
        make_pekeris(), DEPTHS, RANGES, [160.0]).interpolation
    assert cell == pytest.approx(100.0 / 213)
    assert cell > 1500.0 / 160.0 / 20.0

    # One interval per medium, each at its own wavelength: the 20 m layer at
    # its compressional speed (int(35.3) = 35 points), the 1 m one at AT's
    # 10-point floor.
    cells = _depth_cells(_kraken()._derivative_limits(
        _layered_env(), DEPTHS, RANGES, F0))
    assert cells == {(0.0, 100.0): [0.5],
                     (100.0, 120.0): [pytest.approx(20.0 / 35)],
                     (120.0, 121.0): [pytest.approx(0.1)]}

    # An elastic layer is meshed at its shear wavelength:
    # int(20 * 20 * 150 / 400) = 150 points.
    cells = _depth_cells(_kraken()._derivative_limits(
        _layered_env(shear_speed=400.0), DEPTHS, RANGES, F0))
    assert cells[(100.0, 120.0)] == [pytest.approx(20.0 / 150)]


def test_the_automatic_count_is_the_one_at_computes():
    # AT divides the thickness by deltaz = c / freq0 / 20 in double
    # precision: 100 m at 2000 m/s and 150 Hz is 149.99999999999997 deltaz,
    # 149 points, where 20 * 100 * 150 / 2000 would be exactly 150.
    assert 20.0 * 100.0 * 150.0 / 2000.0 == 150.0
    assert at_mesh_count(100.0, 2000.0, 150.0) == 149
    env = make_pekeris(bottom=SeabedColumn(
        layers=[SedimentLayer(thickness=100.0, sound_speed=2000.0,
                              density=1.9, attenuation=0.2)],
        halfspace=make_halfspace(2200.0)))
    for settings in (_kraken(), _scooter()):
        cells = _depth_cells(settings._derivative_limits(
            env, DEPTHS, RANGES, F0))
        assert cells[(100.0, 200.0)] == [100.0 / 149]


def test_kraken_band_deck_meshes_each_bin_from_its_deck_frequency():
    # A 150 Hz source run over a 30-100 Hz band: the deck is sized at
    # 150 Hz (200 points over the water) and kraken.f90:75 solves bin f on
    # INT(200 * f / 150) points, 133 at 100 Hz and 40 at 30 Hz.
    band = _kraken(_kraken_launch(
        marched_frequencies=np.linspace(30.0, 100.0, 8)), route='band')
    cells = _depth_cells(band._derivative_limits(
        make_pekeris(), DEPTHS, RANGES, [30.0, 100.0]))
    assert cells == {(0.0, 100.0): [2.5, pytest.approx(100.0 / 133)]}

    # A pinned count is scaled the same way; a medium scaled to no point at
    # all has an infinite cell (1 m layer: 10 points at 150 Hz, none at
    # 10 Hz).
    pinned = _kraken(_kraken_launch(
        marched_frequencies=np.array([10.0, 75.0, 150.0]), n_mesh=300),
        route='band')
    cells = _depth_cells(pinned._derivative_limits(
        make_pekeris(), DEPTHS, RANGES, [75.0, 150.0]))
    assert cells == {(0.0, 100.0): [pytest.approx(100.0 / 150),
                                    pytest.approx(100.0 / 300)]}
    auto = _kraken(_kraken_launch(
        marched_frequencies=np.array([10.0, 150.0])), route='band')
    cells = _depth_cells(auto._derivative_limits(
        _layered_env(), DEPTHS, RANGES, [10.0, 150.0]))
    assert cells[(120.0, 121.0)] == [np.inf, pytest.approx(0.1)]


def test_kraken_reports_each_bin_on_the_launch_that_solved_it():
    # A range-dependent band is solved one bin per launch, each sized at its
    # own frequency: 266, 133 and 200 points.
    by_bin = _kraken(*(_kraken_launch(deck_frequency=f)
                       for f in (200.0, 100.0, 150.0)),
                     route='band_by_frequency')
    cells = _depth_cells(by_bin._derivative_limits(
        make_pekeris(), DEPTHS, RANGES, [100.0, 150.0, 200.0]))
    assert cells == {(0.0, 100.0): pytest.approx(
        [100.0 / 133, 0.5, 100.0 / 266])}

    # Pinned counts, one for every medium or one per medium, each launch
    # its own.
    pinned = _kraken(_kraken_launch(n_mesh=400),
                     _kraken_launch(deck_frequency=300.0,
                                    n_mesh=(250, 80, 20)),
                     route='band_by_frequency')
    cells = _depth_cells(pinned._derivative_limits(
        _layered_env(), DEPTHS, RANGES, [150.0, 300.0]))
    assert cells == {(0.0, 100.0): pytest.approx([0.25, 0.4]),
                     (100.0, 120.0): pytest.approx([0.05, 0.25]),
                     (120.0, 121.0): pytest.approx([1.0 / 400, 0.05])}

    # A frequency no launch solved is not this run's field.
    with pytest.raises(ConfigurationError) as excinfo:
        by_bin._derivative_limits(make_pekeris(), DEPTHS, RANGES, [175.0])
    assert excinfo.value.code == 'velocity.frequency_mismatch'
    assert excinfo.value.parameter == 'frequencies'


def test_kraken_reports_one_interval_per_medium_of_each_profile():
    # A multi-profile deck over a sloping seafloor: each profile's water
    # column and the half-space pad that brings it onto the common bottom
    # (150.1 m) are separate media, each meshed on its own.
    env = make_pekeris(bathymetry=[(0.0, 100.0), (5000.0, 150.0)])
    three = _kraken_launch(profile_ranges=np.array([0.0, 2500.0, 5000.0]),
                           c_high=(1785.0,) * 3)
    cells = _depth_cells(_kraken(three, mode_coupling='adiabatic')
                         ._derivative_limits(env, DEPTHS, RANGES, F0))
    assert sorted(cells) == [(0.0, 100.0), (0.0, 125.0), (0.0, 150.0),
                             (100.0, 150.1), (125.0, 150.1), (150.0, 150.1)]
    # Water at 150 Hz: 2 points per metre in every profile.
    for upper in (100.0, 125.0, 150.0):
        assert cells[(0.0, upper)] == [pytest.approx(0.5)]
    pad = {lower: cell for (lower, _upper), (cell,) in cells.items()
           if lower > 0.0}
    assert pad == pytest.approx({100.0: 50.1 / 88, 125.0: 25.1 / 44,
                                 150.0: 0.01})

    # Bins segmented apart: a profile only the 150 Hz deck holds has no
    # cell (0) at 300 Hz.
    two = _kraken_launch(deck_frequency=300.0,
                         profile_ranges=np.array([0.0, 5000.0]),
                         c_high=(1785.0,) * 2)
    cells = _depth_cells(_kraken(three, two, mode_coupling='adiabatic',
                                 route='band_by_frequency')
                         ._derivative_limits(env, DEPTHS, RANGES,
                                             [150.0, 300.0]))
    assert cells[(0.0, 100.0)] == pytest.approx([0.5, 0.25])
    assert cells[(0.0, 125.0)] == pytest.approx([0.5, 0.0])
    assert cells[(125.0, 150.1)] == pytest.approx([25.1 / 44, 0.0])


def test_kraken_refuses_an_environment_its_mesh_counts_do_not_match():
    # One count per medium recorded for three media; an environment with
    # one medium is not the one the run used.
    settings = _kraken(_kraken_launch(n_mesh=(250, 80, 20)))
    with pytest.raises(ConfigurationError) as excinfo:
        settings._derivative_limits(make_pekeris(), DEPTHS, RANGES, F0)
    assert excinfo.value.code == 'velocity.environment_mismatch'
    assert excinfo.value.parameter == 'env'
    assert 'gives the deck 1 medium;' in str(excinfo.value)


# ── Scooter ─────────────────────────────────────────────────────────────────

def test_scooter_limits_follow_its_n_mesh():
    def cells(env=None, frequencies=F0, **overrides):
        limits = _scooter(**overrides)._derivative_limits(
            env if env is not None else make_pekeris(), DEPTHS, RANGES,
            frequencies)
        assert dict(limits.position_error) == {}
        assert limits.delay_precision is None
        return _depth_cells(limits)

    # Unset: AT's 20 points per wavelength at the deck's reference
    # frequency, 200 points over the 100 m of water at 150 Hz.
    assert cells() == {(0.0, 100.0): [0.5]}
    assert cells(frequencies=[300.0], mesh_reference_frequency=300.0,
                 deck_max_frequency=300.0) == {(0.0, 100.0): [0.25]}
    # Pinned, one count for every medium or one per medium.
    assert cells(n_mesh=400) == {(0.0, 100.0): [0.25]}
    assert cells(_layered_env(), n_mesh=(300, 200, 0)) == {
        (0.0, 100.0): [pytest.approx(100.0 / 300)],
        (100.0, 120.0): [pytest.approx(0.1)],
        (120.0, 121.0): [pytest.approx(0.01)]}
    # scooter.f90 never meshes a medium on fewer than 100 points: a pinned
    # 50, or AT's 66 at 50 Hz, runs on 100.
    assert cells(n_mesh=50) == {(0.0, 100.0): [1.0]}
    assert cells(frequencies=[50.0], mesh_reference_frequency=50.0) == {
        (0.0, 100.0): [1.0]}
    # A swept frequency scales the count from the reference one,
    # INT(f / 150 * 200), with the same floor: 40 -> 100, 100, 200, 400.
    assert cells(frequencies=[30.0, 75.0, 150.0, 300.0],
                 deck_max_frequency=300.0) == {
        (0.0, 100.0): [1.0, 1.0, 0.5, 0.25]}
    # The deck reaches no frequency above its last one.
    with pytest.raises(ConfigurationError) as excinfo:
        _scooter(deck_max_frequency=300.0)._derivative_limits(
            make_pekeris(), DEPTHS, RANGES, [150.0, 301.0])
    assert excinfo.value.code == 'velocity.frequency_mismatch'
    assert excinfo.value.parameter == 'frequencies'

    # One count per medium of another deck: not the environment it ran on.
    with pytest.raises(ConfigurationError) as excinfo:
        _scooter(n_mesh=(300, 200, 0))._derivative_limits(
            make_pekeris(), DEPTHS, RANGES, F0)
    assert excinfo.value.code == 'velocity.environment_mismatch'
    assert excinfo.value.parameter == 'env'
    assert 'gives the deck 1 medium;' in str(excinfo.value)


# ── RAM ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('backend', ['ramgeo', 'rams', 'ramsurf'])
def test_ram_collins_reports_its_depth_cell_and_its_written_range_lattice(
        backend):
    settings = _ram(backend, _ram_grid(ndr=3), depth_decimation=2)
    limits = settings._derivative_limits(make_pekeris(), DEPTHS, RANGES,
                                         [100.0])
    # The depth cell is set by the decimation once it is above 1, and the
    # complex field is interpolated across it. In range the binary writes
    # every dr × ndr and the envelope is resampled modulus and phase apart,
    # which no bound covers: the range axis is the lattice of that step.
    assert limits.interpolation == (
        ('depth', 0.0, 300.0, (0.5,), 'depth_decimation'),)
    (steps, how), = limits.resampled.values()
    assert list(limits.resampled) == ['range']
    assert steps == (15.0,)
    assert f'{backend} writes the field every dr × ndr' in how
    assert 'modulus and the phase interpolated apart' in how
    assert dict(limits.position_error) == {}
    assert limits.delay_precision is None
    one = _ram(backend, _ram_grid(ndr=1))._derivative_limits(
        make_pekeris(), DEPTHS, RANGES, [100.0])
    assert one.interpolation == (('depth', 0.0, 300.0, (0.25,), 'dz'),)
    assert one.resampled['range'][0] == (5.0,)

    # A band marches one launch per bin, each bin on its own grid.
    band = _ram(backend, _ram_grid(ndr=4),
                _ram_grid(frequency=50.0, dz=0.4, zmax=400.0, ndr=3))
    limits = band._derivative_limits(make_pekeris(), DEPTHS, RANGES,
                                     [50.0, 100.0])
    assert limits.interpolation == (
        ('depth', 0.0, 400.0, (0.4, 0.25), 'dz'),)
    assert limits.resampled['range'][0] == (15.0, 20.0)
    with pytest.raises(ConfigurationError) as excinfo:
        band._derivative_limits(make_pekeris(), DEPTHS, RANGES, [75.0])
    assert excinfo.value.code == 'velocity.frequency_mismatch'
    assert excinfo.value.parameter == 'frequencies'


def test_mpirams_position_error_vanishes_on_the_march_grid():
    settings = _ram('mpirams', _ram_grid(dr=2.5), depth_decimation=3)
    sweep = [90.0, 100.0, 110.0]

    def shortfall(ranges, record=settings):
        # A run on these receiver ranges, its field holding them all.
        record = dataclasses.replace(record,
                                     receiver_ranges=np.asarray(ranges))
        limits = record._derivative_limits(make_pekeris(), DEPTHS,
                                           np.asarray(ranges), sweep)
        (delta, cause), = limits.position_error.values()
        assert set(limits.position_error) == {'range'}
        assert cause == 'range spacing'
        return delta

    # One grid marches the whole sweep, interpolated in depth only, between
    # the depths it keeps.
    limits = settings._derivative_limits(make_pekeris(), DEPTHS, RANGES,
                                         sweep)
    assert limits.interpolation == (
        ('depth', 0.0, 300.0, (0.75,) * 3, 'depth_decimation'),)
    assert limits.delay_precision is None

    # Ranges on the dr steps, and ranges the march lands on by shortening
    # its last step (ram.f90:187-188): none is short of its label.
    assert shortfall([0.0, 1000.0, 1002.5, 5000.0]) == 0.0
    assert shortfall([1000.0, 1001.05]) == 0.0
    assert shortfall([999.5, 1000.0, 1000.5]) == 0.0
    # A remainder under MPIRAMS_RANGE_TOL past a whole step stops the march
    # that far short (ram.f90:169); the next range is marched from there.
    assert shortfall([1002.55]) == pytest.approx(0.05)
    assert shortfall([1002.55, 1005.0]) == pytest.approx(0.05)
    assert shortfall([1001.0, 1003.55]) == pytest.approx(0.05)
    # The threshold from both sides, and a range a hair past a step.
    assert shortfall([1000.0999]) == pytest.approx(0.0999)
    assert shortfall([1000.0999]) < MPIRAMS_RANGE_TOL
    assert shortfall([1000.1]) == 0.0
    assert 0.0 < shortfall([1000.0 + 1e-9]) < 1e-8
    # A remainder of exactly MPIRAMS_RANGE_TOL in decimal falls on the side
    # the binary's step-by-step sums put it: 0.3 m steps reach 9.9 m a hair
    # past it, 0.1 m short of the 10 m receiver, as the binary records
    # (0.09999999999999787 m, its rout). Whole quotients would say 0.
    tie = _ram('mpirams', _ram_grid(dr=0.3))
    assert shortfall(np.arange(10.0, 210.0, 10.0), tie) == 0.09999999999999787
    assert shortfall(np.arange(10.0, 110.0, 10.0),
                     _ram('mpirams', _ram_grid(dr=0.15))) == (
        0.09999999999998721)
    # A step under the tolerance is never shortened: the march stops at the
    # first remainder under it (0.25, 0.17, 0.09).
    fine = _ram('mpirams', _ram_grid(dr=0.08))
    assert shortfall([0.25], fine) == pytest.approx(0.09)


def test_a_field_cut_in_range_reads_the_shortfalls_of_its_run():
    # The run marched 1001.0 then 1003.55 m with 2.5 m steps: from 1001.0
    # its full step reaches 1003.5, 0.05 m short of the second range, under
    # MPIRAMS_RANGE_TOL. A march replayed from 0 to 1003.55 alone would land
    # on it (1002.5, then one shortened step).
    run = _ram('mpirams', _ram_grid(dr=2.5),
               receiver_ranges=[1001.0, 1003.55])

    def shortfall(ranges):
        limits = run._derivative_limits(make_pekeris(), DEPTHS,
                                        np.asarray(ranges), [100.0])
        return limits.position_error['range'][0]

    assert shortfall([1001.0, 1003.55]) == pytest.approx(0.05)
    assert shortfall([1003.55]) == pytest.approx(0.05)
    assert shortfall([1001.0]) == 0.0
    # A range the run never marched to takes the bound.
    assert shortfall([1001.0, 1002.0]) == MPIRAMS_RANGE_TOL


# ── Bellhop ─────────────────────────────────────────────────────────────────

def test_bellhop_broadband_reports_single_precision_delays_and_coherent_tl_does_not():
    # BROADBAND and TIME_SERIES are synthesised from an arrivals ('A') deck,
    # whose delays the binary stores in single precision.
    limits = _bellhop('A')._derivative_limits(make_pekeris(), DEPTHS, RANGES,
                                              [90.0, 100.0])
    assert limits.delay_precision == 2.0 ** -24
    assert limits.delay_precision == np.finfo(np.float32).eps / 2
    assert limits.interpolation == ()
    assert dict(limits.position_error) == {}

    for run_type in ('C', 'I', 'S'):
        limits = _bellhop(run_type)._derivative_limits(
            make_pekeris(), DEPTHS, RANGES, [100.0])
        assert limits.delay_precision is None
        assert limits.interpolation == () and not limits.resampled


def test_every_bellhop_record_marks_its_depth_derivative_unreliable():
    # The beams interpolate the field across the ray fan, so the field's
    # structure across the rays, mostly depth here, is an interpolant's:
    # whatever the run type, v_z is unreliable, and v_r, along the rays,
    # is not marked.
    for run_type in ('A', 'C'):
        limits = _bellhop(run_type)._derivative_limits(
            make_pekeris(), DEPTHS, RANGES, [100.0])
        assert set(limits.unreliable) == {'depth'}
        assert 'ray fan' in limits.unreliable['depth']
    for record, frequency in ((_kraken(), F0), (_scooter(), F0),
                              (_ram('mpirams', _ram_grid(dr=2.5, dz=0.01)),
                               [100.0])):
        limits = record._derivative_limits(make_pekeris(), DEPTHS, RANGES,
                                           frequency)
        assert limits is None or not limits.unreliable


@pytest.mark.parametrize('run_type', ['C', 'A'])
def test_a_bellhop_field_warns_once_that_its_vertical_velocity_is_unreliable(
        run_type):
    # A lambda/50 stencil at 150 Hz and 2 km, well clear of the BROADBAND
    # precision floor: the only finding is the beams' depth structure.
    sensors = Receiver(depths=[30.0, 50.0], ranges=[2000.0])
    field = _run_field(sensors, F0, _bellhop(run_type),
                       depth_spacing=0.2, range_spacing=0.2)

    message, = _numerics(field, make_pekeris(), sensors)

    assert message.startswith('Field.particle_velocity: the velocity along '
                              'depth (v_z) of this field is unreliable')
    assert 'ray fan' in message
    assert '2.5–4.5 dB' in message and 'local velocity scale' in message
    assert 'v_r' in message and 'within the target' in message
    assert 'Kraken, Scooter or OASP' in message
    # The other engines' records name no such limit.
    for record in (_kraken(), _scooter()):
        assert not [m for m in _numerics(_with_engine(field, record),
                                         make_pekeris(), sensors)
                    if 'unreliable' in m]


# ── the base and the engines without limits ─────────────────────────────────

def test_the_base_record_and_engines_without_limits_return_none():
    assert EngineSettings()._derivative_limits(
        make_pekeris(), DEPTHS, RANGES, F0) is None

    from uacpy.models._registry import ENGINES
    for entry in ENGINES.values():
        entry.load()
    found, todo = [], [EngineSettings]
    while todo:
        for sub in todo.pop().__subclasses__():
            found.append(sub)
            todo.append(sub)
    overriding = {cls.__name__ for cls in found
                  if cls._derivative_limits
                  is not EngineSettings._derivative_limits}
    assert overriding == {'BellhopSettings', 'KrakenSettings',
                          'RamSettings', 'ScooterSettings'}
    # OASES's programs, SPARC and BOUNCE inherit the base.
    assert {cls.__name__ for cls in found} - overriding >= {
        'OASPSettings', 'OASTSettings', 'SparcSettings', 'BounceSettings'}


def test_the_limits_record_is_frozen_and_holds_plain_numbers():
    limits = _DerivativeLimits(
        interpolation=[('depth', 0, 100, [np.float64(2.5), 0.75], 'n_mesh')],
        resampled={'range': ([np.float64(5.0)], 'resampled apart')},
        position_error={'range': (np.float64(0.05), 'range spacing')},
        delay_precision=2.0 ** -24,
        unreliable={'depth': 'the beams interpolate across the ray fan'})
    assert dict(limits.unreliable) == {
        'depth': 'the beams interpolate across the ray fan'}
    assert limits.interpolation == (
        ('depth', 0.0, 100.0, (2.5, 0.75), 'n_mesh'),)
    assert type(limits.interpolation[0][3][0]) is float
    assert dict(limits.resampled) == {'range': ((5.0,), 'resampled apart')}
    assert type(limits.resampled['range'][0][0]) is float
    assert dict(limits.position_error) == {'range': (0.05, 'range spacing')}
    assert repr(limits) == (
        '_DerivativeLimits(depth 0-100 m: cell 0.75–2.5 m (n_mesh), range '
        'resampled off multiples of 5 m, range position error 0.05 m (range '
        'spacing), delay precision 5.96e-08, depth derivative unreliable)')
    with pytest.raises(dataclasses.FrozenInstanceError, match='interpolation'):
        limits.interpolation = ()
    with pytest.raises(TypeError, match='does not support item assignment'):
        limits.position_error['depth'] = (0.1, 'dz')
    assert limits == _DerivativeLimits(
        interpolation=(('depth', 0.0, 100.0, (2.5, 0.75), 'n_mesh'),),
        resampled={'range': ((5.0,), 'resampled apart')},
        position_error={'range': (0.05, 'range spacing')},
        delay_precision=2.0 ** -24,
        unreliable={'depth': 'the beams interpolate across the ray fan'})


# ── the derivation's engine checks ──────────────────────────────────────────
#
# Field.particle_velocity reads these limits off the record the field
# carries (field.run_settings.engine) and holds each to the 0.5 dB target:
# the engine's interpolation cell, the error of the positions it labels, and
# the precision of the delays it synthesised the field from. Analytic fields
# here, each given a hand-built record.

#: Sound speed (m/s) of the water of make_pekeris(), which the fields below
#: are computed in.
C = 1500.0

#: The largest error against the local velocity scale the 0.5 dB target
#: allows either way: -20·log10(1 - e) = 0.5 dB.
TARGET_ERROR = 1.0 - 10.0 ** (-0.5 / 20.0)


def _level_error(error):
    """The level error (dB) an error against the local velocity scale can
    make either way."""
    return max(20.0 * np.log10(1.0 + error), -20.0 * np.log10(1.0 - error))


def _run_field(sensors, frequencies, engine, *, depth_spacing,
               range_spacing, source_depth=40.0):
    """A free-field pressure on ``sensors``' gradient stencil, carrying a run
    record whose engine part is ``engine``."""
    grid = sensors.with_gradient_stencil(depth_spacing=depth_spacing,
                                         range_spacing=range_spacing)
    field = free_field(Source(depths=[source_depth],
                              frequencies=list(frequencies)),
                       grid, sound_speed=C)
    return _with_engine(field, engine)


def _with_engine(field, engine):
    settings = RunSettings(
        model='Test', run_mode=RunMode.COHERENT_TL,
        frequencies=np.asarray(field.frequencies, dtype=float),
        source_depths=np.asarray(field.source_depths, dtype=float),
        engine=engine)
    return field.replace(run_settings=settings)


def _numerics(field, env, receiver=None):
    with recorded_warnings() as record:
        field.particle_velocity(env, receiver=receiver)
    return [str(w.message) for w in record
            if issubclass(w.category, NumericsWarning)]


def _stated(pattern, message):
    return float(re.search(pattern, message).group(1))


def test_kraken_derivation_warns_naming_n_mesh_and_the_count_that_meets_half_a_dB():
    # 150 Hz in 1500 m/s water: lambda = 10 m, and the default mesh (AT's
    # 200 points over the 100 m of water) a 0.5 m cell. A lambda/200 depth
    # stencil reads nearly the chord slope of the cell it sits in, whose
    # error at the worst node position is (k/2)(H - 2h) for the centred
    # formula: 0.126, 1.17 dB.
    sensors = Receiver(depths=[30.0, 50.0], ranges=[1000.0])
    field = _run_field(sensors, [150.0], _kraken(), depth_spacing=0.05,
                       range_spacing=0.2)
    k = 2.0 * np.pi * 150.0 / C

    messages = _numerics(field, make_pekeris(), sensors)

    assert len(messages) == 1, messages
    message = messages[0]
    assert 'n_mesh' in message and '2 of 2 cells' in message
    assert _stated(r'reaches ([0-9.]+) dB', message) == pytest.approx(
        _level_error(k / 2.0 * (0.5 - 2.0 * 0.05)), abs=0.01)
    # The count it names meets the target for these centred stencils,
    # (k/2)·(100/N) within it, and is the least that does: about 56 points
    # per wavelength, 562 over the 100 m of water.
    count = int(_stated(r'n_mesh=(\d+)', message))
    assert k / 2.0 * 100.0 / count <= TARGET_ERROR
    assert k / 2.0 * 100.0 / (count - 1) > TARGET_ERROR
    assert count == 562

    # Run at that count, the same stencil is silent.
    meshed = _with_engine(field, _kraken(_kraken_launch(n_mesh=count)))
    assert _numerics(meshed, make_pekeris(), sensors) == []


def test_the_chord_slope_error_falls_as_the_stencil_spans_more_of_a_cell():
    # The engine's field between its nodes is their linear interpolant; the
    # stencil differentiates that, so its error is the stencil applied to
    # the interpolation error, at the worst position of the nodes. On the
    # default lambda/20 mesh a lambda/50 stencil spans 4/5 of a cell and
    # stays under the target, (pi/20)(1 - 4/5) = 0.031 (0.28 dB); a
    # lambda/1000 one reads nearly the whole chord-slope error, kH/2.
    k = 2.0 * np.pi * 150.0 / C
    sensors = Receiver(depths=[50.0], ranges=[1000.0])
    silent = _run_field(sensors, [150.0], _kraken(), depth_spacing=0.2,
                        range_spacing=0.2)
    assert _numerics(silent, make_pekeris(), sensors) == []

    def worst_direct(h, cell=0.5):
        # exp(ikz) interpolated linearly between nodes `cell` apart, at 400
        # node positions, read by the centred difference at z = 0.
        worst = 0.0
        for phase in np.linspace(0.0, cell, 400, endpoint=False):
            def chord(z):
                left = np.floor((z - phase) / cell) * cell + phase
                t = (z - left) / cell
                return ((1.0 - t) * np.exp(1j * k * left)
                        + t * np.exp(1j * k * (left + cell)))
            read = (chord(h) - chord(-h)) / (2.0 * h)
            worst = max(worst, abs(read / (1j * k) - 1.0))
        return worst

    for h in (0.05, 0.01):
        field = _run_field(sensors, [150.0], _kraken(), depth_spacing=h,
                           range_spacing=0.2)
        message, = _numerics(field, make_pekeris(), sensors)
        stated = _stated(r'reaches ([0-9.]+) dB', message)
        assert stated == pytest.approx(
            _level_error(k / 2.0 * (0.5 - 2.0 * h)), abs=0.01)
        # The bound holds, and is tight, against the interpolated wave.
        direct = _level_error(worst_direct(h))
        assert direct <= stated + 0.01
        assert direct >= stated - 0.1


def test_a_boundary_cell_needs_twice_the_mesh_and_its_count_silences_it():
    # A cell on the sea surface or the seafloor takes the one-sided formula
    # (-3, 4, -1)/(2h). With a sample on its middle point it reads twice the
    # chord-slope error: the bound tends to k·H, not k·H/2, so the count
    # meeting the target is twice the centred one, 1124 over the 100 m of
    # water at 150 Hz. Following it silences the check.
    sensors = Receiver(depths=[0.0, 50.0, 100.0], ranges=[1000.0])
    field = _run_field(sensors, [150.0], _kraken(), depth_spacing=0.01,
                       range_spacing=0.2)
    k = 2.0 * np.pi * 150.0 / C

    message, = _numerics(field, make_pekeris(), sensors)

    count = int(_stated(r'n_mesh=(\d+)', message))
    assert count == int(np.ceil(100.0 * 2.0 * k / (2.0 * TARGET_ERROR)))
    assert count == 1124
    assert 'one-sided formula' in message
    meshed = _with_engine(field, _kraken(_kraken_launch(n_mesh=count)))
    assert _numerics(meshed, make_pekeris(), sensors) == []
    # The centred count alone would leave the boundary cells over it.
    centred = _with_engine(field, _kraken(_kraken_launch(n_mesh=562)))
    assert len(_numerics(centred, make_pekeris(), sensors)) == 1


def test_a_ram_depth_cell_is_bounded_as_a_linear_interpolation_and_its_dz_silences_it():
    # The Collins backends interpolate the complex field in depth, as
    # mpiramS does: a depth cell is held to the linear bound, and the dz it
    # names silences it. A range stencil on the written ranges (whole
    # multiples of dr × ndr, 0.25 m here) reads the binary's own samples.
    record = _ram('ramgeo', _ram_grid(dz=0.5, dr=0.25, ndr=1))
    sensors = Receiver(depths=[50.0], ranges=[1000.0])
    field = _run_field(sensors, [100.0], record, depth_spacing=0.05,
                       range_spacing=0.25)

    message, = _numerics(field, make_pekeris(), sensors)

    assert 'In depth (dz)' in message
    assert 'against the local velocity scale |p|/(ρc)' in message
    assert 'modulus' not in message and 'resampled' not in message
    dz = _stated(r'RAM\(dz=([0-9.]+), depth_decimation=1\)', message)
    k = 2.0 * np.pi * 100.0 / C
    assert dz <= 2.0 * TARGET_ERROR / k
    assert _numerics(_with_engine(field, _ram(
        'ramgeo', _ram_grid(dz=dz, dr=0.25, ndr=1))), make_pekeris(),
        sensors) == []


@pytest.mark.parametrize('sensor_range, range_spacing, own, stencil', [
    (400.0, 0.25, False, False),    # 1600 steps of 0.25 m, all on them
    (399.75, 0.5, False, False),    # a multiple of the step is on it too
    (400.1, 0.25, True, True),      # the sensor and its stencil off them
    (400.0, 0.3, False, True),      # the sensor on them, its stencil not
    (400.125, 0.125, True, False),  # the stencil's ends on them, the sensor
])                                  # not
def test_a_collins_range_stencil_is_exact_on_the_written_ranges_and_flagged_off_them(
        sensor_range, range_spacing, own, stencil):
    # Collins backends resample their envelope in range modulus and phase
    # apart, which no bound covers near a pressure minimum. A cell whose
    # range and range stencil lie on the ranges the binary wrote reads its
    # own samples. Off them, a cell's pressure and v_z come from resampled
    # samples, and a stencil reading off them makes its v_r do; one
    # warning with no figure says which, leads with mpiramS, and offers the
    # march's lattice where a run can write every range of the stencil:
    # its farthest receiver within 20000 spacings.
    sensors = Receiver(depths=[50.0], ranges=[sensor_range])
    grid = sensors.with_gradient_stencil(depth_spacing=0.05,
                                         range_spacing=range_spacing)
    record = _ram('ramgeo', _ram_grid(dz=0.01, dr=0.25, ndr=1),
                  receiver_ranges=grid.ranges)
    field = _run_field(sensors, [100.0], record, depth_spacing=0.05,
                       range_spacing=range_spacing)

    messages = _numerics(field, make_pekeris(), sensors)

    if not (own or stencil):
        assert messages == []
        return
    message, = messages
    assert 'resampled the field in a way the derivation cannot bound' in (
        message)
    assert ('the pressure and v_z of 1 of 1 cells, which lie off them'
            in message) == own
    assert ('v_r of 1 of 1 cells, whose range stencil reads off them'
            in message) == stencil
    assert ' dB' not in message
    assert 'whole multiples of 0.25 m at 100 Hz' in message
    assert 'modulus and the phase interpolated apart' in message
    assert 'elastic' in message and 'rough' in message
    assert (message.index("backend='mpirams'")
            < message.index(f'RAM(dr={range_spacing:g}), or a dr that '
                            f'divides'))
    # Under 0.1 m a range spacing is one mpiramS refuses.
    assert ('at least 0.1 m (MPIRAMS_RANGE_TOL)' in message) == (
        range_spacing < 0.1)

    # Out to 7 km, past the default 20000 records at spacings of 0.25 or
    # 0.3 m: mpiramS, or the lattice with the record ceiling raised to the
    # count the stencil needs.
    far, = _numerics(_with_engine(field, _ram(
        'ramgeo', _ram_grid(dz=0.01, dr=0.25, ndr=1),
        receiver_ranges=[sensor_range, 7000.0])), make_pekeris(), sensors)
    need = int(np.ceil(7000.0 / range_spacing))
    assert "backend='mpirams'" in far
    assert 'more than the max_output_ranges=20000 records' in far
    assert (f'RAM(dr={range_spacing:g}, max_output_ranges={need})'
            in far)
    # A record of a run whose ceiling holds them offers the lattice alone.
    held, = _numerics(_with_engine(field, _ram(
        'ramgeo', _ram_grid(dz=0.01, dr=0.25, ndr=1),
        receiver_ranges=[sensor_range, 7000.0],
        max_output_ranges=need)), make_pekeris(), sensors)
    assert f'RAM(dr={range_spacing:g}), or a dr that divides' in held
    assert 'max_output_ranges' not in held


def test_mpirams_is_named_with_its_least_range_spacing_under_it():
    # mpiramS refuses ranges closer than MPIRAMS_RANGE_TOL (0.1 m): with a
    # 0.075 m stencil (lambda/50 at 400 Hz) its remedy says so.
    sensors = Receiver(depths=[50.0], ranges=[400.01])
    grid = sensors.with_gradient_stencil(depth_spacing=0.05,
                                         range_spacing=0.075)
    record = _ram('ramgeo', _ram_grid(dz=0.01, dr=0.25, ndr=1),
                  receiver_ranges=grid.ranges)
    field = _run_field(sensors, [100.0], record, depth_spacing=0.05,
                       range_spacing=0.075)

    message, = _numerics(field, make_pekeris(), sensors)

    assert ("backend='mpirams' with a range spacing of at least 0.1 m "
            "(MPIRAMS_RANGE_TOL)") in message


def test_a_band_names_the_step_of_each_bin_that_flagged_a_cell():
    # Each bin of a Collins band writes its own lattice: a stencil on the
    # 0.25 m one of 100 Hz but off the 0.4 m one of 50 Hz is flagged, and
    # the warning names the 0.4 m step of 50 Hz that flagged it.
    record = _ram('ramgeo', _ram_grid(dz=0.01, dr=0.25, ndr=1),
                  _ram_grid(frequency=50.0, dz=0.01, dr=0.4, ndr=1))
    sensors = Receiver(depths=[50.0], ranges=[1000.0])
    field = _run_field(sensors, [50.0, 100.0], record, depth_spacing=0.05,
                       range_spacing=0.25)

    message, = _numerics(field, make_pekeris(), sensors)

    assert 'cannot bound' in message
    assert 'whole multiples of 0.4 m at 50 Hz' in message
    assert _numerics(field.at(frequency=100.0), make_pekeris(),
                     sensors) == []
    # Off both lattices, the warning names the range of the steps.
    off, = _numerics(_with_engine(_run_field(
        Receiver(depths=[50.0], ranges=[1000.1]), [50.0, 100.0], record,
        depth_spacing=0.05, range_spacing=0.3), record), make_pekeris(),
        Receiver(depths=[50.0], ranges=[1000.1]))
    assert '(0.25–0.4 m over the 2 steps that flagged a cell)' in off


def test_each_frequency_bin_is_checked_with_its_own_cell_and_wavenumber():
    # A band deck at 150 Hz pinned to 600 points solves 50 Hz on
    # INT(600·50/150) = 200 (0.5 m cells) and 150 Hz on 600 (1/6 m): 60
    # points per wavelength in both bins, each within the target. The 50 Hz
    # cell read at 150 Hz would not be: (k/2)·0.5 = 0.157, 1.5 dB.
    sensors = Receiver(depths=[30.0, 50.0], ranges=[1000.0])
    band = _kraken(_kraken_launch(marched_frequencies=np.array([50.0, 150.0]),
                                  n_mesh=600), route='band')
    field = _run_field(sensors, [50.0, 150.0], band, depth_spacing=0.005,
                       range_spacing=0.2)
    assert _numerics(field, make_pekeris(), sensors) == []

    # One launch per bin, the 50 Hz one on 100 points (1 m, 30 points per
    # wavelength): that bin alone misses the target. One count for every
    # launch is pinned, each launch meshing at its own frequency, so the
    # count named is the one the highest bin needs.
    by_bin = _kraken(_kraken_launch(deck_frequency=50.0, n_mesh=100),
                     _kraken_launch(deck_frequency=150.0, n_mesh=600),
                     route='band_by_frequency')
    message, = _numerics(_with_engine(field, by_bin), make_pekeris(),
                         sensors)
    assert 'at 50 Hz' in message
    assert 'n_mesh=562' in message
    k = 2.0 * np.pi * 50.0 / C
    assert _stated(r'reaches ([0-9.]+) dB', message) == pytest.approx(
        _level_error(k / 2.0 * (1.0 - 2.0 * 0.005)), abs=0.01)


#: A 150-250 Hz band on a deck whose frequency line, and so AT's default
#: count (266 over the 100 m of water), is at 200 Hz: the deck of a
#: one-frequency 200 Hz Source, whose default band this is (the docs'
#: recipe lists the band, which puts the line at 150 Hz). A lambda/50
#: stencil at 250 Hz, 0.12 m, is finer than lambda/50 at the lower bins,
#: where the default mesh then warns.
_BAND = np.array([150.0, 175.0, 200.0, 225.0, 250.0])


def _band_count(message):
    return int(_stated(r'needs n_mesh=(\d+)', message))


def test_a_kraken_band_names_the_count_to_pass_at_its_frequency_line():
    # At 250 Hz a cell of 2e/k meets the target, 937 points over the 100 m
    # of water; the band deck at 200 Hz meshes bin f on INT(n·f/200)
    # points, so the count to pass is 750 (INT(750·f/200) covers
    # 100·f/(937-cell·250) at every bin), not 937 times anything.
    sensors = Receiver(depths=[40.0, 50.0, 60.0], ranges=[3000.0])
    band = _kraken(_kraken_launch(deck_frequency=200.0,
                                  marched_frequencies=_BAND), route='band')
    field = _run_field(sensors, _BAND, band, depth_spacing=0.12,
                       range_spacing=0.12)

    message, = _numerics(field, make_pekeris(), sensors)

    assert 'at 150 Hz' in message
    count = _band_count(message)
    assert count == 750
    assert 'f0/' not in message
    passed = _kraken(_kraken_launch(deck_frequency=200.0,
                                    marched_frequencies=_BAND,
                                    n_mesh=count), route='band')
    assert _numerics(_with_engine(field, passed), make_pekeris(),
                     sensors) == []


def test_a_scooter_band_names_the_count_to_pass_at_its_reference():
    # The same band on Scooter, meshed at MAX(INT(f/200·n), 100) points.
    sensors = Receiver(depths=[40.0, 50.0, 60.0], ranges=[3000.0])
    band = _scooter(mesh_reference_frequency=200.0, deck_max_frequency=250.0)
    field = _run_field(sensors, _BAND, band, depth_spacing=0.12,
                       range_spacing=0.12)

    message, = _numerics(field, make_pekeris(), sensors)

    count = _band_count(message)
    assert count == 750
    assert 'f0/' not in message
    passed = _scooter(mesh_reference_frequency=200.0,
                      deck_max_frequency=250.0, n_mesh=count)
    assert _numerics(_with_engine(field, passed), make_pekeris(),
                     sensors) == []


def test_a_medium_meshed_on_no_point_always_warns():
    # The band deck sized at 150 Hz gives the 1 m layer AT's 10 points,
    # INT(10·10/150) = 0 at 10 Hz: that bin's layer has no mesh at all.
    sensors = Receiver(depths=[120.5], ranges=[1000.0])
    band = _kraken(_kraken_launch(marched_frequencies=np.array([10.0, 150.0])),
                   route='band')
    field = _run_field(sensors, [10.0, 150.0], band, depth_spacing=0.1,
                       range_spacing=0.5)

    message, = _numerics(field, _layered_env(), sensors)

    assert 'on no point' in message and 'at 10 Hz' in message
    assert '120-121 m' in message
    assert 'n_mesh' in message


def test_a_bellhop_spacing_under_its_floor_warns_with_the_minimum_spacing():
    # Arrival delays stored in single precision, eps = 2**-24, are a phase
    # error of up to eps·k·R: at 50 km a centred 1 cm difference reads a
    # gradient error of up to eps·R·sum|w| = eps·R/h = 0.30 (3.1 dB).
    eps = 2.0 ** -24
    sensors = Receiver(depths=[50.0], ranges=[50000.0])
    field = _run_field(sensors, [100.0], _bellhop('A'), depth_spacing=0.01,
                       range_spacing=0.01)

    message, = [m for m in _numerics(field, make_pekeris(), sensors)
                if 'unreliable' not in m]

    assert 'single precision' in message and '1 of 1 cells' in message
    assert _stated(r'reaches ([0-9.]+) dB', message) == pytest.approx(
        _level_error(eps * 50000.0 / 0.01), abs=0.01)
    # The spacing it names meets the target at that range, and is not much
    # more than the least that does.
    spacing = _stated(r'at least ([0-9.]+) m', message)
    assert eps * 50000.0 / spacing <= TARGET_ERROR
    assert eps * 50000.0 / (spacing * 0.9) > TARGET_ERROR
    assert 'RunMode.COHERENT_TL' in message

    # The same grid of a coherent TL run reads the field the binary wrote,
    # not one synthesised from stored delays: only the beams' depth
    # structure is left.
    unreliable, = _numerics(_with_engine(field, _bellhop('C')),
                            make_pekeris(), sensors)
    assert 'unreliable' in unreliable
    # And the arrivals' field on that 1 cm stencil at 2 km is within it.
    near = Receiver(depths=[50.0], ranges=[2000.0])
    unreliable, = _numerics(_run_field(near, [100.0], _bellhop('A'),
                                       depth_spacing=0.01,
                                       range_spacing=0.01),
                            make_pekeris(), near)
    assert 'unreliable' in unreliable


def test_an_mpirams_range_stencil_off_the_march_grid_warns_with_the_position_error():
    # 2.5 m steps reach 1000 m exactly; 1000.09 m is then 0.09 m away,
    # under MPIRAMS_RANGE_TOL, so the march stops there 0.09 m short of the
    # first range, and every later one it reaches by one shortened step.
    # A centred 0.2 m difference whose samples may each be that short reads
    # up to 0.09·max(sum w+, sum |w-|) = 0.09/0.4 = 0.225 of the gradient.
    grid = Receiver(depths=50.0 + 0.2 * np.arange(-2.0, 3.0),
                    ranges=1000.09 + 0.2 * np.arange(5.0))
    record = _ram('mpirams', _ram_grid(dr=2.5, dz=0.01),
                  receiver_ranges=grid.ranges)
    sensor = Receiver(depths=[50.0], ranges=[grid.ranges[2]])
    off = _with_engine(free_field(Source(depths=[40.0], frequencies=[100.0]),
                                  grid, sound_speed=C), record)

    message, = _numerics(off, make_pekeris(), sensor)

    assert '0.09 m' in message and 'range spacing' in message
    assert '1 of 1 cells' in message
    assert _stated(r'reaches ([0-9.]+) dB', message) == pytest.approx(
        _level_error(0.09 / 0.4), abs=0.01)
    spacing = _stated(r'range spacing of at least ([0-9.]+) m', message)
    assert 0.09 / (2.0 * spacing) <= TARGET_ERROR
    assert 0.09 / (2.0 * spacing * 0.9) > TARGET_ERROR

    # Ranges the march lands on, the first a whole number of steps out.
    on = Receiver(depths=grid.depths, ranges=1000.0 + 0.2 * np.arange(5.0))
    landed = _with_engine(free_field(Source(depths=[40.0],
                                            frequencies=[100.0]),
                                     on, sound_speed=C),
                          dataclasses.replace(record,
                                              receiver_ranges=on.ranges))
    assert _numerics(landed, make_pekeris(),
                     Receiver(depths=[50.0], ranges=[on.ranges[2]])) == []


def test_ram_remedies_name_dz_and_depth_decimation():
    # A ramgeo record keeping every 2nd depth of a 0.5 m march (a 1 m cell):
    # the remedy names the product dz × depth_decimation.
    record = _ram('ramgeo', _ram_grid(dz=0.5, dr=0.05, ndr=1),
                  depth_decimation=2)
    sensors = Receiver(depths=[50.0], ranges=[1000.0])
    field = _run_field(sensors, [100.0], record, depth_spacing=0.05,
                       range_spacing=0.05)

    message, = _numerics(field, make_pekeris(), sensors)

    assert 'In depth (depth_decimation)' in message
    assert 'dz × depth_decimation' in message
    assert 'cannot bound' not in message


def test_a_field_without_run_settings_skips_the_engine_checks():
    # The default Kraken mesh under a lambda/1000 stencil is over the
    # target; only the record says so.
    sensors = Receiver(depths=[50.0], ranges=[1000.0])
    field = _run_field(sensors, [150.0], _kraken(), depth_spacing=0.01,
                       range_spacing=0.2)
    assert len(_numerics(field, make_pekeris(), sensors)) == 1

    bare = field.replace(run_settings=None)
    assert bare.run_settings is None
    assert _numerics(bare, make_pekeris(), sensors) == []
    # A record with no engine part, or an engine whose field is its own
    # value at every labelled position.
    for engine in (None, EngineSettings()):
        assert _numerics(_with_engine(field, engine), make_pekeris(),
                         sensors) == []


def test_a_record_not_matching_the_field_is_refused_in_the_callers_terms():
    sensors = Receiver(depths=[50.0], ranges=[1000.0])
    # One count per medium of three media; make_pekeris() has one.
    field = _run_field(sensors, [150.0],
                       _kraken(_kraken_launch(n_mesh=(250, 80, 20))),
                       depth_spacing=0.1, range_spacing=0.2)
    with pytest.raises(ConfigurationError) as excinfo:
        field.particle_velocity(make_pekeris(), receiver=sensors)
    assert excinfo.value.code == 'velocity.environment_mismatch'
    assert excinfo.value.parameter == 'env'
    assert str(excinfo.value).startswith('Field.particle_velocity:')
    assert 'projected_environment' in excinfo.value.remediation

    # A 175 Hz field under the record of a 150 Hz run.
    other = _run_field(sensors, [175.0], _kraken(), depth_spacing=0.1,
                       range_spacing=0.2)
    with pytest.raises(ConfigurationError) as excinfo:
        other.particle_velocity(make_pekeris(), receiver=sensors)
    assert excinfo.value.code == 'velocity.frequency_mismatch'
    assert excinfo.value.parameter == 'frequencies'
    assert str(excinfo.value).startswith('Field.particle_velocity:')
    assert '175 Hz' in str(excinfo.value)
