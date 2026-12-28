"""The check that tells when krakenc.exe loses normal modes without a word.

KRAKENC takes its mode shapes from the first mesh of its Richardson sequence
and its wavenumbers from every mesh (``krakenc.f90:263``, ``:284``), and a
root its search skips on a mesh is dropped from the count (``:429``), so a
run can sum a mode set with a hole in it. Two tests read the run's own
output (Jensen et al., *Computational Ocean Acoustics*, §5.8): the zero
counts of the mode shapes, which rise by one per mode (R1), and the roots in
the window against the count under the window edge, estimated from the WKB
phase index (R5, §2.5.2).

On krakenc.exe the rules are two, since which meshes lose modes depends on
the build: a solve that keeps the converged mode count raises no warning
(ten metres of sand over limestone or chalk under 100 m of water at 50 Hz,
the hard half-space, cp 3000 / cs 1400 m/s, at 100 Hz, and others), and a
hole the test makes in the binary's own mode set is one warning naming it.
"""

import math
import re
import warnings

import numpy as np
import pytest

from uacpy.core import BoundaryProperties, Environment, Receiver, Source
from uacpy.core.environment import SeabedColumn, SedimentLayer
from uacpy.core.exceptions import NumericsWarning
from uacpy.core.run_settings import RunMode
from uacpy.models import Kraken
from uacpy.models.kraken import _mode_check
from uacpy.models.kraken import _model as kraken_model_module
from uacpy.tests.conftest import make_pekeris, recorded_warnings


_NEEDLE = 'lost normal modes'


def _sand_over(basement, depth=100.0):
    """The audit's seabed: 10 m of the 'sand' preset (shear 110 m/s) over a
    ``basement`` preset half-space, under isovelocity water."""
    return Environment(
        name=f'sand-over-{basement}', bathymetry=depth, ssp=1500.0,
        bottom=SeabedColumn(
            layers=[SedimentLayer.from_preset('sand', thickness=10.0)],
            halfspace=BoundaryProperties.from_preset(basement)))


def _hard_halfspace():
    """100 m of water over cp 3000 / cs 1400 m/s (the n_mesh docstring's
    case)."""
    return Environment(
        name='hard-hs', bathymetry=100.0, ssp=1500.0,
        bottom=BoundaryProperties(sound_speed=3000.0, density=2.2,
                                  attenuation=0.1, shear_speed=1400.0,
                                  shear_attenuation=0.2))


def _fluid_layers():
    """Two fluid sediment layers over a fluid half-space under a downward
    refracting profile: Kraken carries the layers as acoustic media."""
    return Environment(
        name='fluid-layers', bathymetry=100.0,
        ssp=[(0.0, 1510.0), (40.0, 1500.0), (100.0, 1490.0)],
        bottom=SeabedColumn(
            layers=[SedimentLayer(20.0, sound_speed=1600.0, density=1.7,
                                  attenuation=0.3),
                    SedimentLayer(30.0, sound_speed=1750.0, density=1.9,
                                  attenuation=0.2)],
            halfspace=BoundaryProperties(sound_speed=2500.0, density=2.3,
                                         attenuation=0.1)))


def _scholte():
    """Limestone directly under 100 m of water: a Scholte wave below the
    water speed."""
    return Environment(name='scholte', bathymetry=100.0, ssp=1500.0,
                       bottom=BoundaryProperties.from_preset('limestone'))


def _wedge():
    """A Pekeris wedge, 100 to 120 m over 5 km."""
    return Environment(
        name='wedge', bathymetry=[(0.0, 100.0), (5000.0, 120.0)],
        ssp=1500.0, bottom=BoundaryProperties(sound_speed=1700.0,
                                              density=1.5, attenuation=0.5))


def _source(frequency):
    return Source(depths=25.0, frequencies=frequency)


#: The audit's receivers: 30 and 60 m, 1-8 km every 50 m.
_RECEIVER = Receiver(depths=np.array([30.0, 60.0]),
                     ranges=np.arange(1000.0, 8001.0, 50.0))


def _lost_mode_warnings(run):
    """The lost-mode warnings ``run()`` raises."""
    with recorded_warnings() as rec:
        result = run()
    return result, [w for w in rec if _NEEDLE in str(w.message)]


def _without_the_check(monkeypatch):
    """Turn the lost-mode check off: no check depth joins a deck and no
    mode file is read for it (the run as it was before the check)."""
    monkeypatch.setattr(
        kraken_model_module, 'tabulation_with_check',
        lambda env, ranges, frequencies, tabulation, *, keep, limit=None:
            (np.asarray(tabulation, dtype=float), None))
    monkeypatch.setattr(kraken_model_module.Kraken, '_check_lost_modes',
                        lambda self, inputs, launch, base: None)


# ── the rule on synthetic mode sets (no binary) ──────────────────────────

_FREQ = 50.0
_OMEGA = 2.0 * math.pi * _FREQ


def _pekeris_column():
    """The acoustic column of the 100 m Pekeris guide (1500 m/s over a fluid
    1700 m/s half-space)."""
    (column,) = _mode_check.acoustic_columns(make_pekeris(), None)
    return column


def _rigid_like_modes(numbers, depth=100.0, c=1500.0, dz=0.25):
    """``(k, phi, z)``: sinusoids ``sin(kz z)`` with ``kz D = (m - 1/2) pi``
    for each mode number ``m`` of ``numbers``, the wavenumber paired to
    each, sampled every ``dz`` over the water column."""
    z = np.arange(0.0, depth + 1e-9, dz)
    kz = (np.asarray(numbers, dtype=float) - 0.5) * math.pi / depth
    k = np.sqrt((_OMEGA / c) ** 2 - kz ** 2).astype(complex)
    return k, np.sin(np.outer(z, kz)).astype(complex), z


def _check(k, phi, z, **kw):
    """R1 and R5 on a synthetic set over the Pekeris column under a derived
    1680 m/s window edge, where three modes propagate."""
    return _mode_check.lost_modes(k, phi, z, _pekeris_column(), _FREQ,
                                  c_high=1680.0, derived=True, **kw)


def test_a_mode_shape_has_one_zero_fewer_than_its_mode_number():
    z = np.linspace(0.0, 100.0, 401)
    for m in range(1, 8):
        assert _mode_check.zero_count(np.sin(m * math.pi * z / 100.0)) \
            == m - 1


def test_a_sample_on_a_node_is_one_zero_and_a_phase_changes_nothing():
    z = np.linspace(0.0, 100.0, 401)    # 25 m nodes of mode 4 on samples
    shape = np.sin(4.0 * math.pi * z / 100.0) * np.exp(0.7j)
    assert _mode_check.zero_count(shape) == 3


def test_the_phase_index_of_isovelocity_water_is_kz_depth_over_pi():
    column = _pekeris_column()
    c_high = 1785.0
    kz = _OMEGA / 1500.0 * math.sqrt(1.0 - (1500.0 / c_high) ** 2)
    assert _mode_check.phase_index(_OMEGA / c_high, column, _FREQ) \
        == pytest.approx(kz * 100.0 / math.pi, rel=1e-6)


def test_a_complete_mode_set_passes_both_tests():
    assert _check(*_rigid_like_modes([1, 2, 3])) is None


def test_a_missing_interior_mode_is_a_zero_count_step_of_two():
    lost = _check(*_rigid_like_modes([1, 3]))
    assert lost is not None
    assert lost.gaps == ((0, 1, 0, 2),)
    assert lost.first_zeros == 0


def test_a_missing_first_mode_is_a_first_mode_with_a_zero():
    lost = _check(*_rigid_like_modes([2, 3]))
    assert lost is not None and lost.first_zeros == 1


def test_a_missing_last_mode_is_a_count_under_the_estimate():
    lost = _check(*_rigid_like_modes([1, 2]))
    assert lost is not None
    assert (lost.gaps, lost.n_roots, lost.bound.count) == ((), 2, 3)


def test_a_repeated_zero_count_is_not_a_loss():
    """An elastic layer's resonance and a root at the window edge repeat a
    zero count; only a step of two or more is a missing shape."""
    k, phi, z = _rigid_like_modes([1, 2, 3])
    k = np.append(k, k[-1] * 0.999)
    phi = np.column_stack([phi, phi[:, -1]])
    assert _check(k, phi, z) is None


def test_an_interface_root_is_not_read():
    """A root slower than the slowest speed of the column (a Scholte or
    Stoneley wave) is not one of the modes §5.8 counts."""
    k, phi, z = _rigid_like_modes([1, 2, 3])
    scholte = np.exp(-(100.0 - z) / 5.0)[:, None]
    assert _check(np.concatenate([[_OMEGA / 1300.0], k]),
                  np.column_stack([scholte, phi]), z) is None


def test_a_zeroed_shape_is_a_root_and_not_a_lost_mode():
    """krakenc zeroes a shape whose inverse iteration fails and keeps its
    root (``krakenc.f90:708-711``), which the ``.prt`` relay names: R5
    counts the root and R1 expects the zero it does not show."""
    k, phi, z = _rigid_like_modes([1, 2, 3])
    phi[:, 1] = 0.0
    assert _check(k, phi, z) is None


def test_a_zeroed_shape_beside_a_lost_one_is_named_as_zeroed():
    k, phi, z = _rigid_like_modes([1, 2, 3, 5, 6])
    phi[:, 1] = 0.0
    lost = _mode_check.lost_modes(k, phi, z, _pekeris_column(), _FREQ,
                                  c_high=1750.0, derived=True)
    assert lost is not None
    assert lost.gaps == ((1, 2, 2, 4),) and lost.zeroed == (2,)
    text = _mode_check.findings_text(lost, _pekeris_column(), 1750.0)
    assert 'mode 2 has a root and a shape the binary zeroed' in text


def test_a_window_floor_above_the_column_reads_the_steps_only():
    """With c_low above the slowest speed of the column the window opens
    past the first modes: the first one it holds has zeros, and R5's count
    from the surface does not apply."""
    k, phi, z = _rigid_like_modes([2, 3])
    assert _check(k, phi, z, c_low=1510.0) is None
    k, phi, z = _rigid_like_modes([2, 4])
    lost = _check(k, phi, z, c_low=1510.0)
    assert lost is not None and lost.gaps == ((0, 1, 1, 3),)
    assert lost.first_zeros is None and lost.bound is None


def test_a_coarse_tabulation_leaves_the_zero_counts_out():
    """Under four samples per half wavelength of the slowest speed the
    zero counts are not read; the mode count, which reads no shape, still
    is."""
    k, phi, z = _rigid_like_modes([1, 3], dz=10.0)
    column = _pekeris_column()
    assert not _mode_check.resolves_shapes(z, column, 400.0)
    assert _mode_check.resolves_shapes(np.arange(0.0, 100.1, 0.4), column,
                                       400.0)
    lost = _check(k, phi, z, read_shapes=False)
    assert lost.gaps == () and lost.first_zeros is None and lost.short


def test_the_findings_name_the_test_the_modes_and_the_estimate():
    lost = _check(*_rigid_like_modes([1, 3]))
    text = _mode_check.findings_text(lost, _pekeris_column(), 1680.0)
    assert text.startswith('zero count (R1): mode 1 (')
    assert 'has 0 zeros in the column and mode 2 (' in text
    assert '1 shape between them is missing' in text
    lost = _check(*_rigid_like_modes([1, 2]))
    text = _mode_check.findings_text(lost, _pekeris_column(), 1680.0)
    assert text.startswith('mode count (R5): it kept 2 roots between '
                           '1500.0 m/s and c_high = 1680.0 m/s, where the '
                           'WKB phase index')
    assert ('estimates 3 (⌊P⌋, the Prüfer bound; Jensen et al. §2.5.2, '
            '§5.8)') in text
    assert 'about 1 mode is missing' in text


@pytest.mark.parametrize('derived, expected', [(True, 12), (False, 11)])
def test_the_estimate_over_an_elastic_half_space(derived, expected):
    """At the derived c_high (1.05 cp) the window edge lies past the
    half-space speed and the estimate is the rounded phase index (empirical
    over an elastic seabed); a window the caller set keeps the Prüfer bound,
    its integer part."""
    (column,) = _mode_check.acoustic_columns(_hard_halfspace(), None)
    assert column.below == 'elastic'
    bound = _mode_check.mode_count_bound(column, 100.0, 3150.0,
                                         derived=derived)
    assert bound.count == expected
    assert ('empirical' in bound.rule) is derived


def test_the_estimate_over_a_fluid_half_space_rounds_the_phase_index():
    column = _pekeris_column()
    p = _mode_check.phase_index(_OMEGA / 1785.0, column, _FREQ)
    assert _mode_check.mode_count_bound(
        column, _FREQ, 1785.0, derived=True).count == math.floor(p + 0.5)


def test_fluid_sediment_layers_take_the_integer_part():
    """The phase index leaves out the phase the layers' density jumps add:
    over two fluid layers at 30 Hz the rounded estimate (5, P = 4.65) calls
    short a set of four, where Scooter's wavenumber spectrum holds no fifth
    peak but the half-space branch point's and krakenc's field is as close
    to OAST's as Scooter's."""
    (column,) = _mode_check.acoustic_columns(_fluid_layers(), None)
    bound = _mode_check.mode_count_bound(column, 30.0, 2625.0, derived=True)
    assert bound.phase_index == pytest.approx(4.65, abs=0.01)
    assert bound.count == 4


def test_the_column_holds_the_fluid_layers_above_the_first_elastic_one():
    (fluid,) = _mode_check.acoustic_columns(_fluid_layers(), None)
    assert fluid.bottom == pytest.approx(150.0)
    assert fluid.below == 'fluid'
    assert fluid.c_min == pytest.approx(1490.0)
    (elastic,) = _mode_check.acoustic_columns(_sand_over('limestone'), None)
    assert elastic.bottom == pytest.approx(100.0)
    assert elastic.below == 'elastic'


def test_the_check_grid_is_uniform_at_sixteen_points_per_wavelength():
    columns = _mode_check.acoustic_columns(_fluid_layers(), None)
    grid = _mode_check.check_grid(columns, np.array([100.0, 400.0]))
    step = np.diff(grid)
    assert grid[0] == 0.0 and grid[-1] == pytest.approx(150.0)
    assert np.allclose(step, step[0])
    assert step[0] <= 1490.0 / (16.0 * 400.0)


def test_a_check_depth_next_to_a_kept_one_is_left_out():
    added = _mode_check.added_check_depths(
        np.array([0.0, 30.0, 60.0]), np.linspace(0.0, 100.0, 11),
        keep=np.array([25.0]))
    assert 30.0 not in added and 60.0 not in added and 0.0 not in added
    assert np.all(np.abs(added[:, None] - np.array([0.0, 25.0, 30.0, 60.0]))
                  > 1e-4)


def test_a_dense_enough_tabulation_takes_no_check_depth():
    added = _mode_check.added_check_depths(
        np.linspace(0.0, 100.0, 1001), np.linspace(0.0, 100.0, 101),
        keep=np.array([25.0]))
    assert added.size == 0


@pytest.mark.requires_binary
def test_kraken_exe_runs_no_check():
    settings = Kraken(verbose=False).run_settings(
        make_pekeris(), _source(50.0), _RECEIVER)
    assert settings.engine.backend == 'kraken'
    assert settings.engine.launches[0].check_depths is None


@pytest.mark.requires_binary
def test_a_krakenc_modes_run_tabulates_the_check_grid_too():
    engine = Kraken(verbose=False, backend='krakenc').run_settings(
        make_pekeris(), _source(50.0), _RECEIVER,
        run_mode=RunMode.MODES).engine
    launch = engine.launches[0]
    assert launch.check_depths.size > 0
    np.testing.assert_array_equal(
        np.union1d(_RECEIVER.depths, launch.check_depths),
        launch.tabulation_depths)


@pytest.mark.requires_binary
def test_a_coupled_track_keeps_its_own_tabulation():
    """The coupling integrals are formed on the tabulation
    (``EvaluateCMMod.f90``), so a coupled deck takes no check depth; an
    adiabatic one does, at receivers that sit on it."""
    receiver = Receiver(depths=np.array([30.0, 60.0]),
                        ranges=np.arange(500.0, 5001.0, 100.0))
    coupled, adiabatic = (
        Kraken(verbose=False, backend='krakenc',
               mode_coupling=coupling).run_settings(
            _wedge(), _source(400.0), receiver).engine.launches[0]
        for coupling in ('coupled', 'adiabatic'))
    assert coupled.check_depths.size == 0
    assert adiabatic.check_depths.size > 0


# ── krakenc.exe's own solves ─────────────────────────────────────────────

#: Solves of krakenc.exe, each with its converged mode count: krakenc's own
#: on 8000 and 16000 points, which agree, or kraken.exe's where a window
#: floor above the water speed leaves that ladder unsettled (its Sturm
#: sequences isolate every root, ``kraken.f90:914``). The meshes are among
#: those the check was measured on (the :mod:`._mode_check` docstring). Which
#: of them lose modes depends on the build: the AT Makefile compiles with
#: ``-march=native -ffast-math``, and a root search near a missed root
#: changes with the CPU the binary targets and with the compiler.
_SOLVES = [
    pytest.param(_sand_over('limestone'), 50.0, {'n_mesh': n}, 7,
                 id=f'limestone-{n}') for n in (1500, 1990, 2000, 2300)
] + [
    pytest.param(_sand_over('chalk'), 50.0, {'n_mesh': n}, 6,
                 id=f'chalk-{n}') for n in (1200, 2000)
] + [
    pytest.param(_hard_halfspace(), 100.0, {'n_mesh': n}, 12,
                 id=f'hard-halfspace-{n}') for n in (200, 3000, 4000)
] + [
    pytest.param(_hard_halfspace(), 100.0, {}, 12, id='hard-halfspace-auto'),
    # Default meshes whose fields agree with OAST to 0.002-0.1 dB (median)
    # and whose count is ⌊P⌋ with a phase index under a half: one past ⌊P⌋
    # would call each of them short.
    pytest.param(_hard_halfspace(), 200.0, {}, 23, id='hard-halfspace-200Hz'),
    pytest.param(_hard_halfspace(), 60.0, {}, 7, id='hard-halfspace-60Hz'),
    pytest.param(_sand_over('chalk'), 40.0, {}, 4, id='chalk-40Hz'),
    pytest.param(_sand_over('limestone'), 35.0, {}, 4, id='limestone-35Hz'),
    pytest.param(_scholte(), 49.0, {'c_low': 1000.0}, 6,
                 id='scholte-49Hz-c_low-1000'),
    pytest.param(_scholte(), 50.0, {'c_low': 1000.0}, 6,
                 id='scholte-50Hz-c_low-1000'),
    pytest.param(make_pekeris(), 50.0, {}, 4, id='pekeris-50'),
    pytest.param(make_pekeris(), 400.0, {}, 29, id='pekeris-400'),
    pytest.param(_fluid_layers(), 50.0, {}, 8, id='fluid-layers-50'),
    # Four modes on every mesh: Scooter's wavenumber spectrum holds no fifth
    # peak but the branch point's, and the field is as close to OAST's as
    # Scooter's; kraken.exe's fifth, at 2528.9 m/s, lies above the 2500 m/s
    # half-space, where its real arithmetic solves a rigid floor
    # (BCImpedanceMod.f90:83-88).
    pytest.param(_fluid_layers(), 30.0, {}, 4, id='fluid-layers-30'),
    pytest.param(make_pekeris(), 100.0, {'c_low': 1550.0}, 4,
                 id='pekeris-c_low-1550'),
    pytest.param(make_pekeris(), 100.0, {'c_low': 1510.0}, 6,
                 id='pekeris-c_low-1510'),
]


@pytest.mark.requires_binary
@pytest.mark.parametrize('env, frequency, knobs, converged', _SOLVES)
def test_a_solve_that_keeps_the_converged_count_is_silent(
        env, frequency, knobs, converged):
    """No false alarm on the binary's own output: a solve that keeps the
    converged count raises no lost-mode warning, and no solve raises more
    than one. A solve short of that count is not read here; what the check
    says of a hole is pinned below, on holes the tests make themselves."""
    modes, found = _lost_mode_warnings(lambda: Kraken(
        verbose=False, backend='krakenc', **knobs).run(
            env, _source(frequency), _RECEIVER, run_mode=RunMode.MODES))
    assert len(found) <= 1
    if modes.n_modes == converged:
        assert found == [], str(found[0].message)


def _with_a_hole(monkeypatch, modes, where=lambda block: True):
    """Have the lost-mode check read the binary's mode sets with the modes
    ``modes(block)`` (0-based) left out of each block ``where`` selects, and
    return those blocks as the check reads them. Only the check reads these
    blocks (:meth:`~uacpy.models.Kraken._check_lost_modes`): the run's result
    is the binary's."""
    parse = kraken_model_module.parse_mode_blocks
    cut = []

    def parse_with_a_hole(path, *, n_profiles):
        for block in parse(path, n_profiles=n_profiles):
            if where(block):
                keep = np.setdiff1d(np.arange(block.k.size), modes(block))
                block = block._replace(k=block.k[keep],
                                       phi=block.phi[:, keep])
                cut.append(block)
            yield block

    monkeypatch.setattr(kraken_model_module, 'parse_mode_blocks',
                        parse_with_a_hole)
    return cut


def _speeds(block):
    """The phase speeds (m/s) of ``block``'s modes, as the check names
    them."""
    return 2.0 * math.pi * block.frequency / np.real(block.k)


@pytest.mark.requires_binary
def test_a_shape_left_out_is_one_warning_naming_the_modes_either_side(
        monkeypatch):
    """Mode 3 of the Pekeris guide's four at 50 Hz left out: the modes
    either side, now numbered 2 and 3, have 1 and 3 zeros (R1)."""
    cut = _with_a_hole(monkeypatch, lambda block: [2])
    _field, found = _lost_mode_warnings(lambda: Kraken(
        verbose=False, backend='krakenc').run(
            make_pekeris(), _source(50.0), _RECEIVER))
    (block,) = cut
    c = _speeds(block)
    assert len(found) == 1
    assert found[0].category is NumericsWarning
    message = str(found[0].message)
    assert (f'at 50 Hz: zero count (R1): mode 2 ({c[1]:.1f} m/s) has 1 zero '
            f'in the column and mode 3 ({c[2]:.1f} m/s) 3') in message
    assert 'Rerun with n_mesh=' in message


@pytest.mark.requires_binary
def test_a_tail_left_out_is_named_by_the_mode_count(monkeypatch):
    """The last of the four left out: the zero counts still rise by one,
    and three roots fall short of the count under the window edge (R5)."""
    _with_a_hole(monkeypatch, lambda block: [block.k.size - 1])
    _field, found = _lost_mode_warnings(lambda: Kraken(
        verbose=False, backend='krakenc').run(
            make_pekeris(), _source(50.0), _RECEIVER))
    assert len(found) == 1
    message = str(found[0].message)
    assert 'at 50 Hz: mode count (R5): it kept 3 roots' in message
    assert 'zero count (R1)' not in message


@pytest.mark.requires_binary
@pytest.mark.parametrize('env, frequency, knobs, rerun', [
    pytest.param(_sand_over('limestone'), 50.0, {'n_mesh': 1990},
                 'Rerun with n_mesh=3980 and n_mesh=7960 (this deck meshed '
                 'its media on up to 1990 points);', id='pinned'),
    pytest.param(_scholte(), 49.0, {'c_low': 1000.0},
                 'Rerun with n_mesh=130 and n_mesh=260 (this deck meshed its '
                 "media on up to 65 points, AT's automatic count);",
                 id='automatic'),
])
def test_the_remedy_names_the_meshes_to_try(env, frequency, knobs, rerun,
                                            monkeypatch):
    """On the automatic mesh the record's ``n_mesh`` is 0, so the remedy
    names counts from what the deck meshed on: AT's own (``Nneeded``) where
    it sized the media."""
    _with_a_hole(monkeypatch, lambda block: [1])
    _field, found = _lost_mode_warnings(lambda: Kraken(
        verbose=False, backend='krakenc', **knobs).run(
            env, _source(frequency), _RECEIVER))
    assert len(found) == 1
    assert rerun in str(found[0].message)


@pytest.mark.requires_binary
def test_the_loss_is_found_on_a_modes_run_too(monkeypatch):
    cut = _with_a_hole(monkeypatch, lambda block: [2])
    modes, found = _lost_mode_warnings(lambda: Kraken(
        verbose=False, backend='krakenc').run(
            make_pekeris(), _source(50.0), _RECEIVER,
            run_mode=RunMode.MODES))
    assert len(found) == 1 and 'zero count (R1)' in str(found[0].message)
    assert modes.n_modes == cut[0].k.size + 1


@pytest.mark.requires_binary
@pytest.mark.parametrize('receiver', [
    pytest.param(_RECEIVER, id='two-receivers'),
    pytest.param(None, id='no-receiver'),
])
def test_a_modes_result_is_the_one_a_run_without_the_check_returns(
        receiver, monkeypatch):
    """The check grid joins the deck's tabulation and leaves the result:
    the mode set, its depths and its half-space tails are those of a run
    whose deck tabulates no check depth."""
    def modes():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return Kraken(verbose=False, backend='krakenc').run(
                make_pekeris(), _source(400.0), receiver,
                run_mode=RunMode.MODES)

    checked = modes()
    assert checked.run_settings.engine.launches[0].check_depths.size > 0
    _without_the_check(monkeypatch)
    plain = modes()
    np.testing.assert_array_equal(checked.depths, plain.depths)
    np.testing.assert_array_equal(checked.k, plain.k)
    np.testing.assert_array_equal(checked.phi, plain.phi)
    assert checked.halfspace_tails.keys() == plain.halfspace_tails.keys()
    for side, tail in plain.halfspace_tails.items():
        for key, value in tail.items():
            np.testing.assert_array_equal(
                checked.halfspace_tails[side][key], value)


@pytest.mark.requires_binary
def test_a_coupled_field_is_the_one_a_run_without_the_check_returns(
        monkeypatch):
    """A coupled sum forms its coupling integrals on the mode tabulation,
    so the check, which adds depths to every other deck, adds none to it:
    the field is the field of a run with no check, bit for bit."""
    receiver = Receiver(depths=np.array([30.0, 60.0]),
                        ranges=np.arange(500.0, 5001.0, 100.0))

    def field():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return Kraken(verbose=False, backend='krakenc',
                          mode_coupling='coupled').run(
                _wedge(), _source(400.0), receiver)

    checked = field()
    _without_the_check(monkeypatch)
    np.testing.assert_array_equal(np.asarray(checked.data),
                                  np.asarray(field().data))


@pytest.mark.requires_binary
def test_a_coupled_track_too_coarse_for_the_shapes_is_noted():
    """On a coupled track's own grid the zero counts are read only where it
    resolves the shapes; a coarse pinned grid leaves them out, which the
    run settings note, and the mode count is still read."""
    receiver = Receiver(depths=np.array([30.0, 60.0]),
                        ranges=np.arange(500.0, 5001.0, 100.0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        field = Kraken(verbose=False, backend='krakenc',
                       mode_coupling='coupled',
                       mode_points_per_meter=1.5).run(
            _wedge(), _source(400.0), receiver)
    notes = [n for n in field.run_settings.notes
             if n.startswith('lost-mode check')]
    assert notes == [
        'lost-mode check: the zero counts (R1) were not read at profile 1 '
        'at 400 Hz, profile 2 at 400 Hz, profile 3 at 400 Hz, profile 4 at '
        '400 Hz, profile 5 at 400 Hz, profile 6 at 400 Hz, profile 7 at '
        '400 Hz, profile 8 at 400 Hz and 15 more, whose mode tabulation '
        'samples the acoustic column at fewer than 4 points per half '
        'wavelength of its slowest speed (raise mode_points_per_meter); the '
        'mode count (R5) was read there.']


@pytest.mark.requires_binary
def test_the_one_pass_block_reader_reads_what_read_modes_reads(tmp_path):
    """Every mode set of a band's ``.mod``, read in one pass, is the one
    :func:`~uacpy.io.read_modes` reads at that frequency."""
    from uacpy.io import read_modes
    from uacpy.io._parsers import parse_mode_blocks
    frequencies = np.array([48.0, 50.0, 52.0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Kraken(verbose=False, backend='krakenc', work_dir=str(tmp_path),
               cleanup=False).run(
            make_pekeris(), _source(frequencies), _RECEIVER,
            run_mode=RunMode.BROADBAND)
    (mod,) = tmp_path.rglob('*.mod')
    # Records past the last profile, as krakenc leaves them when a first
    # mesh found more roots than its last kept, are not read as a profile.
    with open(mod, 'ab') as handle:
        handle.write(bytes(mod.stat().st_size))
    blocks = list(parse_mode_blocks(mod, n_profiles=1))
    assert [(b.profile, b.frequency) for b in blocks] == [
        (1, f) for f in frequencies]
    for block in blocks:
        modes = read_modes(mod, frequency=block.frequency)
        np.testing.assert_array_equal(block.k, modes.k)
        np.testing.assert_array_equal(block.phi, modes.phi)
        np.testing.assert_array_equal(block.depths, modes.depths)


@pytest.mark.requires_binary
def test_a_band_names_the_bins_that_lost_modes(monkeypatch):
    """The Pekeris guide at 49 and 50 Hz with a shape left out at 50 Hz
    only: the one warning names that bin."""
    _with_a_hole(monkeypatch, lambda block: [1],
                 where=lambda block: block.frequency == 50.0)
    _field, found = _lost_mode_warnings(lambda: Kraken(
        verbose=False, backend='krakenc').run(
            make_pekeris(), _source(np.array([49.0, 50.0])), _RECEIVER,
            run_mode=RunMode.BROADBAND))
    assert len(found) == 1 and 'at 50 Hz:' in str(found[0].message)


@pytest.mark.requires_binary
def test_a_track_names_each_profile_that_lost_modes(monkeypatch):
    """The Pekeris wedge at 50 Hz, four profiles, with a shape left out of
    profiles 1 and 3: the warnings name those two."""
    receiver = Receiver(depths=np.array([30.0, 60.0]),
                        ranges=np.arange(500.0, 5001.0, 250.0))
    _with_a_hole(monkeypatch, lambda block: [1],
                 where=lambda block: block.profile in (1, 3))
    field, found = _lost_mode_warnings(lambda: Kraken(
        verbose=False, backend='krakenc').run(
            _wedge(), _source(50.0), receiver))
    assert field.run_settings.engine.launches[0].n_profiles == 4
    named = sorted(int(m) for w in found
                   for m in re.findall(r'profile (\d) of 4', str(w.message)))
    assert named == [1, 3]


def _sloping_sand(frequency=120.0):
    """Two profiles over the 'sand' half-space, 200 and 110 m: the second
    meshes 90 m of sand pad, where krakenc's first mesh can find hundreds of
    spurious roots and its last keeps a handful, so its mode file can run on
    past the last profile (``krakenc.f90:263``, ``:720``, ``:122``)."""
    env = Environment(name='sloping-sand',
                      bathymetry=[(0.0, 200.0), (1000.0, 110.0)],
                      ssp=1500.0, bottom='sand')
    receiver = Receiver(depths=np.linspace(1.0, 100.0, 5),
                        ranges=np.linspace(50.0, 1000.0, 5))
    return env, Source(depths=30.0, frequencies=frequency), receiver


@pytest.mark.requires_binary
def test_a_mode_file_longer_than_its_profiles_is_checked(tmp_path):
    """The regression of a sloping-sand track: the check read the records
    past the last profile as a profile and stopped the run. It reads the
    deck's two profiles. How many records krakenc leaves past them depends
    on the compiler (none to over a thousand), so the test adds its own."""
    from uacpy.io._parsers import parse_mode_blocks
    from uacpy.io.modes_reader import _ModFile
    env, source, receiver = _sloping_sand()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        field = Kraken(verbose=False, n_segments=2, work_dir=str(tmp_path),
                       cleanup=False).run(env, source, receiver)
    assert field.run_settings.engine.backend == 'krakenc'
    assert not [n for n in field.run_settings.notes
                if 'not checked' in n]
    (mod,) = tmp_path.rglob('*.mod')
    with open(mod, 'rb') as handle:
        reader = _ModFile(handle, str(mod))
        records = reader.file_size // reader.record_bytes
        end = 0
        for _profile in range(2):
            end = reader.next_block(end + 5, reader.mode_count(end + 5))
        assert records >= end
        handle.seek(0)
        profiles = handle.read(end * reader.record_bytes)
        # Record 7 is the first profile's first eigenvector.
        shape = profiles[7 * reader.record_bytes:8 * reader.record_bytes]
    mod.write_bytes(profiles)
    alone = list(parse_mode_blocks(mod, n_profiles=2))
    mod.write_bytes(profiles + 20 * shape)
    longer = list(parse_mode_blocks(mod, n_profiles=2))
    assert [b.profile for b in longer] == [1, 2]
    for block, expected in zip(longer, alone):
        np.testing.assert_array_equal(block.k, expected.k)
        np.testing.assert_array_equal(block.phi, expected.phi)


_UNREAD = ('lost-mode check: the mode set at 50 Hz not checked: the mode '
           'file could not be read or interpreted there (FileFormatError: a '
           'mode file the check cannot read); the result does not depend on '
           'the check.')


@pytest.mark.requires_binary
@pytest.mark.parametrize('where, expected', [
    ('reading', [_UNREAD]),
    ('rule', [_UNREAD]),
    # The grid not laid out, the check reads the run's own depths.
    ('grid', []),
])
def test_the_check_never_stops_a_run(where, expected, monkeypatch):
    """Whatever the check cannot lay out, read or interpret, it leaves out
    with a note: the run returns the field it returns with the check off."""
    from uacpy.core.exceptions import FileFormatError
    receiver = Receiver(depths=np.array([30.0, 60.0]),
                        ranges=np.arange(500.0, 5001.0, 100.0))

    def field():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return Kraken(verbose=False, backend='krakenc',
                          n_mesh=1990).run(_sand_over('limestone'),
                                           _source(50.0), receiver)

    def broken(*args, **kwargs):
        raise FileFormatError('a mode file the check cannot read')

    with monkeypatch.context() as patch:
        _without_the_check(patch)
        plain = field()
    with monkeypatch.context() as patch:
        target = {'reading': 'parse_mode_blocks', 'rule': 'lost_modes',
                  'grid': 'tabulation_with_check'}[where]
        patch.setattr(kraken_model_module, target, broken)
        checked = field()
    np.testing.assert_array_equal(np.asarray(checked.data),
                                  np.asarray(plain.data))
    assert [n for n in checked.run_settings.notes
            if n.startswith('lost-mode check')] == expected


@pytest.mark.requires_binary
def test_a_window_floor_above_the_water_notes_the_count_did_not_run():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        field = Kraken(verbose=False, backend='krakenc', c_low=1510.0).run(
            make_pekeris(), _source(100.0), _RECEIVER)
    assert [n for n in field.run_settings.notes
            if n.startswith('lost-mode check')] == [
        'lost-mode check: the mode count (R5) did not run at 100 Hz: c_low '
        '= 1510 m/s lies above the slowest speed of the acoustic column '
        '(1500 m/s), so the window opens past the first modes; only the '
        'steps of the zero counts (R1) were read, and a lost tail of modes '
        'there goes unseen.']
