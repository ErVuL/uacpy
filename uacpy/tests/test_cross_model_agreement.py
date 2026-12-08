"""Cross-model agreement on canonical generic problems.

Each ``Scenario`` defines an environment + source + receiver and lists the
models that should produce a sufficiently-similar TL field. One reference
model is named per scenario; every other applicable model is compared
against it pairwise with an RMSE tolerance computed in a stable range
window (avoiding the very near field where geometric singularities and
self-starter artefacts dominate).

Adding a scenario:
1. Append a ``Scenario(name=..., env=..., source=..., receiver=...,
   reference=..., comparisons=[...], tolerance_dB=...)`` to ``SCENARIOS``.
2. Each entry in ``comparisons`` is a ``(label, callable)`` pair, where
   the callable takes ``(env, source, receiver)`` and returns a
   ``Field`` holding TL (the comparison reads its ``.dB``).

Tests are parametrised over ``(scenario, comparison)`` so the failure
report tells you exactly which model disagreed on which scenario.

Every tolerance is set from a measurement, quoted beside it as RMSE (median /
90th percentile / maximum of the absolute difference) over the scenario's
window: about 2-3 times the measured RMSE where the engines solve the same
problem, with a floor of a few tenths of a dB except where deterministic
engines agree to hundredths. Where the measured figure is a limit of one
engine rather than its noise, the comment says which, and the tolerance is
placed between that figure and the figure a named fault produces. Measured on
2026-11-15 with the binaries of ``uacpy/bin/BUILD_INFO.txt``: gfortran 14.2.0,
``-march=native``; the Acoustics Toolbox at ``-O1 -ffast-math
-fno-finite-math-only``; mpiramS, ramsurf and ramgeo at ``-O2
-ffp-contract=off``; bellhopcuda / bellhopcxx and OASES as built on
2026-11-14. Every figure repeated to the digits quoted over three runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import pytest

import uacpy
from uacpy.core.environment import (
    BoundaryProperties, Environment, SeabedColumn, SedimentLayer,
)
from uacpy.core.receiver import Receiver
from uacpy.core.source import Source
from uacpy.models import (
    Bellhop, Kraken, OAST, RAM, RunMode, Scooter,
)
from uacpy.tests.conftest import make_pekeris


# Detect availability of compiled RAM-family binaries — env-dependent so
# the rough-surface scenario can be skipped cleanly when ramsurf isn't built.
def _has_ramsurf() -> bool:
    # Runs at import (module-level SCENARIOS guard), before pytest markers
    # apply — so it must survive a fully binary-less machine. RAM.__init__
    # raises ExecutableNotFoundError (not a FileNotFoundError) when even its
    # primary backend is absent; treat any missing binary as "no ramsurf".
    from uacpy.core.exceptions import ExecutableNotFoundError
    try:
        ram = RAM(verbose=False, dr=20.0, dz=2.0)
        ram._collins_binary('ramsurf')
        return True
    except (FileNotFoundError, ExecutableNotFoundError):
        return False


pytestmark = pytest.mark.requires_binary


# ─── Scenario plumbing ─────────────────────────────────────────────────────


@dataclass
class Scenario:
    """One generic problem with a reference model and a list of models that
    should agree with it.

    ``comparisons`` is a list of ``(label, runner)`` or ``(label, runner,
    tolerance_dB)`` tuples. The third element overrides the scenario-level
    ``tolerance_dB`` for that one comparison — useful when ray-vs-mode or
    PE-vs-mode physics disagree more than mode-vs-mode but you still want
    to track the agreement.

    ``median_tolerance_dB`` adds a bound on the median absolute difference,
    for a scenario whose RMSE is carried by a few interference nulls while
    the fault it guards against moves every sample. ``marks`` are the pytest
    markers its comparisons carry beside the module's ``requires_binary``.
    """
    name: str
    env: Environment
    source: Source
    receiver: Receiver
    reference_label: str
    reference: Callable[[Environment, Source, Receiver], 'uacpy.core.results.Result']
    comparisons: List[Tuple] = field(default_factory=list)
    tolerance_dB: float = 3.0
    range_window_m: Tuple[float, float] = (1000.0, 8000.0)
    slow: bool = False         # adds ``@pytest.mark.slow`` to the generated params
    median_tolerance_dB: Optional[float] = None
    marks: Tuple = ()


# ─── Reference / comparison runners ───────────────────────────────────────


def _kraken_field_tl(env, src, rcv):
    """Kraken.run → COHERENT_TL Field; auto-routes to krakenc for elastic."""
    return Kraken(verbose=False).run(env, src, rcv, run_mode=RunMode.COHERENT_TL)


def _scooter_tl(env, src, rcv):
    return Scooter(verbose=False).run(env, src, rcv, run_mode=RunMode.COHERENT_TL)


def _bellhop_tl(env, src, rcv):
    return Bellhop(verbose=False).run(env, src, rcv, run_mode=RunMode.COHERENT_TL)


def _ram_tl(env, src, rcv):
    """RAM dispatcher — picks mpiramS / rams / ramsurf based on env."""
    import warnings as _warnings
    with _warnings.catch_warnings():
        # Lytaev grid-relaxation warnings are informational here and locally
        # consumed; cross-model agreement tolerances absorb the small
        # accuracy degradation.
        _warnings.filterwarnings(
            'ignore', message=r'RAM:.*raised dz from', category=UserWarning,
        )
        _warnings.filterwarnings(
            'ignore', message=r'RAM:.*Lytaev relaxed', category=UserWarning,
        )
        return RAM(verbose=False).run(env, src, rcv, run_mode=RunMode.COHERENT_TL)


# ─── Scenarios ─────────────────────────────────────────────────────────────


def _pekeris_fluid() -> Scenario:
    env = make_pekeris(name='pekeris-fluid', density=1.7)
    src = Source(depths=36.0, frequencies=50.0)
    rcv = Receiver(
        depths=np.array([36.0]),
        ranges=np.linspace(200.0, 8000.0, 50),
    )
    return Scenario(
        name='pekeris-fluid-50Hz-36m',
        env=env, source=src, receiver=rcv,
        reference_label='Kraken',
        reference=_kraken_field_tl,
        comparisons=[
            # Wavenumber integration against the modal sum: RMSE 0.19 dB
            # (0.05 / 0.21 / 0.94). krakenc against kraken reads 0.12 dB
            # here, so the figure is the two formulations' own difference.
            ('Scooter', _scooter_tl, 0.5),
            # RMSE 1.03 dB (0.31 / 1.74 / 3.78), and it is RAM's default
            # grid, not the engines' physics: pinned to dr=5 m, dz=0.25 m it
            # reads 0.66 dB and at dr=2 m, dz=0.1 m 0.34 dB. ramgeo, an
            # independent PE on the same grid rule, reads 1.12 dB.
            ('RAM(mpiramS)', _ram_tl, 2.5),
            # Ray theory out of its range, kept as a tracked comparison and
            # not as an agreement: at 50 Hz the 100 m guide is 3.3
            # wavelengths deep and traps three modes, so the ray sum places
            # the interference nulls elsewhere. RMSE 5.25 dB
            # (1.20 / 8.58 / 18.6), the same to 0.001 dB on the CUDA, C++
            # and Fortran builds of Bellhop. The bound sits under the 6.30 dB
            # (median 3.59) of the same rays summed without phase, the one
            # fault this comparison tells apart. It is too coarse to tell a
            # factor of two in the seabed's attenuation: doubled, Bellhop
            # reads 3.15 dB from Kraken and halved 4.52 dB, both under the
            # correct seabed's own figure.
            ('Bellhop', _bellhop_tl, 6.0),
        ],
        tolerance_dB=0.5,
    )


def _pekeris_elastic() -> Scenario:
    """The Pekeris-elastic scenario — the canonical RAMS-vs-krakenc validation.

    Tuning rationale: the comparison pins ``n_pade=6`` and
    ``rams_rotation_angle_deg=45`` (the rotation's default, see
    uacpy/models/ram/_stability.py:theta_for_freq). On
    this scenario the dispatcher routes to rams0.5; with those values the
    RMSE against Kraken (which auto-routes to the krakenc backend for elastic)
    is 0.16 dB over the 1-8 km window (median 0.11, 90th percentile 0.22,
    maximum 0.42 dB). One elastic medium below the seafloor is what rams0.5
    resolves; a sharp jump between two solid layers it does not
    (``_sand_over_rock``).
    """
    elastic_layered = SeabedColumn(
        layers=[SedimentLayer(
            thickness=10.0, sound_speed=1700.0, density=1.8,
            attenuation=0.2, shear_speed=400.0, shear_attenuation=0.5,
        )],
        halfspace=BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0, density=1.8, attenuation=0.2,
            shear_speed=400.0, shear_attenuation=0.5,
        ),
    )
    elastic_halfspace = BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1700.0, shear_speed=400.0, density=1.8,
        attenuation=0.2, shear_attenuation=0.5,
    )
    env_layered = Environment(
        name='pekeris-elastic-layered', bathymetry=100.0, ssp=1500.0, bottom=elastic_layered,
    )
    env_halfspace = Environment(
        name='pekeris-elastic-halfspace', bathymetry=100.0, ssp=1500.0, bottom=elastic_halfspace,
    )
    src = Source(depths=36.0, frequencies=50.0)
    rcv = Receiver(
        depths=np.array([36.0]),
        ranges=np.linspace(200.0, 8000.0, 50),
    )

    # Kraken wants the half-space form (elastic Comp selector applies
    # to a single halfspace). RAMS wants the layered form (the writer
    # emits the layered bottom as a Collins piecewise profile). The
    # underlying physics is the same; both bottoms describe the same
    # elastic medium below the seafloor.
    def reference(env_unused, src, rcv):
        return _kraken_field_tl(env_halfspace, src, rcv)

    # RAMS is sensitive to (dr, dz, n_pade, theta); the values below
    # were tuned against the krakenc-backend reference (RMSE 0.16 dB over
    # 1-8 km). The README of the upstream code
    # explicitly notes that RAMS needs hand-tuning per problem; uacpy's
    # default ``rams_rotation_angle_deg=45`` comes from this scenario (at
    # n_pade=6; the RAM default order is 8, Collins' sample deck).
    def rams(env_unused, src, rcv):
        ram = RAM(verbose=False, n_pade=6, dr=2.0, dz=0.25, zmax=400.0,
                  rams_rotation_angle_deg=45.0)
        return ram.run(env_layered, src, rcv, run_mode=RunMode.COHERENT_TL)

    return Scenario(
        name='pekeris-elastic-50Hz-36m',
        env=env_layered, source=src, receiver=rcv,
        reference_label='Kraken (auto-krakenc)',
        reference=reference,
        # RMSE 0.16 dB (0.11 / 0.22 / 0.42).
        comparisons=[('RAM(rams0.5)', rams, 0.45)],
        tolerance_dB=0.45,
    )


def _altimetry_consistency() -> Scenario:
    """Bellhop and RAM(ramsurf) should describe the *same* surface, not the
    inverse of each other. ``env.altimetry`` follows uacpy's "positive up"
    convention; the RAM dispatcher converts to ramsurf's "depth below z=0"
    convention internally. This scenario guards against any sign drift.

    ``dz=0.0625`` puts 24 depth steps on the 1.5 m keel, which is what
    makes the comparison one of the surface and not of the PE's staircase:
    against ramsurf at ``dr=2, dz=0.03125`` the field at ``dz=0.25`` (six
    steps) stands 3.5-4.6 dB RMSE away, at ``dz=0.125`` 1.7-2.0 dB, at
    ``dr=5, dz=0.0625`` 0.39 dB. The sibling ``_altimetry_broadband_at_fc``
    runs the same grid on the same surface.

    What is left, 2.29 dB RMSE over 1-5 km (median 0.80, 90th percentile
    3.66, maximum 7.88 dB), is ray theory against the PE at 200 Hz, in the
    interference nulls: the two read 2.3 dB apart over a flat surface too
    (sampled every 50 m), and the grid-converged ramsurf is 2.1 dB from
    Bellhop. It does not go
    to zero with either engine's settings (16 000 beams move Bellhop by
    0.8 dB), so the bounds are placed against the fault instead: with the
    sign of the conversion flipped ramsurf marches a surface raised above
    z = 0, which it reads as flat (0.03 dB from its flat-surface run), and
    the comparison measures 6.31 dB RMSE and 4.66 dB median. The RMSE bound
    sits at 1.75 times the measurement and the median bound at 2.5 times;
    the fault is 1.6 and 2.3 times past them.
    """
    surface = [
        (0.0, 0.0),
        (1500.0, -1.5),  # ice-keel-style depression
        (3000.0, 0.0),
        (4500.0, -1.5),
        (6000.0, 0.0),
    ]
    fluid = BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1700.0, density=1.7, attenuation=0.5,
    )
    env = Environment(
        name='altimetry-rough', bathymetry=100.0, ssp=1500.0, bottom=fluid, altimetry=surface,
    )
    src = Source(depths=50.0, frequencies=200.0)
    rcv = Receiver(
        depths=np.array([50.0]),
        ranges=np.linspace(500.0, 6000.0, 30),
    )
    return Scenario(
        name='altimetry-consistency-bellhop-vs-ramsurf',
        env=env, source=src, receiver=rcv,
        reference_label='Bellhop',
        reference=lambda env, s, r: Bellhop(verbose=False).run(
            env, s, r, run_mode=RunMode.COHERENT_TL),
        comparisons=[
            # RMSE 2.29 dB (0.80 / 3.66 / 7.88); the flipped sign reads
            # 6.31 dB (4.66 / 9.28 / 14.1). The max|err| tripwire does not
            # catch the flip (14.1 dB, under 6 x 4.0 = 24 dB): the RMSE and
            # median bounds are what guard this scenario.
            ('RAM(ramsurf1.5)', lambda env, s, r: RAM(verbose=False, dr=5.0, dz=0.0625).run(
                env, s, r, run_mode=RunMode.COHERENT_TL), 4.0),
        ],
        tolerance_dB=4.0,
        median_tolerance_dB=2.0,
        range_window_m=(1000.0, 5000.0),
    )


def _pekeris_fluid_hf() -> Scenario:
    """Higher-frequency Pekeris (250 Hz). With 16 trapped modes the
    ray-mode agreement tightens to 1.1 dB, and Scooter and RAM(mpiramS)
    track Kraken to 0.1 dB. A second test point above the 50 Hz scenario
    gives the framework a frequency-dependence handle.
    """
    env = Environment(
        name='pekeris-fluid-hf', bathymetry=100.0, ssp=1500.0,
        bottom=BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0, density=1.7, attenuation=0.5,
        ),
    )
    src = Source(depths=36.0, frequencies=250.0)
    rcv = Receiver(
        depths=np.array([36.0]),
        ranges=np.linspace(200.0, 8000.0, 50),
    )
    return Scenario(
        name='pekeris-fluid-250Hz-36m',
        env=env, source=src, receiver=rcv,
        reference_label='Kraken',
        reference=_kraken_field_tl,
        comparisons=[
            # RMSE 0.11 dB (0.08 / 0.18 / 0.39).
            ('Scooter', _scooter_tl, 0.35),
            # RMSE 0.13 dB (0.06 / 0.20 / 0.38); ramgeo reads 0.16 dB.
            ('RAM(mpiramS)', _ram_tl, 0.4),
            # RMSE 1.10 dB (0.61 / 1.74 / 3.72) on all three Bellhop builds:
            # the Gaussian-beam sum against the modal sum. The bound is 1.55
            # times that, placed under what a wrong seabed reads: 2.07 dB
            # with the attenuation doubled and 1.99 dB with it halved (the
            # same rays summed without phase: 4.55 dB).
            ('Bellhop', _bellhop_tl, 1.7),
        ],
        tolerance_dB=0.35,
    )


def _pekeris_elastic_broadband_at_fc() -> Scenario:
    """RAMS broadband validation against Kraken broadband.

    Same Pekeris-elastic env as ``_pekeris_elastic`` but exercises the
    full BROADBAND path: ``rams0.5`` is driven in a Python frequency
    loop reading the patched ``pcomplex.bin``, yielding an engineering
    travelling-wave H(f). The agreement is checked on the TL slice at
    the centre frequency — that's where ``rams_rotation_angle_deg`` has been tuned
    and where Kraken's modal sum is best resolved. Per-frequency
    RMSE across the full band is naturally looser (~5 dB) due to RAMS'
    theta sensitivity vs. frequency; the centre-frequency agreement is
    the meaningful regression anchor: RMSE 0.16 dB over 1-7 km (median
    0.11, 90th percentile 0.25, maximum 0.41 dB), the narrowband
    scenario's figure.
    """
    elastic_layered = SeabedColumn(
        layers=[SedimentLayer(
            thickness=10.0, sound_speed=1700.0, density=1.8,
            attenuation=0.2, shear_speed=400.0, shear_attenuation=0.5,
        )],
        halfspace=BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0, density=1.8, attenuation=0.2,
            shear_speed=400.0, shear_attenuation=0.5,
        ),
    )
    elastic_halfspace = BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1700.0, shear_speed=400.0, density=1.8,
        attenuation=0.2, shear_attenuation=0.5,
    )
    env_layered = Environment(
        name='pekeris-elastic-bb-layered', bathymetry=100.0, ssp=1500.0, bottom=elastic_layered,
    )
    env_halfspace = Environment(
        name='pekeris-elastic-bb-halfspace', bathymetry=100.0, ssp=1500.0, bottom=elastic_halfspace,
    )
    src = Source(depths=36.0, frequencies=50.0)
    rcv = Receiver(
        depths=np.array([36.0]),
        ranges=np.linspace(500.0, 8000.0, 30),
    )

    def reference(env_unused, src_, rcv_):
        kf = Kraken(verbose=False).run(
            env_halfspace,
            Source(depths=src_.depths, frequencies=np.linspace(25.5, 74.5, 99)),
            rcv_,
            run_mode=RunMode.BROADBAND,
        )
        return kf.at(frequency=50.0).to_dB()

    def rams_bb(env_unused, src_, rcv_):
        # Only the fc=50 Hz slice is asserted, and each band frequency is an
        # independent PE solve — so sample the band coarsely (Δf = 5 Hz)
        # with fc on the grid: 11 PE marches, the fc-slice TL unchanged.
        ram = RAM(verbose=False, n_pade=6, dr=2.0, dz=0.25, zmax=400.0,
                  rams_rotation_angle_deg=45.0)
        hf = ram.run(env_layered,
                     Source(depths=src_.depths,
                            frequencies=np.linspace(25.0, 75.0, 11)),
                     rcv_, run_mode=RunMode.BROADBAND)
        return hf.at(frequency=50.0).to_dB()

    return Scenario(
        name='pekeris-elastic-broadband-50Hz-fc-slice',
        env=env_layered, source=src, receiver=rcv,
        reference_label='Kraken broadband (fc slice)',
        reference=reference,
        # RMSE 0.16 dB (0.11 / 0.25 / 0.41).
        comparisons=[('RAM(rams0.5) broadband', rams_bb, 0.45)],
        tolerance_dB=0.45,
        range_window_m=(1000.0, 7000.0),
        slow=True,                    # rams0.5 broadband Python freq-loop
    )


def _altimetry_broadband_at_fc() -> Scenario:
    """ramsurf BROADBAND validation against Bellhop on the same env.

    Same Pekeris+altimetry env as ``_altimetry_consistency`` but
    exercises the full BROADBAND path: ``ramsurf1.5`` is driven in a
    Python frequency loop reading the patched ``pcomplex.bin``,
    yielding an engineering travelling-wave H(f). The agreement is
    checked on the centre-frequency TL slice; full broadband ray-vs-PE
    on a rough surface drifts more across the band so the fc slice is
    the meaningful regression anchor. On the grid that resolves the keel
    (``_altimetry_consistency``) the slice is the narrowband field: 2.28 dB
    RMSE against Bellhop over 1-5 km (median 0.80, 90th percentile 3.67,
    maximum 7.86 dB), where a flat-surface sweep reads 6.29 dB (median
    4.59), so it takes the narrowband scenario's bounds for the same
    reasons.
    """
    fluid = BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1700.0, density=1.7, attenuation=0.5,
    )
    surface = [
        (0.0, 0.0),
        (1500.0, -1.5),
        (3000.0, 0.0),
        (4500.0, -1.5),
        (6000.0, 0.0),
    ]
    env = Environment(
        name='altimetry-rough-bb', bathymetry=100.0, ssp=1500.0, bottom=fluid, altimetry=surface,
    )
    src = Source(depths=50.0, frequencies=200.0)
    rcv = Receiver(
        depths=np.array([50.0]),
        ranges=np.linspace(500.0, 6000.0, 30),
    )

    def reference(env_, src_, rcv_):
        bh = Bellhop(verbose=False).run(
            env_, src_, rcv_, run_mode=RunMode.COHERENT_TL,
        )
        return bh

    def ramsurf_bb(env_, src_, rcv_):
        # Only the fc=200 Hz slice is asserted; sample the band coarsely
        # (Δf = 5 Hz) and narrowly (175-225 Hz) with fc on the grid. 11 PE
        # marches on the dz that resolves the keel; the fc-slice statistics
        # are those of a 150-250 Hz band to 0.001 dB.
        ram = RAM(verbose=False, n_pade=6, dr=5.0, dz=0.0625, zmax=400.0)
        hf = ram.run(env_,
                     Source(depths=src_.depths,
                            frequencies=np.linspace(175.0, 225.0, 11)),
                     rcv_, run_mode=RunMode.BROADBAND)
        return hf.at(frequency=200.0).to_dB()

    return Scenario(
        name='altimetry-broadband-200Hz-fc-slice',
        env=env, source=src, receiver=rcv,
        reference_label='Bellhop',
        reference=reference,
        # RMSE 2.28 dB (0.80 / 3.67 / 7.86).
        comparisons=[('RAM(ramsurf1.5) broadband', ramsurf_bb, 4.0)],
        tolerance_dB=4.0,
        median_tolerance_dB=2.0,
        range_window_m=(1000.0, 5000.0),
        slow=True,                    # ramsurf1.5 broadband Python freq-loop
    )


def _oast_tl(env, src, rcv):
    return OAST(verbose=False).run(env, src, rcv, run_mode=RunMode.COHERENT_TL)


#: The meshes KRAKENC's leg tries in turn, for one that keeps every mode.
_KRAKENC_MESHES = (2000, 4000, 8000, 16000)


def _krakenc_dense_mesh_tl(n_modes: int):
    """A runner of KRAKENC on the first mesh of :data:`_KRAKENC_MESHES` whose
    mode search keeps ``n_modes``, the count of the converged solution.

    The count is read from a MODES run of the same model, whose launch
    carries the mode solve of the TL run: the same mesh, phase-speed window
    and ``rmax``. Which meshes keep the count depends on the build, as the
    root search's rounding moves with the CPU the binary targets (over
    limestone, one build keeps the seven modes at 2000 points and another
    from 8000 on), so a mesh short of it is passed over; a count short of
    ``n_modes`` on all of them fails here, naming the counts, before any
    field is compared."""
    def run(env, src, rcv):
        kept = []
        for n_mesh in _KRAKENC_MESHES:
            model = Kraken(verbose=False, backend='krakenc', n_mesh=n_mesh)
            modes = model.run(env, src, rcv, run_mode=RunMode.MODES)
            kept.append(modes.n_modes)
            if modes.n_modes == n_modes:
                break
        assert kept[-1] == n_modes, (
            f"KRAKENC kept {kept} modes on the {list(_KRAKENC_MESHES)}-point "
            f"meshes where the converged solution has {n_modes}: the field it "
            f"sums is short of modes, whatever its distance from OAST")
        field = model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        solved, summed = (result.run_settings.engine.launches[0]
                          for result in (modes, field))
        assert (solved.n_mesh, solved.c_low, solved.c_high, solved.rmax) == (
            summed.n_mesh, summed.c_low, summed.c_high, summed.rmax)
        return field
    return run


def _scooter_dense_mesh_tl(env, src, rcv):
    return Scooter(verbose=False, n_mesh=2000).run(
        env, src, rcv, run_mode=RunMode.COHERENT_TL)


def _sand_over_rock(basement: str, krakenc_tolerance_dB: float,
                    krakenc_modes: int) -> Scenario:
    """Ten metres of the ``'sand'`` preset (shear 110 m/s) over a
    ``basement`` preset half-space, under 100 m of water at 50 Hz: a sharp
    jump in shear stiffness between two solids, solved by three independent
    formulations that agree to hundredths of a dB in the median — OAST's
    wavenumber integration (the reference), KRAKENC's complex modes and
    Scooter's finite-element wavenumber integration, Scooter on an explicit
    2000-point mesh and KRAKENC on the first of 2000, 4000, 8000 and 16000
    points that keeps every mode. Both receiver depths (30 and 60 m) are
    compared, 1-8 km every 50 m.

    The meshes are part of the consensus. At its default mesh KRAKENC sits
    0.10 dB RMSE from OAST over limestone and 0.67 dB over chalk, where one
    92 dB null reads 9.4 dB off (median 0.08 dB); Scooter at its default
    sits 0.27 and 0.85 dB RMSE
    (``test_scooter_converges_with_its_mesh_in_elastic_sediment_layers``
    measures that gap on another seabed).

    KRAKENC's leg holds on a mesh that keeps every mode, not at every mesh.
    On this seabed its root search loses modes at some meshes, which the
    binary does not say and the run's lost-mode check warns of
    (docs/models/kraken.md §7 "krakenc can lose modes").
    Measured on one build, on 37 meshes, every hundred points from 1000 to
    4000 and 1950, 1990, 1995, 2005, 2010 and 2050: over limestone it keeps
    the seven modes of the converged solution at 23 of them and two to six
    at the other 14, and the field fails this scenario's bound at 10; over chalk it
    keeps all six at 28 and three to five at the other 9, every one of which
    fails. At ``n_mesh=1990`` over limestone it returns five modes, the
    1633 and 2966 m/s ones missing, and the field stands 1.16 dB RMSE and
    7.8 dB at worst from OAST; at 1995, 2000, 2005 and 2010 it returns all
    seven and 0.10 dB. A mesh short of modes can pass on the field alone
    (1200, 2050, 2300 and 2400 over limestone, the lost modes being the
    most damped), so the comparison first holds the mode count to
    ``krakenc_modes``, read from a MODES run of the same solve
    (``_krakenc_dense_mesh_tl``). Which meshes keep them all depends on the
    build, so the leg takes the first of its meshes that does, and a build
    or a default that moved the search past all of them would be named as a
    loss of modes and not as a disagreement of a few tenths.

    RAM is deliberately not in this consensus. Its elastic backend, rams0.5,
    takes the seabed's elastic properties as continuous in depth and
    applies interface conditions at the water-seabed boundary only, so the
    jump is not resolved: 7.8 dB RMSE (median 6.2) from OAST over limestone
    and 6.6 dB (median 5.6) over chalk, with the grid it chooses. That
    limit is documented, not guarded: ``docs/models/ram.md``, "Reach for
    something else when", the row on a sharp jump in shear stiffness
    between two solid layers.
    """
    column = SeabedColumn(
        layers=[SedimentLayer.from_preset('sand', thickness=10.0)],
        halfspace=BoundaryProperties.from_preset(basement))
    env = Environment(name=f'sand-over-{basement}', bathymetry=100.0,
                      ssp=1500.0, bottom=column)
    return Scenario(
        name=f'sand-over-{basement}-50Hz',
        env=env,
        source=Source(depths=25.0, frequencies=50.0),
        receiver=Receiver(depths=np.array([30.0, 60.0]),
                          ranges=np.arange(1000.0, 8001.0, 50.0)),
        reference_label='OAST',
        reference=_oast_tl,
        comparisons=[
            ('KrakenC(n_mesh>=2000)', _krakenc_dense_mesh_tl(krakenc_modes),
             krakenc_tolerance_dB),
            ('Scooter(n_mesh=2000)', _scooter_dense_mesh_tl, 0.1),
        ],
        tolerance_dB=0.1,
        marks=(pytest.mark.requires_oases,),
    )


SCENARIOS: List[Scenario] = [
    _pekeris_fluid(),
    _pekeris_fluid_hf(),
    _pekeris_elastic(),
    _pekeris_elastic_broadband_at_fc(),
    # KrakenC, seven modes, RMSE 0.097 dB (0.032 / 0.106 / 0.78); Scooter
    # 0.027 dB (0.018 / 0.044 / 0.12), unchanged to 0.0005 dB at n_mesh=4000.
    _sand_over_rock('limestone', 0.3, krakenc_modes=7),
    # KrakenC, six modes, RMSE 0.155 dB (0.020 / 0.138 / 1.60, the maximum
    # at a 92 dB null); Scooter 0.020 dB (0.007 / 0.019 / 0.24), unchanged
    # to 0.0013 dB at n_mesh=4000.
    _sand_over_rock('chalk', 0.4, krakenc_modes=6),
]
if _has_ramsurf():
    SCENARIOS.append(_altimetry_broadband_at_fc())
if _has_ramsurf():
    SCENARIOS.append(_altimetry_consistency())


def _comparison_pairs():
    """Flatten (scenario, label, callable, tolerance) for parametrize."""
    out = []
    for s in SCENARIOS:
        for entry in s.comparisons:
            if len(entry) == 2:
                label, fn = entry
                tol = s.tolerance_dB
            elif len(entry) == 3:
                label, fn, tol = entry
            else:
                raise ValueError(
                    f"Scenario {s.name!r}: comparison entry must be "
                    f"(label, fn) or (label, fn, tolerance_dB); got {entry!r}"
                )
            marks = ((pytest.mark.slow,) if s.slow else ()) + tuple(s.marks)
            out.append(pytest.param(
                s, label, fn, tol,
                id=f"{s.name}::{label}",
                marks=marks,
            ))
    return out


# ─── The agreement check ──────────────────────────────────────────────────

# Peak-error gate as a multiple of the per-scenario RMSE tolerance. Calibrated
# above legitimate deep-null misalignment: the largest measured ratio of
# max|err| to its tolerance is 4.0 (KrakenC at a 92 dB null over chalk), then
# 3.1 (Bellhop at 50 Hz), so it only trips on gross divergence, not physics.
MAX_ERR_TOLERANCE_FACTOR = 6.0


def _agreement_in_window(tl_a: np.ndarray, tl_b: np.ndarray,
                         ranges: np.ndarray,
                         window: Tuple[float, float]) -> dict:
    """``rmse``, ``max``, ``median`` and ``p90`` (dB) of ``|tl_a - tl_b|``
    over the finite samples of every receiver depth whose range lies in
    ``window``; the arrays are ``(n_depths, n_ranges)``."""
    rmin, rmax = window
    in_window = (ranges >= rmin) & (ranges <= rmax)
    mask = in_window[None, :] & np.isfinite(tl_a) & np.isfinite(tl_b)
    diff = np.abs(tl_a[mask] - tl_b[mask])
    return dict(rmse=float(np.sqrt(np.mean(diff ** 2))),
                max=float(np.max(diff)),
                median=float(np.median(diff)),
                p90=float(np.percentile(diff, 90)))


@pytest.mark.parametrize("scenario,label,callable_,tolerance", _comparison_pairs())
def test_cross_model_agreement(scenario: Scenario, label: str, callable_,
                               tolerance: float):
    """For each (scenario, comparison) pair, assert RMSE within tolerance.

    Every receiver depth of the scenario is compared. A failure reports
    RMSE, median, 90th percentile and maximum of the absolute difference,
    the figures each tolerance was set from.
    """
    ref_field = scenario.reference(scenario.env, scenario.source, scenario.receiver)
    cmp_field = callable_(scenario.env, scenario.source, scenario.receiver)

    ref_tl = np.atleast_2d(np.asarray(ref_field.dB, dtype=float))
    cmp_tl = np.atleast_2d(np.asarray(cmp_field.dB, dtype=float))
    assert ref_tl.shape == cmp_tl.shape == (
        len(scenario.receiver.depths), len(scenario.receiver.ranges))

    ranges = np.asarray(scenario.receiver.ranges)
    found = _agreement_in_window(cmp_tl, ref_tl, ranges,
                                 scenario.range_window_m)
    measured = (f"RMSE={found['rmse']:.3f} dB, median={found['median']:.3f}, "
                f"p90={found['p90']:.3f}, max|err|={found['max']:.2f} dB in "
                f"window {scenario.range_window_m}")

    assert found['rmse'] <= tolerance, (
        f"{scenario.name} :: {label} disagrees with "
        f"{scenario.reference_label}: RMSE over the {tolerance} dB bound "
        f"({measured})"
    )
    if scenario.median_tolerance_dB is not None:
        assert found['median'] <= scenario.median_tolerance_dB, (
            f"{scenario.name} :: {label} disagrees with "
            f"{scenario.reference_label}: median |err| over the "
            f"{scenario.median_tolerance_dB} dB bound ({measured})"
        )
    # Max-error tripwire: RMSE averages over the window and so dilutes a single
    # catastrophic local discrepancy (a near-field spike, a sentinel-filled
    # cell, a gross divergence). Gate the peak too. The factor is calibrated
    # ABOVE legitimate deep-null misalignment, which reaches 4.0x the RMSE
    # tolerance (MAX_ERR_TOLERANCE_FACTOR); 6x stays a true catastrophe catch
    # (a sentinel is tens of dB over a sub-dB tolerance) without flagging
    # physics.
    max_err_limit = MAX_ERR_TOLERANCE_FACTOR * tolerance
    assert found['max'] <= max_err_limit, (
        f"{scenario.name} :: {label} has a local outlier vs "
        f"{scenario.reference_label}: max|err| over {max_err_limit:.2f} dB "
        f"({MAX_ERR_TOLERANCE_FACTOR}x tol={tolerance}) ({measured})"
    )


# ─── Scooter's mesh in elastic sediment layers ────────────────────────────


def _median_and_p90(tl_a: np.ndarray, tl_b: np.ndarray) -> Tuple[float, float]:
    """Median and 90th percentile (dB) of ``|tl_a - tl_b|`` over the finite
    samples."""
    diff = np.abs(tl_a - tl_b)
    diff = diff[np.isfinite(diff)]
    return float(np.median(diff)), float(np.percentile(diff, 90))


@pytest.mark.slow
@pytest.mark.requires_oases
def test_scooter_converges_with_its_mesh_in_elastic_sediment_layers():
    """On a three-medium elastic seabed Scooter's field converges with
    ``n_mesh`` onto OAST's, and the field of its default mesh stays within
    a stated distance of the converged one.

    Case: 100 m of water (1510 / 1500 / 1490 m/s at 0 / 40 / 100 m) over
    20 m of sediment with shear at 200 m/s, 30 m at 400 m/s and a half-space
    at 1100 m/s; source at 25 m, 150 Hz; receivers every 10 m from 10 to
    90 m, 0.5-5 km every 50 m.

    Measured on 2026-11-15 (the build the module docstring names), median /
    90th percentile of the absolute TL difference:

    - ``n_mesh=4000`` against ``n_mesh=2000``: 0.015 / 0.062 dB;
    - ``n_mesh=4000`` against OAST: 0.013 / 0.050 dB;
    - ``n_mesh=2000`` against OAST: 0.025 / 0.089 dB (``n_mesh=1000``:
      0.078 / 0.32 dB; ``n_mesh=500``: 0.30 / 1.17 dB);
    - the default mesh against ``n_mesh=4000``: 0.68 / 2.56 dB, and against
      OAST 0.69 / 2.55 dB, with a maximum of 17.5 dB.

    The default (``n_mesh=None``) leaves the count to the toolbox, 20 points
    per wavelength of the slowest speed in each medium
    (``misc/ReadEnvironmentMod.f90:103``), and that field is not converged
    here: its bounds below are twice the measured gap, there to catch a
    change that widens it, not to call it small. The dense-mesh bounds are
    three times their measurements.
    """
    column = SeabedColumn(
        layers=[
            SedimentLayer(thickness=20.0, sound_speed=1600.0, density=1.7,
                          attenuation=0.3, shear_speed=200.0,
                          shear_attenuation=1.5),
            SedimentLayer(thickness=30.0, sound_speed=1750.0, density=1.9,
                          attenuation=0.2, shear_speed=400.0,
                          shear_attenuation=1.0),
        ],
        halfspace=BoundaryProperties(
            sound_speed=2500.0, density=2.3, attenuation=0.1,
            shear_speed=1100.0, shear_attenuation=0.25))
    env = Environment(
        name='three-medium-elastic', bathymetry=100.0,
        ssp=[(0.0, 1510.0), (40.0, 1500.0), (100.0, 1490.0)], bottom=column)
    src = Source(depths=25.0, frequencies=150.0)
    rcv = Receiver(depths=np.arange(10.0, 100.0, 10.0),
                   ranges=np.arange(500.0, 5001.0, 50.0))

    def tl(model):
        field = model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        return np.asarray(field.dB, dtype=float)

    oast = tl(OAST(verbose=False))
    default = tl(Scooter(verbose=False))
    dense = tl(Scooter(verbose=False, n_mesh=2000))
    denser = tl(Scooter(verbose=False, n_mesh=4000))

    median, p90 = _median_and_p90(denser, dense)
    assert median < 0.05 and p90 < 0.19, (median, p90)
    median_2000, p90_2000 = _median_and_p90(dense, oast)
    assert median_2000 < 0.075 and p90_2000 < 0.27, (median_2000, p90_2000)
    median_4000, p90_4000 = _median_and_p90(denser, oast)
    assert median_4000 < 0.04 and p90_4000 < 0.15, (median_4000, p90_4000)
    # The denser mesh is the closer one to the independent solution.
    assert median_4000 < median_2000 and p90_4000 < p90_2000

    median, p90 = _median_and_p90(default, denser)
    assert median < 1.4 and p90 < 5.1, (median, p90)
