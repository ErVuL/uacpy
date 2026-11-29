"""Tests for the RAM multi-backend dispatcher and the Collins-style I/O."""

import os
import re
import subprocess
import warnings
from pathlib import Path

import numpy as np
from types import SimpleNamespace
import pytest
from scipy.io import FortranFile

from uacpy.core.environment import (
    Bottom,
    BoundaryProperties,
    Environment,
    SeabedColumn,
    SedimentLayer,
)
from uacpy import Field
from uacpy.core.receiver import Receiver
from uacpy.core.source import Source
from uacpy.io.mpirams_writer import write_mpirams_inpe
from uacpy.io.ramsurf_writer import write_ram_in
from uacpy.models import RAM, RunMode
from uacpy.core.exceptions import (
    ConfigurationError,
    FileFormatError,
    ModelExecutionError,
    UnsupportedFeatureError,
)
from uacpy.models.ram import (
    _domain as ram_domain,
    _band as ram_band,
    _seabed as ram_seabed,
    _stability as ram_stability,
    _grid as ram_grid,
    _mpirams as ram_mpirams,
    _collins as ram_collins,
)
from uacpy.tests.conftest import recorded_warnings
from uacpy.tests.conftest import make_pekeris
from uacpy.models._checks import speed_bounds

#: Every propagation loss these guides reach stays below this; a TL above it
#: is a zero-field floor, not a level to compare. The RAM binary's ``outpt``
#: writes ``tl = -20*log10(|u| + eps) + 10*log10(r + eps)``
#: (``ramgeo1.5.f:421``, ``eps = 1e-20`` from ``:121``), so its zero sample
#: reads 400 dB plus the cylindrical term; uacpy's own no-energy level is
#: ``NO_ENERGY_DB`` (600 dB).
_PROPAGATION_LOSS_CEILING_DB = 200.0


class _FakeProc:
    """Stands in for a subprocess that exits 0 and writes no output file."""
    returncode = 0
    stdout = ''
    stderr = ''


# ─── Fixtures ──────────────────────────────────────────────────────────────


def _fluid_bottom():
    return BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1600.0, density=1.5, attenuation=0.5,
    )


def _fluid_layered_bottom():
    """A layered bottom with no shear — the regime RAMGEO is built for."""
    return SeabedColumn(
        layers=[
            SedimentLayer(
                thickness=15, sound_speed=1650, density=1.6, attenuation=0.4,
            ),
        ],
        halfspace=BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1900, density=1.9, attenuation=0.2,
        ),
    )


def _elastic_bottom():
    return SeabedColumn(
        layers=[
            SedimentLayer(
                thickness=20, sound_speed=1700, density=1.5,
                attenuation=0.5, shear_speed=400, shear_attenuation=1.0,
            ),
        ],
        halfspace=BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1900, density=2.0, attenuation=0.1,
            shear_speed=600, shear_attenuation=0.5,
        ),
    )


def _rough_altimetry():
    # Surface depression — ramsurf only models h <= 0.
    return [(0.0, 0.0), (1000.0, -2.0), (5000.0, 0.0)]


def _env(*, bottom, altimetry=None):
    return Environment(
        name='test', bathymetry=100.0, ssp=1500.0,
        bottom=bottom, altimetry=altimetry,
    )


def _collins_launch_grid(model, env, src, rcv, run_mode=RunMode.COHERENT_TL,
                         *, frequency=None, **run_kwargs):
    """One Collins launch of ``model.run(env, src, rcv, run_mode)`` — the
    launch nearest ``frequency``, or the only one — driven through the stage
    hooks on the settings ``run_settings`` resolves, and its output on the
    binary's own grid (``ram._collins.read_collins_grid``)."""
    from uacpy.models.base import StageInputs
    settings = model.run_settings(env, src, rcv, run_mode, **run_kwargs)
    grids = settings.engine.grids
    launch = (0 if frequency is None else int(np.argmin(
        [abs(g.frequency - frequency) for g in grids])))
    projected = model._project_environment(env)
    fm = model._setup_file_manager()
    try:
        inputs = StageInputs(
            work_dir=fm.work_dir, env=projected, source=src, receiver=rcv,
            settings=settings, launch=launch,
            prepared=model._prepare_launches(projected, settings))
        deck = model._write_input(inputs)
        model._launch(inputs, deck)
        return ram_collins.read_collins_grid(inputs,
                                             knobs=model._knob_record())
    finally:
        fm.finish()


# ─── Collins bottom-profile depth reference ────────────────────────────────


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestCollinsDepthReference:
    """ramgeo/ramsurf read bottom-profile depths as depth-below-seafloor:
    their ``matrc`` restarts the bottom-array index at ``ii=1`` on the grid
    point below the local seafloor (``ii=1; do i=iz+1,nz+2`` —
    ``ramgeo1.5.f:262-269``, ``ramsurf1.5.f:249-256``). rams0.5's ``matrc``
    indexes the same arrays absolutely (``lamb(i)`` over ``i=iz+1,ib+2``,
    ``rams0.5.f:491-498``), so its depths run from z=0. The segment builder
    must emit each convention."""

    # These pin the depth-frame rule in the geometric frame; the default
    # ``earth_curvature`` maps every deck depth by ``z/Re``.
    def _segments(self, kind):
        env = _env(bottom=_fluid_layered_bottom())     # 100 m water, 15 m layer
        model = RAM(verbose=False, earth_curvature=False)
        return ram_collins.collins_range_segments(
            env, kind, zmax=400.0, freq=250.0, knobs=model._knob_record())

    @pytest.mark.parametrize('kind', ['ramgeo', 'ramsurf'])
    def test_relative_for_ramgeo_ramsurf(self, kind):
        seg = self._segments(kind)[0]
        depths = [d for d, _ in seg['bottom_c']]
        assert depths[0] == pytest.approx(0.0)          # top of sediment
        assert depths[1] == pytest.approx(15.0)         # layer bottom
        assert max(depths) == pytest.approx(300.0)      # zmax - seafloor
        # layer speed then half-space speed
        assert seg['bottom_c'][0][1] == pytest.approx(1650.0)
        assert seg['bottom_c'][-1][1] == pytest.approx(1900.0)

    def test_absolute_for_rams(self):
        seg = self._segments('rams')[0]
        depths = [d for d, _ in seg['bottom_c']]
        assert depths[0] == pytest.approx(100.0)        # seafloor (absolute)
        assert depths[1] == pytest.approx(115.0)        # layer bottom
        assert max(depths) == pytest.approx(400.0)      # zmax (absolute)


@pytest.mark.requires_binary
class TestBackendScopedKnobWarnings:
    """Row 5 of ``ram.in`` holds ``ns rs`` on the fluid Collins codes and
    ``irot theta`` on rams0.5 — mutually exclusive, so overriding the pair
    the selected backend does not read is discarded silently unless warned.
    """

    @pytest.mark.parametrize('backend,kw,expect', [
        ('rams', dict(n_stability=5, stability_range=1234.0),
         'n_stability, stability_range'),
        ('rams', dict(rams_rotation_angle_deg=60.0), None),
        ('ramgeo', dict(rams_rotation_angle_deg=60.0, rams_rotation=False),
         'rams_rotation_angle_deg, rams_rotation'),
        ('ramgeo', dict(n_stability=5, stability_range=1234.0), None),
        ('mpirams', dict(rams_rotation_angle_deg=60.0), 'rams_rotation_angle_deg'),
        ('ramsurf', dict(rams_rotation=False), 'rams_rotation'),
        # A pin equal to the derived value is still a pin the run discards.
        ('ramgeo', dict(rams_rotation=True), 'rams_rotation'),
        ('rams', dict(rams_rotation=True), None),
        ('rams', dict(n_stability=1), 'n_stability'),
        ('ramgeo', dict(rams_dr_factor=5.0), 'rams_dr_factor'),
        ('mpirams', dict(rams_dr_factor=2.0), 'rams_dr_factor'),
        ('rams', dict(rams_dr_factor=2.0), None),
    ])
    def test_unreadable_knobs_warn(self, backend, kw, expect):
        m = RAM(verbose=False, **kw)
        with recorded_warnings() as w:
            m._note_settings_the_backend_ignores(backend)
        hits = [str(x.message) for x in w if 'ignores these' in str(x.message)]
        if expect is None:
            assert not hits, f"{backend} reads {kw} but warned: {hits}"
        else:
            assert any(expect in h for h in hits), \
                f"{backend} discards {kw} without warning; got {hits}"

    @pytest.mark.parametrize('rotation, said', [(False, 1), (None, 0)])
    def test_an_angle_beside_the_rotation_off_is_not_used(self, rotation,
                                                          said):
        # rams0.5 reads theta only in rpade, called when irot = 1.
        m = RAM(verbose=False, rams_rotation=rotation,
                rams_rotation_angle_deg=30.0)
        with recorded_warnings() as w:
            m._note_settings_the_backend_ignores('rams')
        hits = [x for x in w
                if 'rams_rotation_angle_deg is not used' in str(x.message)]
        assert len(hits) == said

    @pytest.mark.parametrize('backend', ['mpirams', 'ramgeo', 'ramsurf'])
    @pytest.mark.parametrize('n_stability, noticed', [(0, True), (1, False),
                                                      (None, False)])
    def test_a_stability_range_with_no_terms_is_noticed(self, backend,
                                                        n_stability, noticed):
        """Past ``rs`` the codes only set ``ns = 0`` (ramgeo1.5.f:368-371,
        mpiramS/src/ram.f90:250-253), so ``n_stability=0`` leaves the range
        nothing to do."""
        m = RAM(verbose=False, n_stability=n_stability,
                stability_range=1234.0)
        with recorded_warnings() as w:
            m._note_settings_the_backend_ignores(backend)
        hits = [str(x.message) for x in w
                if 'stability_range=1234 m' in str(x.message)]
        assert bool(hits) == noticed, hits


@pytest.mark.requires_binary
class TestDerivedStabilityKnobs:
    """``n_stability`` and ``rams_dr_factor`` default to ``None``: the
    derived value (1 stability term, ram.pdf p.3; a 5x rams step divisor,
    uacpy guidance) when unset, a set value used exactly; each grid of the
    run's record names the deck values it derived."""

    ENV = Environment(bathymetry=100.0, ssp=1500.0, bottom=_fluid_bottom())
    SRC = Source(depths=30.0, frequencies=100.0)
    RCV = Receiver(depths=[30.0], ranges=[1000.0, 2000.0])

    @pytest.mark.parametrize('backend', ['mpirams', 'ramgeo'])
    @pytest.mark.parametrize('pinned, written', [(None, 1), (0, 0), (2, 2)])
    def test_the_deck_carries_the_derived_or_pinned_stability_terms(
            self, tmp_path, backend, pinned, written):
        model = RAM(backend=backend, n_stability=pinned, dr=20.0, dz=0.5,
                    verbose=False, work_dir=str(tmp_path), cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            field = model.run(self.ENV, self.SRC, self.RCV)
        # The Padé order is Collins' sample deck's 8 when left at its
        # default (ram.pdf p.12 Fig. 2).
        assert model.n_pade == 8
        if backend == 'mpirams':
            line = (tmp_path / 'in.pe').read_text().splitlines()[6]
            assert line.split()[:2] == ['8', str(written)]
        else:
            row5 = (tmp_path / 'ramgeo.in').read_text().splitlines()[4]
            assert row5.split()[1:3] == ['8', str(written)]
        # The record names the count the deck carries.
        assert field.run_settings.engine.grids[0].n_stability == written

    def test_the_mpirams_record_names_the_sediment_deck_it_wrote(self,
                                                                tmp_path):
        """``n_sediment_points`` and the absorber floor of the record are
        the deck's ``nzs`` row and the last point of its attenuation row
        (``in.pe``, ``peramx.f90:151-153``)."""
        model = RAM(backend='mpirams', verbose=False, work_dir=str(tmp_path),
                    cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            field = model.run(self.ENV, self.SRC, self.RCV)
        lines = (tmp_path / 'in.pe').read_text().splitlines()
        grid = field.run_settings.engine.grids[0]
        assert grid.n_sediment_points == int(lines[17])
        assert grid.absorber_attenuation == (float(lines[21].split()[-1]),)

    _SHEAR = Environment(bathymetry=100.0, ssp=1500.0,
                         bottom=BoundaryProperties(
                             sound_speed=1800.0, shear_speed=400.0,
                             density=1.8, attenuation=0.5,
                             shear_attenuation=12.0))

    @pytest.mark.parametrize('backend, kw, expected', [
        ('mpirams', {}, dict(n_stability=1, rams_rotation=None,
                             n_sediment_points=1000,
                             absorber_attenuation=(10.0,))),
        ('ramgeo', {}, dict(n_stability=1, rams_rotation=None,
                            n_sediment_points=None,
                            absorber_attenuation=(10.0,))),
        ('ramgeo', {'absorber_attenuation': 20.0},
         dict(absorber_attenuation=(20.0,))),
        ('rams', {}, dict(n_stability=None, rams_rotation=True,
                          n_sediment_points=None,
                          absorber_attenuation=((10.0, 12.0),))),
        ('rams', {'rams_rotation': False}, dict(rams_rotation=False)),
    ])
    def test_the_grid_records_the_deck_values_it_derived(self, backend, kw,
                                                         expected):
        """Each grid names the stability terms, rotation flag, sediment
        points and absorber floors its deck carries (the floor: the larger
        of 10 dB/λ and the seabed's own, per wave on rams0.5), ``None``
        where the backend reads no such value."""
        env = self._SHEAR if backend == 'rams' else self.ENV
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            grid = RAM(backend=backend, verbose=False, **kw).run_settings(
                env, self.SRC, self.RCV).engine.grids[0]
        assert {name: getattr(grid, name) for name in expected} == expected

    @pytest.mark.parametrize('kw, searched', [({}, True),
                                              ({'accuracy': 1e-2}, True),
                                              ({'dr': 20.0, 'dz': 0.5},
                                               False)])
    def test_the_grid_records_the_search_that_chose_it(self, kw, searched):
        """The ε and θ the Lytaev search met; ``None`` for pinned
        steps."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = RAM(backend='ramgeo', verbose=False, **kw)
            grid = model.run_settings(self.ENV, self.SRC,
                                      self.RCV).engine.grids[0]
        if not searched:
            assert grid.search_accuracy is None
            assert grid.search_angle_max_deg is None
            return
        assert grid.search_accuracy >= kw.get('accuracy', 1e-3)
        assert 0.0 < grid.search_angle_max_deg <= 90.0
        # The fields are not knob names: a replay takes the grid steps.
        rebuilt = RAM.from_run_settings(
            model.run_settings(self.ENV, self.SRC, self.RCV))
        assert rebuilt.accuracy == kw.get('accuracy')

    def test_the_rams_step_divisor_is_derived_or_pinned(self):
        from uacpy.models.ram._grid import DEFAULT_RAMS_DR_FACTOR
        assert DEFAULT_RAMS_DR_FACTOR == 5.0
        elastic = Environment(bathymetry=100.0, ssp=1500.0,
                              bottom=BoundaryProperties(
                                  sound_speed=1700.0, density=1.8,
                                  attenuation=0.5, shear_speed=400.0))
        steps = {}
        for factor in (None, 5.0, 50.0):
            m = RAM(backend='rams', rams_dr_factor=factor, verbose=False)
            # The λ/5 cap (1500/(5·100) = 3 m) sits above 10/5 = 2 m.
            steps[factor] = ram_grid.tighten_rams_dr(
                elastic, 100.0, 10.0, 'rams', c0_pe=1600.0, c_min=1500.0,
                c_min_all=1500.0, c_max_all=1700.0, max_range=2000.0,
                knobs=m._knob_record(), log=m._log)
        assert steps[None] == steps[5.0] == pytest.approx(10.0 / 5.0)
        assert steps[50.0] == pytest.approx(10.0 / 50.0)

    def test_a_divisor_beside_a_pinned_rams_step_is_named_unused(self):
        notices = []
        ram_grid.warn_if_pinned_rams_dr_factor_is_unused(
            'rams', notices=notices,
            knobs=RAM(backend='rams', rams_dr_factor=5.0, dr=1.0,
                      verbose=False)._knob_record())
        assert [n for n in notices if 'rams_dr_factor=5' in n.message
                and 'not used' in n.message]
        for kw in (dict(rams_dr_factor=5.0), dict(dr=1.0)):
            quiet = []
            ram_grid.warn_if_pinned_rams_dr_factor_is_unused(
                'rams', notices=quiet,
                knobs=RAM(backend='rams', verbose=False, **kw)._knob_record())
            assert not quiet, kw


# ─── Backend selection (no binary needed) ─────────────────────────────────


@pytest.mark.requires_binary  # constructs RAM (resolves its binary) to probe select_backend
class TestBackendSelection:
    """Pure-Python dispatch logic — no native binaries required."""

    def test_fluid_flat_simple_selects_mpirams(self):
        # A simple half-space fluid bottom auto-routes to mpiramS (no layer
        # geometry for ramgeo to track).
        env = _env(bottom=_fluid_bottom())
        assert RAM(verbose=False, dr=20.0, dz=2.0).select_backend(env) == 'mpirams'

    def test_fluid_flat_layered_narrowband_selects_ramgeo(self):
        env = _env(bottom=_fluid_layered_bottom())
        ram = RAM(verbose=False, dr=20.0, dz=2.0)
        assert ram.select_backend(env, RunMode.COHERENT_TL) == 'ramgeo'
        # run_mode=None defaults to the COHERENT_TL choice
        assert ram.select_backend(env) == 'ramgeo'

    def test_fluid_flat_layered_broadband_stays_mpirams(self):
        env = _env(bottom=_fluid_layered_bottom())
        ram = RAM(verbose=False, dr=20.0, dz=2.0)
        assert ram.select_backend(env, RunMode.BROADBAND) == 'mpirams'
        assert ram.select_backend(env, RunMode.TIME_SERIES) == 'mpirams'

    def test_ramgeo_accepts_forced_simple_bottom(self):
        # ramgeo runs on a plain half-space when forced: the writer emits its
        # two breakpoints.
        env = _env(bottom=_fluid_bottom())
        assert RAM(verbose=False, dr=20.0, dz=2.0,
                   backend='ramgeo').select_backend(env) == 'ramgeo'

    def test_backend_override_forces_choice(self):
        env = _env(bottom=_fluid_layered_bottom())
        assert RAM(verbose=False, dr=20.0, dz=2.0,
                   backend='mpirams').select_backend(env) == 'mpirams'
        assert RAM(verbose=False, dr=20.0, dz=2.0,
                   backend='ramgeo').select_backend(env) == 'ramgeo'

    def test_backend_override_unknown_raises(self):
        with pytest.raises(ConfigurationError, match="not a known backend"):
            RAM(verbose=False, dr=20.0, dz=2.0, backend='nope')

    def test_backend_override_fluid_on_elastic_raises(self):
        env = _env(bottom=_elastic_bottom())
        for bk in ('mpirams', 'ramgeo', 'ramsurf'):
            with pytest.raises(ConfigurationError, match="fluid PE"):
                RAM(verbose=False, dr=20.0, dz=2.0,
                    backend=bk).select_backend(env)

    def test_backend_override_flat_on_rough_raises(self):
        env = _env(bottom=_fluid_bottom(), altimetry=_rough_altimetry())
        for bk in ('mpirams', 'ramgeo', 'rams'):
            with pytest.raises(ConfigurationError, match="flat pressure-release"):
                RAM(verbose=False, dr=20.0, dz=2.0,
                    backend=bk).select_backend(env)

    def test_backend_override_ramsurf_needs_altimetry(self):
        env = _env(bottom=_fluid_bottom())  # flat
        with pytest.raises(ConfigurationError, match="variable surface"):
            RAM(verbose=False, dr=20.0, dz=2.0,
                backend='ramsurf').select_backend(env)

    def test_elastic_flat_selects_rams(self):
        env = _env(bottom=_elastic_bottom())
        assert RAM(verbose=False, dr=20.0, dz=2.0).select_backend(env) == 'rams'

    def test_fluid_rough_selects_ramsurf(self):
        env = _env(bottom=_fluid_bottom(), altimetry=_rough_altimetry())
        assert RAM(verbose=False, dr=20.0, dz=2.0).select_backend(env) == 'ramsurf'

    def test_elastic_rough_raises_not_implemented(self):
        env = _env(bottom=_elastic_bottom(), altimetry=_rough_altimetry())
        with pytest.raises(UnsupportedFeatureError, match="elastic bottom \\+ sea-surface altimetry"):
            RAM(verbose=False, dr=20.0, dz=2.0).select_backend(env)


# ─── Every auto-dispatch choice can write its own deck ─────────────────────


class _SolverStopped(Exception):
    """Raised in place of the solver subprocess once the deck is on disk."""


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestDispatchedDeckIsWritable:
    """Each ``select_backend`` auto-branch lands on a backend whose
    deck-writing path accepts the very environment that routed there.

    The routing table (above) and the writers are tested separately; this
    is the coupling between them: dispatch once routed a slower-than-water
    seabed to mpiramS while mpiramS's own ``.sed`` writer refused it two
    layers down, so examples 05/16 died inside their handlers with a
    ConfigurationError no routing-only test could see. ``_run_subprocess``
    is replaced with a sentinel, so each case runs env-shaping, validation
    and the deck write — everything up to the solver — without a march."""

    SRC = Source(depths=25.0, frequencies=100.0)
    RCV = Receiver(depths=[50.0], ranges=[2000.0])

    # Input-deck filename each binary hardcodes (mirrors _collins_in_name).
    _DECK_NAME = {'mpirams': 'in.pe', 'ramgeo': 'ramgeo.in',
                  'rams': 'rams.in', 'ramsurf': 'ram.in'}

    def _written_deck(self, env, tmp_path, monkeypatch, *, expect,
                      run_mode=RunMode.COHERENT_TL, **run_kwargs):
        def stop(model_self, *args, **kwargs):
            raise _SolverStopped()

        monkeypatch.setattr(RAM, '_run_subprocess', stop)
        ram = RAM(work_dir=str(tmp_path), cleanup=False, verbose=False)
        assert ram.select_backend(env, run_mode) == expect
        with pytest.raises(_SolverStopped), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ram.run(env, self.SRC, self.RCV, run_mode=run_mode, **run_kwargs)
        deck = tmp_path / self._DECK_NAME[expect]
        assert deck.is_file() and deck.stat().st_size > 0
        return deck

    def test_fluid_flat_simple_writes_the_mpirams_deck(
            self, tmp_path, monkeypatch):
        self._written_deck(_env(bottom=_fluid_bottom()), tmp_path,
                           monkeypatch, expect='mpirams')

    def test_fluid_flat_layered_writes_the_ramgeo_deck(
            self, tmp_path, monkeypatch):
        self._written_deck(_env(bottom=_fluid_layered_bottom()), tmp_path,
                           monkeypatch, expect='ramgeo')

    def test_elastic_flat_writes_the_rams_deck(self, tmp_path, monkeypatch):
        self._written_deck(_env(bottom=_elastic_bottom()), tmp_path,
                           monkeypatch, expect='rams')

    def test_fluid_rough_writes_the_ramsurf_deck(self, tmp_path, monkeypatch):
        self._written_deck(
            _env(bottom=_fluid_bottom(), altimetry=_rough_altimetry()),
            tmp_path, monkeypatch, expect='ramsurf')

    def test_layered_broadband_writes_the_mpirams_deck(
            self, tmp_path, monkeypatch):
        # Broadband stays on mpiramS (native multi-frequency sweep) even
        # for the layered bottom that COHERENT_TL routes to ramgeo.
        self._written_deck(
            _env(bottom=_fluid_layered_bottom()), tmp_path, monkeypatch,
            expect='mpirams', run_mode=RunMode.BROADBAND,
            frequencies=np.linspace(75.0, 125.0, 5))

    def test_slower_than_water_halfspace_stays_writable_on_mpirams(
            self, tmp_path, monkeypatch):
        # cp = 1450 under 1500 water routes to mpiramS, whose inline
        # sediment column (range_dependent_sediment=0) carries the negative offsets.
        env = _env(bottom=BoundaryProperties(
            acoustic_type='half-space', sound_speed=1450.0,
            density=1.5, attenuation=0.3))
        self._written_deck(env, tmp_path, monkeypatch, expect='mpirams')

    def test_slower_than_water_rd_bottom_writes_a_legal_sed_file(
            self, tmp_path, monkeypatch):
        # The once-broken case: a range-dependent slower-than-water bottom
        # goes through write_mpirams_sediment (range_dependent_sediment=1), whose '-1 range'
        # header sentinel refuses any profile record leading with a
        # negative token — before the surface control point was clamped,
        # this raised ConfigurationError on the mpiramS path dispatch
        # itself had chosen.
        env = _env(bottom=Bottom.from_halfspaces(
            np.array([0.0, 2000.0]),
            sound_speed=np.array([1450.0, 1460.0]),
            density=np.array([1.5, 1.6]),
            attenuation=np.array([0.5, 0.5])))
        self._written_deck(env, tmp_path, monkeypatch, expect='mpirams')
        lines = (tmp_path / 'sediment.sed').read_text().splitlines()
        assert lines
        # Each profile is 4 records: '-1 range' header, cs, rho, attn.
        # peramx counts profiles by testing every record's first token for
        # < 0, so the headers must be the only negative-leading records.
        headers = [i for i, ln in enumerate(lines)
                   if float(ln.split()[0]) < 0]
        assert headers == [0, 4]


@pytest.mark.requires_binary
class TestCollinsProfilesStartAtTheSource:
    """A bathymetry or altimetry whose first sample sits past the source is
    held constant back to r=0, the way ``env.bathymetry.eval`` and the
    mpiramS deck do. The Collins binaries carry no node of their own at r=0
    and ``updat`` (``ramgeo1.5.f:348-350``) runs the FIRST segment's slope
    backward over every range below the second node, so the written deck
    has to carry the origin node itself."""

    SRC = Source(depths=25.0, frequencies=100.0)
    RCV = Receiver(depths=[20.0, 50.0], ranges=[400.0, 3000.0])
    BOTTOM = BoundaryProperties(acoustic_type='half-space', sound_speed=1700.0,
                                density=1.7, attenuation=0.5)
    SLOPE = [(500.0, 100.0), (4500.0, 140.0)]

    @classmethod
    def _env(cls, bathymetry, altimetry=None):
        return Environment(name='slope', bathymetry=bathymetry, ssp=1500.0,
                           bottom=cls.BOTTOM, altimetry=altimetry)

    @classmethod
    def _deck(cls, env, work_dir, monkeypatch, kind):
        def stop(model_self, *args, **kwargs):
            raise _SolverStopped()

        monkeypatch.setattr(RAM, '_run_subprocess', stop)
        ram = RAM(backend=kind, dr=10.0, dz=0.5, work_dir=str(work_dir),
                  cleanup=False, verbose=False)
        with pytest.raises(_SolverStopped), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ram.run(env, cls.SRC, cls.RCV)
        return (work_dir / ram_collins.collins_in_name(kind)).read_bytes()

    def test_the_ramgeo_deck_carries_the_origin_node(self, tmp_path,
                                                     monkeypatch):
        implicit = self._deck(self._env(self.SLOPE), tmp_path / 'a',
                              monkeypatch, 'ramgeo')
        explicit = self._deck(self._env([(0.0, 100.0)] + self.SLOPE),
                              tmp_path / 'b', monkeypatch, 'ramgeo')
        assert implicit == explicit

    def test_the_ramsurf_surface_carries_the_origin_node(self):
        env = self._env(100.0, altimetry=[(500.0, -2.0), (4500.0, 0.0)])
        surface = ram_grid.ramsurf_surface_nodes(
            env, knobs=RAM(backend='ramsurf', verbose=False)._knob_record())
        assert surface[0] == (0.0, surface[1][1])
        assert surface[1][0] == 500.0

    def test_the_marched_field_is_the_constant_extension(self):
        fields = []
        for bathymetry in (self.SLOPE, [(0.0, 100.0)] + self.SLOPE):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fields.append(np.asarray(RAM(
                    backend='ramgeo', dr=10.0, dz=0.5, verbose=False).run(
                    self._env(bathymetry), self.SRC, self.RCV).dB))
        assert np.all(np.isfinite(fields[0]))
        np.testing.assert_allclose(fields[0], fields[1], atol=1e-9, rtol=0.0)


# ─── SeabedColumn → piecewise ────────────────────────────────────────────


class TestPiecewiseBreakpoints:

    def test_two_layers_emit_step_function(self):
        lb = SeabedColumn(
            layers=[
                SedimentLayer(thickness=10, sound_speed=1550,
                              density=1.3, attenuation=0.5),
                SedimentLayer(thickness=20, sound_speed=1650,
                              density=1.7, attenuation=0.3),
            ],
            halfspace=BoundaryProperties(
                acoustic_type='half-space',
                sound_speed=1800, density=2.0, attenuation=0.1,
            ),
        )
        bp = ram_seabed.piecewise_breakpoints(
            lb,
            seafloor_depth=100, zmax=200,
            properties=('sound_speed', 'density', 'attenuation'),
        )
        depths = [d for d, _ in bp['sound_speed']]
        values = [v for _, v in bp['sound_speed']]
        # Three layers (two sediment + halfspace), each emits two breakpoints
        # at top/bottom with the same value
        assert depths == [100, 110, 110, 130, 130, 200]
        assert values == [1550, 1550, 1650, 1650, 1800, 1800]

    def test_elastic_properties_round_trip(self):
        lb = SeabedColumn(
            layers=[SedimentLayer(thickness=5, sound_speed=1700,
                                  density=1.6, attenuation=0.4,
                                  shear_speed=350, shear_attenuation=1.5)],
            halfspace=BoundaryProperties(
                acoustic_type='half-space',
                sound_speed=2000, density=2.2, attenuation=0.2,
                shear_speed=700, shear_attenuation=0.3,
            ),
        )
        bp = ram_seabed.piecewise_breakpoints(
            lb,
            seafloor_depth=50, zmax=200,
            properties=('shear_speed', 'shear_attenuation'),
        )
        # Shear speed step from 350 → 700 across the sediment / half-space boundary
        assert bp['shear_speed'][1] == (55.0, 350.0)
        assert bp['shear_speed'][2] == (55.0, 700.0)
        assert bp['shear_attenuation'][1] == (55.0, 1.5)
        assert bp['shear_attenuation'][2] == (55.0, 0.3)

    def test_missing_property_defaults_to_zero(self):
        # SedimentLayer without explicit shear → 0.0 emitted
        lb = SeabedColumn(
            layers=[SedimentLayer(thickness=5, sound_speed=1600,
                                  density=1.5, attenuation=0.5)],
            halfspace=BoundaryProperties(
                acoustic_type='half-space',
                sound_speed=1800, density=2.0, attenuation=0.1),
        )
        bp = ram_seabed.piecewise_breakpoints(
            lb,
            seafloor_depth=50, zmax=200,
            properties=('shear_speed',),
        )
        assert all(v == 0.0 for _, v in bp['shear_speed'])


# ─── Writer round-trip ────────────────────────────────────────────────────


class TestRamInWriter:

    def test_ramsurf_kind_includes_surface_block(self, tmp_path):
        out = tmp_path / 'ram.in'
        write_ram_in(
            str(out), kind='ramsurf',
            frequency=100.0, zs=50.0, zr_line=50.0,
            rmax_march=5000.0, dr=10.0, range_decimation=2,
            zmax=400.0, dz=1.0, depth_decimation=2, zmplt=200.0,
            c0=1500.0, n_pade=4,
            surface=[(0.0, 0.0), (5000.0, 0.0)],
            bathymetry=[(0.0, 100.0), (5000.0, 100.0)],
            range_segments=[dict(
                range=0.0,
                water_ssp=[(0.0, 1500.0), (100.0, 1500.0)],
                bottom_c=[(0.0, 1600.0), (400.0, 1600.0)],
                bottom_rho=[(0.0, 1.5), (400.0, 1.5)],
                bottom_attn=[(0.0, 0.5), (400.0, 0.5)],
            )],
        )
        text = out.read_text()
        # surface block + bathy + 4 profile blocks = 6 terminators
        assert text.count('-1 -1') == 6

    def test_rams_kind_uses_irot_theta_and_six_profiles(self, tmp_path):
        out = tmp_path / 'rams.in'
        write_ram_in(
            str(out), kind='rams',
            frequency=100.0, zs=50.0, zr_line=50.0,
            rmax_march=5000.0, dr=10.0, range_decimation=2,
            zmax=400.0, dz=1.0, depth_decimation=2, zmplt=200.0,
            c0=1500.0, n_pade=4, rams_rotation=1, rams_rotation_angle_deg=45.0,
            bathymetry=[(0.0, 100.0), (5000.0, 100.0)],
            range_segments=[dict(
                range=0.0,
                water_ssp=[(0.0, 1500.0), (100.0, 1500.0)],
                bottom_c=[(0.0, 1600.0), (400.0, 1600.0)],
                bottom_cs=[(0.0, 400.0), (400.0, 400.0)],
                bottom_rho=[(0.0, 1.5), (400.0, 1.5)],
                bottom_attn=[(0.0, 0.5), (400.0, 0.5)],
                bottom_attns=[(0.0, 1.0), (400.0, 1.0)],
            )],
        )
        text = out.read_text()
        # Row 5 for rams carries (irot, theta) — note 45 instead of 0
        assert '1500 4 1 45\n' in text
        # bath + 6 profile blocks (cw, cp, cs, rho, attnp, attns) = 7 terminators
        assert text.count('-1 -1') == 7

    def test_the_rotation_defaults_are_the_ones_the_rams_model_writes(self):
        """Left unset, the writer's (irot, theta) are RAM(backend='rams')'s
        own unset values: rotation on, 45°."""
        import inspect
        from uacpy.models.ram._stability import (
            DEFAULT_RAMS_ROTATION, RAMS_DEFAULT_THETA_DEG)
        params = inspect.signature(write_ram_in).parameters
        assert params['rams_rotation_angle_deg'].default == RAMS_DEFAULT_THETA_DEG
        assert params['rams_rotation'].default == int(DEFAULT_RAMS_ROTATION)

    def test_ramgeo_kind_is_fluid_flat(self, tmp_path):
        """ramgeo = ramsurf format minus the surface block, no shear: row-5
        carries (ns, rs) and there are only 4 profile blocks per range."""
        out = tmp_path / 'ramgeo.in'
        write_ram_in(
            str(out), kind='ramgeo',
            frequency=100.0, zs=50.0, zr_line=50.0,
            rmax_march=5000.0, dr=10.0, range_decimation=2,
            zmax=400.0, dz=1.0, depth_decimation=2, zmplt=200.0,
            c0=1500.0, n_pade=4, n_stability=1, stability_range=0.0,
            bathymetry=[(0.0, 100.0), (5000.0, 100.0)],
            range_segments=[dict(
                range=0.0,
                water_ssp=[(0.0, 1500.0), (100.0, 1500.0)],
                bottom_c=[(0.0, 1600.0), (400.0, 1600.0)],
                bottom_rho=[(0.0, 1.5), (400.0, 1.5)],
                bottom_attn=[(0.0, 0.5), (400.0, 0.5)],
            )],
        )
        text = out.read_text()
        # Row 5 carries (ns, rs) — fluid, no irot/theta
        assert '1500 4 1 0\n' in text
        # bathy + 4 profile blocks (cw, cp, rho, attnp) = 5 terminators; no
        # surface block (cf. ramsurf's 6).
        assert text.count('-1 -1') == 5

    def test_rams_requires_shear_profiles(self, tmp_path):
        out = tmp_path / 'rams.in'
        with pytest.raises(ConfigurationError, match="bottom_cs and bottom_attns"):
            write_ram_in(
                str(out), kind='rams',
                frequency=100.0, zs=50.0, zr_line=50.0,
                rmax_march=5000.0, dr=10.0, range_decimation=2,
                zmax=400.0, dz=1.0, depth_decimation=2, zmplt=200.0,
                c0=1500.0, n_pade=4,
                bathymetry=[(0.0, 100.0), (5000.0, 100.0)],
                range_segments=[dict(
                    range=0.0,
                    water_ssp=[(0.0, 1500.0)],
                    bottom_c=[(0.0, 1600.0)],
                    bottom_rho=[(0.0, 1.5)],
                    bottom_attn=[(0.0, 0.5)],
                )],
            )


class TestMpiramsDeckUnits:
    """The units split of the mpiramS decks (docs/guide/io.md §'What
    converts'): the SSP file's profile-header range axis is km
    (``peramx.f90:240`` multiplies it back by 1000), while the bathymetry
    and output-range files are read unscaled in metres. Deck-level, no
    binary."""

    def test_ssp_profile_headers_are_km_and_pairs_metres(self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_ssp
        out = tmp_path / 'ssp.dat'
        write_mpirams_ssp(
            out,
            depths=np.array([0.0, 100.0]),
            sound_speed=np.array([[1500.0, 1520.0], [1490.0, 1480.0]]),
            ranges=np.array([0.0, 3000.0]),
        )
        lines = out.read_text().splitlines()
        headers = [ln.split() for ln in lines if ln.startswith('-1')]
        assert [float(h[1]) for h in headers] == [0.0, 3.0], (
            f"SSP range headers must be km: {headers}")
        pairs = [ln.split() for ln in lines if not ln.startswith('-1')]
        # depth/speed pairs stay in metres / m/s.
        assert float(pairs[1][0]) == 100.0
        assert float(pairs[1][1]) == 1490.0

    def test_bathymetry_file_is_metres_unscaled(self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_bathymetry
        out = tmp_path / 'bth.dat'
        write_mpirams_bathymetry(out, ranges=np.array([0.0, 5000.0]),
                                 depths=np.array([100.0, 220.0]))
        rows = [[float(v) for v in ln.split()]
                for ln in out.read_text().splitlines()]
        assert rows == [[0.0, 100.0], [5000.0, 220.0]], (
            "bathymetry rows must be range(m) depth(m), no km conversion")

    def test_output_ranges_file_is_metres_unscaled(self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_ranges
        out = tmp_path / 'ranges.dat'
        write_mpirams_ranges(out, ranges=np.array([500.0, 4500.0]))
        values = [float(ln) for ln in out.read_text().split()]
        assert values == [500.0, 4500.0]


# ─── Integration: each Collins binary end-to-end ─────────────────────────


@pytest.mark.requires_binary
class TestCollinsBinaries:
    """Exercise the actual rams0.5 / ramsurf1.5 binaries via the wrapper.
    Skipped automatically when the binaries are not built."""

    def _src_rcv(self):
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(
            depths=np.array([25.0, 50.0, 75.0]),
            ranges=np.linspace(500.0, 5000.0, 20),
        )
        return src, rcv

    def test_ramsurf_rough_surface_runs_clean(self):
        env = _env(bottom=_fluid_bottom(), altimetry=_rough_altimetry())
        src, rcv = self._src_rcv()
        ram = RAM(verbose=False, dr=20.0, dz=2.0)
        result = ram.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert isinstance(result, Field)
        assert result.backend == 'ramsurf'
        assert result.data.shape == (3, 20)
        assert np.all(np.isfinite(result.data))
        # Sensible TL range (no gain, bounded loss)
        assert 0 < result.dB.min() < 60
        assert result.dB.max() < 200

    def test_rams_elastic_runs(self):
        env = _env(bottom=_elastic_bottom())
        src, rcv = self._src_rcv()
        ram = RAM(verbose=False, dr=20.0, dz=2.0)
        result = ram.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert isinstance(result, Field)
        assert result.backend == 'rams'
        assert result.data.shape == (3, 20)
        assert np.all(np.isfinite(result.data))

    def test_ramgeo_layered_runs(self):
        """A fluid layered Pekeris auto-routes to RAMGEO and gives a sane,
        finite, bounded TL field."""
        env = _env(bottom=_fluid_layered_bottom())
        src, rcv = self._src_rcv()
        result = RAM(verbose=False, dr=20.0, dz=1.0).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert isinstance(result, Field)
        assert result.backend == 'ramgeo'
        assert result.data.shape == (3, 20)
        assert np.all(np.isfinite(result.data))
        assert 0 < result.dB.min() < 80
        assert result.dB.max() < 200

    def test_ramgeo_agrees_with_mpirams(self):
        """RAMGEO and mpiramS are independent PE codes; on the same fluid
        layered Pekeris their TL envelopes should agree closely."""
        env = _env(bottom=_fluid_layered_bottom())
        src, rcv = self._src_rcv()
        geo = RAM(verbose=False, dr=20.0, dz=1.0, backend='ramgeo').run(
            env, src, rcv)
        mpi = RAM(verbose=False, dr=20.0, dz=1.0, backend='mpirams').run(
            env, src, rcv)
        d = np.abs(geo.dB - mpi.dB)
        # The bound is loose because two independent PE codes discretise a
        # 15 m layer differently, and still discriminating because the thing
        # under test — ramgeo reading bottom depths from the local seafloor,
        # mpiramS from z=0 (see TestCollinsDepthReference) — misplaces the
        # whole sub-bottom by the water depth when it is wrong.
        assert np.nanmedian(d) < 3.0

    def test_ramgeo_broadband_runs(self):
        """A forced ramgeo serves BROADBAND via its complex-envelope patch —
        capability parity with rams0.5 / ramsurf1.5."""
        env = _env(bottom=_fluid_layered_bottom())
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([25.0, 50.0, 75.0]),
                       ranges=np.linspace(500.0, 5000.0, 20))
        # Smoke test (type/shape/finite only): a coarse grid keeps it cheap.
        f = RAM(verbose=False, n_pade=6, dr=8.0, dz=1.0, zmax=200.0,
                q_factor=2.0, record_duration=2.0, backend='ramgeo').run(
            env, src, rcv, run_mode=RunMode.BROADBAND)
        assert isinstance(f, Field)
        assert f.backend == 'ramgeo'
        assert f.phase_reference == 'travelling_wave'
        assert f.data.ndim == 3 and f.frequencies.size > 1
        assert np.all(np.isfinite(f.data))

    @pytest.mark.slow
    def test_mpirams_broadband_rd_ssp_short_range(self):
        """BROADBAND with a range-dependent SSP at rmax < 5 km must not take
        mpiramS's horizontal_interpolation=1 path (nrp=nint(rmax/10000)=0 → zero-length allocate
        → SIGABRT); the 2-D ssp.dat already carries the per-range profiles."""
        from uacpy.core.ssp import SoundSpeedProfile
        ssp = SoundSpeedProfile.from_2d(
            depths=[0.0, 50.0, 100.0], ranges=[0.0, 1500.0, 3000.0],
            matrix=np.array([[1500.0, 1505.0, 1510.0],
                             [1495.0, 1500.0, 1505.0],
                             [1490.0, 1495.0, 1500.0]]))
        env = Environment(name='rd', bathymetry=100.0, ssp=ssp,
                          bottom=_fluid_bottom())
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([30.0, 60.0]),
                       ranges=np.linspace(500.0, 3000.0, 10))
        f = RAM(verbose=False, n_pade=6, dr=8.0, dz=1.0, zmax=200.0,
                q_factor=2.0, record_duration=2.0, backend='mpirams').run(
            env, src, rcv, run_mode=RunMode.BROADBAND)
        assert isinstance(f, Field)
        assert np.all(np.isfinite(f.data))

    @pytest.mark.slow
    def test_mpirams_broadband_below_domain_depth_is_nan(self):
        """A receiver depth below the PE domain must come back NaN in
        BROADBAND, matching the COHERENT_TL below-domain convention — not a
        plausible-looking edge-extrapolated H(f)."""
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([50.0, 300.0]),   # 300 m > zmax=200
                       ranges=np.linspace(500.0, 3000.0, 10))
        with pytest.warns(UserWarning, match="below the model's resolvable"):
            f = RAM(verbose=False, n_pade=6, dr=8.0, dz=1.0, zmax=200.0,
                    q_factor=2.0, record_duration=2.0, backend='mpirams').run(
                env, src, rcv, run_mode=RunMode.BROADBAND)
        assert np.all(np.isfinite(f.data[0]))            # in-domain row
        assert np.all(np.isnan(f.data[1].real))          # below-domain row

    @pytest.mark.slow
    def test_collins_backend_broadband_returns_transfer_function(self):
        """ramsurf BROADBAND emits the patched complex envelope and the
        wrapper assembles an engineering travelling-wave H(f), tagged
        identically to mpiramS so synthesize_time_series treats both
        backends the same."""
        env = _env(bottom=_fluid_bottom(), altimetry=_rough_altimetry())
        src, rcv = self._src_rcv()
        # Smoke test (type/shape/finite only): a coarse grid keeps it cheap.
        ram = RAM(verbose=False, n_pade=6, dr=8.0, dz=1.0, zmax=200.0,
                  q_factor=2.0, record_duration=2.0)
        f = ram.run(env, src, rcv, run_mode=RunMode.BROADBAND)
        assert isinstance(f, Field)
        assert f.backend == 'ramsurf'
        assert f.phase_reference == 'travelling_wave'
        # Shape: (n_d, n_r, n_f) — trailing axis is variable.
        assert f.data.ndim == 3
        assert f.data.shape[0] == len(rcv.depths)
        assert f.data.shape[1] == len(rcv.ranges)
        assert f.data.shape[2] == f.frequencies.size
        assert f.frequencies.size > 1
        assert np.all(np.isfinite(f.data))

    def test_collins_backend_time_series_requires_waveform(self):
        env = _env(bottom=_fluid_bottom(), altimetry=_rough_altimetry())
        src, rcv = self._src_rcv()
        ram = RAM(verbose=False, dr=20.0, dz=2.0)
        with pytest.raises(ConfigurationError, match="source_waveform"):
            ram.run(env, src, rcv, run_mode=RunMode.TIME_SERIES)


# ─── Per-backend pinned TL on Pekeris waveguide ─────────────────────────────


@pytest.mark.requires_binary
@pytest.mark.slow
class TestRamPekerisReference:
    """Per-backend pinned-TL agreement against Kraken on a Pekeris waveguide.

    Cross-model RMSE tests average over a window and can hide localized
    errors; this asserts agreement at specific (range, depth) sample
    points for each of the three RAM dispatcher backends. Kraken is the
    reference (mode sum on Pekeris is essentially the analytical
    solution).

    ``tol_dB`` bounds a *method* difference, not numerical noise: a Padé
    PE and an exact mode sum part company by genuine wide-angle error, which
    grows with the water/seabed speed contrast. Measured 2026-09-19 over the
    sample window: mpiramS 0.54 dB, ramgeo/ramsurf 0.37 dB, rams0.5 on the
    elastic seabed 1.35 dB — so the fluid backends take 1.5 dB and the
    elastic one 2.0 dB, each below a factor-2 power error (3.01 dB).
    :class:`TestMpiramsAutoGridIsAccurateEnough` holds the auto grid to the
    same 1.5 dB as a pinned one.
    """

    _SRC_DEPTH = 36.0
    _SRC_FREQ = 50.0
    _RCV_DEPTHS = np.array([20.0, 36.0, 80.0])
    _RCV_RANGES = np.linspace(500.0, 8000.0, 200)
    # Probe windows are 600 m wide so the median over the window smooths
    # out modal interference fringes — the test catches envelope-level
    # disagreements (wrapper bugs in scaling, attenuation, or carrier
    # bake-in) rather than fringe-phase offsets between PE and modes.
    _PROBE_WINDOWS = ((1500.0, 2100.0), (3500.0, 4100.0), (6500.0, 7100.0))
    _PROBE_DEPTHS = (20.0, 36.0)

    def _src_rcv(self):
        src = Source(depths=self._SRC_DEPTH, frequencies=self._SRC_FREQ)
        rcv = Receiver(depths=self._RCV_DEPTHS, ranges=self._RCV_RANGES)
        return src, rcv

    def _kraken_reference(self, env, src, rcv):
        from uacpy.models import Kraken
        return Kraken(verbose=False).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL,
        )

    def _window_median_tl(self, field, depth, r_lo, r_hi):
        ranges = np.asarray(field.ranges)
        depths = np.asarray(field.depths)
        zi = int(np.argmin(np.abs(depths - depth)))
        mask = (ranges >= r_lo) & (ranges <= r_hi)
        tl_strip = field.dB[zi, mask]
        return float(np.median(tl_strip[np.isfinite(tl_strip)]))

    def _assert_window_agreement(self, ram_field, ref_field, tol_dB, label):
        for (r_lo, r_hi) in self._PROBE_WINDOWS:
            for z in self._PROBE_DEPTHS:
                tl_ram = self._window_median_tl(ram_field, z, r_lo, r_hi)
                tl_ref = self._window_median_tl(ref_field, z, r_lo, r_hi)
                assert np.isfinite(tl_ram), (
                    f"{label}: NaN median in z={z}, r=[{r_lo},{r_hi}]"
                )
                assert abs(tl_ram - tl_ref) < tol_dB, (
                    f"{label}: window-median TL mismatch at z={z} m, "
                    f"r=[{r_lo},{r_hi}] m — RAM={tl_ram:.2f} dB, "
                    f"ref={tl_ref:.2f} dB, tol={tol_dB} dB"
                )

    def test_mpirams_pekeris_fluid(self):
        """``dr`` is pinned so this measures the wrapper — scaling,
        attenuation, carrier bake-in — against Kraken, not the auto grid.
        The auto grid has its own defect, pinned in
        :class:`TestMpiramsAutoGridIsAccurateEnough`; leaving it in here would
        conflate a grid-selection error with a wrapper error."""
        env = _env(bottom=BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0, density=1.7, attenuation=0.5,
        ))
        src, rcv = self._src_rcv()
        ram_field = RAM(verbose=False, dr=20.0).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL,
        )
        assert ram_field.backend == 'mpirams'
        ref_field = self._kraken_reference(env, src, rcv)
        self._assert_window_agreement(
            ram_field, ref_field, tol_dB=1.5, label='mpirams',
        )

    def test_rams_pekeris_elastic(self):
        env = _env(bottom=_elastic_bottom())
        src, rcv = self._src_rcv()
        ram_field = RAM(verbose=False).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL,
        )
        assert ram_field.backend == 'rams'
        ref_field = self._kraken_reference(env, src, rcv)
        self._assert_window_agreement(
            ram_field, ref_field, tol_dB=2.0, label='rams0.5',
        )

    def test_ramsurf_pekeris_flat_altimetry(self):
        # Flat altimetry triggers ramsurf dispatch on a fluid Pekeris;
        # answer should still match Kraken within the same tolerance as
        # mpiramS since the surface is undeformed.
        bottom = BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0, density=1.7, attenuation=0.5,
        )
        env_ram = _env(
            bottom=bottom,
            altimetry=[(0.0, 0.0), (10000.0, 0.0)],
        )
        env_ref = _env(bottom=bottom)
        src, rcv = self._src_rcv()
        ram_field = RAM(verbose=False).run(
            env_ram, src, rcv, run_mode=RunMode.COHERENT_TL,
        )
        assert ram_field.backend == 'ramsurf'
        ref_field = self._kraken_reference(env_ref, src, rcv)
        self._assert_window_agreement(
            ram_field, ref_field, tol_dB=1.5, label='ramsurf1.5',
        )


@pytest.mark.requires_binary  # runs rams
def test_rams_elastic_field_is_physical_on_a_fast_shear_seabed():
    """A fast-shear elastic seabed yields a physical field on the auto grid.

    The Collins elastic march stays convergent because the shear wavelength
    bounds Δz (:func:`rams_dz_shear_cap`); on a grid coarser than λ_s/8 it
    diverges instead, and the wrapper then clamps the wreckage to 200 dB. So
    the discriminating assertions are that nothing is clamped and nothing is
    non-finite — not merely that TL is non-negative.
    """
    import uacpy
    el = uacpy.BoundaryProperties(sound_speed=1800.0, density=2.0,
                                  attenuation=0.1, shear_speed=800.0,
                                  shear_attenuation=0.2)
    env = uacpy.Environment(bathymetry=200.0, ssp=1500.0,
                            bottom=uacpy.Bottom([uacpy.SeabedColumn([], el)]))
    src = Source(depths=50.0, frequencies=100.0)
    rcv = Receiver(depths=np.linspace(10, 190, 8), ranges=np.linspace(500, 6000, 20))
    with recorded_warnings() as caught:
        tl = np.asarray(RAM(backend='rams').compute_field(env, src, rcv).dB)
    assert not [w for w in caught
                if 'unphysically negative' in str(w.message)], \
        "the march diverged and the field was clamped"
    assert np.isfinite(tl).all(), "no sample may be NaN/inf"
    assert (tl >= 0).all(), "TL must be >= 0 (no field gain)"
    assert not (tl == 200.0).any(), "no sample may sit on the clamp"


@pytest.mark.requires_binary  # runs the Collins binaries
class TestCollinsArrayLimits:
    """Overrunning a Collins binary's fixed arrays must raise before launch.

    All three are locally enlarged over upstream and all three ``stop`` with a
    diagnostic on an overrun, but they exit before writing ``tl.grid``, so the
    failure otherwise reaches the caller as a ``FileFormatError`` about a
    truncated file. ``mz`` is consumed at different rates: rams0.5 interleaves
    the elastic field vector (2*nz+4), the fluid codes use nz+2.
    """

    @staticmethod
    def _env(n_points):
        from uacpy.core.environment import Bathymetry
        # The track ends at the farthest receiver: the deck carries only the
        # nodes the march reaches, so every node here is written.
        r = np.linspace(0.0, 5000.0, n_points)
        d = 200.0 + 10.0 * np.sin(r / 3000.0)
        return Environment(
            name='rd', bathymetry=Bathymetry(ranges=r, depths=d), ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1800.0, density=1.8,
                                      attenuation=0.5, shear_speed=300.0))

    @staticmethod
    def _fluid_env():
        return make_pekeris(name='flat', bathymetry=200.0, sound_speed=1800.0)

    def test_rams_rejects_more_bathymetry_points_than_mr(self):
        from uacpy.core.exceptions import ConfigurationError
        src = Source(depths=50.0, frequencies=50.0)
        rcv = Receiver(depths=100.0, ranges=np.array([5000.0]))
        with pytest.raises(ConfigurationError, match="mr=505"):
            RAM(verbose=False, backend='rams').run(self._env(600), src, rcv)

    @pytest.mark.parametrize('kind,mz', [('ramgeo', 20002), ('rams', 40004)])
    def test_pinned_dz_past_mz_is_rejected(self, kind, mz):
        """A pinned ``dz`` bypasses the MAX_DEPTH_POINTS cap, so nz can exceed
        mz. The binary stops with 'Need to increase parameter mz', writes no
        output, and the reader then reports a truncated tl.grid — the mz bound
        has to be caught before launch instead."""
        from uacpy.core.exceptions import ConfigurationError
        src = Source(depths=50.0, frequencies=50.0)
        rcv = Receiver(depths=100.0, ranges=np.array([5000.0]))
        env = self._env(5) if kind == 'rams' else self._fluid_env()
        with pytest.raises(ConfigurationError, match=f"mz={mz}"):
            RAM(verbose=False, backend=kind, dz=0.005).run(env, src, rcv)

    def test_auto_dz_past_mz_is_coarsened_not_rejected(self):
        """An auto-picked grid is uacpy's own choice, so a bound it cannot meet
        is coarsened with a warning rather than raised (same policy as
        MAX_DEPTH_POINTS). Reachable with a pinned zmax and an auto dz."""
        m = RAM(verbose=False, backend='ramgeo', zmax=100000.0)
        with pytest.warns(UserWarning, match="fit the binary's depth arrays"):
            dr, dz, zmax = ram_collins.resolve_collins_grid(
                self._fluid_env(), 50.0, 'ramgeo', 5000.0, None, None, None,
                knobs=m._knob_record(), log=m._log)
        needed, mz, _ = ram_collins.collins_mz_budget('ramgeo', zmax)
        assert needed(dz) <= mz

    def test_the_auto_dz_fits_mz_in_the_frame_the_deck_is_written_in(
            self, monkeypatch):
        """``mz`` bounds the deck's depth grid, and the deck is written in
        the flat-earth frame (``ram._domain.deck_depth``: 2000 m -> 2000.31
        m). A fit measured on the geometric ``zmax`` therefore lands 1-3
        slots over ``mz`` once the deck's own ``nz = zmax/dz - 0.5`` is
        counted, and ``ram._collins.check_collins_array_limits`` then refuses
        a grid uacpy chose itself. The seafloor here is placed so the
        seafloor alignment leaves the fitted dz within a slot of the bound,
        which is where a geometric-frame fit overruns."""
        zmax = 2000.0
        m = RAM(verbose=False, backend='ramgeo', zmax=zmax)
        monkeypatch.setattr(
            'uacpy.models.ram._grid.optimize_grid_relaxing',
            lambda **kw: (SimpleNamespace(dr=10.0, dz=0.05), kw['eps0'], kw['theta0']))
        env = Environment(
            name='deep-domain', bathymetry=100.005, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1600.0, density=1.5,
                                      attenuation=0.5))
        with pytest.warns(UserWarning, match="fit the binary's depth arrays"):
            _dr, dz, zmax_out = ram_collins.resolve_collins_grid(
                env, 1000.0, 'ramgeo', 5000.0, None, None, None,
                knobs=m._knob_record(), log=m._log)
        assert zmax_out == zmax
        needed, mz, _ = ram_collins.collins_mz_budget(
            'ramgeo', ram_domain.deck_depth(zmax, knobs=m._knob_record()))
        assert needed(dz) <= mz, (needed(dz), mz)
        ram_collins.check_collins_array_limits('ramgeo', dz,
                                               ram_domain.deck_depth(
            zmax, knobs=m._knob_record()),
                                      [(0.0, 100.005), (5000.0, 100.005)])

    def test_a_fitted_dz_past_the_rams_shear_cap_is_refused(self):
        """The shear cap outranks the depth-array fit.

        ``ram._grid.compute_grid_lytaev`` tightens an elastic ``dz`` to
        ``λ_s/14`` because a coarser grid makes the elastic march DIVERGE
        (measured 134 dB against OASES at 0.55 λ_s on Collins 1991 example D,
        against 0.83 dB at λ_s/14). Coarsening past that cap to fit ``mz``
        hands back a grid that produces no usable answer, so it is refused.
        Measured: 3000 m domain, 300 Hz, c_s=300 m/s — the fit wants 0.1564 m,
        the cap is 0.0714 m, and this used to return the coarser value with two
        warnings that contradicted each other and named neither the cap nor the
        divergence.
        """
        from uacpy.core.exceptions import ConfigurationError
        env = Environment(
            name='deep-elastic', bathymetry=3000.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1800.0, density=2.0,
                                      attenuation=0.1, shear_speed=300.0,
                                      shear_attenuation=0.5))
        m = RAM(verbose=False, backend='rams')
        with pytest.raises(ConfigurationError, match=r"shear wavelength"):
            ram_collins.resolve_collins_grid(env, 300.0, 'rams', 3000.0,
                                    None, None, None, knobs=m._knob_record(),
                                    log=m._log)

    def test_the_refusal_names_the_cap_and_the_fitted_value(self):
        from uacpy.core.exceptions import ConfigurationError
        env = Environment(
            name='deep-elastic', bathymetry=3000.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1800.0, density=2.0,
                                      attenuation=0.1, shear_speed=300.0,
                                      shear_attenuation=0.5))
        m = RAM(verbose=False, backend='rams')
        with pytest.raises(ConfigurationError,
                           match='the elastic march needs dz') as excinfo:
            ram_collins.fit_dz_to_mz(env, 'rams', 0.02, 3000.0, freq=300.0,
                                     knobs=m._knob_record())
        text = str(excinfo.value)
        assert '0.0714' in text                      # λ_s/14 at 300 m/s, 300 Hz
        assert 'mz=40004' in text
        assert 'c_s=300' in text
        # every preset carries its shear: the remedy names the fluid routes
        assert 'env.without_shear()' in text
        assert "from_preset(name, elastic=False)" in text

    def test_an_elastic_preset_past_the_cap_is_told_the_fluid_routes(self):
        """The default 'sand' preset is elastic (c_s 110 m/s); at 4 kHz its
        λ_s/14 cap does not fit rams0.5's depth arrays, and the refusal
        names env.without_shear() / from_preset(name, elastic=False)."""
        from uacpy.core.exceptions import ConfigurationError
        env = Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
        with pytest.raises(ConfigurationError,
                           match='the elastic march needs dz') as excinfo:
            with recorded_warnings():
                RAM(verbose=False).run_settings(
                    env, Source(depths=50.0, frequencies=4000.0),
                    Receiver(depths=[50.0], ranges=[500.0, 1000.0]))
        assert 'env.without_shear()' in str(excinfo.value)

    def test_a_band_refusal_names_the_lowest_bin_that_sized_the_domain(self):
        """A rams band sizes its automatic zmax at its lowest bin; the
        refusal names that bin and frequencies= beside zmax=."""
        from uacpy.core.exceptions import ConfigurationError
        env = Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
        with pytest.raises(ConfigurationError,
                           match='the elastic march needs dz') as excinfo:
            with recorded_warnings():
                RAM(verbose=False).run_settings(
                    env, Source(depths=30.0, frequencies=100.0),
                    Receiver(depths=[30.0, 70.0], ranges=[1000.0, 2000.0]),
                    run_mode=RunMode.BROADBAND,
                    frequencies=np.linspace(5.8, 277.0, 28))
        text = str(excinfo.value)
        assert "sized for the band's lowest bin (5.8 Hz)" in text
        assert 'Start the band higher with frequencies=' in text
        assert 'pin a smaller zmax=' in text
        assert 'absorber_width_wavelengths' not in text

    def test_a_fitted_dz_inside_the_shear_cap_is_coarsened_not_refused(self):
        """The refusal must not swallow the ordinary case: when the fit lands
        at or under the cap there is nothing to refuse and the existing
        coarsening warning still fires."""
        env = Environment(
            name='fast-shear', bathymetry=3000.0, ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1800.0, density=2.0,
                                      attenuation=0.1, shear_speed=3000.0,
                                      shear_attenuation=0.5))
        m = RAM(verbose=False, backend='rams')
        with pytest.warns(UserWarning, match="fit the binary's depth arrays"):
            dz = ram_collins.fit_dz_to_mz(env, 'rams', 0.02, 3000.0, freq=50.0,
                                          knobs=m._knob_record())
        assert dz > 0.02

    def test_a_fluid_backend_is_not_capped_by_shear(self):
        # rams_dz_shear_cap returns 0 for a fluid env, and ramgeo never reads
        # shear at all, so only the rams branch can refuse.
        with pytest.warns(UserWarning, match="fit the binary's depth arrays"):
            dz = ram_collins.fit_dz_to_mz(
                self._fluid_env(), 'ramgeo', 0.005, 3000.0, freq=300.0,
                knobs=RAM(verbose=False, backend='ramgeo')._knob_record())
        assert dz > 0.005

    def test_broadband_auto_dz_is_coarsened_like_narrowband(self):
        """The broadband sweep hands its own Lytaev ``dz`` down as an
        override; that is still uacpy's choice, so it is coarsened to fit
        ``mz`` rather than raising a ConfigurationError telling the user to
        coarsen a value they never pinned."""
        env = Environment(
            name='deep-slope',
            bathymetry=[(0.0, 50.0), (10000.0, 5000.0)], ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1700.0, density=1.7,
                                      attenuation=0.5))
        src = Source(depths=25.0, frequencies=500.0)
        rcv = Receiver(depths=np.array([100.0]),
                       ranges=np.array([5000.0, 10000.0]))
        m = RAM(verbose=False, backend='ramgeo', q_factor=50.0, record_duration=0.02)
        with pytest.warns(UserWarning, match="fit the binary's depth arrays"):
            field = m.run(env, src, rcv, run_mode=RunMode.BROADBAND)
        needed, mz, _ = ram_collins.collins_mz_budget('ramgeo',
                                                      field.run_settings.engine.grids[-1].zmax)
        assert needed(field.run_settings.engine.grids[0].dz) <= mz

    def test_broadband_pinned_dz_past_mz_is_rejected(self):
        """Coarsening applies only to an auto grid; a pinned ``dz`` the
        binary cannot hold is still an error the caller must resolve."""
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.core.run_settings import RunMode
        src = Source(depths=50.0, frequencies=50.0)
        rcv = Receiver(depths=100.0, ranges=np.array([5000.0]))
        with pytest.raises(ConfigurationError, match="mz=20002"):
            RAM(verbose=False, backend='ramgeo', dz=0.005,
                q_factor=50.0, record_duration=0.2).run(self._fluid_env(), src, rcv,
                                   run_mode=RunMode.BROADBAND)

    def test_broadband_path_also_checks_the_limits(self):
        """The narrowband entry point is not the only way in — the broadband
        sweep calls the per-frequency runner directly."""
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.core.run_settings import RunMode
        src = Source(depths=50.0, frequencies=np.array([40.0, 50.0, 60.0]))
        rcv = Receiver(depths=100.0, ranges=np.array([5000.0]))
        with pytest.raises(ConfigurationError, match="mr=505"):
            RAM(verbose=False, backend='rams').run(
                self._env(600), src, rcv, run_mode=RunMode.BROADBAND)

    def test_mz_consumption_rate_matches_the_fortran_indexing(self):
        """rams0.5 interleaves the elastic field vector, so it indexes 2*nz+4
        where the fluid codes index nz+2. Getting this factor wrong understates
        rams' depth capacity by 2x.

        Anchored on the *upstream* field-array initialisation loop
        (``rams0.5.f:154``, ``ramsurf1.5.f:140``, ``ramgeo1.5.f:155``) as well
        as the ``.gt.mz`` guard, because rams0.5's guard is itself a uacpy
        addition (third_party/MODIFICATIONS.md) and cannot vouch for the rate
        on its own."""
        import re
        from pathlib import Path
        from uacpy.models.ram._collins import _COLLINS_ARRAY_LIMITS
        root = Path(__file__).resolve().parents[1] / 'third_party'
        srcs = {'rams': root / 'ramsurf' / 'rams0.5.f',
                'ramsurf': root / 'ramsurf' / 'ramsurf1.5.f',
                'ramgeo': root / 'ramgeo' / 'ramgeo1.5.f'}
        for kind, path in srcs.items():
            if not path.exists():
                pytest.skip(f"{path.name} not vendored here")
            lim = _COLLINS_ARRAY_LIMITS[kind]
            expected = (f"{lim['nz_factor']}*nz+{lim['nz_pad']}"
                        if lim['nz_factor'] != 1 else f"nz+{lim['nz_pad']}")
            text = path.read_text(errors='ignore')
            guard = re.search(r'if\(([^)]*nz[^)]*)\.gt\.mz\)', text)
            assert guard, f"no mz bounds check in {path.name}"
            assert guard.group(1).replace(' ', '') == expected, (
                f"{path.name} guards {guard.group(1)!r}, table says {expected!r}")
            init = re.search(r'do +\d+ +i=1,(\d?\*?nz\+\d)\n +u\(i\)', text)
            assert init, f"no field-array init loop in {path.name}"
            assert init.group(1).replace(' ', '') == expected, (
                f"{path.name} initialises u to {init.group(1)!r}, "
                f"table says {expected!r}")

    def test_limit_table_matches_the_vendored_sources(self):
        """The table must track the actual ``parameter (mr=…)`` declarations."""
        import re
        from pathlib import Path
        from uacpy.models.ram._collins import _COLLINS_ARRAY_LIMITS
        root = Path(__file__).resolve().parents[1] / 'third_party'
        srcs = {'rams': root / 'ramsurf' / 'rams0.5.f',
                'ramsurf': root / 'ramsurf' / 'ramsurf1.5.f',
                'ramgeo': root / 'ramgeo' / 'ramgeo1.5.f'}
        for kind, path in srcs.items():
            if not path.exists():
                pytest.skip(f"{path.name} not vendored here")
            m = re.search(r'parameter\s*\(mr=(\d+),mz=(\d+)',
                          path.read_text(errors='ignore'))
            assert m, f"could not find array dims in {path.name}"
            assert _COLLINS_ARRAY_LIMITS[kind]['mr'] == int(m.group(1))
            assert _COLLINS_ARRAY_LIMITS[kind]['mz'] == int(m.group(2))


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestTheRotationAngleIsRecordedWhereADeckReadsIt:
    """rams0.5 reads its Padé rotation angle on row 5, where ramgeo and
    ramsurf read their stability terms (``c0, np, ns, rs``,
    ``ramgeo1.5.f:108``, ``ramsurf1.5.f:80``): the fluid code's grid records
    no angle, the elastic one the angle its deck carries."""

    _SRC = Source(depths=50.0, frequencies=100.0)
    _RCV = Receiver(depths=[50.0], ranges=[1000.0, 2000.0])

    def test_a_fluid_deck_records_no_angle(self):
        with recorded_warnings():
            model = RAM(backend='ramgeo', verbose=False)
            grid = model.run_settings(make_pekeris(), self._SRC,
                                      self._RCV).engine.grids[0]
        assert grid.rams_rotation_angle_deg is None
        assert 'rotation angle' not in grid.summary()

    def test_an_elastic_deck_records_its_angle(self):
        with recorded_warnings():
            grid = RAM(backend='rams', verbose=False).run_settings(
                make_pekeris(shear_speed=400.0, shear_attenuation=0.5),
                self._SRC, self._RCV).engine.grids[0]
        assert grid.rams_rotation_angle_deg == pytest.approx(
            ram_stability.RAMS_DEFAULT_THETA_DEG)


@pytest.mark.requires_binary
class TestRamsRotatedPadeScalar:
    """``ram._stability.rams_rot0`` mirrors rams0.5's ``rpade``
    (``rams0.5.f:859-892``), the Milinazzo–Zala–Brooke (JASA 101, 1997)
    rotated-Padé square root the elastic PE marches with. The paper
    documents the properties asserted here: α = 0 is "equivalent to real
    Padé coefficients" (§IV.B, Fig. 10) so no rotation means ``rot0 = 1``
    exactly; the rotated branch introduces decay of the evanescent spectrum,
    never growth (§II–III), so ``Im(rot0) > 0`` — ``g0 = exp(i k0 Δr rot0)``
    then has ``|g0| < 1``; and "rotation of the branch cut to higher angles
    implies higher-order coefficients are necessary" (§IV.B), i.e. at fixed
    α the residual ``|rot0 - 1|`` — the rotation's artificial attenuation of
    the *propagating* value √1 — shrinks as ``np`` grows."""

    @staticmethod
    def _model(n_pade=4, rotation=True):
        return RAM(verbose=False, n_pade=n_pade, rams_rotation=rotation)

    def test_zero_rotation_is_exactly_one(self):
        assert ram_stability.rams_rot0(
            45.0, knobs=self._model(rotation=False)._knob_record()) == 1.0 + 0.0j
        assert ram_stability.rams_rot0(
            1e-9,
            knobs=self._model()._knob_record()) == pytest.approx(1.0 + 0.0j)

    def test_rotation_decays_and_never_grows(self):
        for theta in (5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0):
            rot0 = ram_stability.rams_rot0(theta,
                                           knobs=self._model()._knob_record())
            assert rot0.imag > 0.0, (
                f"theta={theta}: Im(rot0)={rot0.imag} would make "
                f"g0 = exp(i k0 dr rot0) grow along the march")

    def test_higher_order_recovers_the_exact_square_root(self):
        residuals = [abs(
            ram_stability.rams_rot0(
                45.0, knobs=self._model(n_pade=n)._knob_record()) - 1.0)
                     for n in (2, 4, 6, 8, 10)]
        assert all(a > b for a, b in zip(residuals, residuals[1:]))
        assert residuals[-1] < 1e-12


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
def test_forcing_rams_on_a_fluid_bottom_is_rejected():
    """rams0.5 is the elastic PE; on a fluid bottom every node has
    ``mub = rhob·cs² = 0`` (``rams0.5.f:204``) and its fluid–solid
    interface rows divide by it (``:593-600``).

    ``ram._dispatch.validate_forced_backend`` therefore rejects each Collins
    backend when its defining feature is absent: ramsurf without altimetry,
    rams without shear. Auto-dispatch never routes fluid to rams, so only
    ``backend='rams'`` can reach it.
    """
    from uacpy.core.exceptions import ConfigurationError
    fluid = Environment(
        name='f', bathymetry=200.0, ssp=1500.0,
        bottom=BoundaryProperties(acoustic_type='half-space',
                                  sound_speed=1800.0, density=1.8,
                                  attenuation=0.5))
    src = Source(depths=50.0, frequencies=100.0)
    rcv = Receiver(depths=100.0, ranges=np.array([1000.0]))

    assert RAM(verbose=False).select_backend(fluid) != 'rams'
    with pytest.raises(ConfigurationError, match="elastic PE"):
        RAM(verbose=False, backend='rams').run(fluid, src, rcv)

    # With shear present, rams is both auto-selected and functional.
    elastic = Environment(
        name='e', bathymetry=200.0, ssp=1500.0,
        bottom=BoundaryProperties(acoustic_type='half-space',
                                  sound_speed=1800.0, density=1.8,
                                  attenuation=0.5, shear_speed=300.0))
    assert RAM(verbose=False).select_backend(elastic) == 'rams'
    tl = np.asarray(RAM(verbose=False, backend='rams').run(
        elastic, src, rcv).dB).ravel()
    assert np.all(np.isfinite(tl)) and np.all(tl < 150.0), tl


@pytest.mark.requires_binary
class TestRamsRefusesAZeroShearTopLayer:
    """``rams0.5.f:593-600`` divides by the shear modulus of the first
    sediment node below the seafloor, so a top layer left at the
    ``SedimentLayer`` default ``shear_speed=0`` over an elastic half-space
    ("sediment over rock") makes every sample NaN; no grid setting helps.
    Dispatch refuses it, on both the automatic and the forced path. A
    zero-shear layer deeper in the stack is marched fine (the solid-layer
    rows only difference the modulus), so only layer 0 is tested."""

    HALFSPACE = BoundaryProperties(
        acoustic_type='half-space', sound_speed=2400.0, density=2.2,
        attenuation=0.1, shear_speed=1000.0, shear_attenuation=0.2)

    @classmethod
    def _env(cls, *shear_speeds):
        layers = [SedimentLayer(thickness=20.0, sound_speed=1600.0 + 50.0 * i,
                                density=1.6, attenuation=0.5, shear_speed=cs,
                                shear_attenuation=0.5 if cs else 0.0)
                  for i, cs in enumerate(shear_speeds)]
        return _env(bottom=SeabedColumn(layers=layers, halfspace=cls.HALFSPACE))

    def test_a_zero_shear_top_layer_is_refused_at_dispatch(self):
        with pytest.raises(ConfigurationError, match=r"rams0\.5\.f:593-600"):
            RAM(verbose=False).select_backend(self._env(0.0))

    def test_the_forced_backend_is_refused_the_same_way(self):
        with pytest.raises(ConfigurationError, match=r"rams0\.5\.f:593-600"):
            RAM(verbose=False, backend='rams').select_backend(self._env(0.0))

    def test_the_refusal_names_both_ways_out(self):
        with pytest.raises(ConfigurationError,
                           match='cannot march this seabed') as excinfo:
            RAM(verbose=False).select_backend(self._env(0.0))
        text = str(excinfo.value)
        assert 'shear_speed > 0' in text
        assert 'ramgeo' in text

    def test_a_sheared_top_layer_dispatches_to_rams(self):
        assert RAM(verbose=False).select_backend(self._env(200.0)) == 'rams'

    def test_a_zero_shear_second_layer_dispatches_to_rams(self):
        assert RAM(verbose=False).select_backend(
            self._env(200.0, 0.0)) == 'rams'


@pytest.mark.requires_binary
class TestTheNonFiniteSampleNoteNamesFastShearOnly:
    """The NaN-sample warning's rams note fires only when a shear speed
    exceeds the PE reference speed ``c0`` — the case where the rotated
    march loses accuracy fastest — and names both speeds."""

    @staticmethod
    def _env(shear_speed):
        return _env(bottom=BoundaryProperties(
            acoustic_type='half-space', sound_speed=1800.0, density=2.0,
            attenuation=0.1, shear_speed=shear_speed, shear_attenuation=0.2))

    @staticmethod
    def _warning_for(env):
        raw = {'tl': np.array([[60.0, np.nan]]), 'ranges': np.array([100.0, 200.0]),
               'frequency': 100.0, 'pcomplex': np.ones((1, 2), dtype=complex)}
        with recorded_warnings() as caught:
            model = RAM(verbose=False)
            ram_collins.mark_non_finite_collins_samples(
                raw, env, 'rams', knobs=model._knob_record())
        texts = [str(w.message) for w in caught if 'NaN/inf' in str(w.message)]
        assert len(texts) == 1
        return texts[0]

    def test_a_slow_shear_seabed_gets_no_fast_shear_note(self):
        text = self._warning_for(self._env(300.0))
        assert 'reference speed' not in text and 'fast shear' not in text

    def test_a_shear_speed_above_c0_is_named(self):
        env = self._env(3000.0)
        model = RAM(verbose=False)
        c0 = ram_domain.resolve_c0(env, knobs=model._knob_record())
        assert 3000.0 > c0
        text = self._warning_for(env)
        assert 'reference speed' in text
        assert '3000 m/s' in text


@pytest.mark.requires_binary  # runs the Collins binaries
class TestCollinsArrayBoundaries:
    """The Fortran reads N pairs *plus* the ``-1 -1`` terminator into index
    N+1 before testing ``i.gt.mr`` (ramgeo1.5.f:146, ramsurf1.5.f:131), and the
    writer may append one more point to reach the last receiver — so the guard
    must bound what is actually written, not ``env.bathymetry.n_ranges``."""

    @staticmethod
    def _bathy_env(n):
        from uacpy.core.environment import Bathymetry
        # Ends at the farthest receiver, so the deck writes every node.
        r = np.linspace(0.0, 5000.0, n)
        d = 200.0 + 10.0 * np.sin(r / 3000.0)
        return Environment(
            name='b', bathymetry=Bathymetry(ranges=r, depths=d), ssp=1500.0,
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1800.0, density=1.8,
                                      attenuation=0.5))

    _SRC = staticmethod(lambda: Source(depths=50.0, frequencies=50.0))
    _RCV = staticmethod(lambda: Receiver(depths=100.0, ranges=np.array([5000.0])))

    def test_bathymetry_at_the_boundary_raises_not_truncated_read(self):
        """504 written points + terminator == mr fits; 505 does not, and
        must be refused here rather than surface downstream as a truncated
        ``tl.grid``."""
        from uacpy.core.exceptions import ConfigurationError
        m = RAM(verbose=False, backend='ramgeo', timeout=600)
        tl = np.asarray(m.run(self._bathy_env(504), self._SRC(), self._RCV()).dB)
        assert np.all(np.isfinite(tl))
        with pytest.raises(ConfigurationError, match="mr=505"):
            RAM(verbose=False, backend='ramgeo', timeout=600).run(
                self._bathy_env(505), self._SRC(), self._RCV())

    def test_ramsurf_altimetry_count_is_guarded(self):
        """ramsurf1.5.f:82-88 reads the surface into rsrf(mr)/zsrf(mr) with no
        bounds check of its own, so an over-long altimetry silently returns a
        ~430 dB null field (or segfaults) instead of raising."""
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.core.environment import Altimetry
        r = np.linspace(0.0, 5000.0, 600)
        env = Environment(
            name='a', bathymetry=200.0, ssp=1500.0,
            altimetry=Altimetry(ranges=r, heights=np.full(r.size, -2.0)),
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1800.0, density=1.8,
                                      attenuation=0.5))
        with pytest.raises(ConfigurationError, match="mr=505"):
            RAM(verbose=False, backend='ramsurf', timeout=600).run(
                env, self._SRC(), self._RCV())


@pytest.mark.requires_binary
class TestUpslopeSubBottomIsNotStale:
    """mpiramS rebuilds its sub-bottom arrays when the seafloor index moves.

    ``profl`` fills them at absolute depth indices and ``matrc`` reads them at
    the current ``iz``, so deferring the rebuild leaves a band of seabed
    carrying water sound speed below a *rising* seafloor. Downslope is immune
    (the stale band lands above ``iz``), so the two slopes agreeing is the
    signature of a correct sub-bottom.
    """

    @staticmethod
    def _wedge(depths):
        from uacpy.core.environment import Bathymetry
        r = np.linspace(0.0, 6000.0, 61)
        return Environment(
            name='wedge', ssp=1500.0,
            bathymetry=Bathymetry(ranges=r, depths=depths),
            bottom=BoundaryProperties(acoustic_type='half-space',
                                      sound_speed=1700.0, density=1.7,
                                      attenuation=0.5))

    def _disagreement(self, depths):
        env = self._wedge(depths)
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=[30.0, 70.0],
                       ranges=np.linspace(500.0, 5000.0, 19))
        kw = dict(dr=10.0, dz=0.5, zmax=500.0, timeout=600, verbose=False)
        a = np.asarray(RAM(backend='mpirams', **kw).run(env, src, rcv).dB)
        b = np.asarray(RAM(backend='ramgeo', **kw).run(env, src, rcv).dB)
        return np.abs(a - b)

    def test_upslope_agrees_with_ramgeo(self):
        up = self._disagreement(np.linspace(200.0, 100.0, 61))
        assert np.nanmedian(up) < 1.5, (
            f"mpiramS vs ramgeo median {np.nanmedian(up):.2f} dB on an upslope "
            f"wedge — the sub-bottom is stale below the rising seafloor")

    def test_upslope_and_downslope_are_symmetric(self):
        up = np.nanmedian(self._disagreement(np.linspace(200.0, 100.0, 61)))
        down = np.nanmedian(self._disagreement(np.linspace(100.0, 200.0, 61)))
        assert abs(up - down) < 1.0, (
            f"upslope {up:.2f} dB vs downslope {down:.2f} dB — a one-sided "
            f"error is the sub-bottom staleness signature")


@pytest.mark.requires_binary  # runs every RAM backend
class TestBackendIndependentResultShape:
    """``Field.kind`` must not depend on which backend auto-dispatch picked."""

    _FLUID = BoundaryProperties(acoustic_type='half-space', sound_speed=1700.0,
                                density=1.7, attenuation=0.5)

    def _run(self, **env_kw):
        env = _env(bottom=self._FLUID, **env_kw)
        src = Source(depths=25.0, frequencies=50.0)
        rcv = Receiver(depths=np.arange(10.0, 90.0, 10.0),
                       ranges=np.arange(500.0, 5000.0, 500.0))
        return RAM(verbose=False).run(env, src, rcv,
                                      run_mode=RunMode.COHERENT_TL)

    def test_mpirams_and_collins_agree_on_kind_and_phase_reference(self):
        mpirams = self._run()
        collins = self._run(altimetry=[(0.0, 0.0), (10000.0, 0.0)])
        assert mpirams.backend == 'mpirams' and collins.backend == 'ramsurf'
        for f in (mpirams, collins):
            assert f.kind == 'pressure'
            assert np.iscomplexobj(f.data)
            assert f.phase_reference == 'travelling_wave'

    def test_the_two_backends_agree_on_level(self):
        """A flat altimetry only changes the binary, not the physics."""
        a, b = np.asarray(self._run().dB), np.asarray(
            self._run(altimetry=[(0.0, 0.0), (10000.0, 0.0)]).dB)
        ok = np.isfinite(a) & np.isfinite(b)
        assert np.nanmedian(np.abs(a[ok] - b[ok])) < 1.0

    def test_collins_tl_reproduces_the_binary_grid(self):
        """Deriving TL from the complex envelope must not shift the level.

        Interpolating the complex field instead of its modulus biases the
        median by ~4 dB, because opposite-phase lobes cancel across an
        interference null. Resampling the modulus leaves a residual well
        under 0.1 dB — linear interpolation of |ψ| and of log|ψ| are not the
        same operation — which is negligible against the 1–2 dB tolerances
        the cross-model benchmarks use."""
        env = _env(bottom=self._FLUID,
                   altimetry=[(0.0, 0.0), (10000.0, 0.0)])
        src = Source(depths=25.0, frequencies=50.0)
        rcv = Receiver(depths=np.arange(1.0, 99.0, 1.0),
                       ranges=np.arange(100.0, 10000.0, 50.0))
        m = RAM(verbose=False)
        field = m.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        raw = _collins_launch_grid(m, env, src, rcv)
        from uacpy.acoustics import resample_depth_range
        native = resample_depth_range(
            np.asarray(raw['tl'], float), raw['depths'], raw['ranges'],
            rcv.depths.astype(float), rcv.ranges.astype(float))
        got = np.asarray(field.dB)
        # Compare where the binary's own TL is unclamped; the near-source
        # samples the divergence clamp rewrites are not a level comparison.
        ok = (np.isfinite(native) & np.isfinite(got)
              & (native > 0.0) & (native < _PROPAGATION_LOSS_CEILING_DB))
        assert abs(float(np.median(got[ok] - native[ok]))) < 0.15


class TestDivergedSamplesDoNotContaminateNeighbours:
    """A PE sample the march failed to solve is no data, and interpolating
    it as a zero is worse than dropping it: the zero is a real pressure,
    so every receiver cell whose stencil touches one comes back finite and
    credible. ``ram._interp.interp_envelope_to_receiver_grid``, the regrid
    of the Collins backends, therefore lets NaN through wherever a NaN
    sample carries weight; a receiver on a sample reads that sample alone,
    whatever its neighbours hold."""

    @staticmethod
    def _grid_with_a_diverged_patch():
        depths = np.linspace(0.0, 100.0, 5)
        ranges = np.linspace(100.0, 500.0, 5)
        field = np.full((5, 5), 1e-3 + 0.0j)
        field[2, 2] = np.nan          # the march failed here
        return depths, ranges, field

    @staticmethod
    def _read(depth, rng):
        from uacpy.models.ram._interp import interp_envelope_to_receiver_grid
        depths, ranges, field = (
            TestDivergedSamplesDoNotContaminateNeighbours
            ._grid_with_a_diverged_patch())
        return interp_envelope_to_receiver_grid(
            depths, ranges, field, np.array([depth]), np.array([rng]),
            carrier_rate=0.01).ravel()[0]

    def test_a_diverged_sample_marks_its_neighbours_no_data(self):
        # On it, between it and a neighbour in depth, in range, and both.
        for depth, rng in ((50.0, 300.0), (37.5, 300.0), (50.0, 250.0),
                           (37.5, 250.0)):
            assert np.isnan(self._read(depth, rng)), (
                f"a receiver reading the failed sample at {depth} m, "
                f"{rng} m came back finite")

    def test_cells_away_from_the_failure_keep_their_value(self):
        assert self._read(0.0, 100.0) == pytest.approx(1e-3)
        assert self._read(87.5, 450.0) == pytest.approx(1e-3)

    def test_a_receiver_on_a_sample_next_to_the_failure_reads_the_sample(self):
        # On the sample a row above the failed one, and on the one a column
        # before it: the failed sample carries no weight there.
        assert self._read(25.0, 300.0) == pytest.approx(1e-3)
        assert self._read(50.0, 200.0) == pytest.approx(1e-3)

    def test_outside_the_written_grid_is_no_data(self):
        assert np.isnan(self._read(-1.0, 300.0))
        assert np.isnan(self._read(50.0, 501.0))


@pytest.mark.requires_binary
class TestCollinsBroadbandLevel:
    """The BROADBAND sweep resamples the same envelope as COHERENT_TL.

    The Collins output grid is ``dr·ndr``-spaced, sized for Padé accuracy
    and unrelated to the envelope's range Nyquist. With the default
    ``c0`` (Lytaev Eq. 15, ~1687 m/s against a 1500 m/s water column) ψ
    turns >90° between adjacent output samples, so the carrier is divided
    out and the envelope's modulus and phase are interpolated apart in
    range; interpolating the complex field there instead averages across
    opposite-phase lobes and roughly doubles the median TL error at the
    output steps (measured 0.29 against 0.14 dB at 250 Hz over 10 m).
    """

    _ENV = dict(
        bathymetry=[(0.0, 100.0), (10000.0, 100.0)],
        ssp=[(0.0, 1500.0), (100.0, 1500.0)],
        bottom=BoundaryProperties(acoustic_type='half-space',
                                  sound_speed=1700.0, density=1.7,
                                  attenuation=0.5),
    )

    def _setup(self):
        env = Environment(name='pekeris', **self._ENV)
        src = Source(depths=36.0, frequencies=250.0)
        rcv = Receiver(depths=np.array([36.0]),
                       ranges=np.linspace(200.0, 8000.0, 50))
        return env, src, rcv

    def test_broadband_fc_slice_matches_the_binary_grid(self):
        env, src, rcv = self._setup()
        m = RAM(backend='ramgeo', q_factor=8.0, record_duration=0.05, verbose=False)
        bb = m.run(env, src, rcv, run_mode=RunMode.BROADBAND)
        got = np.asarray(bb.at(frequency=250.0).to_dB().data, dtype=float)

        # Re-run the binary on the sweep's own launch at 250 Hz and
        # dB-interpolate its tl.grid — the reference the COHERENT_TL test
        # uses.
        raw = _collins_launch_grid(m, env, src, rcv, RunMode.BROADBAND,
                                   frequency=250.0)
        assert raw['frequency'] == pytest.approx(250.0)

        from uacpy.acoustics import resample_depth_range
        native = resample_depth_range(
            np.asarray(raw['tl'], float), raw['depths'], raw['ranges'],
            rcv.depths.astype(float), rcv.ranges.astype(float))
        ok = (np.isfinite(native) & np.isfinite(got)
              & (native > 0.0) & (native < _PROPAGATION_LOSS_CEILING_DB))
        bias = float(np.median(got[ok] - native[ok]))
        assert abs(bias) < 0.15, (
            f"BROADBAND fc slice is {bias:+.3f} dB off the binary's own "
            f"tl.grid — the envelope is being resampled as a complex field")

    def test_broadband_fc_slice_matches_the_narrowband_run(self):
        env, src, rcv = self._setup()
        bb = RAM(backend='ramgeo', q_factor=8.0, record_duration=0.05, verbose=False).run(
            env, src, rcv, run_mode=RunMode.BROADBAND)
        nb = RAM(backend='ramgeo', verbose=False).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL)
        got = np.asarray(bb.at(frequency=250.0).to_dB().data, dtype=float)
        ref = np.asarray(nb.dB, dtype=float)
        ok = np.isfinite(got) & np.isfinite(ref)
        bias = float(np.median(got[ok] - ref[ok]))
        assert abs(bias) < 0.25, (
            f"BROADBAND fc slice sits {bias:+.3f} dB off the COHERENT_TL "
            f"run of the same environment")

    def test_metadata_c_min_is_the_environment_minimum(self):
        """``c_min`` documents the slowest speed the solver brackets, not
        the Padé reference — which on this env is 1687 m/s against a
        1500 m/s water column and rides on ``pe_reference_speed``. No
        ``c0`` key is stamped: the synthesis window anchor reads ``c0``
        as a physical speed, which the Padé expansion point is not."""
        env, src, rcv = self._setup()
        m = RAM(backend='ramgeo', q_factor=8.0, record_duration=0.05, verbose=False)
        field = m.run(env, src, rcv, run_mode=RunMode.BROADBAND)
        assert field.run_settings.waveguide.c_min == pytest.approx(1500.0)
        assert field.run_settings.engine.c0 != pytest.approx(1500.0)
        assert 'c0' not in field.metadata


@pytest.mark.requires_binary  # runs RAM
def test_run_frequencies_preserves_every_source_field():
    """``run(frequencies=…)`` rebuilds the Source; it must not silently drop
    ``source_type`` / ``beam_pattern`` and bypass their validation."""
    env = _env(bottom=BoundaryProperties(
        acoustic_type='half-space', sound_speed=1700.0, density=1.7,
        attenuation=0.5))
    src = Source(depths=25.0, frequencies=50.0, source_type='line')
    rcv = Receiver(depths=np.array([30.0]), ranges=np.array([1000.0]))
    m = RAM(verbose=False)
    # Inspect the rebuilt Source directly via the public path instead of
    # patching: a line source is rejected downstream, so the guard firing at
    # all proves source_type survived the rebuild.
    with pytest.raises((ConfigurationError, UnsupportedFeatureError),
                       match='line'):
        m.run(env, src, rcv, run_mode=RunMode.BROADBAND,
              frequencies=np.array([40.0, 50.0, 60.0]))


@pytest.mark.requires_binary
class TestStaleOutputsAreCleared:
    """The Collins and mpiramS binaries write fixed filenames with no
    run-specific stem, so a pinned ``work_dir`` holding a previous run's
    ``tl.grid`` / ``pcomplex.bin`` / ``psif.dat`` would be read back as this
    run's answer. Each launch clears them first."""

    def _setup(self, tmp_path, **kw):
        env = _env(bottom=_fluid_bottom(), **kw)
        src = Source(depths=25.0, frequencies=50.0)
        rcv = Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
        return env, src, rcv

    def test_collins_stale_grid_is_not_returned(self, tmp_path, monkeypatch):
        env, src, rcv = self._setup(tmp_path)
        for name in ('tl.grid', 'pcomplex.bin'):
            (tmp_path / name).write_bytes(b'\x00' * 4096)
        m = RAM(backend='ramgeo', verbose=False, work_dir=str(tmp_path),
                cleanup=False)
        monkeypatch.setattr(type(m), '_run_subprocess',
                            lambda self, *a, **k: _FakeProc())
        with pytest.raises(ModelExecutionError, match='tl.grid'):
            m.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert not (tmp_path / 'tl.grid').exists()
        assert not (tmp_path / 'pcomplex.bin').exists()

    def test_mpirams_stale_psif_is_not_returned(self, tmp_path, monkeypatch):
        env, src, rcv = self._setup(tmp_path)
        (tmp_path / 'psif.dat').write_bytes(b'\x00' * 4096)
        m = RAM(backend='mpirams', verbose=False, work_dir=str(tmp_path),
                cleanup=False)
        monkeypatch.setattr(type(m), '_run_subprocess',
                            lambda self, *a, **k: _FakeProc())
        with pytest.raises(ModelExecutionError, match='psif.dat'):
            m.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert not (tmp_path / 'psif.dat').exists()


@pytest.mark.requires_binary
def test_warnings_are_attributed_to_the_callers_frame():
    """Ten frames separate ``ram._grid.compute_grid_lytaev`` from user code,
    so a hand-counted ``stacklevel`` cannot span it. ``skip_file_prefixes``
    skips all of ``uacpy/models/`` instead."""
    env = _env(bottom=_fluid_bottom())
    src = Source(depths=25.0, frequencies=50.0)
    rcv = Receiver(depths=np.array([50.0, 500.0]), ranges=np.array([1000.0]))
    with recorded_warnings() as caught:
        RAM(backend='ramgeo', q_factor=4.0, verbose=False).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL)
    ram_warnings = [w for w in caught if str(w.message).startswith('RAM')]
    assert ram_warnings, 'expected at least one RAM warning'
    for w in ram_warnings:
        assert w.filename == __file__, (
            f"{str(w.message)[:60]!r} was attributed to {w.filename}, "
            f"not the caller's frame")


# ─── Regression: Collins output grid must cover the receiver grid ──────────


@pytest.mark.requires_binary
class TestCollinsOutputGridCoversReceivers:
    """The Collins binaries write only at ``r = k·dr·ndr`` and stop at the
    first ``r >= rmax``, so a march handed ``rmax = max_range`` verbatim ends
    up to ``(ndr-1)·dr`` short and the outermost receiver column reads NaN.
    ``ram._collins.collins_output_stride`` extends the marched rmax instead."""

    def _run(self, backend, bottom, *, rmax, n_ranges, **kw):
        env = _env(bottom=bottom)
        src = Source(depths=50.0, frequencies=250.0)
        rcv = Receiver(depths=np.array([10.0, 50.0, 90.0]),
                       ranges=np.linspace(100.0, rmax, n_ranges))
        return RAM(backend=backend, verbose=False, **kw).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL)

    @staticmethod
    def _all_nan_columns(field):
        d = field.data
        return [j for j in range(d.shape[1])
                if np.all(~np.isfinite(d[:, j]))]

    def test_ramgeo_coarse_dr_keeps_the_last_range(self):
        # ndr = floor((10000/3)/1000) = 3, so a march to rmax = 10000 m
        # verbatim writes its last record at 9999 m and leaves the receiver
        # at 10000 m outside the output grid.
        field = self._run('ramgeo', _fluid_bottom(), rmax=10000.0,
                          n_ranges=100, dr=3.0)
        assert self._all_nan_columns(field) == []

    def test_rams_default_grid_keeps_the_last_range(self):
        field = self._run('rams', _elastic_bottom(), rmax=5000.0, n_ranges=50)
        assert self._all_nan_columns(field) == []

    def test_stride_math_reaches_max_range(self):
        # Every written range is k·dr·ndr; the march stops at the first
        # r >= rmax_march, which must be a multiple of dr·ndr past max_range.
        for dr, max_range in ((3.0, 10000.0), (1.2, 5000.0), (0.7, 12345.0)):
            ndr, rmax_march = ram_collins.collins_output_stride(
                dr, max_range, np.linspace(100.0, max_range, 40))
            n_steps = int(np.ceil(rmax_march / dr - 1e-9))
            assert n_steps % ndr == 0, (dr, max_range, ndr)
            assert n_steps * dr >= max_range - 1e-9

    def test_stride_caps_output_record_count(self):
        # A near-field receiver would otherwise force ndr=1 over a long run.
        ndr, _ = ram_collins.collins_output_stride(
            0.5, 200_000.0, np.array([1.0, 200_000.0]))
        assert 200_000.0 / (0.5 * ndr) <= 20_000 + 1


# ─── Regression: the shallowest output depth ──────────────────────────────


@pytest.mark.requires_binary
class TestSurfaceDepthIsResolvable:
    """``rams0.5``'s ``outpt`` loops ``do 1 i=1+ndz,nzplt,ndz``, so its
    shallowest stored sample sits at ``ndz·dz`` and a receiver at z=0 lies
    outside the interpolation grid. The surface is pressure-release in every
    Collins backend, so the z=0 node is prepended carrying no energy — a
    literal zero, reported at the shared no-energy level."""

    def test_rams_receiver_at_the_surface_is_not_nan(self):
        env = _env(bottom=_elastic_bottom())
        src = Source(depths=50.0, frequencies=250.0)
        rcv = Receiver(depths=np.array([0.0, 1.0, 50.0]),
                       ranges=np.linspace(100.0, 5000.0, 50))
        field = RAM(backend='rams', verbose=False).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL)
        d = field.data
        assert [i for i in range(d.shape[0])
                if np.all(~np.isfinite(d[i, :]))] == []
        # z=0 carries no energy: the pressure-release boundary value, floored
        # by the shared dB conversion like every other model's zero.
        from uacpy.core.constants import PRESSURE_FLOOR
        assert np.allclose(field.dB[0, :], -20.0 * np.log10(PRESSURE_FLOOR))
        assert np.all(field.dB[1, :] < _PROPAGATION_LOSS_CEILING_DB)

    def test_prepended_node_is_skipped_when_the_grid_starts_at_zero(self):
        depths = np.array([0.0, 1.0, 2.0])
        tl = np.zeros((3, 4))
        pc = np.zeros((3, 4), dtype=complex)
        out_d, out_tl, out_pc = ram_collins.prepend_surface_node(depths, tl,
                                                                 pc)
        assert out_d is not None and out_d.size == 3
        assert out_tl.shape == (3, 4) and out_pc.shape == (3, 4)


# ─── Regression: phase across the decimated output grid ───────────────────


@pytest.mark.requires_binary
class TestEnvelopePhaseSurvivesResampling:
    """``rams0.5`` bakes the carrier into u (``solve`` multiplies by
    ``g0`` each step), and every Collins backend leaves ``k_r - k0`` in the
    envelope. Linear interpolation of the unit phasor is only faithful while
    the rotation between source samples is under π, so
    ``interp_envelope_to_receiver_grid`` divides the carrier out first."""

    def _raw(self, backend, bottom, freq=250.0):
        env = _env(bottom=bottom)
        src = Source(depths=50.0, frequencies=freq)
        rcv = Receiver(depths=np.array([10.0, 50.0, 90.0]),
                       ranges=np.linspace(200.0, 3000.0, 40))
        model = RAM(backend=backend, verbose=False)
        raw = _collins_launch_grid(model, env, src, rcv)
        rate = ram_stability.collins_carrier_rate(
            env, backend, freq, raw['theta'], knobs=model._knob_record())
        return raw, rate

    @staticmethod
    def _phase_error(raw, rate, decimation):
        from uacpy.models.ram._interp import interp_envelope_to_receiver_grid
        d, r, psi = raw['depths'], raw['ranges'], raw['pcomplex']
        src_r = r[decimation - 1::decimation]
        src_psi = psi[:, decimation - 1::decimation]
        keep = (r >= src_r[0]) & (r <= src_r[-1])
        truth = psi[:, keep]
        out = interp_envelope_to_receiver_grid(
            d, src_r, src_psi, d, r[keep], carrier_rate=rate)
        # Deep nulls carry no meaningful phase; weight them out.
        good = (np.isfinite(out) & np.isfinite(truth)
                & (np.abs(truth) > 0.05 * np.nanmedian(np.abs(truth))))
        return np.degrees(np.abs(np.angle(out[good] / truth[good])))

    def test_rams_decimated_by_eight_keeps_phase(self):
        raw, rate = self._raw('rams', _elastic_bottom())
        assert rate > 0.5, 'rams bakes the whole carrier into its envelope'
        no_fix = self._phase_error(raw, 0.0, 8)
        fixed = self._phase_error(raw, rate, 8)
        assert np.median(no_fix) > 45.0
        assert np.median(fixed) < 10.0

    def test_ramgeo_carrier_rate_is_the_c0_offset(self):
        raw, rate = self._raw('ramgeo', _fluid_bottom())
        no_fix = self._phase_error(raw, 0.0, 8)
        fixed = self._phase_error(raw, rate, 8)
        assert 0.0 < rate < 0.5
        assert np.median(fixed) < np.median(no_fix) / 2.0

    def test_carrier_round_trip_is_exact_on_the_source_grid(self):
        from uacpy.models.ram._interp import interp_envelope_to_receiver_grid
        rng = np.random.default_rng(0)
        d = np.array([0.0, 1.0, 2.0])
        r = np.linspace(10.0, 100.0, 19)
        psi = rng.normal(size=(3, 19)) + 1j * rng.normal(size=(3, 19))
        out = interp_envelope_to_receiver_grid(
            d, r, psi, d, r, carrier_rate=1.0472)
        assert np.allclose(out, psi, atol=1e-10)


# ─── Regression: mpiramS output depth grid is not uniform ─────────────────


@pytest.mark.requires_binary
class TestBroadbandDepthGridIsNonUniform:
    """``earth_curvature=True`` (the default is ``False``) makes peramx un-transform its
    output depth axis with ``zg/(1 + eps/2 + eps²/3)`` (peramx.f90:444-449)
    — a quadratic map, so ``ram._mpirams.assemble_broadband_field`` cannot
    bracket receiver depths with the uniform ``(z - zg[0]) / (zg[1] -
    zg[0])``."""

    def _deep_env(self):
        return Environment(
            name='deep', bathymetry=3000.0,
            ssp=[(0.0, 1520.0), (1000.0, 1490.0), (3000.0, 1520.0)],
            bottom=_fluid_bottom(),
        )

    def test_broadband_depths_land_on_the_real_grid(self):
        env = self._deep_env()
        src = Source(depths=100.0, frequencies=50.0)
        rcv = Receiver(depths=np.array([200.0, 1500.0, 2900.0]),
                       ranges=np.linspace(1000.0, 8000.0, 8))
        model = RAM(backend='mpirams', verbose=False, dr=50.0, dz=2.0,
                    q_factor=50.0, record_duration=1.0)
        field = model.run(env, src, rcv, run_mode=RunMode.BROADBAND)
        assert field.data.shape[0] == 3
        assert np.all(np.isfinite(field.data))

    def test_broadband_fc_slice_matches_the_narrowband_run_per_depth(self):
        """The fc bin of H(f), converted to dB at each of the three
        documented depths, is the same physics as a COHERENT_TL run of the
        identical environment and grid — a misplaced depth row or a
        synthesis scaling error shows up as a per-depth bias."""
        env = self._deep_env()
        src = Source(depths=100.0, frequencies=50.0)
        depths = np.array([200.0, 1500.0, 2900.0])
        rcv = Receiver(depths=depths, ranges=np.linspace(1000.0, 8000.0, 8))
        bb = RAM(backend='mpirams', verbose=False, dr=50.0, dz=2.0,
                 q_factor=50.0, record_duration=1.0).run(env, src, rcv, run_mode=RunMode.BROADBAND)
        nb = RAM(backend='mpirams', verbose=False, dr=50.0, dz=2.0).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL)
        got = np.asarray(bb.at(frequency=50.0).to_dB().data, dtype=float)
        ref = np.asarray(nb.dB, dtype=float)
        for i, depth in enumerate(depths):
            ok = np.isfinite(got[i]) & np.isfinite(ref[i])
            assert ok.any(), f"no finite overlap at {depth:g} m"
            bias = float(np.median(got[i][ok] - ref[i][ok]))
            assert abs(bias) < 0.5, (
                f"BROADBAND fc slice at {depth:g} m sits {bias:+.3f} dB off "
                f"the COHERENT_TL run of the same environment")

    def test_uniform_assumption_would_misplace_deep_receivers(self):
        # Prove the grid really is non-uniform, so the interpolation change
        # is not a no-op: rebuild peramx's un-transform.
        #
        # 6371 km is the mean Earth radius; mpiramS itself uses the WGS-84
        # equatorial 6378137 m (``mpiramS/src/param.f90:10``, ``invRe=1/Re``).
        # The 0.1% difference shifts eps far below the millimetre-scale
        # departures asserted here, so it does not affect the demonstration —
        # but this is a stand-in for the un-transform, not a copy of it.
        zg = np.arange(0, 5000.0, 2.0)
        eps = zg / 6371000.0
        zg1 = zg / (1.0 + eps / 2.0 + eps ** 2 / 3.0)
        spacing = np.diff(zg1)
        assert spacing.max() - spacing.min() > 1e-4
        uniform = zg1[0] + np.arange(zg1.size) * spacing[0]
        assert np.max(np.abs(zg1 - uniform)) > 1.0     # metres


# ─── Regression: the artificial absorbing layer on the Collins path ───────


@pytest.mark.requires_binary
class TestCollinsAbsorbingLayer:
    """Collins' readme (``third_party/ramsurf/readme.orig:127-134``) requires
    the attenuation to be ramped up over the deepest part of the PE domain,
    not carried flat from the half-space value down to zmax."""

    # Pinned in the geometric frame (``earth_curvature=False``).
    def _attn(self, bottom, **kw):
        env = _env(bottom=bottom)
        model = RAM(backend='ramgeo', verbose=False, earth_curvature=False, **kw)
        zmax = kw.get(
            'zmax') or ram_domain.compute_zmax(
                env, 250.0, max_range=5000.0, knobs=model._knob_record())
        segs = ram_collins.collins_range_segments(
            env, 'ramgeo', zmax=zmax, freq=250.0, knobs=model._knob_record())
        return segs[0]['bottom_attn'], zmax

    def test_attenuation_ramps_to_the_absorbing_value(self):
        attn, zmax = self._attn(_fluid_bottom())
        assert attn[-1][0] == pytest.approx(zmax - 100.0)   # seafloor-relative
        assert attn[-1][1] == pytest.approx(10.0)           # default attn
        assert attn[0][1] == pytest.approx(0.5)             # seabed's own value

    def test_ramp_starts_below_the_modelled_sediment(self):
        attn, _ = self._attn(_fluid_layered_bottom(), zmax=400.0,
                             absorber_width_wavelengths=5.0)
        depths = [d for d, _ in attn]
        values = [v for _, v in attn]
        # The 15 m layer keeps its own attenuation.
        assert values[0] == pytest.approx(0.4)
        assert max(d for d, v in attn if v <= 0.4) >= 15.0
        # 5 wavelengths of ramp at the domain floor.
        assert depths[-1] == pytest.approx(300.0)
        assert values[-1] == pytest.approx(10.0)

    def test_absorbing_knobs_are_not_reported_as_ignored(self):
        """The Collins path honours both absorbing-layer knobs, so listing
        them as mpiramS-only would warn the caller off a setting that works."""
        names = [n for n, _ in RAM._MPIRAMS_ONLY_SETTINGS]
        assert 'absorber_width_wavelengths' not in names
        assert 'absorber_attenuation' not in names
        model = RAM(backend='ramgeo', verbose=False,
                    absorber_width_wavelengths=8.0, absorber_attenuation=15.0)
        with recorded_warnings() as caught:
            model._note_settings_the_backend_ignores('ramgeo')
        assert not any('absorbing_layer' in str(w.message) for w in caught)


# ─── Regression: mpiramS results carry the domain depth they marched ─────


@pytest.mark.requires_binary
class TestMpiramsResultsCarryTheDomainDepth:
    """The domain depth a caller checks a seabed against is the run
    settings' grid ``zmax`` on every backend: the value the binary marched —
    snapped onto its own ``deltaz`` grid by
    :func:`~uacpy.models.ram._mpirams.mpirams_zmax`, not a recomputation."""

    FREQ = 800.0

    def _grid(self):
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=50.0, frequencies=self.FREQ)
        rcv = Receiver(depths=np.linspace(10.0, 90.0, 9),
                       ranges=np.linspace(200.0, 2000.0, 20))
        return env, src, rcv

    def test_a_narrowband_result_stamps_the_marched_domain_depth(self):
        env, src, rcv = self._grid()
        model = RAM(backend='mpirams', verbose=False, dz=0.25, dr=10.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            field = model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert 'zmax' not in field.metadata
        assert field.run_settings.engine.grids[-1].zmax == pytest.approx(
            ram_mpirams.mpirams_zmax(env, self.FREQ, 0.25,
                                     max_range=5000.0, knobs=model._knob_record(),
                                     log=model._log))
        assert field.run_settings.engine.grids[-1].zmax > env.depth

    def test_a_broadband_result_stamps_the_band_domain_depth(self):
        # Sized at the band's freq_min, since the absorbing layer is a
        # wavelength count and freq_min gives the longest wavelength in the band.
        env, src, rcv = self._grid()
        model = RAM(backend='mpirams', verbose=False, dz=0.25, dr=10.0,
                    q_factor=20.0, record_duration=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tf = model.run(env, src, rcv, run_mode=RunMode.BROADBAND)
        band = ram_band.broadband_frequencies(self.FREQ, 20.0, 0.05)
        assert tf.run_settings.engine.grids[-1].zmax == pytest.approx(
            ram_mpirams.mpirams_zmax(env, float(np.min(band)), 0.25,
                                     max_range=5000.0, knobs=model._knob_record(),
                                     log=model._log))


@pytest.mark.requires_binary
class TestMpiramsDomainSitsOnTheDzLattice:
    """mpiramS lays its depth grid out as ``linspace(0, zmax, floor(zmax/dz
    - 0.5) + 2)`` (``peramx.f90:391, :404``) while its operator and seafloor
    index use ``dz`` (``ram.f90:51, :101``): the two agree only for a
    ``zmax`` on the ``dz`` lattice. An automatic ``zmax`` is snapped onto
    it; a pinned one is kept and the automatic ``dz`` chosen to divide it;
    a pinned pair off the lattice is refused naming the nearest ``zmax``."""

    ENV = Environment(bathymetry=100.0, ssp=1500.0,
                      bottom=BoundaryProperties(acoustic_type='half-space',
                                                sound_speed=1600.0,
                                                density=1.6, attenuation=0.5))
    SRC = Source(depths=25.0, frequencies=200.0)
    RCV = Receiver(depths=[20.0, 60.0], ranges=[1000.0, 3000.0])

    def _grid(self, **kw):
        return RAM(backend='mpirams', verbose=False, **kw).run_settings(
            self.ENV, self.SRC, self.RCV).engine.grids[0]

    @staticmethod
    def _cells(grid, earth_curvature=False):
        z = (ram_domain.flat_earth_depth(grid.zmax) if earth_curvature
             else grid.zmax)
        return z / grid.dz

    def test_an_automatic_zmax_is_snapped_onto_the_lattice(self):
        grid = self._grid(dz=0.3)
        assert self._cells(grid) == pytest.approx(round(self._cells(grid)),
                                                  abs=1e-9)

    # 400.01 m: the fewest cells reaching the automatic dz put the seafloor
    # half a cell from its node, so the divisor has to move past them.
    @pytest.mark.parametrize('zmax', [400.3, 400.01])
    @pytest.mark.parametrize('earth_curvature', [False, True])
    def test_a_pinned_zmax_is_kept_and_the_automatic_dz_divides_it(
            self, earth_curvature, zmax):
        free = self._grid(earth_curvature=earth_curvature)
        grid = self._grid(zmax=zmax, earth_curvature=earth_curvature)
        assert grid.zmax == zmax
        cells = self._cells(grid, earth_curvature)
        assert cells == pytest.approx(round(cells), abs=1e-6)
        assert grid.dz <= free.dz
        # The seafloor stays near the quarter cell the automatic grid uses.
        from uacpy.models.ram._grid import (
            SEAFLOOR_CELL_OFFSET, SEAFLOOR_QUARTER_TOLERANCE)
        h = ram_domain.flat_earth_depth(100.0) if earth_curvature else 100.0
        frac = (h / grid.dz) % 1.0
        assert abs(frac - SEAFLOOR_CELL_OFFSET) <= SEAFLOOR_QUARTER_TOLERANCE

    def test_a_pinned_pair_on_the_lattice_runs(self):
        grid = self._grid(zmax=400.0, dz=0.5)
        assert (grid.zmax, grid.dz) == (400.0, 0.5)

    @pytest.mark.parametrize('earth_curvature', [False, True])
    def test_a_pinned_pair_off_the_lattice_is_refused_naming_both(
            self, earth_curvature):
        with pytest.raises(ConfigurationError,
                           match='not a whole number') as caught:
            self._grid(zmax=400.3, dz=0.5, earth_curvature=earth_curvature)
        text = str(caught.value)
        assert 'pinned zmax=400.3 m' in text and 'pinned dz=0.5 m' in text
        assert 'peramx.f90:391' in text
        lattice = re.search(r'are ([0-9.]+) m and ([0-9.]+) m', text)
        for z in map(float, lattice.groups()):
            mapped = ram_domain.flat_earth_depth(z) if earth_curvature else z
            assert mapped / 0.5 == pytest.approx(round(mapped / 0.5),
                                                 abs=1e-6)
        assert float(lattice.group(1)) < 400.3 < float(lattice.group(2))


# ─── Regression: a sub-bin bandwidth marches ONE mpiramS frequency ────────


@pytest.mark.requires_binary
class TestNarrowbandMarchesOneMpiramsFrequency:
    """``peramx.f90:360-379`` sizes the marched band as
    ``nf1 = int((bw-df)/df) + 1``, ``nf = 2*nf1 + 1``. Fortran's ``int()``
    truncates toward zero, so a bandwidth NARROWER than one bin gives a
    negative argument, ``int(...) = 0``, ``nf1 = 1`` and ``nf = 3``: a
    COHERENT_TL deck (q_factor=1e6, record_duration=1, so bw=8e-4 Hz against df=1 Hz at fc=800 Hz)
    marched fc-1, fc and fc+1 Hz. uacpy keeps the centre bin, so no reported
    number was ever wrong — it was 2.4x the runtime of the default fluid
    backend on every narrowband call. The vendored source now forces
    ``nf1 = 0`` when ``bw < df``.

    Measured on the same 100 m Pekeris deck, single-threaded: 0.066 s and
    ``nf=3`` before the patch, 0.027 s and ``nf=1`` after, with the returned
    TL bit-identical (max |diff| exactly 0.0 dB).
    """

    def test_a_coherent_tl_deck_records_one_marched_frequency(self, tmp_path):
        from uacpy.io import read_psif
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=50.0, frequencies=800.0)
        rcv = Receiver(depths=np.linspace(10.0, 90.0, 9),
                       ranges=np.linspace(200.0, 2000.0, 20))
        model = RAM(backend='mpirams', verbose=False, dz=0.25, dr=10.0,
                    work_dir=str(tmp_path), cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        out = read_psif(tmp_path)
        assert out.frequencies.size == 1, (
            f"mpiramS marched {out.frequencies.size} frequencies for a band "
            f"narrower than one bin; uacpy discards all but the centre one")
        assert out.frequencies[0] == pytest.approx(800.0)


@pytest.mark.requires_binary
class TestMpiramsMemoryIsEstimatedBeforeTheDeckIsWritten:
    """mpiramS allocates ``psif(nzo, nf, nr)`` complex(8) with no estimate of
    its own (``peramx.f90:399``), the reader holds a copy of it and the
    wrapper converts its receiver rows, so a many-range broadband run at
    high ``Q`` dies of a MemoryError
    or an OOM kill after the march; each marching thread also holds its
    depth arrays, which a pinned ``accuracy`` lets grow with no depth-point
    cap. The deck writer estimates both first, from the binary's own
    arithmetic, and announces them above half the memory available and
    refuses them past it — stage-3 work, so ``run_settings`` says it before
    anything is written."""

    ENV = _env(bottom=_fluid_bottom())
    SRC = Source(depths=20.0, frequencies=100.0)
    RCV = Receiver(depths=np.array([50.0]), ranges=np.array([500.0, 1000.0]))

    def test_the_estimated_shape_is_the_binarys_own(self, tmp_path):
        """Three frequencies (a BROADBAND run with q_factor=10, record_duration=0.1 pinned at
        100 Hz: bw = df = 10 Hz, so nf1 = 1), every third depth, two
        ranges — the header of the ``psif.dat`` the binary writes is the
        shape the estimate used."""
        from uacpy.io import read_psif
        model = RAM(backend='mpirams', verbose=False, dz=0.5, dr=10.0,
                    q_factor=10.0, record_duration=0.1, depth_decimation=3,
                    work_dir=str(tmp_path), cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            field = model.run(self.ENV, self.SRC, self.RCV,
                              run_mode=RunMode.BROADBAND)
        out = read_psif(tmp_path)
        assert out.frequencies.size == 3
        shape = ram_mpirams.mpirams_field_shape(
            field.run_settings.engine.grids[-1].zmax, field.run_settings.engine.grids[0].dz, 100.0, 10.0, 0.1,
            self.RCV.ranges.size, knobs=model._knob_record())
        assert shape == out.pe_field.shape

    def _deck_warnings(self, tmp_path, monkeypatch, available):
        queried = []

        def reported_memory():
            queried.append(available)
            return available

        from uacpy.models import _budget
        monkeypatch.setattr(_budget, 'available_memory_bytes',
                            reported_memory)
        model = RAM(backend='mpirams', verbose=False, dr=10.0, dz=0.5,
                    work_dir=str(tmp_path / 'wd'))
        with recorded_warnings() as caught:
            model.run_settings(self.ENV, self.SRC, self.RCV)
        assert not (tmp_path / 'wd').exists()
        # A silent case proves nothing unless the check read the patched
        # memory: the host's own memory would keep it silent too.
        assert queried, "the deck check never asked for the available memory"
        return [str(w.message) for w in caught
                if 'allocate a field' in str(w.message)]

    def _threshold(self):
        from uacpy.models._budget import HEADROOM_FRACTION
        from uacpy.models.ram._mpirams import (
            _MPIRAMS_FIELD_COPIES,
            _MPIRAMS_FIELD_BYTES_PER_SAMPLE,
            _MPIRAMS_RECEIVER_ROW_COPIES,
        )
        model = RAM(backend='mpirams', verbose=False)
        nzo, nf, nr = ram_mpirams.mpirams_field_shape(
            ram_mpirams.mpirams_zmax(self.ENV, 100.0, 0.5,
                                     max_range=5000.0, knobs=model._knob_record(),
                                     log=model._log), 0.5,
                                     100.0, 1e6, 1.0,
            self.RCV.ranges.size, knobs=model._knob_record())
        assert (nzo, nf, nr) == (nzo, 1, 2)
        zmax = ram_mpirams.mpirams_zmax(
            self.ENV, 100.0, 0.5, max_range=5000.0,
            knobs=model._knob_record(), log=model._log)
        total = (_MPIRAMS_FIELD_COPIES * _MPIRAMS_FIELD_BYTES_PER_SAMPLE
                 * nzo * nf * nr
                 + _MPIRAMS_RECEIVER_ROW_COPIES
                 * _MPIRAMS_FIELD_BYTES_PER_SAMPLE
                 * self.RCV.depths.size * nf * nr
                 + ram_mpirams.mpirams_march_bytes(
                     zmax, 0.5, nr, ram_mpirams.mpirams_threads(nf),
                     knobs=model._knob_record()))
        return total / HEADROOM_FRACTION

    def test_warns_when_the_copies_exceed_the_fraction_available(
            self, tmp_path, monkeypatch):
        texts = self._deck_warnings(tmp_path, monkeypatch,
                                    self._threshold() * (1.0 - 1e-6))
        assert len(texts) == 1
        for remedy in ('depth_decimation', 'fewer receiver ranges',
                       'larger q_factor', 'smaller record_duration', 'peramx.f90:399'):
            assert remedy in texts[0], remedy

    def test_is_silent_when_they_fit(self, tmp_path, monkeypatch):
        assert not self._deck_warnings(tmp_path, monkeypatch,
                                       self._threshold() * (1.0 + 1e-6))

    def test_is_silent_where_the_host_cannot_report_memory(
            self, tmp_path, monkeypatch):
        assert not self._deck_warnings(tmp_path, monkeypatch, None)

    def test_is_refused_when_the_copies_exceed_what_is_free(
            self, tmp_path, monkeypatch):
        """All the copies over the free memory is refused before the deck
        is written; exactly the free memory is announced, not refused."""
        total = self._threshold() * self._fraction()
        with pytest.raises(ConfigurationError, match='allocate a field'):
            self._deck_warnings(tmp_path, monkeypatch, total * (1.0 - 1e-6))
        assert not (tmp_path / 'wd').exists()
        assert len(self._deck_warnings(tmp_path, monkeypatch,
                                       total * (1.0 + 1e-6))) == 1

    @staticmethod
    def _fraction():
        from uacpy.models._budget import HEADROOM_FRACTION
        return HEADROOM_FRACTION

    def test_the_march_arrays_alone_can_refuse_a_run(self, monkeypatch):
        """A narrowband run to two ranges holds a small field, but a pinned
        accuracy's fine depth grid (no depth-point cap) makes the marching
        arrays the peak: weighed and refused naming what shrinks them."""
        model = RAM(backend='mpirams', verbose=False, accuracy=1e-3)
        settings = model.run_settings(self.ENV, self.SRC, self.RCV)
        grid = settings.engine.grids[0]
        march = ram_mpirams.mpirams_march_bytes(
            grid.zmax, grid.dz, self.RCV.ranges.size,
            ram_mpirams.mpirams_threads(1), knobs=model._knob_record())
        from uacpy.models import _budget
        monkeypatch.setattr(_budget, 'available_memory_bytes',
                            lambda: int(march * 0.9))
        with pytest.raises(ConfigurationError,
                           match='marching thread') as caught:
            model.run_settings(self.ENV, self.SRC, self.RCV)
        assert 'coarser dz' in str(caught.value.remediation)

    def test_the_march_holds_its_arrays_per_depth_row_and_thread(self):
        model = RAM(backend='mpirams', verbose=False, n_pade=6)
        one = ram_mpirams.mpirams_march_bytes(100.0, 1.0, 2, 1,
                                              knobs=model._knob_record())
        # 101 rows (floor(100 - 0.5) + 2), 6 x 6 + 6 + 2 complex and 10 real.
        assert one == 101 * (16 * (36 + 6 + 2) + 8 * 10)
        assert ram_mpirams.mpirams_march_bytes(
            100.0, 1.0, 2, 4, knobs=model._knob_record()) == 4 * one


# ─── Regression: the PE domain holds the whole sediment stack ─────────────


def _stacked_bottom():
    """100 m of water over a 60 m layer on a faster half-space — a stack the
    automatic grid used to end 17 m short of."""
    return SeabedColumn(
        layers=[SedimentLayer(thickness=60.0, sound_speed=1600.0,
                              density=1.6, attenuation=0.05)],
        halfspace=BoundaryProperties(acoustic_type='half-space',
                                     sound_speed=1800.0, density=2.0,
                                     attenuation=0.1))


@pytest.mark.requires_binary
class TestTheAutomaticDomainHoldsTheSedimentStack:
    """``ram._domain.adequate_zmax`` had no term for the sediment stack, so on
    a layered bottom the automatic grid ended INSIDE the seabed: 100 m of water
    over a 60 m layer at 800 Hz gave zmax=143.33 m against a layer base at 160
    m. Three things went wrong at once and none of them warned — the layers
    below the floor were never modelled, the half-space never entered the run,
    and ``ram._collins.ramp_absorbing_attenuation`` returned the block unchanged
    because its ramp start ``z_abs`` had fallen past ``z_bottom``.

    Measured against a converged zmax=400 m over 200 m-2 km and 9 receiver
    depths: 2.75 dB rms / 15.77 dB max on ramgeo. An independent pass measured
    3.37 / 16.15 on ramgeo over a wider sweep, 3.65 / 11.89 on mpiramS and
    3.65 / 9.13 on rams (200 Hz, 200 m layer).
    """

    FREQ = 800.0

    def _env(self):
        return _env(bottom=_stacked_bottom())

    def test_the_ramgeo_attenuation_block_ends_at_the_absorbing_value(self):
        # The deck-level symptom: with the stack outside the grid the ramp
        # start sits below the domain floor, so the block ends on the
        # half-space's own 0.1 dB/lambda instead of the absorbing value and
        # the domain floor reflects.
        env = self._env()
        model = RAM(backend='ramgeo', verbose=False, earth_curvature=False)
        zmax = ram_domain.compute_zmax(env, self.FREQ,
                                       max_range=5000.0,
                                       knobs=model._knob_record())
        segs = ram_collins.collins_range_segments(env, 'ramgeo', zmax=zmax,
                                             freq=self.FREQ,
                                             knobs=model._knob_record())
        attn = segs[0]['bottom_attn']
        assert attn[-1][0] == pytest.approx(zmax - env.depth)
        assert attn[-1][1] == pytest.approx(
            ram_domain.DEFAULT_ABSORBER_ATTENUATION)
        # The 60 m layer keeps its own attenuation all the way to its base.
        assert max(d for d, v in attn if v <= 0.05) >= 60.0

    def test_the_mpirams_sediment_control_points_stay_inside_the_grid(self,
                                                                      tmp_path):
        # ``profl`` puts control point ``nzs-1`` at ``seafloor + sedlayer``
        # and ``nzs`` at ``zmax`` (``mpiramS/src/ram.f90:334-342``). With the
        # stack outside the grid ``sedlayer`` is stretched to the real stack
        # thickness while ``zmax`` is not, so the second-to-last point lands
        # BELOW the last one and the absorbing ramp is inverted.
        env = self._env()
        model = RAM(backend='mpirams', verbose=False)
        _, dz = ram_mpirams.resolve_mpirams_grid(
            env, self.FREQ, 2000.0, knobs=model._knob_record(), log=model._log)
        zmax_pe = ram_mpirams.mpirams_zmax(env, self.FREQ, dz,
                                           max_range=5000.0, knobs=model._knob_record(),
                                           log=model._log)
        span = ram_domain.absorber_span(env, self.FREQ, zmax_pe,
                                        knobs=model._knob_record())
        sedlayer, nzs = ram_mpirams.prepare_bottom_properties(
            env, tmp_path, span, zmax_pe, dz=dz, knobs=model._knob_record(),
            log=model._log)[:2]
        cps = ram_mpirams.control_point_depths(env.depth, sedlayer, nzs,
                                               zmax_pe)
        assert cps[-2] <= zmax_pe
        assert cps[-2] >= env.depth + env.bottom.total_thickness_max()

    def test_the_automatic_grid_matches_a_converged_pinned_one(self):
        # The TL consequence. zmax=400 m is converged here: 400 against 700
        # measures 0.0001 dB rms on this environment.
        env = self._env()
        src = Source(depths=50.0, frequencies=self.FREQ)
        rcv = Receiver(depths=np.linspace(10.0, 90.0, 9),
                       ranges=np.linspace(200.0, 2000.0, 20))
        auto = RAM(backend='ramgeo', verbose=False).run(env, src, rcv)
        deep = RAM(backend='ramgeo', verbose=False, zmax=400.0).run(
            env, src, rcv)
        a = np.asarray(auto.dB, float)
        d = np.asarray(deep.dB, float)
        ok = np.isfinite(a) & np.isfinite(d)
        assert ok.any()
        diff = a[ok] - d[ok]
        rms = float(np.sqrt(np.mean(diff ** 2)))
        assert rms < 0.2, (
            f"automatic zmax is {rms:.3f} dB rms from a converged pinned "
            f"grid — the PE domain is ending inside the seabed")

    def test_the_automatic_mpirams_grid_matches_a_converged_pinned_one(self):
        """The same TL consequence on mpiramS, the backend whose automatic
        domain the ramgeo pin above says nothing about.

        The bound here is looser than ramgeo's ``rms < 0.2`` and that is not
        slack: on this environment mpiramS's automatic grid sits 0.3844 dB rms
        / 1.7051 dB max from the pinned 400 m reference, where ramgeo sits at
        0.0378 / 0.2304. The residual is not domain-depth error. It is the
        SEDIMENT CONTROL-POINT INTERVAL differing between the two decks: the
        automatic grid (zmax 207.73 m, sedlayer 64.52 m) spreads the default
        1000 points at 0.552 depth cells, while the 400 m reference (sedlayer
        256.78 m) is held to exactly 1.000 cell by
        ``nzs = max(n_sediment_points, ceil(sedlayer/dz) + 3)``. The automatic deck
        resolves the seabed FINER than the reference does, so the two sample
        the 100 m/160 m interfaces differently. Raising ``n_sediment_points`` until
        both decks oversample collapses auto-vs-400 to 0.0566 / 0.3543 —
        measured below, so this claim is pinned rather than merely asserted.
        The pinned reference is itself converged in depth (400 against 700 is
        0.0518 dB rms at the automatic dz).

        The job of the bound is to catch a REGRESSION of the domain-depth term
        in ``ram._domain.adequate_zmax``, not to demand ramgeo's accuracy from
        mpiramS. Dropping the stack term puts this at 3.8876 dB rms / 21.8744
        dB max, roughly five times the thresholds below.
        """
        env = self._env()
        src = Source(depths=50.0, frequencies=self.FREQ)
        rcv = Receiver(depths=np.linspace(10.0, 90.0, 9),
                       ranges=np.linspace(200.0, 2000.0, 20))

        def tl(**kw):
            model = RAM(backend='mpirams', verbose=False, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return np.asarray(model.run(env, src, rcv).dB, float)

        def disagreement(a, d):
            ok = np.isfinite(a) & np.isfinite(d)
            assert ok.any()
            diff = a[ok] - d[ok]
            return (float(np.sqrt(np.mean(diff ** 2))),
                    float(np.max(np.abs(diff))))

        rms, worst = disagreement(tl(), tl(zmax=400.0))
        # 2x the measured 0.3844 / 1.7051, 5x below the pre-fix 3.89 / 21.87.
        assert rms < 0.8 and worst < 4.0, (
            f"automatic mpiramS zmax is {rms:.3f} dB rms / {worst:.3f} dB max "
            f"from a converged pinned grid — the PE domain is ending inside "
            f"the seabed")

        # With the control-point interval no longer the difference between the
        # two decks, what is left is domain depth alone — and it is small. This
        # is what makes the loose bound above honest: 0.0566 / 0.3543 measured.
        fine = dict(n_sediment_points=8000)
        rms, worst = disagreement(tl(**fine), tl(zmax=400.0, **fine))
        assert rms < 0.15 and worst < 0.8, (
            f"with the sediment control points oversampled on both decks the "
            f"automatic grid is still {rms:.3f} dB rms / {worst:.3f} dB max "
            f"from the converged one — that residual IS domain depth")


@pytest.mark.requires_binary
class TestMpiramsSedimentControlPointsResolveTheDepthCell:
    """``profl`` spreads its interior sediment control points at
    ``dz_sed = sedlayer/(nzs-3)`` (``mpiramS/src/ram.f90:337``) and
    interpolates the sediment arrays linearly between them (``gorp``,
    ``:373-403``), so ``dz_sed`` is what resolves an interface — not ``nzs``.
    With ``nzs`` fixed at ``n_sediment_points`` that interval grew with
    ``sedlayer``, which grows with the domain depth.

    Measured on 100 m of water over a 60 m layer at 800 Hz, dz=0.25 m:
    zmax=700 m against zmax=400 m moved the field by 1.04 dB rms / 4.84 dB max
    at the default 1000 points, while equalising the control-point INTERVAL
    collapsed it to 0.16 / 0.67 — the interval is the mechanism, not the depth.
    At the default the interval was already 0.263 m, i.e. 2.2 depth cells, at
    zmax=400 m.
    """

    DZ = 0.25
    FREQ = 800.0

    def _interval(self, zmax, tmp_path):
        env = _env(bottom=_stacked_bottom())
        model = RAM(backend='mpirams', verbose=False, zmax=zmax, dz=self.DZ,
                    dr=10.0)
        zmax_pe = ram_mpirams.mpirams_zmax(env, self.FREQ, self.DZ,
                                           max_range=5000.0, knobs=model._knob_record(),
                                           log=model._log)
        span = ram_domain.absorber_span(env, self.FREQ, zmax_pe,
                                        knobs=model._knob_record())
        sedlayer, nzs = ram_mpirams.prepare_bottom_properties(
            env, tmp_path, span, zmax_pe, dz=self.DZ,
            knobs=model._knob_record(), log=model._log)[:2]
        return sedlayer / (nzs - 3), nzs

    @pytest.mark.parametrize('zmax', [400.0, 700.0])
    def test_the_control_point_interval_stays_within_one_depth_cell(
            self, zmax, tmp_path):
        interval, _ = self._interval(zmax, tmp_path)
        assert interval <= self.DZ + 1e-9, (
            f"sediment control points are {interval / self.DZ:.1f} depth "
            f"cells apart at zmax={zmax:g} m — the layer contrasts the deck "
            f"exists to represent are being interpolated away")

    def test_a_deeper_domain_does_not_coarsen_the_sediment_profile(
            self, tmp_path):
        shallow, _ = self._interval(400.0, tmp_path)
        deep, _ = self._interval(700.0, tmp_path)
        assert deep == pytest.approx(shallow, rel=0.05)

    @pytest.mark.parametrize('points', [4000, 50])
    def test_a_pinned_point_count_is_written_as_given(self, points, tmp_path):
        # ``n_sediment_points`` is a caller-facing knob: a pinned count is
        # the deck's, above or below the one-cell interval the unset
        # default holds.
        env = _env(bottom=_stacked_bottom())
        model = RAM(backend='mpirams', verbose=False, zmax=400.0, dz=self.DZ,
                    dr=10.0, n_sediment_points=points)
        zmax_pe = ram_mpirams.mpirams_zmax(env, self.FREQ, self.DZ,
                                           max_range=5000.0, knobs=model._knob_record(),
                                           log=model._log)
        span = ram_domain.absorber_span(env, self.FREQ, zmax_pe,
                                        knobs=model._knob_record())
        nzs = ram_mpirams.prepare_bottom_properties(
            env, tmp_path, span, zmax_pe, dz=self.DZ,
            knobs=model._knob_record(), log=model._log)[1]
        assert nzs == points

    def test_a_deeper_domain_agrees_with_a_shallower_converged_one(self):
        # The TL consequence, on the same environment the interval is
        # measured on: two grids that differ only in where the domain floor
        # sits must not differ in the water column.
        env = _env(bottom=_stacked_bottom())
        src = Source(depths=50.0, frequencies=self.FREQ)
        rcv = Receiver(depths=np.linspace(10.0, 90.0, 9),
                       ranges=np.linspace(200.0, 2000.0, 20))

        def tl(zmax):
            model = RAM(backend='mpirams', verbose=False, zmax=zmax,
                        dz=self.DZ, dr=10.0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return np.asarray(model.run(env, src, rcv).dB, float)

        a, b = tl(400.0), tl(700.0)
        ok = np.isfinite(a) & np.isfinite(b)
        assert ok.any()
        rms = float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))
        assert rms < 0.5, (
            f"a deeper mpiramS domain moves the field by {rms:.3f} dB rms — "
            f"the sediment control-point interval is following zmax")


# ─── Regression: sediment speed referenced to the LOCAL seafloor ──────────


def _bottom_props(model, env, work_dir, freq=100.0):
    """``ram._mpirams.prepare_bottom_properties`` with the absorber geometry
    the deck writer derives, so tests see the same profile mpiramS is given."""
    dz = 0.5
    zmax = ram_mpirams.mpirams_zmax(env, freq, dz, max_range=5000.0, knobs=model._knob_record(),
                                    log=model._log)
    span = ram_domain.absorber_span(env, freq, zmax,
                                    knobs=model._knob_record())
    return ram_mpirams.prepare_bottom_properties(env, work_dir, span, zmax,
                                                 dz=dz,
                                                 knobs=model._knob_record(),
                                                 log=model._log)


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestMpiramsAbsorberIsAFloorOnTheHalfSpaceAttenuation:
    """The last sediment control point carries ``absorber_attenuation`` as a
    FLOOR on the half-space value, the way the Collins ramp does and RAM's
    guide describes ("increased over the lower few wavelengths"). ``gorp``
    interpolates linearly between control points (``ram.f90:373-405``), so a
    seabed attenuating harder than the absorber would otherwise ramp DOWN
    into the domain floor."""

    @staticmethod
    def _last_two(attn_halfspace, tmp_path):
        env = _env(bottom=BoundaryProperties(
            acoustic_type='half-space', sound_speed=1600.0, density=1.5,
            attenuation=attn_halfspace))
        model = RAM(verbose=False)
        attn = _bottom_props(model, env, tmp_path)[4]
        return (float(attn[-2]), float(attn[-1]),
                ram_domain.DEFAULT_ABSORBER_ATTENUATION)

    def test_a_seabed_above_the_absorber_value_keeps_its_own(self, tmp_path):
        below, last, floor = self._last_two(15.0, tmp_path)
        assert 15.0 > floor
        assert below == pytest.approx(15.0)
        assert last == pytest.approx(15.0)

    def test_an_ordinary_seabed_ramps_to_the_absorber_value(self, tmp_path):
        below, last, floor = self._last_two(0.5, tmp_path)
        assert below == pytest.approx(0.5)
        assert last == pytest.approx(floor)

    @pytest.mark.parametrize('pinned, seabed', [(2.0, 3.0), (15.0, 0.5)])
    def test_a_pinned_value_is_written_as_given(self, pinned, seabed,
                                                tmp_path):
        """A set ``absorber_attenuation`` reaches the deck as given, below
        the seabed's own (the ramp then decreases) as above it."""
        env = _env(bottom=BoundaryProperties(
            acoustic_type='half-space', sound_speed=1600.0, density=1.5,
            attenuation=seabed))
        model = RAM(verbose=False, absorber_attenuation=pinned)
        attn = _bottom_props(model, env, tmp_path)[4]
        assert (float(attn[-2]), float(attn[-1])) == pytest.approx(
            (seabed, pinned))


class TestSedimentSpeedFollowsTheLocalSeafloor:
    """mpiramS rebuilds the sediment speed as ``csg = cwg + cs``
    (``mpiramS/src/ram.f90:345-346``) against the water column at the *local*
    seafloor, so the offset uacpy writes must be referenced to the same
    column."""

    def _wedge(self, bottom=None):
        return Environment(
            name='wedge',
            bathymetry=[(0.0, 200.0), (10000.0, 100.0)],
            ssp=[(0.0, 1520.0), (100.0, 1500.0), (200.0, 1480.0)],
            bottom=bottom or _fluid_bottom(),       # cb = 1600 m/s
        )

    @staticmethod
    def _written_csg(model, env, tmp_path, freq=100.0):
        """``(range, z_ctrl, csg)`` per written sediment profile.

        ``csg = cwg + cs`` (``ram.f90:345-346``) is what mpiramS rebuilds, so
        it is the quantity the deck has to get right — not the raw offset.
        """
        dz = 0.5
        zmax = ram_mpirams.mpirams_zmax(env, freq, dz,
                                        max_range=5000.0, knobs=model._knob_record(),
                                        log=model._log)
        sedlayer, nzs, _cs, _rho, _attn, isedrd, sed_name = _bottom_props(
            model, env, tmp_path, freq)
        assert isedrd == 1 and sed_name
        # Profile blocks are 4 lines: header, cs, rho, attn; the header range
        # is in km.
        rows = (tmp_path / sed_name).read_text().splitlines()
        out = []
        for i in range(len(rows) // 4):
            rng = 1000.0 * float(rows[4 * i].split()[1])
            cs_row = np.fromstring(rows[4 * i + 1], sep=' ')
            seafloor = float(np.asarray(env.bathymetry.eval(range=rng)).flat[0])
            z = ram_mpirams.control_point_depths(seafloor, sedlayer, nzs, zmax)
            out.append((rng, z, ram_domain.ssp_column(env, rng, z) + cs_row))
        return out

    @pytest.mark.requires_binary
    def test_halfspace_offset_reproduces_cb_at_every_range(self, tmp_path):
        env = self._wedge()
        model = RAM(backend='mpirams', verbose=False)
        ranges, _cwg = ram_mpirams.varying_seafloor_speeds(env, log=model._log)
        # The seafloor slides continuously between the two declared breaks and
        # mpiramS picks the nearest profile, so the axis samples the slope.
        assert ranges is not None and len(ranges) > 2
        for _rng, _z, csg in self._written_csg(model, env, tmp_path):
            assert csg[1:] == pytest.approx(1600.0, abs=1e-6)

    @pytest.mark.requires_binary
    def test_flat_environment_writes_one_profile(self, tmp_path):
        env = _env(bottom=_fluid_bottom())
        model = RAM(backend='mpirams', verbose=False)
        assert ram_mpirams.varying_seafloor_speeds(env,
                                                   log=model._log) == (None,
                                                                       None)
        _, _, cs, _, _, isedrd, sed_name = _bottom_props(
            model, env, tmp_path)
        assert isedrd == 0 and sed_name == ''
        assert cs[2] == pytest.approx(1600.0 - 1500.0)

    @pytest.mark.requires_binary
    def test_layered_bottom_uses_the_local_reference_too(self, tmp_path):
        # 15 m @1650, hs @1900
        env = self._wedge(bottom=_fluid_layered_bottom())
        model = RAM(backend='mpirams', verbose=False)
        for rng, z, csg in self._written_csg(model, env, tmp_path):
            seafloor = float(np.asarray(env.bathymetry.eval(range=rng)).flat[0])
            in_layer = (z > seafloor) & (z < seafloor + 15.0)
            assert csg[in_layer] == pytest.approx(1650.0, abs=1e-6)
            # The last interior control point already carries the half-space.
            assert csg[-2] == pytest.approx(1900.0, abs=1e-6)


# ─── Regression: the tl.line receiver depth is bounds-checked ─────────────


@pytest.mark.requires_binary
def test_tl_line_receiver_depth_stays_inside_the_pe_arrays(tmp_path):
    """``ramsurf1.5.f:427`` reads ``u(ir)`` / ``f3(ir+1)`` with no bounds
    check, so an unclamped ``zr_line`` past the PE domain reads out of
    bounds. The writer must receive a depth inside ``nz = zmax/dz - 0.5``."""
    env = _env(bottom=_fluid_bottom())
    src = Source(depths=50.0, frequencies=100.0)
    rcv = Receiver(depths=np.array([50.0, 5000.0]),
                   ranges=np.linspace(500.0, 3000.0, 10))
    model = RAM(backend='ramgeo', verbose=False, dr=20.0, dz=2.0,
                work_dir=str(tmp_path), cleanup=False)
    with pytest.warns(UserWarning, match='exceed the PE domain'):
        model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
    zmax, dz = (float(x) for x in
                (tmp_path / 'ramgeo.in').read_text().splitlines()[3].split()[:2])
    zr_line = float((tmp_path / 'ramgeo.in').read_text().splitlines()[1].split()[2])
    nz = int(zmax / dz - 0.5)
    assert 1 + zr_line / dz + 1 <= nz + 2


@pytest.mark.requires_binary
class TestRamStampsCMax:
    """Every RAM result carries ``c_max`` in ``run_settings.waveguide``, the
    fastest compressional speed the PE domain meshes through.

    ``Field.to_time_trace`` anchors the output window on ``r / c_max`` — the
    earliest arrival. Without the key it falls back to an estimate and warns,
    so a result that omits it degrades the time series silently.
    """

    #: Water 1500, sediment 1650, basement 1900 — the basement is fastest and
    #: the RAM domain meshes through it, so it sets the earliest arrival.
    EXPECTED = 1900.0

    def _rig(self):
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([25.0, 75.0]),
                       ranges=np.linspace(500.0, 5000.0, 10))
        return _env(bottom=_fluid_layered_bottom()), src, rcv

    @pytest.mark.parametrize('backend', ['mpirams', 'ramgeo'])
    def test_narrowband_carries_c_max(self, backend):
        env, src, rcv = self._rig()
        result = RAM(backend=backend, verbose=False, dr=20.0, dz=2.0).run(
            env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert result.run_settings.waveguide.c_max == pytest.approx(
            self.EXPECTED)

    @pytest.mark.parametrize('backend', ['mpirams', 'ramgeo'])
    def test_broadband_carries_c_max(self, backend):
        env, src, rcv = self._rig()
        src = Source(depths=50.0, frequencies=np.linspace(80.0, 120.0, 5))
        result = RAM(backend=backend, verbose=False, dr=20.0, dz=2.0).run(
            env, src, rcv, run_mode=RunMode.BROADBAND)
        assert result.run_settings.waveguide.c_max == pytest.approx(
            self.EXPECTED)

    def test_c_max_includes_the_seabed_not_just_the_water(self):
        """A water-only c_max would anchor the window behind the
        bottom-refracted first arrival."""
        env, _, _ = self._rig()
        assert speed_bounds(env)[1] == pytest.approx(self.EXPECTED)
        assert float(np.max(env.ssp.sound_speed)) < self.EXPECTED

    def test_time_series_does_not_warn_about_an_estimated_window(self):
        """The whole point of the key: a long-range trace anchors exactly."""
        env, _, _ = self._rig()
        fs, n = 2000.0, 256
        t = np.arange(n) / fs
        waveform = np.sin(2 * np.pi * 100.0 * t) * np.hanning(n)
        src = Source(depths=50.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([75.0]), ranges=np.array([40000.0]))
        with recorded_warnings() as caught:
            result = RAM(verbose=False, dr=50.0, dz=2.0).run(
                env, src, rcv, run_mode=RunMode.TIME_SERIES,
                frequencies=np.linspace(60.0, 140.0, 17),
                source_waveform=waveform, sample_rate=fs,
            )
        assert result.run_settings.waveguide.c_max == pytest.approx(
            self.EXPECTED)
        assert not [w for w in caught if 'wrap to the end' in str(w.message)]


@pytest.mark.requires_binary
class TestTheRelaxationWarningDescribesTheGridThatRuns:
    """The Lytaev relaxation warning used to report ``eps_used`` — the
    threshold at which the SEARCH stopped — as if it were the accuracy of the
    grid returned. It is not: the search ladder runs down to
    ``pe_grid.dz_ladder_end`` (0.01 m, λ/200 above 750 Hz), while the
    binding limit on every
    ordinary run is the wrapper's own cost floor ``c_min/(16 f)`` (0.1156 m at
    800 Hz, 0.0462 at 2 kHz, 0.0185 at 5 kHz). The ε in the warning therefore
    belonged to a Δz an order of magnitude finer than the one marched: at
    800 Hz over 2 km it read ε=3e-02 for a grid whose real predicted error is
    2.38.

    Flooring the LADDER at that cost floor was tried and rejected on
    measurement: it forces further ε relaxation, which licenses a coarser Δx,
    and the marched field moved further from a converged (dr=1 m,
    dz=0.03 m) grid — with 2 kHz refused outright where it had run. The
    selection is therefore unchanged and the warning tells the truth
    instead.
    """

    ENV = dict(bathymetry=100.0, ssp=1500.0,
               bottom=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=1600.0, density=1.5,
                                         attenuation=0.5))
    FREQ = 800.0
    RMAX = 2000.0

    def _env(self):
        return Environment(name='relax', **self.ENV)

    def _relax(self, backend='ramgeo', **model_kwargs):
        """The default chooser's relaxation (``accuracy`` unset): its
        message, a log line or a warning."""
        model = RAM(backend=backend, verbose=False, **model_kwargs)
        env = self._env()
        logged = []
        model._log = lambda msg, level='info': logged.append(msg)
        with recorded_warnings() as caught:
            dr, dz = ram_grid.compute_grid_lytaev(
                env, self.FREQ, max_range=self.RMAX, kind=backend,
                knobs=model._knob_record(), log=model._log)
        texts = [str(w.message) for w in caught
                 if 'Lytaev relaxed' in str(w.message)]
        texts += [m for m in logged if 'Lytaev relaxed' in m]
        assert texts, 'the relaxation message did not appear anywhere'
        warned = any('Lytaev relaxed' in str(w.message) for w in caught)
        return model, env, dr, dz, texts[0], warned

    def test_the_warning_reports_the_returned_grids_own_error(self):
        from uacpy.models.pe_grid import grid_error
        model, env, dr, dz, text, _ = self._relax()
        c_min_all, c_max_all = speed_bounds(env)
        c_min, c_max = ram_domain.water_speed_bounds(env)
        c0 = ram_domain.resolve_c0(env, knobs=model._knob_record())
        c_min, c_max = min(c_min, c0), max(c_max, c0)   # the scored band
        # angle_max_deg is whichever relaxation rung succeeded, so score the
        # returned grid at each rung and require the warning to name one.
        candidates = [
            grid_error(dr=dr, dz=dz, frequency=self.FREQ, c_min=c_min,
                       c_max=c_max, rmax=self.RMAX, c0=c0,
                       angle_max_deg=theta, n_pade=int(model.n_pade), alpha=0.0,
                       c_min_all=c_min_all, c_max_all=c_max_all)
            for theta in (30.0, 20.0, 15.0)
        ]
        assert f"dr={dr:.3g} m, dz={dz:.3g} m" in text
        assert any(f"predicted error of {e:.2e}" in text for e in candidates), (
            f"the warning does not name the returned grid's own error; "
            f"candidates {[f'{e:.2e}' for e in candidates]}, text: {text}")

    def test_the_warning_names_the_floor_and_the_refinement_from_it(self):
        from uacpy.models.ram._grid import LAMBDA_PER_DZ_FLOOR
        _model, _env, _dr, dz, text, _ = self._relax()
        floor = 1500.0 / (LAMBDA_PER_DZ_FLOOR * self.FREQ)
        assert f"starts at the dz={floor:.4g} m floor" in text
        assert f"refined to dz={dz:.4g} m" in text
        assert 'ladder end' in text

    def test_the_selected_grid_is_the_one_an_unfloored_ladder_finds(self):
        """Guard against re-flooring the search ladder: the dr returned is
        the one ``optimize_grid`` finds with its own ladder end
        (``dz_ladder_end``),
        at the ε rung the relaxation stopped on. Checked on mpiramS, whose
        dr carries no output-stride cap; the dz starts at the λ/16 floor and
        is refined until the band's steepest component scores under 1 —
        on the floor it reads 1.14 dB median |dTL| from Scooter on a sand
        channel at 800 Hz to 2 km, refined 0.36 dB."""
        from uacpy.models.pe_grid import dz_ladder_end, optimize_grid
        model, env, dr, dz, text, _ = self._relax(backend='mpirams')
        eps_used = float(re.search(r'ε=[0-9e+-]+→([0-9e+-]+)', text).group(1))
        c_min_all, c_max_all = speed_bounds(env)
        c0 = ram_domain.resolve_c0(env, knobs=model._knob_record())
        c_min, c_max = ram_domain.water_speed_bounds(env)
        c_min, c_max = min(c_min, c0), max(c_max, c0)   # the scored band
        res = optimize_grid(frequency=self.FREQ, c_min=c_min, c_max=c_max,
                            rmax=self.RMAX, c0=c0,
                            angle_max_deg=30.0, eps=eps_used, n_pade=int(model.n_pade),
                            alpha=0.0, c_min_all=c_min_all,
                            c_max_all=c_max_all)
        assert res.dz < 1500.0 / (16.0 * self.FREQ), (
            "the search ladder must run below the floor for this to bite")
        assert res.dz >= dz_ladder_end(self.FREQ, c_min)
        assert dr == pytest.approx(res.dr, rel=1e-9)
        floor = 1500.0 / (16.0 * self.FREQ)
        assert res.dz <= dz < floor
        from uacpy.models.pe_grid import grid_error
        assert grid_error(dr=dr, dz=dz, frequency=self.FREQ, c_min=c_min,
                          c_max=c_max, rmax=self.RMAX, c0=c0, angle_max_deg=30.0,
                          n_pade=int(model.n_pade), alpha=0.0,
                          c_min_all=c_min_all, c_max_all=c_max_all) < 1.0

    def test_a_saturated_error_is_labelled_not_resolved(self, monkeypatch):
        """``grid_error`` saturates at τ ≤ 2 per step, so a value at or
        above 1 ranks nothing; the message says so instead of quoting it as
        an estimate. The refinement is held off here (as the depth budget
        holds it on a deep column), so the floored grid is the one scored."""
        monkeypatch.setattr(
            'uacpy.models.ram._grid.refine_dz_for_the_steepest_component',
            lambda self, *a, **k: None)
        _model, _env, _dr, _dz, text, _ = self._relax()
        err = float(re.search(r'predicted error of ([0-9.e+-]+)', text).group(1))
        assert err >= 1.0
        assert 'not resolved by the model' in text

    def test_an_epsilon_only_relaxation_is_a_log_line_and_a_pinned_accuracy_is_not_relaxed(
            self):
        """The ε rung is forced on essentially every run at and above
        ~500 Hz by the ladder's own 0.01 m end, and the marched dz is then
        the floor anyway, so at the default accuracy it is a log line — the
        same policy as the floor's own message. A pinned accuracy is never
        relaxed: the same case is refused naming it."""
        _, _, _, _, text, warned = self._relax()
        assert not warned
        assert 'Lytaev relaxed' in text
        model = RAM(backend='ramgeo', accuracy=1e-3, verbose=False)
        with pytest.raises(ConfigurationError,
                           match='pinned accuracy=0.001'):
            ram_grid.compute_grid_lytaev(
                self._env(), self.FREQ, max_range=self.RMAX, kind='ramgeo',
                knobs=model._knob_record(), log=model._log)

    @pytest.mark.parametrize('eps_used,warns', [(0.243, False), (0.729, True)])
    def test_a_rung_past_the_routine_range_warns_at_the_default_accuracy(
            self, monkeypatch, eps_used, warns):
        """Up to ``ROUTINE_EPS_RELAXATION`` (0.5) an ε relaxation is routine
        and logged; the 0.729 rung is a grid the chooser used to refuse, so
        it warns even at the default accuracy and says which component its
        score bounds."""
        from uacpy.models.ram._grid import ROUTINE_EPS_RELAXATION
        assert 0.243 < ROUTINE_EPS_RELAXATION < 0.729
        model = RAM(backend='ramgeo', verbose=False)
        monkeypatch.setattr(
            'uacpy.models.ram._grid.optimize_grid_relaxing',
            lambda **kw: (SimpleNamespace(dr=10.0, dz=0.5), eps_used, kw['theta0']))
        with recorded_warnings() as caught:
            ram_grid.compute_grid_lytaev(self._env(), 100.0,
                                       max_range=self.RMAX, kind='ramgeo',
                                       knobs=model._knob_record(),
                                       log=model._log)
        relaxed = [str(w.message) for w in caught
                   if 'Lytaev relaxed' in str(w.message)]
        assert bool(relaxed) is warns
        if warns:
            assert 'steepest scored component' in relaxed[0]

    def test_the_theta_clause_appears_only_when_the_aperture_narrowed(
            self, monkeypatch):
        _, _, _, _, text, _ = self._relax()
        assert 'θ_max=' not in text, text
        # A narrowed aperture changes the physics asked for: it warns even at
        # the default accuracy, and names the step it took.
        model = RAM(backend='ramgeo', verbose=False)
        monkeypatch.setattr(
            'uacpy.models.ram._grid.optimize_grid_relaxing',
            lambda **kw: (SimpleNamespace(dr=10.0, dz=0.5), kw['eps0'], 20.0))
        with pytest.warns(UserWarning, match='Lytaev relaxed') as record:
            ram_grid.compute_grid_lytaev(self._env(), 100.0,
                                       max_range=self.RMAX, kind='ramgeo',
                                       knobs=model._knob_record(),
                                       log=model._log)
        texts = [str(w.message) for w in record
                 if 'Lytaev relaxed' in str(w.message)]
        assert 'θ_max=30°→20°' in texts[0]
        # ε did not move, so no "ε=1e-03→1e-03" clause describes a step
        # that was never taken.
        assert 'ε=1e-03→' not in texts[0], texts[0]

    @staticmethod
    def _no_grid_is_feasible(monkeypatch):
        """Every candidate refused, as on a band the ladder cannot meet: the
        λ/200 ladder end and the 100 000-point budget leave no ordinary
        case infeasible, so the refusal is driven directly."""
        from uacpy.models.pe_grid import GridInfeasibleError

        def refuse(**kw):
            raise GridInfeasibleError(
                f"No (Δx, Δz) candidate satisfies ε={kw['eps']:.2e}.")
        monkeypatch.setattr('uacpy.models.ram._grid.optimize_grid', refuse)

    def test_an_infeasible_search_names_frequency_range_and_floor(
            self, monkeypatch):
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.models.ram._grid import LAMBDA_PER_DZ_FLOOR
        self._no_grid_is_feasible(monkeypatch)
        model = RAM(backend='ramgeo', verbose=False)
        with pytest.raises(ConfigurationError,
                           match='no Lytaev grid feasible') as excinfo:
            ram_grid.compute_grid_lytaev(self._env(), 10000.0,
                                       max_range=self.RMAX, kind='ramgeo',
                                       knobs=model._knob_record(),
                                       log=model._log)
        text = str(excinfo.value)
        assert 'f=10000.0 Hz' in text
        assert f'rmax={self.RMAX:.0f} m' in text
        assert f'{1500.0 / (LAMBDA_PER_DZ_FLOOR * 10000.0):.4g} m' in text

    @pytest.mark.requires_binary
    def test_shallow_water_at_2_khz_runs_and_matches_scooter(self):
        """2 kHz over 50 m of water on a 1700 m/s seabed to 2 km: with
        ``dz`` refined for the band's steepest component the march reads
        about 0.3 dB median |dTL| from Scooter (0.13 dB at worst on the
        200 m range-averaged level). The pin is the field error, not the
        score."""
        from uacpy.models import Scooter
        env = Environment(name='2khz', bathymetry=50.0, ssp=1500.0,
                          bottom=BoundaryProperties(
                              acoustic_type='half-space', sound_speed=1700.0,
                              density=1.5, attenuation=0.5))
        src = Source(depths=20.0, frequencies=2000.0)
        rcv = Receiver(depths=np.arange(5.0, 50.0, 5.0),
                       ranges=np.arange(1000.0, 2000.0, 10.0))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ram = RAM(verbose=False).run(env, src, rcv)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ref = Scooter(verbose=False).run(env, src, rcv)
        assert np.nanmedian(np.abs(ram.tl - ref.tl)) < 0.6
        p_ram, p_ref = 10 ** (-ram.tl / 10), 10 ** (-ref.tl / 10)
        bins = [10 * np.log10(np.nanmean(p_ram[:, i:i + 20])
                              / np.nanmean(p_ref[:, i:i + 20]))
                for i in range(0, p_ram.shape[1], 20)]
        assert np.max(np.abs(bins)) < 0.3

    def test_an_infeasible_search_names_the_last_epsilon_it_tried(
            self, monkeypatch):
        """The ladder triples ε from 1e-3 while the next rung stays below
        ``EPS_LADDER_CEILING`` (1, where the score saturates), so the last
        value asked of the optimiser is 0.729, and the refusal names that
        rung rather than the ceiling."""
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.models.ram._grid import EPS_LADDER_CEILING
        eps_last = 1e-3
        while eps_last * 3.0 < EPS_LADDER_CEILING:
            eps_last *= 3.0
        assert eps_last == pytest.approx(0.729)
        self._no_grid_is_feasible(monkeypatch)
        with pytest.raises(ConfigurationError,
                           match='no Lytaev grid feasible') as excinfo:
            model = RAM(backend='ramgeo', verbose=False)
            ram_grid.compute_grid_lytaev(
                self._env(), 10000.0, max_range=self.RMAX, kind='ramgeo',
                knobs=model._knob_record(), log=model._log)
        text = str(excinfo.value)
        assert f'ε={eps_last:.3g}' in text
        assert 'ε=1 ' not in text

    def test_the_refusal_prescribes_a_pinned_grid_ladder(self, monkeypatch):
        """A pinned grid is unscored on every backend, so the refusal has to
        say how to converge one: dz first (it bound the hard rock case), then
        dr, against a reference model."""
        from uacpy.core.exceptions import ConfigurationError
        self._no_grid_is_feasible(monkeypatch)
        with pytest.raises(ConfigurationError,
                           match='no Lytaev grid feasible') as excinfo:
            model = RAM(backend='ramgeo', verbose=False)
            ram_grid.compute_grid_lytaev(
                self._env(), 10000.0, max_range=self.RMAX, kind='ramgeo',
                knobs=model._knob_record(), log=model._log)
        text = str(excinfo.value)
        assert 'halve dz' in text and 'halve dr' in text
        assert 'unscored' in text

    def test_the_scored_band_is_the_water_column_widened_to_c0(self):
        """The accuracy band is the water column (``c_min``/``c_max`` of the
        SSP) widened to contain the ``c0`` Eq. (15) puts above it, inside the
        medium's hull: the widening buys the finer dr whose near field
        measures closer to Kraken (sand 25 m against 57 m at 200 Hz, 9 × 19
        receivers). Checked on mpiramS, whose dr carries no output-stride
        cap, at a frequency where ε=1e-3 is met without relaxation."""
        from uacpy.models.pe_grid import optimal_c0, optimize_grid
        model = RAM(backend='mpirams', verbose=False)
        env = self._env()
        c_min_all, c_max_all = speed_bounds(env)
        c_min, c_max = ram_domain.water_speed_bounds(env)
        c0 = ram_domain.resolve_c0(env, knobs=model._knob_record())
        assert c0 == pytest.approx(optimal_c0(c_min, c_max, 30.0,
                                              c_max_all=c_max_all))
        assert c0 > c_max, "c0 inside the water band would make this blind"
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dr, _dz = ram_grid.compute_grid_lytaev(
                env, 200.0, max_range=5000.0, kind='mpirams',
                knobs=model._knob_record(), log=model._log)
        kw = dict(frequency=200.0, rmax=5000.0, c0=c0, angle_max_deg=30.0, eps=1e-3,
                  n_pade=int(model.n_pade), alpha=0.0,
                  c_min_all=c_min_all, c_max_all=c_max_all)
        widened = optimize_grid(c_min=c_min, c_max=c0, **kw)
        water = optimize_grid(c_min=c_min, c_max=c_max, **kw)
        assert dr == pytest.approx(float(widened.dr), rel=1e-9)
        assert dr < float(water.dr), "the widening must buy a finer step"

    def test_a_hard_rock_seabed_gets_a_refined_grid_and_no_warning(self):
        """The one-hull chooser refused a 5500 m/s seabed at every rung; the
        band chooser returns a grid, and because the λ/16 floor cannot carry
        the modes trapped out to the 74° critical angle, dz is refined from
        the floor until they score under the limit — so the march runs
        finite and silent. One tiny mpiramS march."""
        env = Environment(name='hard_rock', bathymetry=100.0, ssp=1500.0,
                          bottom=BoundaryProperties(
                              acoustic_type='half-space', sound_speed=5500.0,
                              density=2.6, attenuation=0.1))
        src = Source(depths=25.0, frequencies=100.0)
        rcv = Receiver(depths=[30.0, 70.0], ranges=[500.0, 1000.0])
        model = RAM(backend='mpirams', verbose=False)
        logged = []
        model._log = lambda msg, level='info': logged.append(msg)
        with recorded_warnings() as caught:
            tl = model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        texts = [str(w.message) for w in caught
                 if 'traps modes' in str(w.message)]
        assert texts == []
        assert np.all(np.isfinite(tl.data))
        floor = 1500.0 / (16.0 * 100.0)
        assert tl.run_settings.engine.grids[0].dz < floor
        refined = [m for m in logged if 'refined dz from' in m]
        assert refined and '74°' in ''.join(
            m for m in logged if 'Lytaev grid' in m)


@pytest.mark.requires_binary
class TestRamAppliesTheStabilityFloor:
    """The Lytaev search optimises accuracy alone; RAM then bounds the
    resulting Δz to what its backend needs, and says so.

    A cost floor ``λ_p/16`` (``LAMBDA_PER_DZ_FLOOR``) stops the optimizer
    demanding an absurdly fine depth grid. For ``rams`` the shear wavelength
    is the binding physical scale, so :func:`rams_dz_shear_cap` caps Δz at
    ``λ_s/14`` and also bounds how far the cost floor may coarsen it. The
    bounds live here rather than in ``optimize_grid`` so one function owns
    the grid actually marched.
    """

    def _elastic_env(self, shear_speed):
        return _env(bottom=SeabedColumn(
            layers=[SedimentLayer(thickness=20, sound_speed=1700,
                                  density=1.5, attenuation=0.5,
                                  shear_speed=shear_speed,
                                  shear_attenuation=1.0)],
            halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1900, density=2.0,
                attenuation=0.1, shear_speed=shear_speed,
                shear_attenuation=0.5),
        ))

    def test_the_shear_wavelength_caps_dz(self):
        """A fast shear seabed at low frequency makes λ_s/8 the binding bound,
        so the returned grid must resolve it.

        Collins (1991) JASA 89(3) 1050-1057 resolves λ_s at 14-85 points per
        wavelength in all four of its worked examples; a grid coarser than
        λ_s/8 does not merely lose accuracy, the rams0.5 march diverges.
        """
        from uacpy.models.pe_grid import rams_dz_shear_cap
        env = self._elastic_env(shear_speed=1200.0)
        freq = 30.0
        cap = rams_dz_shear_cap(1200.0, freq)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = RAM(backend='rams', verbose=False)
            dr, dz = ram_grid.compute_grid_lytaev(
                env, freq=freq, max_range=5000.0, kind='rams',
                knobs=model._knob_record(), log=model._log)
        assert dz <= cap * (1.0 + 1e-9), f"dz={dz} coarser than the cap {cap}"
        assert dr > 0

    def test_raising_an_automatic_dz_is_a_log_line_and_a_pinned_accuracy_is_not_raised(
            self, capsys):
        """The floor is the package's own policy for an automatic grid and
        binds on nearly every run, so on the default accuracy target it is
        status, an info log line. A pinned accuracy is met as given: no
        floor raises its dz, which the shear cap still bounds."""
        from uacpy.models.pe_grid import rams_dz_shear_cap
        env = self._elastic_env(shear_speed=1200.0)
        kw = dict(env=env, freq=30.0, max_range=5000.0, kind='rams')
        dzs = {}
        for accuracy in (None, 1e-3):
            extra = {} if accuracy is None else {'accuracy': accuracy}
            model = RAM(backend='rams', verbose='info', **extra)
            capsys.readouterr()
            with recorded_warnings() as caught:
                _, dzs[accuracy] = ram_grid.compute_grid_lytaev(
                    **kw, knobs=model._knob_record(), log=model._log)
            assert not [w for w in caught
                        if 'shear-wavelength resolution' in str(w.message)]
            raised = 'shear-wavelength resolution' in capsys.readouterr().out
            assert raised is (accuracy is None), accuracy
        assert dzs[1e-3] <= rams_dz_shear_cap(1200.0, 30.0) * (1 + 1e-9)
        assert dzs[1e-3] < dzs[None]

    @pytest.mark.parametrize('kind', ['mpirams', 'ramgeo'])
    def test_a_pinned_dz_finer_than_the_floor_is_marched_as_given(self, kind):
        """The floor raises only an automatic dz: 0.1 m sits under the
        λ_p/16 = 0.94 m floor at 100 Hz, and the grid keeps it, with no
        notice of a raise."""
        from uacpy.models.ram._collins import resolve_collins_grid
        from uacpy.models.ram._mpirams import resolve_mpirams_grid
        env = _env(bottom=_fluid_bottom())
        model = RAM(backend=kind, dz=0.1, verbose=False)
        kw = dict(knobs=model._knob_record(), log=model._log)
        with recorded_warnings() as caught:
            if kind == 'mpirams':
                _dr, dz = resolve_mpirams_grid(env, 100.0, 5000.0, **kw)
            else:
                _dr, dz, _zmax = resolve_collins_grid(
                    env, 100.0, kind, 5000.0, None, None, None, **kw)
        assert dz == 0.1
        assert not [w for w in caught if 'raised dz' in str(w.message)]

    def test_a_fluid_env_gets_the_acoustic_floor_not_the_shear_one(self):
        """``rams_dz_shear_cap`` returns 0 without shear, so the acoustic
        λ_p/16 bound is what applies."""
        from uacpy.models.ram._grid import LAMBDA_PER_DZ_FLOOR
        env = _env(bottom=_fluid_bottom())
        freq = 100.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = RAM(verbose=False)
            _dr, dz, *_ = ram_grid.compute_grid_lytaev(
                env, freq=freq, max_range=5000.0, kind='mpirams',
                knobs=model._knob_record(), log=model._log)
        assert dz >= 1500.0 / (LAMBDA_PER_DZ_FLOOR * freq) * (1.0 - 1e-9)

    def test_an_explicit_dz_is_not_overridden_by_the_floor(self):
        """The floor is a default-path guard; a pinned grid is the user's."""
        env = self._elastic_env(shear_speed=1200.0)
        model = RAM(backend='rams', verbose=False, dr=20.0, dz=0.25)
        assert model.dz == 0.25


# ─── Regression: the Collins output grid reaches the deepest receiver ─────


class TestCollinsPlotDepthReachesTheDeepestReceiver:
    """The Collins codes truncate ``nzplt = zmplt/dz - 0.5`` into an integer
    (``ramgeo1.5.f:131``, ``ramsurf1.5.f:112``, ``rams0.5.f:133``) and store
    output up to grid index ``nzplt``, whose depth is ``(nzplt-1)·dz``
    (``ri = 1 + zr/dz``, ``ramgeo1.5.f:126-127``). ``zmplt`` must therefore
    carry more than one ``dz`` of headroom over the deepest requested depth,
    plus whatever ``depth_decimation`` strides past."""

    @staticmethod
    def _fortran_deepest(zmplt, dz, ndz, kind):
        """Literal transcription of the vendored output loops: ``nzplt`` from
        the truncating integer assignment, then ``do i = start, nzplt, ndz``
        with ``start = ndz`` (fluid) or ``1+ndz`` (rams0.5), index ``i`` at
        depth ``(i-1)·dz``."""
        nzplt = int(zmplt / dz - 0.5)
        start = 1 + ndz if kind == 'rams' else ndz
        visited = range(start, nzplt + 1, ndz)
        return (visited[-1] - 1) * dz if len(visited) else -1.0

    @pytest.mark.parametrize('kind', ['ramgeo', 'ramsurf', 'rams'])
    @pytest.mark.parametrize('ndz', [1, 2, 5])
    @pytest.mark.parametrize('dz', [0.25, 0.5, 1.0, 2.2222222])
    @pytest.mark.parametrize('target', [100.0, 97.5, 63.7])
    def test_the_binary_formula_stores_a_sample_at_or_below_the_target(
            self, dz, target, ndz, kind):
        zmplt = ram_collins.collins_zmplt(target, dz, 400.0, ndz, kind)
        assert zmplt <= 400.0
        deepest = ram_collins.collins_deepest_output(zmplt, dz, ndz, kind)
        assert deepest == pytest.approx(
            self._fortran_deepest(zmplt, dz, ndz, kind))
        assert deepest >= target

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('kind', ['ramgeo', 'ramsurf', 'rams'])
    def test_the_generated_deck_reaches_the_seafloor(self, kind, tmp_path):
        """End-to-end: a receiver on the seafloor must come back finite on
        every Collins backend, with no warning."""
        env = _env(
            bottom=(_elastic_bottom() if kind == 'rams'
                    else _fluid_layered_bottom()),
            altimetry=([(0.0, 0.0), (5000.0, 0.0)] if kind == 'ramsurf'
                       else None),
        )
        src = Source(depths=20.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([50.0, 100.0]), ranges=np.array([3000.0]))
        model = RAM(backend=kind, verbose=False, dr=10.0, dz=0.25, zmax=400.0,
                    work_dir=str(tmp_path), cleanup=False)
        with recorded_warnings() as caught:
            field = model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert np.all(np.isfinite(np.asarray(field.data)))
        assert not [w for w in caught if 'exceed the PE domain' in str(w.message)]

        deck = (tmp_path / {'rams': 'rams.in',
                            'ramgeo': 'ramgeo.in'}.get(kind, 'ram.in'))
        _zmax, dz, ndz, zmplt = (
            float(x) for x in deck.read_text().splitlines()[3].split()[:4])
        assert ram_collins.collins_deepest_output(zmplt, dz, int(ndz),
                                                  kind) >= 100.0

    @pytest.mark.requires_binary
    def test_decimated_output_reaches_the_seafloor(self, tmp_path):
        """``depth_decimation`` strides the same loop, so the deepest visited
        index — not ``nzplt`` — is what has to reach the receiver."""
        env = _env(bottom=_fluid_layered_bottom())
        src = Source(depths=20.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([100.0]), ranges=np.array([3000.0]))
        model = RAM(backend='ramgeo', verbose=False, dr=10.0, dz=0.25,
                    zmax=400.0, depth_decimation=5, work_dir=str(tmp_path),
                    cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            field = model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)
        assert np.all(np.isfinite(np.asarray(field.data)))


# ─── Regression: the mpiramS sub-bottom keeps its layer/half-space step ───


@pytest.mark.requires_binary
class TestMpiramsLayeredSubBottomIsNotSmeared:
    """``profl`` puts the sediment control points at ``zwork = [0, d,
    d + k·sedlayer/(nzs-3), max(zg(n), …)]`` and interpolates them linearly
    (``mpiramS/src/ram.f90:334-350``, ``gorp`` at ``:373-403``). Only one control
    point lies between ``d + sedlayer`` and the domain floor, so whatever
    contrast sits between the last two points is spread over the entire
    sub-bottom. The half-space must therefore already be reached at
    ``d + sedlayer`` — control point ``nzs-1``, not ``nzs``."""

    def _layered_env(self):
        # rho_w = 1: the pins below read the seabed density back as written.
        return Environment(
            name='layered', bathymetry=100.0, ssp=1500.0, water_density=1.0,
            bottom=SeabedColumn(
                layers=[SedimentLayer(thickness=5.0, sound_speed=1520.0,
                                      density=1.3, attenuation=0.2)],
                halfspace=BoundaryProperties(
                    acoustic_type='half-space', sound_speed=2800.0,
                    density=2.5, attenuation=0.1)))

    def test_the_deck_puts_the_halfspace_at_the_last_interior_point(
            self, tmp_path):
        model = RAM(backend='mpirams', verbose=False)
        env = self._layered_env()
        sedlayer, nzs, cs, rho, attn, isedrd, _sed = \
            _bottom_props(model, env, tmp_path)
        assert isedrd == 0
        cwg = 1500.0
        # Fortran index nzs-1 is at d + sedlayer, index nzs at the domain
        # floor; both must already carry the half-space.
        assert cs[nzs - 2] + cwg == pytest.approx(2800.0)
        assert cs[nzs - 1] + cwg == pytest.approx(2800.0)
        assert rho[nzs - 2] == pytest.approx(2.5)
        assert rho[nzs - 1] == pytest.approx(2.5)
        # ``sedlayer`` IS the absorbing layer's start
        # (:func:`~uacpy.models.ram._domain.absorber_span`). The automatic grid
        # holds the whole sediment stack, so that span clears the modelled 5 m
        # layer and the seabed pad below it. The interior
        # control points still resolve the layer/half-space step at
        # ``sedlayer/(nzs-3)`` rather than ramping it: the last point inside
        # the 5 m layer still carries the layer, the first point below it
        # already carries the half-space.
        span = ram_domain.absorber_span(
            env, 100.0, ram_mpirams.mpirams_zmax(
                env, 100.0, 0.5, max_range=5000.0, knobs=model._knob_record(),
                log=model._log), knobs=model._knob_record())
        assert sedlayer == pytest.approx(span)
        # stack + the seabed pad (the deeper of two bottom wavelengths and the
        # continuous spectrum's reach), snapped onto the 0.5 m grid
        pad = max(2.0 * 2800.0 / 100.0,
                  ram_domain.leaky_field_depth(env, 100.0, 5000.0,
                                               knobs=model._knob_record()))
        assert sedlayer == pytest.approx(5.0 + pad, abs=0.5)
        assert sedlayer > env.bottom.total_thickness_max()
        z_sed = np.linspace(0.0, sedlayer, nzs - 2)
        last_in_layer = int(np.where(z_sed < 5.0)[0][-1])
        first_below = int(np.where(z_sed > 5.0)[0][0])
        assert cs[1 + last_in_layer] + cwg == pytest.approx(1520.0)
        assert cs[1 + first_below] + cwg == pytest.approx(2800.0)

    @staticmethod
    def _cross_backend_median(env, tmp_path, *, zmax, tag, dz=0.25):
        src = Source(depths=20.0, frequencies=100.0)
        rcv = Receiver(depths=np.arange(2.0, 99.0, 4.0),
                       ranges=np.arange(1000.0, 10001.0, 500.0))

        def tl(backend):
            model = RAM(backend=backend, verbose=False, dr=10.0, dz=dz,
                        zmax=zmax,
                        work_dir=str(tmp_path / f'{tag}_{backend}'))
            data = np.abs(np.asarray(
                model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL).data
            ).squeeze())
            with np.errstate(divide='ignore'):
                return -20.0 * np.log10(data)

        diff = np.abs(tl('mpirams') - tl('ramgeo'))
        return float(np.median(diff[np.isfinite(diff)]))

    @pytest.mark.slow
    def test_mpirams_and_ramgeo_converge_as_the_grid_refines(self, tmp_path):
        """Cross-backend agreement must IMPROVE as ``dz`` refines.

        The RAM manual prescribes settling these questions by convergence test
        — "accuracy may be controlled by performing simple convergence tests to
        determine ... the location of the lower boundary, and the thickness of
        the absorbing layer" — so the physics to assert is the trend, not a
        level. What remains at a fixed ``dz`` is honest discretisation of a
        5 m, high-contrast layer: the two codes place its step differently
        (``gorp`` interpolates the control points, while ``zread``'s
        ``if(i.eq.iold)i=i+1`` — ``ramgeo1.5.f:223`` — bumps the discontinuity
        to the next node when two breakpoints land on one grid index), and
        that difference shrinks with the cell size rather than persisting.
        """
        env = self._layered_env()
        coarse = self._cross_backend_median(env, tmp_path, zmax=700.0,
                                            tag='coarse', dz=0.5)
        fine = self._cross_backend_median(env, tmp_path, zmax=700.0,
                                          tag='fine', dz=0.125)
        assert fine < coarse, (
            f"refining dz from 0.5 m to 0.125 m moved the mpiramS/ramgeo "
            f"median from {coarse:.3f} dB to {fine:.3f} dB; a discretisation "
            f"difference must shrink with the cell size")


# ─── Regression: the mpiramS absorbing layer is the width that was asked ──


@pytest.mark.requires_binary  # runs mpiramS
class TestMpiramsAbsorbingLayerHasTheRequestedWidth:
    """``profl`` interpolates the sediment arrays linearly between control
    point ``nzs-1`` at ``seafloor + sedlayer`` and control point ``nzs`` at
    ``zmax`` (``mpiramS/src/ram.f90:334-342,345-350``), and only the last point
    carries ``absorber_attenuation``. The absorbing layer is therefore the span
    ``[seafloor + sedlayer, zmax]``, so ``sedlayer`` is what sets its width.

    Collins sizes that layer at "the lower **few wavelengths** of the grid"
    (RAM manual), which is what ``absorber_width_wavelengths`` requests. Running the
    ramp from just below the seabed instead replaces the seabed's own
    attenuation with an artificial gradient across the whole sub-bottom.
    """

    @staticmethod
    def _halfspace_env(cb=1600.0, rho=1.8, att=0.5):
        return Environment(
            name='hs', bathymetry=100.0, ssp=1500.0,
            bottom=SeabedColumn(layers=[], halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=cb, density=rho,
                attenuation=att)))

    @staticmethod
    def _geometry(model, env, zmax, freq=100.0):
        """``(absorber_width, requested_width)`` for the deck as written."""
        sedlayer, *_ = ram_mpirams.prepare_bottom_properties(
            env, Path(
                '.'), ram_domain.absorber_span(
                    env, freq, zmax, knobs=model._knob_record()), zmax,
            dz=float(model.dz) if model.dz is not None else 0.5,
            knobs=model._knob_record(), log=model._log)
        c0 = ram_domain.resolve_c0(env, knobs=model._knob_record())
        requested = model.absorber_width_wavelengths * c0 / freq
        return zmax - float(env.depth) - sedlayer, requested

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('zmax', [700.0, 1200.0, 2000.0])
    def test_a_pinned_zmax_does_not_turn_the_sub_bottom_into_sponge(self, zmax):
        env = self._halfspace_env()
        model = RAM(backend='mpirams', verbose=False, dz=0.25, zmax=zmax)
        width, requested = self._geometry(model, env, zmax)
        assert width == pytest.approx(requested, rel=1e-6)

    @pytest.mark.requires_binary
    def test_absorber_width_actually_moves_the_absorber(self):
        env = self._halfspace_env()
        widths = []
        for w in (10.0, 20.0, 40.0):
            model = RAM(backend='mpirams', verbose=False, dz=0.25, zmax=2000.0,
                        absorber_width_wavelengths=w)
            width, requested = self._geometry(model, env, 2000.0)
            assert width == pytest.approx(requested, rel=1e-6)
            widths.append(width)
        assert widths[0] < widths[1] < widths[2]

    @pytest.mark.requires_binary
    def test_the_absorber_never_eats_into_the_modelled_sediment(self):
        """A stack thicker than the room below it keeps its own attenuation;
        the layer is squeezed instead, exactly as
        ``ram._collins.ramp_absorbing_attenuation`` does for the Collins
        backends."""
        env = Environment(
            name='thick', bathymetry=100.0, ssp=1500.0,
            bottom=SeabedColumn(
                layers=[SedimentLayer(thickness=180.0, sound_speed=1700.0,
                                      density=1.8, attenuation=0.3)],
                halfspace=BoundaryProperties(
                    acoustic_type='half-space', sound_speed=2000.0,
                    density=2.0, attenuation=0.5)))
        model = RAM(backend='mpirams', verbose=False, dz=0.25, zmax=400.0)
        sedlayer, *_ = ram_mpirams.prepare_bottom_properties(
            env, Path(
                '.'), ram_domain.absorber_span(
                    env, 100.0, 400.0, knobs=model._knob_record()), 400.0,
            dz=0.25, knobs=model._knob_record(), log=model._log)
        assert sedlayer >= 180.0

    @pytest.mark.slow
    def test_the_two_backends_agree_once_the_absorber_matches(self, tmp_path):
        """The deck geometry asserted above, seen as physics. A half-space is
        a medium both PEs represent exactly, so once their absorbing layers
        span the same depths there is nothing left to separate them — any
        residual here is the absorber, not the seabed."""
        env = self._halfspace_env()
        src = Source(depths=20.0, frequencies=100.0)
        rcv = Receiver(depths=np.arange(2.0, 99.0, 4.0),
                       ranges=np.arange(1000.0, 10001.0, 500.0))

        def tl(backend):
            model = RAM(backend=backend, verbose=False, dr=10.0, dz=0.25,
                        zmax=700.0,
                        work_dir=str(tmp_path / f'agree_{backend}'))
            data = np.abs(np.asarray(
                model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL).data
            ).squeeze())
            with np.errstate(divide='ignore'):
                return -20.0 * np.log10(data)

        diff = np.abs(tl('mpirams') - tl('ramgeo'))
        median = float(np.median(diff[np.isfinite(diff)]))
        assert median < 0.5, f"mpiramS/ramgeo median {median:.3f} dB"


# ─── Regression: one profile-transition rule for every backend ───────────


class TestRangeSegmentMarkersAreMidpoints:
    """``if(r.ge.rp)`` (``ramgeo1.5.f:359``, ``ramsurf1.5.f:364``,
    ``rams0.5.f:332``) switches to a section at its marker range, while
    mpiramS marches with the nearest profile (``minloc(abs(rp-rint))``,
    ``mpiramS/src/ram.f90:231,241``) — the rule ``Bottom.at`` declares. The
    marker is the midpoint so the two agree."""

    def _env(self, breaks):
        columns = [
            SeabedColumn(layers=[], halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=c,
                density=1.5, attenuation=0.5))
            for c in (1700.0, 1550.0, 1450.0)[:len(breaks)]
        ]
        from uacpy.core.bottom import Bottom
        return Environment(
            name='rd', bathymetry=100.0, ssp=1500.0,
            bottom=Bottom(columns=columns, ranges=list(breaks)))

    @pytest.mark.requires_binary  # constructs RAM (resolves its binary)
    def test_markers_sit_halfway_between_consecutive_breakpoints(self):
        model = RAM(verbose=False)
        segs = ram_collins.collins_range_segments(
            self._env([0.0, 2500.0, 6000.0]), 'ramgeo', zmax=300.0, freq=150.0,
            knobs=model._knob_record())
        assert [s['range'] for s in segs] == [0.0, 1250.0, 4250.0]

    @pytest.mark.requires_binary
    def test_the_written_deck_carries_the_midpoint(self, tmp_path):
        src = Source(depths=25.0, frequencies=150.0)
        rcv = Receiver(depths=np.array([50.0]),
                       ranges=np.array([1000.0, 5000.0]))
        model = RAM(backend='ramgeo', verbose=False, dr=20.0, dz=0.5,
                    zmax=300.0, work_dir=str(tmp_path), cleanup=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.run(self._env([0.0, 2500.0]), src, rcv,
                      run_mode=RunMode.COHERENT_TL)
        rows = (tmp_path / 'ramgeo.in').read_text().splitlines()
        markers = [r.strip() for r in rows if len(r.split()) == 1
                   and r.strip() not in ('-1 -1',)]
        assert any(float(m) == 1250.0 for m in markers)


# ─── Regression: the broadband band must stay strictly positive ──────────


class TestBroadbandBandStaysPositive:
    """``peramx.f90:353-379`` builds ``frq(1) = fc - nf1/T`` with no
    positivity guard in the serial driver uacpy builds; its MPI sibling stops
    on exactly this test and names ``Q``
    (``mpiramS/src/peramx_mpi.f90:417-423``)."""

    def test_the_vector_matches_the_fortran_construction(self):
        frq = ram_band.broadband_frequencies(100.0, 4.0, 0.2)
        assert frq == pytest.approx([75.0, 80.0, 85.0, 90.0, 95.0, 100.0,
                                     105.0, 110.0, 115.0, 120.0, 125.0])

    def test_a_band_edge_at_or_below_zero_is_rejected(self):
        with pytest.raises(ConfigurationError, match='lower band edge'):
            ram_band.broadband_frequencies(100.0, 0.5, 0.2)
        with pytest.raises(ConfigurationError, match='lower band edge'):
            ram_band.broadband_frequencies(50.0, 1.0, 0.02)   # frq(1) == 0

    @pytest.mark.requires_binary
    @pytest.mark.parametrize('backend', ['mpirams', 'ramgeo'])
    def test_both_backends_reject_the_same_configuration(self, backend):
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=25.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
        with pytest.raises(ConfigurationError, match='lower band edge'):
            RAM(backend=backend, verbose=False, q_factor=0.5, record_duration=0.2).run(
                env, src, rcv, run_mode=RunMode.BROADBAND)


class TestASubBinBandMarchesTheCentreFrequencyAlone:
    """``peramx.f90:362-370``: a band narrower than one bin (``bw < df``)
    sets ``nf1 = 0`` and marches ``fc`` alone; from one bin wide upwards
    ``nf1 = int((bw - df)/df) + 1`` marches ``fc ± nf1·Δf``. Every backend
    follows that one rule — mpiramS inside its loop, the Collins family
    through :func:`~uacpy.models.ram._band.broadband_frequencies` — so a
    COHERENT_TL collapse (Q = 1e6, T = 1) is one march on all four, and the
    only band edge that can go non-positive is the ``Q``-driven one."""

    def test_a_sub_bin_band_marches_one_bin(self):
        assert ram_band.broadband_frequencies(800.0, 1e6,
                                              1.0).tolist() == [800.0]

    def test_a_band_exactly_one_bin_wide_marches_three(self):
        # bw = fc/Q = 1 Hz == df = 1/T: nf1 = 1, the low side of the rule.
        frq = ram_band.broadband_frequencies(100.0, 100.0, 1.0)
        assert frq == pytest.approx([99.0, 100.0, 101.0])

    def test_a_band_just_under_one_bin_wide_marches_one(self):
        assert ram_band.broadband_frequencies(100.0, 100.0001,
                                              1.0).tolist() == \
            [100.0]

    def test_fc_at_the_frequency_step_marches(self):
        # fc == Δf is marchable: the single bin sits at fc itself.
        assert ram_band.broadband_frequencies(1.0, 1e6, 1.0).tolist() == [1.0]

    def test_a_small_q_band_is_refused_naming_q(self):
        with pytest.raises(ConfigurationError, match='Raise q_factor'):
            ram_band.broadband_frequencies(100.0, 0.5, 0.2)

    @pytest.mark.requires_binary  # constructs RAM (resolves its binary)
    def test_broadband_refuses_a_small_q_before_any_file_exists(
            self, monkeypatch):
        m = RAM(verbose=False, q_factor=0.5, record_duration=0.2)
        monkeypatch.setattr(
            m, '_setup_file_manager',
            lambda: pytest.fail('file manager reached before the band check'))
        with pytest.raises(ConfigurationError, match='lower band edge'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m.run(Environment(name='flat', bathymetry=100.0, ssp=1500.0),
                      Source(depths=25.0, frequencies=100.0),
                      Receiver(depths=np.array([50.0]),
                               ranges=np.array([1000.0])),
                      run_mode=RunMode.BROADBAND)

    @pytest.mark.requires_binary  # constructs RAM (resolves its binary)
    def test_the_collins_loop_marches_one_bin_for_a_sub_bin_band(self):
        """With Q and T pinned the sweep is the spec, so the loop marches
        ``ram._band.broadband_frequencies`` itself: one subprocess, one H(f)
        bin."""
        model = RAM(backend='ramgeo', verbose=False, dr=50.0, dz=0.5,
                    zmax=400.0, q_factor=1e6, record_duration=1.0)
        env = _env(bottom=_fluid_bottom())
        depths, ranges = np.array([30.0, 90.0]), np.array([500.0, 1500.0])
        marched = []
        launch = model._run_collins_binary

        def counted(inputs):
            marched.append(ram_domain.launch_grid(inputs).frequency)
            return launch(inputs)

        model._run_collins_binary = counted
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tf = model.run(env, Source(depths=25.0, frequencies=150.0),
                           Receiver(depths=depths, ranges=ranges),
                           run_mode=RunMode.BROADBAND)
        assert marched == [150.0]
        assert np.asarray(tf.frequencies).tolist() == [150.0]
        assert tf.data.shape[-1] == 1

# ─── Regression: the mpiramS depth grid really is deltaz-spaced ──────────


@pytest.mark.requires_binary
@pytest.mark.parametrize('earth_curvature', [True, False])
def test_mpirams_zmax_is_an_exact_multiple_of_deltaz(tmp_path, earth_curvature):
    """``peramx.f90:391,404`` builds the depth grid as
    ``linspace(0, zmax, floor(zmax/deltaz - 0.5) + 2)``, whose spacing is
    ``zmax/(icount-1)``, while the depth operator (``ram.f90:51``, consumed at
    ``matrc.f90:60-62``) and the seafloor index (``ram.f90:101``) use
    ``deltaz``. They coincide only for a ``zmax`` that is a multiple of
    ``deltaz``.

    The depth that matters is the one ``peramx.f90:388`` reads
    (``zmax = maxval(zw)``), which under the default ``earth_curvature`` is the
    written column *after* ``peramx.f90:272-274`` rescales it — so the check
    has to apply that map, not re-use the written value.
    """
    env = _env(bottom=_fluid_bottom())
    src = Source(depths=20.0, frequencies=100.0)
    rcv = Receiver(depths=np.array([50.0]), ranges=np.array([2000.0]))
    model = RAM(backend='mpirams', verbose=False, work_dir=str(tmp_path),
                cleanup=False, earth_curvature=earth_curvature)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.run(env, src, rcv, run_mode=RunMode.COHERENT_TL)

    deltaz = float((tmp_path / 'in.pe').read_text().splitlines()[4])
    written = np.loadtxt(tmp_path / 'ssp.dat', skiprows=1)[:, 0].max()
    # eps = z/Re; z' = z(1 + eps/2 + eps^2/3), Re from param.f90:10.
    if earth_curvature:
        eps = written / 6378137.0
        zmax = written * (1.0 + eps / 2.0 + eps * eps / 3.0)
        assert zmax != pytest.approx(written, rel=1e-12), (
            "the transform is a no-op here, so this parametrisation proves "
            "nothing")
    else:
        zmax = written
    icount = int(np.floor(zmax / deltaz - 0.5)) + 2
    assert zmax / (icount - 1) == pytest.approx(deltaz, rel=1e-12)


# ─── Regression: angle_max_deg carries the seabed-slope term ─────────────────


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestThetaMaxIncludesTheBottomSlope:
    """Lytaev (2023) §5.1 estimates the spectrum bracket as
    ``θ_max = max(θ_max^src, θ_max^bottom)``, the second being the steepest
    slope between bottom and water. ``angle_max_deg`` on the constructor is the
    source term only; the seabed term comes from ``env.bathymetry``."""

    def _sloped(self, run_m, drop_m):
        return Environment(
            name='slope', ssp=1500.0, bottom=_fluid_bottom(),
            bathymetry=[(0.0, 100.0), (float(run_m), 100.0 + float(drop_m))])

    def test_a_flat_seabed_leaves_the_constructor_value_alone(self):
        model = RAM(verbose=False)
        assert ram_domain.resolve_angle_max(_env(bottom=_fluid_bottom()),
                                            knobs=model._knob_record()) == 30.0
        assert ram_domain.resolve_angle_max(self._sloped(10000.0, 100.0),
                                            knobs=model._knob_record()) == 30.0

    def test_a_steep_slope_widens_the_bracket(self):
        model = RAM(verbose=False)
        env = self._sloped(200.0, 400.0)         # atan(400/200) = 63.43 deg
        assert ram_domain.resolve_angle_max(
            env, knobs=model._knob_record()) == pytest.approx(63.4349,
                                                              abs=1e-3)

    def test_the_wider_bracket_reaches_c0_and_the_grid(self):
        model = RAM(verbose=False)
        flat = _env(bottom=_fluid_bottom())
        steep = self._sloped(200.0, 400.0)
        assert ram_domain.resolve_c0(
            steep, knobs=model._knob_record()) > ram_domain.resolve_c0(
                flat, knobs=model._knob_record())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dr_flat, _ = ram_grid.compute_grid_lytaev(
                flat, 100.0, max_range=5000.0, kind='mpirams',
                knobs=model._knob_record(), log=model._log)
            dr_steep, _ = ram_grid.compute_grid_lytaev(
                steep, 100.0, max_range=5000.0, kind='mpirams',
                knobs=model._knob_record(), log=model._log)
        assert dr_steep < dr_flat


# ─── Regression: the sub-bottom does not inherit the water gradient ──────


@pytest.mark.requires_binary
class TestSubBottomIsIndependentOfSspTabulationDepth:
    """``profl`` rebuilds the sediment speed as ``csg = cwg + cs``
    (``mpiramS/src/ram.f90:345-346``) at every depth, so a water gradient
    tabulated below the seabed would be added into the sediment unless the
    offset cancels it there. ``ram._mpirams.sediment_offsets`` takes ``cs``
    per control point, which cancels *any* column — so the written SSP stays
    true and the sub-bottom still depends on the seabed alone."""

    def _env(self, ssp):
        return Environment(name='grad', bathymetry=100.0, ssp=ssp,
                           bottom=_fluid_bottom())          # cb = 1600 m/s

    def test_the_written_column_keeps_the_true_ssp(self, tmp_path):
        """Holding it flat below the seabed would corrupt real water on a
        slope: mpiramS picks this column by nearest neighbour
        (``ram.f90:308-309``) while interpolating the seafloor continuously
        (``ram.f90:328-330``)."""
        env = self._env([(0.0, 1450.0), (400.0, 1550.0)])
        model = RAM(backend='mpirams', verbose=False)
        ram_mpirams.prepare_ssp(env, tmp_path,
                           ram_mpirams.mpirams_zmax(
                               env, 100.0, 0.25, max_range=5000.0, knobs=model._knob_record(),
                               log=model._log), 0.25,
                               log=model._log)
        ssp = np.loadtxt(tmp_path / 'ssp.dat', skiprows=1)
        below = ssp[ssp[:, 0] > 100.0]
        assert np.ptp(below[:, 1]) > 50.0, "column was flattened below the seabed"
        assert below[:, 1] == pytest.approx(
            np.interp(below[:, 0], [0.0, 400.0], [1450.0, 1550.0]), abs=0.2)

    def test_the_offset_cancels_the_water_column_in_the_sub_bottom(self,
                                                                  tmp_path):
        """``cwg + cs`` must be the requested ``cb`` at every control point,
        which is what makes the sub-bottom independent of the column."""
        env = self._env([(0.0, 1450.0), (400.0, 1550.0)])
        model = RAM(backend='mpirams', verbose=False, dz=0.25, zmax=400.0)
        zmax = ram_mpirams.mpirams_zmax(env, 100.0, 0.25,
                                        max_range=5000.0, knobs=model._knob_record(),
                                        log=model._log)
        sedlayer, nzs, cs, _rho, _attn, isedrd, _sed = \
            ram_mpirams.prepare_bottom_properties(
                env, tmp_path, ram_domain.absorber_span(
                    env, 100.0, zmax, knobs=model._knob_record()), zmax,
                dz=0.25, knobs=model._knob_record(), log=model._log)
        assert isedrd == 0
        z_ctrl = ram_mpirams.control_point_depths(100.0, sedlayer, nzs, zmax)
        csg = ram_domain.ssp_column(env, 0.0, z_ctrl) + cs
        assert csg[1:] == pytest.approx(1600.0, abs=1e-6)

    def test_tl_is_the_same_however_deep_the_ssp_is_tabulated(self, tmp_path):
        src = Source(depths=20.0, frequencies=100.0)
        rcv = Receiver(depths=np.arange(2.0, 99.0, 4.0),
                       ranges=np.arange(1000.0, 10001.0, 1000.0))

        def tl(ssp, tag):
            model = RAM(backend='mpirams', verbose=False, dr=10.0, dz=0.25,
                        zmax=400.0, work_dir=str(tmp_path / tag))
            data = np.abs(np.asarray(
                model.run(self._env(ssp), src, rcv,
                          run_mode=RunMode.COHERENT_TL).data).squeeze())
            with np.errstate(divide='ignore'):
                return -20.0 * np.log10(data)

        deep = tl([(0.0, 1450.0), (400.0, 1550.0)], 'deep')
        cut = tl([(0.0, 1450.0), (100.0, 1475.0)], 'cut')
        # Not bit-identical: uacpy cancels the column with the linear
        # interpolation it writes, while ``gorp2`` (``ram.f90:309``) splines it
        # back onto the grid, so the two tabulations leave a spline-vs-linear
        # residual of order 1e-4 dB rather than exact agreement.
        assert np.nanmax(np.abs(deep - cut)) < 1e-2


# ─── Regression: the marched step is the requested one ───────────────────


@pytest.mark.requires_binary
class TestMpiramsMarchStepIsRestored:
    """``ram.f90`` shrinks ``dr`` to ``rend-rnow`` to land exactly on an output
    range; upstream does not restore it, so every later output range marches at
    that leftover step. uacpy writes *every* receiver range into ``ranges.dat``,
    which makes the marched step — and hence the answer and the cost — a
    function of how many receivers were asked for. The uacpy patch restores the
    full step (``third_party/mpiramS/src/ram.f90``; see ``MODIFICATIONS.md``),
    and this pins that the far-range answer is receiver-count independent."""

    @staticmethod
    def _env():
        return Environment(
            name='pekeris', bathymetry=100.0, ssp=1500.0,
            bottom=SeabedColumn(layers=[], halfspace=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1600.0, density=1.8,
                attenuation=0.5)))

    def _tl_at_far_range(self, n_ranges, tmp_path):
        ranges = (np.array([10000.0]) if n_ranges == 1
                  else np.linspace(10000.0 / n_ranges, 10000.0, n_ranges))
        model = RAM(backend='mpirams', verbose=False,
                    work_dir=str(tmp_path / f'n{n_ranges}'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = np.abs(np.asarray(model.run(
                self._env(), Source(depths=20.0, frequencies=250.0),
                Receiver(depths=np.array([50.0]), ranges=ranges),
                run_mode=RunMode.COHERENT_TL).data).squeeze())
        return float(-20.0 * np.log10(np.atleast_1d(data)[-1]))

    @pytest.mark.slow
    def test_tl_does_not_depend_on_how_many_ranges_were_requested(self,
                                                                  tmp_path):
        """Asking for more receivers must not change the march, because the
        step it marches with is what ``Result`` reports as ``dr``."""
        alone = self._tl_at_far_range(1, tmp_path)
        crowded = self._tl_at_far_range(50, tmp_path)
        # What remains once the step is restored is the shortened landing
        # step's own Padé error, which grows with dr: exactly 0 when dr
        # divides the 200 m receiver spacing, 2.6e-6 dB at the 21 m
        # automatic grid this case gets, 1.5e-4 dB at 31.6 m, 0.17 dB at
        # 60 m. An unrestored step marches every later range at the
        # leftover, which is a different grid altogether.
        assert crowded == pytest.approx(alone, abs=1e-4), (
            f"TL at 10 km moved from {alone:.6f} dB to {crowded:.6f} dB when "
            f"49 nearer receivers were added")


@pytest.mark.requires_binary
class TestMpiramsAutoGridIsAccurateEnough:
    """mpiramS's auto ``dr`` used to be far too coarse on a shallow waveguide,
    and Lytaev's error model never saw it.

    For the Pekeris case below (100 m water, cb=1700 m/s, 50 Hz, 8 km)
    ``optimize_grid`` returns ``dr = 108.1 m`` — 3.6 wavelengths — whose
    window-median TL sat 5.75 dB from Kraken at z=20 m, r=6.5-7.1 km. Pinning
    ``dr`` converged: 50 m → 5.31 dB, 20 m → 0.57 dB, and 10 m / 5 m reproduce
    20 m exactly. The error model disagrees with all of that — it predicts
    9.37e-4 at ``dr=108`` against 9.05e-4 at ``dr=10``, i.e. essentially no
    ``dr`` sensitivity — so the grid was being chosen on a term that does not
    govern the accuracy here.

    The missing term was not Padé error at all, which is why a wavelength cap
    never looked right (upstream's own ``ram.in`` marches 50 Hz at
    ``dr = 500 m``). It was the interaction with the OUTPUT grid, recorded here
    while unexplained as "at ``dr=60`` the window sits 4.44 dB from Kraken at
    37.7 m receiver spacing and 0.62 dB at 100 m or 197 m spacing": a ``deltar``
    longer than the gap between requested output ranges sent the march past
    each range and then "backward" onto it with a forward propagator, because
    mpiramS tested the remainder against the shrunk ``dr`` instead of against
    ``deltar``. That is fixed in ``ram.f90`` itself — the march now lands on
    every requested range at any ``deltar``, which is what makes the auto grid
    below answerable on accuracy alone; the mechanism is pinned by
    :class:`TestMarchLandsOnEachOutputRange`.

    The patched march step (see :class:`TestMpiramsMarchStepIsRestored`) is
    what made this visible: with the remainder step left unrestored the run
    silently refined its own grid past the optimiser's ``dr``, so the coarse
    choice never reached the physics.
    """

    @pytest.mark.slow
    def test_the_auto_grid_matches_kraken_as_well_as_a_pinned_one(self):
        """The auto grid must match Kraken within the same 1.5 dB as a pinned
        grid (measured 0.54 dB, 2026-09-19); an auto grid that refines past
        the optimiser's ``dr`` scores several dB here."""
        env = _env(bottom=BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1700.0, density=1.7, attenuation=0.5,
        ))
        ref = TestRamPekerisReference()
        src, rcv = ref._src_rcv()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            auto = RAM(verbose=False).run(
                env, src, rcv, run_mode=RunMode.COHERENT_TL)
        ref._assert_window_agreement(
            auto, ref._kraken_reference(env, src, rcv), tol_dB=1.5,
            label='mpiramS auto grid')


@pytest.mark.requires_oases
@pytest.mark.benchmark
class TestRamsElasticGridAgreesWithWavenumberIntegration:
    """Collins (1991) JASA 89(3) 1050-1057 example D, arbitrated against OASES.

    The case is range-independent, so OAST (wavenumber integration) is
    essentially exact for an elastic half-space — an independent model rather
    than another PE backend, which is the only way to say which grid is right.
    Collins states his own grid for this example: ``Δr = 5 m and Δz = 0.5 m``,
    i.e. λ_s/64. A rams0.5 march on a grid coarser than λ_s/8 diverges.
    """

    @staticmethod
    def _example_d():
        import uacpy
        from uacpy.core.environment import SoundSpeedProfile
        env = uacpy.Environment(
            bathymetry=200.0,
            ssp=SoundSpeedProfile.from_pairs([(0.0, 1500.0), (200.0, 1500.0)]),
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1700.0,
                shear_speed=800.0, density=1.5, attenuation=0.5,
                shear_attenuation=0.5))
        return (env, Source(depths=100.0, frequencies=25.0),
                Receiver(depths=[30.0],
                         ranges=np.array([1000.0, 2000.0, 4000.0, 8000.0])))

    def test_the_auto_grid_tracks_the_exact_reference(self):
        from uacpy.models import OAST
        from uacpy.models import RAM as _RAM
        env, src, rcv = self._example_d()
        assert _RAM().select_backend(env) == 'rams'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ref = np.asarray(OAST().compute_field(env, src, rcv).dB).ravel()
            tl = np.asarray(_RAM().compute_field(env, src, rcv).dB).ravel()
        # Padé-PE against exact wavenumber integration on a high-contrast
        # elastic half-space; a diverged march reads 100+ dB out here.
        assert np.max(np.abs(tl - ref)) < 8.0
        assert not (tl == 200.0).any(), "no sample may sit on the clamp"

    def test_the_grid_resolves_the_shear_wavelength(self):
        from uacpy.models.pe_grid import rams_dz_shear_cap
        from uacpy.models import RAM as _RAM
        env, src, _rcv = self._example_d()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = _RAM(backend='rams', verbose=False)
            _dr, dz = ram_grid.compute_grid_lytaev(
                env, freq=25.0, max_range=8000.0, kind='rams',
                knobs=model._knob_record(), log=model._log)
        assert dz <= rams_dz_shear_cap(800.0, 25.0) * (1.0 + 1e-9)


@pytest.mark.benchmark
@pytest.mark.requires_binary
def test_a_shear_radiating_guide_stays_on_the_wavenumber_integral():
    """JKPS §4.10.1's guide (100 m of 1500 m/s water over c_p 1800 /
    c_s 600 m/s, ρ 1.8, 0.1 dB/λ on both waves), 20 Hz, source 50 m,
    receiver 60 m: water-borne energy leaks into shear waves that reach
    the grid floor. Measured against Scooter at 4-6 km: median |ΔTL|
    0.25 dB, mean +0.26 dB with both attenuations ramped into the
    absorber (Collins 1991 §III); 1.64 dB, mean −1.64 dB (too loud)
    with the shear attenuation left flat to zmax."""
    from uacpy.models import Scooter
    env = make_pekeris(sound_speed=1800.0, shear_speed=600.0,
                       attenuation=0.1, shear_attenuation=0.1)
    src = Source(depths=50.0, frequencies=20.0)
    rcv = Receiver(depths=[60.0], ranges=np.arange(4000.0, 6000.1, 10.0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = np.asarray(Scooter().compute_field(env, src, rcv).dB).ravel()
        field = RAM(verbose=False).compute_field(env, src, rcv)
    assert field.backend == 'rams'
    d = np.asarray(field.dB).ravel() - ref
    assert np.median(np.abs(d)) < 0.6, np.median(np.abs(d))
    assert np.mean(d) > -0.6, np.mean(d)


# ─── The seafloor-aligned dz survives the deck round-trip ─────────────────


class TestDzSurvivesTheDeck:
    """Every backend places the seafloor at ``iz = int(1 + zb/dz)``
    (``ramgeo1.5.f:133``, ``mpiramS/src/ram.f90:101``) — a truncation with a
    cliff exactly at integer ``zb/dz``. The snapped dz has to keep
    ``h/dz >= n`` after the value is written to the deck and read back."""

    @pytest.mark.parametrize('h,n', [
        (100.0, 266),   # h/n has no finite decimal spelling
        (100.0, 250),   # h/n = 0.4, whose nearest double sits ABOVE 2/5
        (100.0, 200),   # h/n = 0.5, binary-exact
        (87.3, 133),    # non-round depth
        (5000.0, 10000),
    ])
    def test_snap_is_stable_under_both_deck_spellings(self, h, n):
        dz = ram_grid.snap_dz_to_seafloor(h, n)
        # The Collins deck carries %.12g, the mpiramS deck carries repr.
        for spelled in (float(f"{dz:.12g}"), float(repr(dz))):
            assert int(1.0 + h / spelled) == n + 1
        # The snap stays a snap: dz is within one part in 1e9 of h/n.
        assert dz == pytest.approx(h / n, rel=1e-9)

    def test_write_ramin_keeps_twelve_significant_digits(self, tmp_path):
        out = tmp_path / 'ramgeo.in'
        dz = 100.0 / 266.0
        write_ram_in(
            str(out), kind='ramgeo',
            frequency=100.0, zs=50.0, zr_line=50.0,
            rmax_march=5000.0, dr=10.0, range_decimation=2,
            zmax=400.0, dz=dz, depth_decimation=1, zmplt=200.0,
            c0=1500.0, n_pade=4,
            bathymetry=[(0.0, 100.0), (5000.0, 100.0)],
            range_segments=[dict(
                range=0.0,
                water_ssp=[(0.0, 1500.0), (100.0, 1500.0)],
                bottom_c=[(0.0, 1600.0), (400.0, 1600.0)],
                bottom_rho=[(0.0, 1.5), (400.0, 1.5)],
                bottom_attn=[(0.0, 0.5), (400.0, 0.5)],
            )],
        )
        row4 = out.read_text().splitlines()[3].split()
        dz_deck = float(row4[1])
        assert dz_deck == pytest.approx(dz, rel=1e-11)
        # 12 significant digits keep the deck value on the right side of the
        # seafloor-index truncation for this dz (a 6-decimal deck put it on
        # the wrong side: 0.375940 > 100/266).
        assert int(1.0 + 100.0 / dz_deck) == 267


# ─── Collins conventions carry the Hankel quarter-turn ────────────────────


class TestCollinsHankelPhase:
    """The Collins codes factor out only ``exp(+i k0 r)`` (ramgeo1.5.f:436,
    ramsurf1.5.f:445, rams0.5.f:270), so ``psi_to_travelling_wave`` supplies
    the Hankel ``exp(-iπ/4)`` itself; mpiramS bakes it into psif
    (peramx.f90:429) so its branch must not."""

    def test_ramsurf_and_rams_carry_exp_minus_i_pi_4(self):
        from uacpy.models.ram._pe_phase import psi_to_travelling_wave
        psi = np.ones((2, 3), dtype=complex)
        ranges = np.array([100.0, 200.0, 300.0])
        k0 = 0.7
        point_source_phase = np.exp(-1j * np.pi / 4.0)
        rs = psi_to_travelling_wave(
            psi, convention='ramsurf', ranges=ranges, range_axis=1,
            k0=k0, apply_radial=False)
        # Dividing the explicit carrier back out must leave exactly the
        # point source's far-field phase.
        assert np.allclose(rs * np.exp(1j * k0 * ranges), point_source_phase)
        rams = psi_to_travelling_wave(
            psi, convention='rams', ranges=ranges, range_axis=1,
            apply_radial=False)
        assert np.allclose(rams, point_source_phase)
        mp = psi_to_travelling_wave(
            psi, convention='mpirams', ranges=ranges, range_axis=1,
            apply_radial=False)
        assert np.allclose(mp, 4.0 * np.pi)
        # |TL| is untouched: the factor is unit-modulus.
        assert np.allclose(np.abs(rs), np.abs(psi))

    @pytest.mark.requires_binary
    @pytest.mark.slow
    def test_ramgeo_and_mpirams_agree_in_phase(self):
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=25.0, frequencies=250.0)
        rcv = Receiver(depths=np.arange(10.0, 91.0, 10.0),
                       ranges=np.arange(1000.0, 3001.0, 250.0))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rg = RAM(backend='ramgeo', dr=20.0, dz=0.25).run(env, src, rcv)
            mp = RAM(backend='mpirams', dr=20.0, dz=0.25).run(env, src, rcv)
        a, b = np.asarray(rg.data), np.asarray(mp.data)
        m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0)
        z = np.mean(np.exp(1j * np.angle(a[m] / b[m])))
        # Amplitude-weighted circular-mean phase difference between the two
        # fluid backends on the same waveguide stays within a few degrees
        # (it was +45° when the Collins branch lacked the Hankel factor).
        assert abs(np.degrees(np.angle(z))) < 5.0


# ─── run(frequencies=) is scoped to the broadband modes ───────────────────


@pytest.mark.requires_binary
class TestRunFrequenciesIsScopedToBroadband:

    def test_coherent_tl_refuses_frequencies_and_marches_the_source_frequency(self):
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=25.0, frequencies=250.0)
        rcv = Receiver(depths=np.array([50.0]),
                       ranges=np.array([1000.0, 2000.0]))
        model = RAM(backend='mpirams', dr=20.0, dz=0.5)
        with pytest.raises(ConfigurationError,
                           match=r"frequency from source\.frequencies"):
            model.run(env, src, rcv, frequencies=[500.0])
        # The marched frequency is the Source's.
        field = model.run(env, src, rcv)
        assert np.asarray(field.frequencies).ravel()[0] == pytest.approx(250.0)


# ─── The bottom must be geoacoustic ───────────────────────────────────────


@pytest.mark.requires_binary
class TestNonGeoacousticBottomsAreRefused:
    """A vacuum / rigid / tabulated boundary has no RAM deck spelling; the
    ``BoundaryProperties`` placeholders must never be written as if they were
    a real sediment."""

    @pytest.mark.parametrize('kwargs', [
        dict(acoustic_type='vacuum'),
        dict(acoustic_type='rigid'),
        dict(acoustic_type='file', reflection_file='dummy.brc'),
        dict(acoustic_type='precalc', reflection_file='dummy.irc'),
    ])
    def test_each_non_geoacoustic_type_raises(self, kwargs):
        env = _env(bottom=BoundaryProperties(**kwargs))
        src = Source(depths=25.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
        with pytest.raises(UnsupportedFeatureError,
                           match=r"acoustic_type"):
            RAM().run(env, src, rcv)

    def test_a_real_halfspace_validates(self):
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=25.0, frequencies=100.0)
        rcv = Receiver(depths=np.array([50.0]), ranges=np.array([1000.0]))
        RAM().validate_inputs(env, src, rcv)


# ─── mpiramS accepts a seabed slower than the surface water ───────────────


@pytest.mark.requires_binary
class TestSlowerThanWaterSeabed:

    def test_surface_control_point_is_clamped_nonnegative(self, tmp_path):
        # cp = 1450 under 1500 water: the offsets below the seafloor stay
        # negative (they are read), while the sea-surface control point —
        # which matrc never reads — is clamped so it cannot masquerade as
        # the .sed '-1 range' header sentinel.
        env = Environment(
            name='slow', bathymetry=100.0, ssp=1500.0,
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1450.0,
                density=1.5, attenuation=0.3))
        model = RAM(backend='mpirams', verbose=False)
        _sedlayer, nzs, cs, _rho, _attn, _isedrd, _sed = \
            _bottom_props(model, env, tmp_path)
        assert cs[0] >= 0.0
        assert np.all(cs[1:nzs - 1] < 0.0)


# ─── BROADBAND H(f) carries exactly the requested bins ────────────────────


@pytest.mark.requires_binary
@pytest.mark.slow
class TestBroadbandGridRoundTrips:

    def _run(self, backend, freqs):
        env = _env(bottom=_fluid_bottom())
        rcv = Receiver(depths=np.array([30.0, 60.0]),
                       ranges=np.array([1000.0, 2000.0]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return RAM(backend=backend, dr=20.0, dz=0.5).run(
                env, Source(depths=25.0, frequencies=freqs), rcv,
                run_mode=RunMode.BROADBAND)

    @pytest.mark.parametrize('backend', ['mpirams', 'ramgeo'])
    def test_even_length_grid_round_trips_exactly(self, backend):
        freqs = np.array([240.0, 245.0, 250.0, 255.0])
        f = self._run(backend, freqs)
        got = np.asarray(f.coords['frequency'])
        assert got.shape == freqs.shape
        assert np.allclose(got, freqs)
        assert np.all(np.isfinite(f.data))

    def test_single_bin_grid_stays_single_bin(self):
        # A one-element ``frequencies=`` run argument is an explicit grid of
        # one bin; a single-frequency Source alone expands to the default band.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            f = RAM(backend='mpirams', dr=20.0, dz=0.5).run(
                _env(bottom=_fluid_bottom()), Source(depths=25.0,
                                                    frequencies=250.0),
                Receiver(depths=np.array([30.0, 60.0]),
                         ranges=np.array([1000.0, 2000.0])),
                run_mode=RunMode.BROADBAND, frequencies=np.array([250.0]))
        got = np.asarray(f.coords['frequency'])
        assert got.shape == (1,)
        assert got[0] == pytest.approx(250.0)
        assert np.all(np.isfinite(f.data))

    def test_zero_range_column_is_nan_and_keeps_its_coordinate(self):
        env = _env(bottom=_fluid_bottom())
        rcv = Receiver(depths=np.array([30.0, 60.0]),
                       ranges=np.array([0.0, 1000.0]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            f = RAM(backend='mpirams', dr=20.0, dz=0.5).run(
                env, Source(depths=25.0,
                            frequencies=np.array([245.0, 250.0, 255.0])),
                rcv, run_mode=RunMode.BROADBAND)
        r = np.asarray(f.coords['range'])
        assert r[0] == 0.0
        assert np.all(np.isnan(f.data[:, 0, :]))
        assert np.all(np.isfinite(f.data[:, 1, :]))


# ─── Every backend reports the surface node at the TL floor ───────────────


@pytest.mark.requires_binary
class TestSurfaceNodeReportsTheSharedNoEnergyLevel:
    """The pressure-release surface carries no energy, and the wrapper reports
    that by leaving the sample at zero: the shared ``transmission_loss_dB`` floor
    turns it into the one no-energy level every model reports, instead of RAM
    writing a 200 dB level — one a real deep shadow can reach."""

    @pytest.mark.parametrize('backend,ndz', [('ramgeo', 1), ('mpirams', 1)])
    def test_z0_receiver_reads_the_no_energy_floor(self, backend, ndz):
        from uacpy.core.constants import PRESSURE_FLOOR
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=25.0, frequencies=250.0)
        rcv = Receiver(depths=np.array([0.0, 50.0]),
                       ranges=np.array([1000.0]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            f = RAM(backend=backend, dr=20.0, dz=0.25,
                    depth_decimation=ndz).run(env, src, rcv)
        tl = np.asarray(f.dB)
        assert tl[0, 0] == pytest.approx(-20.0 * np.log10(PRESSURE_FLOOR))
        assert tl[1, 0] < _PROPAGATION_LOSS_CEILING_DB


# ─── One mpiramS grid has to serve the whole band ──────────────────────────


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestMpiramsBroadbandGridSpansTheBand:
    """mpiramS reads ``deltaz``/``deltar`` once (``peramx.f90:78-79``) and
    sizes its depth grid once (``icount = floor(zmax/deltaz - 0.5) + 2``,
    ``:391``) *before* the frequency loop opens at ``:414-417``, so a single grid
    marches every bin of the band. Sizing that grid at the band centre leaves
    the top of the band under-sampled in depth and the absorbing layer short
    of ``absorber_width_wavelengths`` wavelengths at the bottom of it, and nothing
    reports either: the Lytaev error is only ever evaluated at the frequency
    the grid was sized for.

    The band below is 50-350 Hz over a 100 m isovelocity column, where a
    centre-frequency grid gives ~9 depth samples per wavelength at 350 Hz
    (``LAMBDA_PER_DZ_FLOOR`` promises 16) and an absorber 5.7 wavelengths
    deep at 50 Hz (``absorber_width_wavelengths`` promises 20)."""

    BAND = np.arange(50.0, 350.1, 10.0)
    F_MIN, F_MAX = 50.0, 350.0
    C_WATER = 1500.0
    DEPTH = 100.0
    RCV = Receiver(depths=[50.0], ranges=[2000.0])

    def _deck(self, tmp_path, monkeypatch, frequencies,
              run_mode=RunMode.BROADBAND, run_frequencies=None):
        """Write the mpiramS deck for ``frequencies`` and stop at the solver.

        Returns ``(deltar, deltaz, zmax)`` — the two grid steps ``in.pe``
        carries and the domain depth mpiramS reads back off the SSP as
        ``zmax = maxval(zw)`` (``peramx.f90:388``).
        """
        def stop(model_self, *args, **kwargs):
            raise _SolverStopped()

        monkeypatch.setattr(RAM, '_run_subprocess', stop)
        tmp_path.mkdir(parents=True, exist_ok=True)
        env = _env(bottom=_fluid_bottom())
        src = Source(depths=25.0, frequencies=frequencies)
        ram = RAM(work_dir=str(tmp_path), cleanup=False, verbose=False)
        with pytest.raises(_SolverStopped), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ram.run(env, src, self.RCV, run_mode=run_mode,
                    frequencies=run_frequencies)
        lines = (tmp_path / 'in.pe').read_text().splitlines()
        deltaz, deltar = float(lines[4].split()[0]), float(lines[5].split()[0])
        zmax = np.loadtxt(tmp_path / 'ssp.dat')[:, 0].max()
        return deltar, deltaz, zmax

    def test_depth_step_resolves_the_top_of_the_band(
            self, tmp_path, monkeypatch):
        _, deltaz, _ = self._deck(tmp_path, monkeypatch, self.BAND)
        per_wavelength = self.C_WATER / (deltaz * self.F_MAX)
        assert per_wavelength >= 15.0, (
            f"dz={deltaz} gives {per_wavelength:.1f} depth samples per "
            f"wavelength at {self.F_MAX} Hz")

    def test_range_step_resolves_the_top_of_the_band(
            self, tmp_path, monkeypatch):
        """The Padé error per range step grows with ``k0·dr``, so ``dr`` has
        to be sized at ``freq_max`` too, as the Collins path sizes it."""
        deltar, _, _ = self._deck(tmp_path, monkeypatch, self.BAND)
        env = _env(bottom=_fluid_bottom())
        ram = RAM(verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dr_top, _ = ram_mpirams.resolve_mpirams_grid(
                env, self.F_MAX, 2000.0, knobs=ram._knob_record(),
                log=ram._log)
            dr_bottom, _ = ram_mpirams.resolve_mpirams_grid(
                env, self.F_MIN, 2000.0, knobs=ram._knob_record(),
                log=ram._log)
        assert deltar == pytest.approx(dr_top)
        assert deltar < dr_bottom

    def test_absorbing_layer_is_sized_at_the_bottom_of_the_band(
            self, tmp_path, monkeypatch):
        _, _, zmax = self._deck(tmp_path, monkeypatch, self.BAND)
        below_seafloor = zmax - self.DEPTH
        # absorber_width_wavelengths wavelengths at freq_min, using the water speed
        # as a lower bound on the reference speed the model actually uses.
        wanted = RAM(verbose=False).absorber_width_wavelengths * (
            self.C_WATER / self.F_MIN)
        assert below_seafloor >= wanted, (
            f"zmax={zmax} leaves {below_seafloor:.0f} m below the seabed, "
            f"under the {wanted:.0f} m the absorbing layer asks for")

    def test_a_one_bin_request_writes_the_narrowband_deck(self, tmp_path,
                                                         monkeypatch):
        """``run(frequencies=[fc])`` collapses the band onto fc, so its
        BROADBAND deck must be the one COHERENT_TL writes."""
        bb = self._deck(tmp_path / 'bb', monkeypatch, 200.0,
                        run_frequencies=[200.0])
        tl = self._deck(tmp_path / 'tl', monkeypatch, 200.0,
                        run_mode=RunMode.COHERENT_TL)
        assert bb == tl


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestDiscardedDepthStepDoesNotWarn:
    """A broadband sweep sizes ``dr`` and ``dz`` at different band edges, so
    one of the two ``ram._grid.compute_grid_lytaev`` calls keeps only ``dr``.
    Its depth-step messages describe a ``dz`` that is thrown away a line
    later — here the ``MAX_DEPTH_POINTS`` cap, which 5000 m of water at
    2200 Hz trips — and firing them trains callers to ignore uacpy warnings.
    ``warn_dz=False`` demotes them to log lines; nothing else about the call
    changes."""

    @staticmethod
    def _env():
        return Environment(name='test', bathymetry=5000.0, ssp=1500.0,
                           bottom=_fluid_bottom())

    @staticmethod
    def _grid(warn_dz):
        with recorded_warnings() as caught:
            model = RAM(verbose=False)
            grid = ram_grid.compute_grid_lytaev(
                TestDiscardedDepthStepDoesNotWarn._env(), 2200.0,
                max_range=5000.0, kind='mpirams', warn_dz=warn_dz,
                knobs=model._knob_record(), log=model._log)
        return grid, [str(w.message) for w in caught
                      if 'to keep the depth grid under' in str(w.message)]

    def test_the_kept_call_warns(self):
        _grid, raised = self._grid(True)
        assert raised, "the depth-point cap stopped warning where it applies"

    def test_the_discarded_call_is_quiet(self):
        _grid, raised = self._grid(False)
        assert not raised, raised

    def test_the_returned_grid_is_identical_either_way(self):
        assert self._grid(True)[0] == self._grid(False)[0]


# ─── Short / mismatched Collins output ─────────────────────────────────────


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestShortCollinsOutputIsRefused:
    """A Collins output grid holding fewer range records than the deck's
    march writes is a truncated file, and the run raises instead of returning
    a Field from it.

    ``_read_lz_records`` stops before a partial trailing record, so a short
    ``tl.grid`` decodes as a SHORTER RANGE AXIS, and
    ``resample_depth_range`` NaN-fills what lies beyond it. Measured on a
    5 km ramgeo run truncated to 30% of its bytes: 80% of the Field NaN, and
    ``np.nanmean(-TL)`` reading 52.68 dB against 58.18 dB true — a plausible
    number 5.5 dB out. A non-zero exit already raises before the read, so the
    short Field needs short output AND exit 0; truncation is one way there, a
    binary that ends its march early is another. The run knows the record
    count its deck's ``rmax``, ``dr`` and ``ndr`` march writes
    (``collins_output_records``) and hands it to the parsers.

    The companion case is the two output files decoding to DIFFERENT shapes,
    which would otherwise surface as ``operands could not be broadcast
    together with shapes (51,250) (51,300)`` — naming neither file.
    """

    DR, DZ = 20.0, 2.0
    DEPTH = 100.0
    FULL_RECORDS = 250          # 250 x dr x ndr = the 5000 m farthest receiver
    RCV = Receiver(depths=np.linspace(10, 90, 9),
                   ranges=np.linspace(500, 5000, 10))

    @classmethod
    def _output_bytes(cls, n_records, dtype, fill):
        """One Collins output file: an int32 ``lz`` header record followed by
        ``n_records`` data records of ``lz`` samples, each record framed by the
        4-byte length markers ``_read_lz_records`` walks."""
        lz = int(round(cls.DEPTH / cls.DZ)) + 1        # covers z = 0..100 m
        framed = lambda payload: (np.int32(len(payload)).tobytes() + payload
                                  + np.int32(len(payload)).tobytes())
        out = framed(np.int32(lz).tobytes())
        for _ in range(n_records):
            out += framed(np.full(lz, fill, dtype=dtype).tobytes())
        return out

    def _run(self, tmp_path, monkeypatch, n_tl, n_pcomplex, single=False):
        """Run ramgeo with the binary replaced by a writer of synthetic output
        grids ``n_tl`` and ``n_pcomplex`` range records long, in the single
        precision of a stock build when ``single``."""
        tl_bytes = self._output_bytes(n_tl, 'f4' if single else 'f8', 60.0)
        pc_bytes = self._output_bytes(n_pcomplex, 'c8' if single else 'c16',
                                      1e-3 + 0j)

        def fake_run(model_self, cmd, cwd, **kwargs):
            Path(cwd, 'tl.grid').write_bytes(tl_bytes)
            Path(cwd, 'pcomplex.bin').write_bytes(pc_bytes)
            return _FakeProc()

        monkeypatch.setattr(RAM, '_run_subprocess', fake_run)
        ram = RAM(verbose=False, backend='ramgeo', dr=self.DR, dz=self.DZ,
                  work_dir=str(tmp_path), cleanup=False)
        with recorded_warnings() as caught:
            field = ram.run(_env(bottom=_fluid_bottom()),
                            Source(depths=50.0, frequencies=50.0), self.RCV)
        return field, [str(w.message) for w in caught]

    def test_the_run_expects_the_records_its_march_writes(self):
        """``outpt`` runs at ``r = dr, 2·dr, …`` up to the first ``r >= rmax``
        and writes every ``ndr``-th call."""
        from uacpy.models.ram._collins import (collins_output_records,
                                               collins_output_stride)
        ndr, rmax_march = collins_output_stride(self.DR, 5000.0,
                                                self.RCV.ranges)
        assert collins_output_records(rmax_march, self.DR, ndr) == (
            self.FULL_RECORDS)
        assert collins_output_records(2999.25, 1.5, 2) == 1000
        assert collins_output_records(1.5 * self.DR, self.DR, 1) == 2

    @pytest.mark.parametrize('dr, max_range, ranges', [
        (7.3, 3.0, [3.0]), (7.3, 7.3, [7.3]), (5.0, 4.0, [0.0, 4.0])])
    def test_the_march_takes_two_steps_at_least(self, dr, max_range, ranges):
        """A farthest receiver within one range step asks for one step, and
        the binaries take two whatever ``rmax`` says, reading the next
        profile at ``2·rmax``: an ``rmax`` half a step short of the first
        one put that read at ``r = dr``, past the end of the deck ("Read
        past ENDFILE"). The deck asks for the two steps."""
        from uacpy.models.ram._collins import (collins_output_records,
                                               collins_output_stride)
        ndr, rmax_march = collins_output_stride(dr, max_range, ranges)
        assert (ndr, rmax_march) == (1, 1.5 * dr)
        assert collins_output_records(rmax_march, dr, ndr) == 2

    def test_full_length_output_is_finite(self, tmp_path, monkeypatch):
        field, _ = self._run(tmp_path, monkeypatch,
                             self.FULL_RECORDS, self.FULL_RECORDS)
        assert np.isfinite(np.asarray(field.dB)).all()

    @pytest.mark.parametrize('n_tl, n_pcomplex, short_file', [
        (125, 125, 'tl.grid'), (249, 250, 'tl.grid'),
        (250, 249, 'pcomplex.bin')])
    def test_short_output_is_refused_naming_the_file_and_both_counts(
            self, tmp_path, monkeypatch, n_tl, n_pcomplex, short_file):
        held = min(n_tl, n_pcomplex)
        with pytest.raises(
                FileFormatError,
                match=f'{held} of the {self.FULL_RECORDS} range records'
        ) as excinfo:
            self._run(tmp_path, monkeypatch, n_tl, n_pcomplex)
        assert short_file in str(excinfo.value)

    def test_a_single_precision_output_one_record_short_warns_and_reads(
            self, tmp_path, monkeypatch):
        """The record count is exact in double precision only: a stock
        build's march can end a record early, so its short grid is read,
        the receivers beyond it NaN, with a warning naming both ranges."""
        field, messages = self._run(tmp_path, monkeypatch,
                                    self.FULL_RECORDS - 1,
                                    self.FULL_RECORDS - 1, single=True)
        short = [m for m in messages if 'output grid stops' in m]
        assert short, messages
        assert '4980.0 m' in short[0] and '5000.0 m' in short[0], short[0]
        values = np.asarray(field.dB)
        assert np.isnan(values[:, -1]).all()
        assert np.isfinite(values[:, :-1]).all()

    def test_mismatched_grid_lengths_raise_naming_both_files(
            self, tmp_path, monkeypatch):
        with pytest.raises(FileFormatError,
                           match='decodes to a .* grid but') as excinfo:
            self._run(tmp_path, monkeypatch, 250, 300)
        message = str(excinfo.value)
        assert 'tl.grid' in message and 'pcomplex.bin' in message, message
        assert '(51, 250)' in message and '(51, 300)' in message, message


@pytest.mark.requires_binary
class TestTheCollinsMarchWritesTheRecordsTheRunExpects:
    """``collins_output_records`` is the count the readers hold a run's
    grids to, so it has to be the count the binaries write: measured here
    on each backend, from the ``rmax``, ``dr`` and ``ndr`` its deck holds,
    over grids with a range step that does not divide the range, an output
    stride above one, a receiver within one step, and a sloping seafloor."""

    SRC = Source(depths=50.0, frequencies=60.0)
    GRIDS = [
        (dict(), [300.0, 3000.0]),
        (dict(dr=7.3), [1234.5]),
        (dict(dr=1.3), [777.7, 4001.3]),
        (dict(dr=0.7), [900.0, 6000.0]),
        (dict(dr=7.3), [3.0]),
    ]

    @staticmethod
    def _env(backend, sloping=False):
        bathymetry = ([(0.0, 100.0), (1500.0, 140.0), (4000.0, 80.0),
                       (7000.0, 120.0)] if sloping else 100.0)
        if backend == 'rams':
            return Environment(name='t', bathymetry=bathymetry, ssp=1500.0,
                               bottom=_elastic_bottom())
        return Environment(
            name='t', bathymetry=bathymetry, ssp=1500.0,
            bottom=_fluid_bottom(),
            altimetry=_rough_altimetry() if backend == 'ramsurf' else None)

    @staticmethod
    def _records_expected_and_written(work_dir):
        """``(ndr, expected, in tl.grid, in pcomplex.bin)`` of the run that
        left ``work_dir``."""
        from uacpy.io._parsers import _read_lz_records
        from uacpy.models.ram._collins import collins_output_records
        (deck,) = Path(work_dir).glob('*.in')
        rmax, dr, ndr = deck.read_text().splitlines()[2].split()[:3]
        expected = collins_output_records(float(rmax), float(dr), int(ndr))
        written = [
            _read_lz_records(Path(work_dir) / name, dtype=dtype)[1].shape[1]
            for name, dtype in (('tl.grid', 'f8'), ('pcomplex.bin', 'c16'))]
        return (int(ndr), expected, *written)

    @pytest.mark.parametrize('backend', ['ramgeo', 'rams', 'ramsurf'])
    def test_every_grid_holds_the_count(self, backend, tmp_path):
        strides = set()
        for i, (knobs, ranges) in enumerate(self.GRIDS):
            work_dir = tmp_path / f'grid{i}'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                RAM(verbose=False, backend=backend, work_dir=str(work_dir),
                    cleanup=False, **knobs).run(
                        self._env(backend), self.SRC,
                        Receiver(depths=[30.0, 50.0], ranges=ranges))
            ndr, expected, in_tl, in_pcomplex = (
                self._records_expected_and_written(work_dir))
            assert in_tl == in_pcomplex == expected, (knobs, ranges, ndr)
            strides.add(ndr)
        assert max(strides) > 1, strides

    @pytest.mark.parametrize('backend', ['ramgeo', 'rams', 'ramsurf'])
    def test_a_sloping_seafloor_holds_the_count(self, backend, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            RAM(verbose=False, backend=backend, work_dir=str(tmp_path),
                cleanup=False, dr=3.7).run(
                    self._env(backend, sloping=True), self.SRC,
                    Receiver(depths=[30.0, 50.0], ranges=[777.7, 5123.4]))
        _, expected, in_tl, in_pcomplex = (
            self._records_expected_and_written(tmp_path))
        assert in_tl == in_pcomplex == expected


class TestWriteSspFileAcceptsListInput:

    def test_list_speeds_write_one_profile_of_depth_speed_pairs(
            self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_ssp
        path = tmp_path / 'profile.ssp'
        write_mpirams_ssp(path, depths=[0.0, 50.0, 100.0],
                          sound_speed=[1500.0, 1510.0, 1520.0])
        lines = path.read_text().splitlines()
        assert lines[0].split()[0] == '-1'
        pairs = [ln.split() for ln in lines[1:]]
        assert [float(p[0]) for p in pairs] == [0.0, 50.0, 100.0]
        assert [float(p[1]) for p in pairs] == [1500.0, 1510.0, 1520.0]

    def test_nested_list_speeds_without_ranges_are_refused(self, tmp_path):
        from uacpy.core.exceptions import ConfigurationError
        from uacpy.io.mpirams_writer import write_mpirams_ssp
        with pytest.raises(ConfigurationError,
                           match='ranges is required for a range-dependent'):
            write_mpirams_ssp(tmp_path / 'p.ssp', depths=[0.0, 100.0],
                              sound_speed=[[1500.0, 1501.0], [1520.0, 1521.0]])


class TestRamsurfWritersUseLengthNotTruthiness:
    """``pairs`` and ``surface`` may arrive as ndarrays, where ``not x`` raises
    numpy's "truth value of an array is ambiguous" ValueError instead of this
    package's typed error.
    """

    def test_an_empty_ndarray_block_raises_the_typed_error(self):
        import io as _io
        from uacpy.io.ramsurf_writer import _write_block
        with pytest.raises(ConfigurationError, match='empty profile block'):
            _write_block(_io.StringIO(), np.zeros((0, 2)))


def _write_psif(work_dir, *, nf=1, nzo=2, nr=1, record_extra=()):
    """A ``psif.dat`` whose depth records carry ``record_extra`` past the
    ``1 + 2*nf`` reals its own header declares."""
    from scipy.io import FortranFile
    work_dir.mkdir(parents=True, exist_ok=True)
    with FortranFile(str(work_dir / 'psif.dat'), 'w') as ff:
        ff.write_record(np.array([8.0, nf, nzo, nr, 1500.0, 1450.0, 1000.0,
                                  0.0], dtype=np.float64))
        ff.write_record(np.full(nf, 100.0, dtype=np.float64))
        ff.write_record(np.full(nr, 500.0, dtype=np.float64))
        for _ir in range(nr):
            for iz in range(nzo):
                row = [10.0 * (iz + 1)] + [1.0, 2.0] * nf + list(record_extra)
                ff.write_record(np.array(row, dtype=np.float64))
    return work_dir


class TestMpiramsSspRejectsDecksThePeramxCounterMisreads:
    """``peramx.f90:228-232`` derives both counts from the sign of each
    record's first token: a negative one is a ``-1 range`` profile header, and
    only the non-negative tokens inside the first profile are counted as
    depths. A negative depth is therefore counted as a profile *and* missed as
    a depth, and the second read pass walks records the file does not have. A
    range vector shorter than the profile count indexes past its own end;
    longer, it drops the trailing profiles without a word."""

    def test_a_short_range_vector_raises_configurationerror(self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_ssp
        with pytest.raises(ConfigurationError, match='2 range.*3 profile'):
            write_mpirams_ssp(tmp_path / 'a.ssp', np.array([0.0, 10.0]),
                              np.full((2, 3), 1500.0), np.array([0.0, 100.0]))

    def test_a_long_range_vector_raises_configurationerror(self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_ssp
        with pytest.raises(ConfigurationError, match='3 range.*2 profile'):
            write_mpirams_ssp(tmp_path / 'b.ssp', np.array([0.0, 10.0]),
                              np.full((2, 2), 1500.0),
                              np.array([0.0, 100.0, 200.0]))

    def test_a_negative_depth_names_the_header_sentinel(self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_ssp
        with pytest.raises(ConfigurationError, match='-1 range'):
            write_mpirams_ssp(tmp_path / 'c.ssp', np.array([-5.0, 10.0]),
                              np.array([1500.0, 1520.0]))

    def test_matched_ranges_write_one_header_per_profile(self, tmp_path):
        from uacpy.io.mpirams_writer import write_mpirams_ssp
        out = tmp_path / 'd.ssp'
        write_mpirams_ssp(out, np.array([0.0, 10.0]), np.full((2, 2), 1500.0),
                          np.array([0.0, 100.0]))
        lines = out.read_text().splitlines()
        assert [ln for ln in lines if ln.startswith('-1')] == \
            ['-1 0.0', '-1 0.1']


class TestMpiramsSedimentRowsMustMatchNzsExactly:
    """``peramx.f90:141-153`` reads every sediment row as
    ``read (nunit,*) (cs(jj,1), jj=1,nzs)``, a list-directed read of exactly
    ``nzs`` values. A row longer than ``nzs`` is truncated with no diagnostic,
    taking the absorbing-layer values at its end with it; a shorter one runs
    the read off the end of the deck. Both writers test for equality, so both
    directions are refused rather than only the shorter one."""

    @staticmethod
    def _write_deck(tmp_path, **overrides):
        from uacpy.io.mpirams_writer import write_mpirams_inpe
        kwargs = dict(
            fc=100.0, q_factor=1.0, record_duration=1.0, zs=10.0, dz=0.5, dr=10.0,
            n_pade=6, n_stability=1, stability_range=0.0, depth_decimation=1, ssp_filename='S.ssp',
            earth_curvature=0, horizontal_interpolation=0, bathymetry_from_file=1, bth_filename='B.bth', n_sediment_points=4,
            cs=np.zeros(4), rho=np.full(4, 1.2), attn=np.full(4, 0.5),
            c0=1500.0,
        )
        kwargs.update(overrides)
        write_mpirams_inpe(tmp_path / 'in.pe', **kwargs)

    def test_an_inpe_row_longer_than_nzs_raises_configurationerror(
            self, tmp_path):
        with pytest.raises(ConfigurationError, match=r'n_sediment_points=4.*5 value'):
            self._write_deck(tmp_path, attn=np.full(5, 0.5))

    def test_an_inpe_row_shorter_than_nzs_raises_configurationerror(
            self, tmp_path):
        with pytest.raises(ConfigurationError, match=r'n_sediment_points=4.*3 value'):
            self._write_deck(tmp_path, cs=np.zeros(3))

    def test_matched_inpe_rows_write_nzs_values_per_record(self, tmp_path):
        self._write_deck(tmp_path)
        lines = (tmp_path / 'in.pe').read_text().splitlines()
        assert [len(ln.split()) for ln in lines[-3:]] == [4, 4, 4]

    @staticmethod
    def _write_sed(tmp_path, n_depths):
        from uacpy.io.mpirams_writer import write_mpirams_sediment
        write_mpirams_sediment(
            tmp_path / 'a.sed', np.array([0.0, 1000.0]),
            np.zeros((n_depths, 2)), np.full((n_depths, 2), 1.2),
            np.full((n_depths, 2), 0.5), n_sediment_points=3)

    def test_a_sediment_profile_longer_than_nzs_raises_configurationerror(
            self, tmp_path):
        with pytest.raises(ConfigurationError, match=r'n_sediment_points=3.*4 depth point'):
            self._write_sed(tmp_path, 4)

    def test_a_sediment_profile_shorter_than_nzs_raises_configurationerror(
            self, tmp_path):
        with pytest.raises(ConfigurationError, match=r'n_sediment_points=3.*2 depth point'):
            self._write_sed(tmp_path, 2)

    def test_matched_sediment_profiles_write_one_header_per_range(
            self, tmp_path):
        self._write_sed(tmp_path, 3)
        lines = (tmp_path / 'a.sed').read_text().splitlines()
        assert [ln for ln in lines if ln.startswith('-1')] == \
            ['-1 0.0', '-1 1.0']


class TestBadCountsAreNamedRatherThanLeakedAsIndexErrors:
    """A boundary deck declaring no points and a ``psif.dat`` depth record
    longer than its own header are both header/file disagreements. Naming the
    count sends the reader to the count line; the generic wrapper pointed at
    the data rows instead."""

    @pytest.mark.parametrize('count', [0, -3])
    def test_a_non_positive_bathymetry_count_is_named(self, tmp_path, count):
        from uacpy.io.bathy_io import read_bathymetry
        p = tmp_path / f'n{abs(count)}.bty'
        p.write_text(f"'L'\n{count}\n")
        with pytest.raises(FileFormatError,
                           match=f'declares {count} points'):
            read_bathymetry(p)

    def test_a_one_point_bathymetry_deck_reads(self, tmp_path):
        from uacpy.io.bathy_io import read_bathymetry
        p = tmp_path / 'one.bty'
        p.write_text("'L'\n1\n0.0 200.0\n")
        data = read_bathymetry(p)
        assert data.interpolation == 'L'
        assert data.ranges.tolist() == [0.0]
        assert data.depths.tolist() == [200.0]

    def test_an_over_long_psif_depth_record_raises_fileformaterror(
            self, tmp_path):
        from uacpy.io.mpirams_reader import read_psif
        wd = _write_psif(tmp_path / 'long', record_extra=(3.0, 4.0))
        with pytest.raises(FileFormatError, match='holds 5 reals, expected 3'):
            read_psif(wd)

    def test_a_short_psif_depth_record_raises_fileformaterror(self, tmp_path):
        from scipy.io import FortranFile
        from uacpy.io.mpirams_reader import read_psif
        wd = tmp_path / 'short'
        wd.mkdir()
        with FortranFile(str(wd / 'psif.dat'), 'w') as ff:
            ff.write_record(np.array([8.0, 1, 2, 1, 1500.0, 1450.0, 1000.0,
                                      0.0], dtype=np.float64))
            ff.write_record(np.array([100.0], dtype=np.float64))
            ff.write_record(np.array([500.0], dtype=np.float64))
            for iz in range(2):
                ff.write_record(np.array([10.0 * (iz + 1), 1.0],
                                         dtype=np.float64))
        with pytest.raises(FileFormatError, match='holds 2 reals, expected 3'):
            read_psif(wd)

    def test_an_exact_psif_depth_record_reads(self, tmp_path):
        from uacpy.io.mpirams_reader import read_psif
        wd = _write_psif(tmp_path / 'exact')
        out = read_psif(wd)
        assert np.array_equal(out.depths, [10.0, 20.0])
        assert np.array_equal(out.pe_field.ravel(), [1 + 2j, 1 + 2j])


@pytest.mark.requires_binary  # constructs RAM (resolves its binary)
class TestMarchLandsOnEachOutputRange:
    """mpiramS marches onto each requested output range instead of writing on
    a fixed stride, shrinking its step to the remainder to land on one. That
    shrink test compares the remainder against ``deltar``, the march step, and
    a remainder is never longer than a full step once it has been marched down
    to one — so the marched range never passes the range it is aiming at, at
    any ``deltar``, on any output grid.

    It used to compare against the *shrunk* ``dr``. An output range whose
    remainder was longer than that leftover step but shorter than ``deltar``
    then failed the test, fell through to uacpy's step-restore branch, and was
    marched a full ``deltar`` PAST its own target; the next iteration walked
    "backward" onto it with a step ``epade`` builds from ``dre = abs(dr)``,
    i.e. a FORWARD propagator, because ``abs()`` strips the sign the march put
    there. Nothing conjugated the field for it.

    Measured on the 200 m / 25 Hz pressure-release waveguide of
    ``test_ram_pressure_release_waveguide_matches_dirichlet_modal_sum``
    (121 ranges at 25 m, auto ``deltar`` = 305.8 m), with the count of
    backward steps read out of an instrumented ``ram.f90``: **60 backward
    steps in 181, against 121 forward steps and 0 backward after the fix** —
    the correct march is also the cheaper one. Against the closed-form modal
    sum, median |dTL| 3.55 dB -> 2.13 dB; with ``dr`` pinned at 40 m,
    3.87 dB -> 1.69 dB.

    The sharpest statement of the defect is that TL depended on which OTHER
    ranges were requested, because the shrink history did. At the 61 ranges
    common to a 25 m and a 50 m output grid over the same water, same source
    and same ``dr``, the two runs disagreed by 3.58 dB median and 20.76 dB max
    with ``dr=40`` pinned. After the fix: 6.0e-6 dB median, 3.8e-5 dB max.
    """

    RANGES = np.arange(500.0, 5001.0, 50.0)   # 50 m gaps, far under the auto dr
    RCV = Receiver(depths=[50.0], ranges=RANGES)

    _RAM_F90 = (Path(__import__('uacpy').__file__).parent / 'third_party' /
                'mpiramS' / 'src' / 'ram.f90')

    def test_the_shrink_test_compares_the_remainder_against_deltar(self):
        """The one-line property the whole class rests on, read off the
        vendored source: ``deltar`` is the live march step's ceiling, and
        testing the shrunk ``dr`` instead is what let the march overshoot."""
        src = self._RAM_F90.read_text()
        assert 'if (abs(rend-rnow)<abs(deltar)) then' in src, (
            "ram.f90's step-shrink test no longer compares the remainder "
            "against deltar; against the live dr the march overshoots every "
            "output range whose remainder exceeds an earlier shrunk step")
        assert 'if (abs(rend-rnow)<abs(dr)) then' not in src

    def _deltar(self, tmp_path, monkeypatch, **ram_kw):
        """``deltar`` from the ``in.pe`` a real ``run()`` writes, stopping at
        the solver so no binary marches."""
        def stop(model_self, *args, **kwargs):
            raise _SolverStopped()

        monkeypatch.setattr(RAM, '_run_subprocess', stop)
        tmp_path.mkdir(parents=True, exist_ok=True)
        ram = RAM(work_dir=str(tmp_path), cleanup=False, verbose=False,
                  **ram_kw)
        with pytest.raises(_SolverStopped), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ram.run(_env(bottom=_fluid_bottom()),
                    Source(depths=25.0, frequencies=25.0), self.RCV)
        lines = (tmp_path / 'in.pe').read_text().splitlines()
        return float(lines[5].split()[0])

    def test_the_auto_step_is_not_pulled_down_to_the_output_spacing(
            self, tmp_path, monkeypatch):
        """Since the march cannot overshoot, nothing needs to hold ``deltar``
        at the output spacing — and holding it there is a trap: the shortest
        gap has no lower bound (``Receiver.ranges`` admits a 1 mm step), so a
        legal 2 mm pair would size a 5,000,000-step march to 10 km. On the
        degenerate grid ``[1000, 1001, 2000...10000]`` that cap cost 196x the
        march steps (51 -> 10,000) and removed no backward step, both counts
        measured."""
        gap = float(np.min(np.diff(self.RANGES)))
        deltar = self._deltar(tmp_path, monkeypatch)
        assert deltar > gap, (
            f"auto dr={deltar:.2f} m was reduced to the {gap:.0f} m "
            f"output-range gap; the Lytaev optimiser's step is what mpiramS "
            f"should march, and the shortest gap has no lower bound")

    def test_a_pinned_step_is_left_alone(self, tmp_path, monkeypatch):
        """``dr=`` is an override, so nothing between the caller and ``in.pe``
        may rewrite it."""
        gap = float(np.min(np.diff(self.RANGES)))
        assert self._deltar(tmp_path, monkeypatch,
                            dr=4.0 * gap) == pytest.approx(4.0 * gap)

    def test_the_march_never_steps_past_the_range_it_is_aiming_at(self):
        """The branch logic replayed: with the remainder tested against
        ``deltar`` the marched range never decreases, at any step against any
        grid, while testing the live ``dr`` walks backward."""
        def marched(deltar, ranges, against_deltar):
            dr, rnow, seq = deltar, 0.0, []
            for rend in ranges:
                while abs(rnow - rend) >= 0.1:
                    ceiling = deltar if against_deltar else dr
                    if abs(rend - rnow) < abs(ceiling):
                        dr = rend - rnow
                    elif abs(abs(dr) - abs(deltar)) > 0.0:
                        dr = deltar if rend - rnow > 0 else -deltar
                    rnow += dr
                    seq.append(rnow)
            return np.array(seq)

        gap = float(np.min(np.diff(self.RANGES)))
        for deltar in (0.5 * gap, gap, 1.5 * gap, 7.3 * gap, 40.0 * gap):
            assert np.all(np.diff(marched(deltar, self.RANGES, True)) > 0.0), (
                f"dr={deltar} m stepped backward onto an output range")
        assert np.any(np.diff(marched(1.5 * gap, self.RANGES, False)) < 0.0), (
            "against the live dr, a deltar above the shortest gap should "
            "overshoot and walk back — the defect this fix closes")


@pytest.mark.requires_binary
@pytest.mark.slow
class TestTlDoesNotDependOnTheOutputGrid:
    """The field mpiramS reports at a range must not depend on which *other*
    ranges were asked for. It did: the march step at any moment carried the
    shrink history of every earlier output range, so adding receivers changed
    the propagator sequence — and, before the ``ram.f90`` fix pinned by
    :class:`TestMarchLandsOnEachOutputRange`, changed how far the field had
    actually been marched.

    Measured on this fixture with ``dr=40`` pinned against a 25 m and a 50 m
    output grid: 3.585 dB median and 20.755 dB max disagreement at the 61
    shared physical ranges before the fix, 5.96e-6 dB median and 3.83e-5 dB
    max after it. What is left is not zero and should not be: the two grids
    still decompose each leg into different Padé steps, and a rational
    approximant of ``exp`` does not compose exactly. The bound below is
    1e-3 dB — 26x over that residual, and 20,000x under the defect.

    The residual is the SOURCE's: the two-node source split carries no
    grid-Nyquist component only when the source sits mid-cell, and the
    Padé legs disagree most on the steepest content. With the source at
    26.5 cells it reads 4e-5 dB max; a quarter cell off, 8e-3; on a node,
    3e-2 — at either of two nearby ``dz``. ``dz`` is pinned so the 100 m
    source sits at 26.5 cells whatever the automatic placement does, and the
    Padé order at 6, where these figures were measured (order 8 reads
    0.028 dB max on the same pair).
    """

    DEPTH, FREQ, ZS, ZR = 200.0, 25.0, 100.0, 30.0
    DZ = DEPTH / 53.0          # source at 26.5 cells
    FINE = np.arange(300.0, 3301.0, 25.0)
    COARSE = np.arange(300.0, 3301.0, 50.0)

    def _tl(self, ranges):
        from uacpy.core.environment import SoundSpeedProfile
        env = Environment(
            bathymetry=self.DEPTH,
            ssp=SoundSpeedProfile.from_pairs(
                [(0.0, 1500.0), (self.DEPTH, 1500.0)]),
            bottom=BoundaryProperties(
                acoustic_type='half-space', sound_speed=1500.0,
                density=1e-4, attenuation=0.0))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = RAM(backend='mpirams', dr=40.0, dz=self.DZ, n_pade=6,
                      verbose=False, timeout=300).compute_field(
                env, Source(depths=self.ZS, frequencies=self.FREQ),
                Receiver(depths=[self.ZR], ranges=ranges))
        return np.asarray(res.dB, dtype=float).ravel()

    def test_tl_at_a_range_is_unchanged_by_a_finer_output_grid(self):
        shared = np.isin(self.FINE, self.COARSE)
        d = np.abs(self._tl(self.FINE)[shared] - self._tl(self.COARSE))
        assert np.max(d) < 1e-3, (
            f"TL at the {int(shared.sum())} shared ranges moved by up to "
            f"{np.max(d):.4f} dB (median {np.median(d):.4f}) when the output "
            f"grid was refined from 50 m to 25 m")


_THIRD_PARTY = Path(__file__).resolve().parents[1] / 'third_party'
_MPIRAMS = _THIRD_PARTY / 'mpiramS'
_MPIRAMS_SRC = _MPIRAMS / 'src'


def _vendored_text(path: Path) -> str:
    if not path.exists():
        pytest.skip(f"{path.name} not vendored here")
    return path.read_text(errors='ignore')


def _write_inpe_kwargs(nzs: int) -> dict:
    return dict(
        fc=75.0, q_factor=75.0, record_duration=1.0, zs=500.0, dz=1.0, dr=100.0,
        n_pade=4, n_stability=1, stability_range=1000.0, depth_decimation=10, ssp_filename='test.ssp',
        earth_curvature=0, horizontal_interpolation=0, bathymetry_from_file=1, bth_filename='test.bth', sedlayer=300.0,
        n_sediment_points=nzs, cs=np.zeros(nzs), rho=np.full(nzs, 1.2),
        attn=np.full(nzs, 0.5), c0=1500.0,
    )


class TestIntervHasNoSharedState:
    """``interv`` runs concurrently under the ``peramx.f90`` OpenMP
    frequency loop (``ram`` -> ``profl`` -> ``gorp2`` -> ``ppvalu`` ->
    ``interv``) and ``splnlib.f90`` carries no OpenMP directive, so any
    SAVE variable in it is process-shared across threads. ``ilo`` is a
    per-call local (third_party/MODIFICATIONS.md, splnlib entry)."""

    def _interv_body(self) -> str:
        text = _vendored_text(_MPIRAMS_SRC / 'splnlib.f90')
        m = re.search(r'subroutine interv\b(.*?)\nend\s*\n', text,
                      re.DOTALL | re.IGNORECASE)
        assert m, "no interv subroutine found in splnlib.f90"
        return m.group(1)

    def test_interv_declares_no_save_variable(self):
        code_lines = [ln for ln in self._interv_body().splitlines()
                      if ln.strip() and not ln.lstrip().startswith('!')]
        offenders = [ln for ln in code_lines
                     if re.search(r'\bsave\b', ln, re.IGNORECASE)]
        assert not offenders, (
            f"interv holds SAVE state, shared across OpenMP threads: "
            f"{offenders}")
        # an initialised declaration (``integer :: ilo = 1``) implies SAVE
        implied = [ln for ln in code_lines if re.search(r'::\s*ilo\s*=', ln)]
        assert not implied, (
            f"initialised declaration gives ilo the SAVE attribute: "
            f"{implied}")

    def test_interv_starts_its_search_from_one_on_every_call(self):
        assert re.search(r'\n\s*ilo\s*=\s*1\s*\n\s*ihi\s*=\s*ilo\s*\+\s*1',
                         self._interv_body()), (
            "interv does not initialise ilo to 1 before its first use")

    def test_built_mpirams_sources_hold_no_save_state_at_all(self):
        """The state the design intends as per-thread sits under
        ``!$OMP THREADPRIVATE`` in the modules; SAVE anywhere else in the
        built sources is shared under ``-fopenmp``. ``peramx_mpi.f90`` is
        excluded: never built (MODIFICATIONS.md)."""
        offenders = []
        for path in sorted(_MPIRAMS_SRC.glob('*.f90')):
            if path.name == 'peramx_mpi.f90':
                continue
            for i, ln in enumerate(path.read_text(errors='ignore')
                                   .splitlines(), 1):
                if ln.strip() and not ln.lstrip().startswith('!') \
                        and re.search(r'\bsave\b', ln, re.IGNORECASE):
                    offenders.append(f"{path.name}:{i}: {ln.strip()}")
        assert not offenders, f"SAVE state in built sources: {offenders}"


class TestZeroInitIsByAssignment:
    def test_built_mpirams_sources_zero_arrays_by_assignment(self):
        """``0.0*x`` on a freshly allocated array keeps NaN/Inf heap
        residue (``0*NaN = NaN``); the built sources zero by assignment
        (MODIFICATIONS.md: matrc / solvetri / ram / gorp / epade entries).
        ``peramx_mpi.f90`` is excluded: never built."""
        pattern = re.compile(r'[=+(]\s*0\.0_wp2?\s*\*')
        offenders = []
        for path in sorted(_MPIRAMS_SRC.glob('*.f90')):
            if path.name == 'peramx_mpi.f90':
                continue
            for i, ln in enumerate(path.read_text(errors='ignore')
                                   .splitlines(), 1):
                if pattern.search(ln):
                    offenders.append(f"{path.name}:{i}: {ln.strip()}")
        assert not offenders, (
            f"multiply-by-zero initialisation in built sources: {offenders}")


class TestNzsFloor:
    """``profl`` lays the sediment control points out as [surface,
    seafloor, nzs-3 interior, domain floor] and stores ``zwork(2)``
    unconditionally (``mpiramS/src/ram.f90:334-342``), so ``n_sediment_points=1`` writes
    past the end of a 1-element allocation. Both the deck writer and the
    binary reject nzs < 4."""

    @pytest.mark.parametrize('nzs', [1, 3])
    def test_write_inpe_rejects_nzs_below_four(self, tmp_path, nzs):
        with pytest.raises(ConfigurationError,
                           match="n_sediment_points must be at least 4"):
            write_mpirams_inpe(tmp_path / 'in.pe', **_write_inpe_kwargs(nzs))

    def test_write_inpe_writes_a_deck_at_the_nzs_floor(self, tmp_path):
        write_mpirams_inpe(tmp_path / 'in.pe', **_write_inpe_kwargs(4))
        lines = (tmp_path / 'in.pe').read_text().splitlines()
        assert lines[17].split()[0] == '4'
        for row in lines[19:22]:
            assert len(row.split()) == 4

    def test_peramx_stops_on_nzs_below_four_at_read_time(self):
        text = _vendored_text(_MPIRAMS_SRC / 'peramx.f90')
        read_nzs = text.index('read (nunit,*) nzs')
        read_isedrd = text.index('read (nunit,*) isedrd')
        guard = text.index('if (nzs < 4) then')
        assert read_nzs < guard < read_isedrd, (
            "the nzs guard must sit between the nzs and isedrd reads, "
            "before any nzs-sized allocation")
        assert 'nzs must be at least 4' in text


class TestShippedSampleDeck:
    """The vendored ``mpiramS/in.pe`` is a current-format deck: one value
    record per line in the order ``peramx.f90:74-105`` consumes them, with
    bare filename lines (the ``(a)`` reads take the whole record)."""

    @staticmethod
    def _tracked_or_no_git(name):
        """True when git metadata is absent, or when git tracks the file.

        A checkout without ``.git`` (tarball, export) cannot distinguish
        tracked from untracked; there the on-disk existence check above is
        the whole test and CI's fresh clone is the backstop."""
        import subprocess
        repo = _MPIRAMS.parents[2]
        if not (repo / '.git').exists():
            return True
        proc = subprocess.run(
            ['git', '-C', str(repo), 'ls-files', '--error-unmatch',
             str((_MPIRAMS / name).relative_to(repo))],
            capture_output=True, text=True)
        return proc.returncode == 0

    def _deck_lines(self):
        return _vendored_text(_MPIRAMS / 'in.pe').splitlines()

    def test_sample_deck_scalar_lines_parse_in_reader_order(self):
        lines = self._deck_lines()
        float(lines[0].split()[0])                    # title: readable number
        fc, q = (float(t) for t in lines[1].split()[:2])
        assert fc > 0 and q > 0
        for idx in (2, 3, 4, 5, 7):                   # T zsrc deltaz deltar rs
            assert float(lines[idx].split()[0]) > 0
        n_pade, nss = (int(t) for t in lines[6].split()[:2])
        assert n_pade >= 2 and nss >= 0
        assert int(lines[8].split()[0]) >= 1          # dzm
        assert float(lines[9].split()[0]) > 0         # c0_user must be positive
        for idx in (11, 12, 13):                      # iflat ihorz ibot flags
            assert int(lines[idx].split()[0]) in (0, 1)
        assert float(lines[16].split()[0]) > 0        # sedlayer

    def test_sample_deck_filename_lines_are_bare_and_resolve(self):
        lines = self._deck_lines()
        for idx in (10, 14, 15):
            name = lines[idx].strip()
            assert '!' not in name, (
                f"line {idx + 1} is read with (a): a trailing comment would "
                f"become part of the filename {name!r}")
            assert (_MPIRAMS / name).exists(), f"{name} not shipped"
            assert self._tracked_or_no_git(name), (
                f"{name} exists here but is not tracked by git, so a fresh "
                f"clone ships a deck naming a file it does not contain")

    def test_sample_deck_sediment_block_matches_its_nzs(self):
        lines = self._deck_lines()
        nzs = int(lines[17].split()[0])
        assert nzs >= 4
        assert int(lines[18].split()[0]) == 0         # isedrd: rows follow
        for row in lines[19:22]:
            values = []
            for token in row.split():
                try:
                    values.append(float(token))
                except ValueError:
                    break
            assert len(values) >= nzs, (
                f"row {row!r} holds {len(values)} readable value(s); the "
                f"reader consumes exactly n_sediment_points={nzs}")

    def test_sample_ranges_file_holds_positive_ranges(self):
        ranges = [float(ln.split()[0]) for ln
                  in _vendored_text(_MPIRAMS / 'ranges.dat').splitlines()
                  if ln.strip()]
        assert ranges and all(r > 0 for r in ranges)


class TestRamsCarrierStatements:
    """rams0.5's ``g0`` march step bakes the carrier into ``u``
    (``rams0.5.f:849-850``); the wrapper's rams branch applies ``conj``
    and ``exp(-i pi/4)`` only (the rams branch of
    ``psi_to_travelling_wave`` in ``models/ram/_pe_phase.py``). The
    comments at both dump sites state that convention."""

    def test_rams05_dump_comment_states_the_baked_in_carrier(self):
        text = _vendored_text(_THIRD_PARTY / 'ramsurf' / 'rams0.5.f')
        start = text.index('UACPY: same envelope')
        block = text[start:text.index('urg(j)=', start)]
        assert 'factored out' not in block, (
            "the dump comment claims a factored-out carrier; rams0.5's g0 "
            "march bakes it in")
        assert 'bakes the carrier' in block

    @pytest.mark.style
    def test_pcomplex_reader_docstring_states_the_per_backend_carrier(self):
        from uacpy.io.ramsurf_reader import read_pcomplex_grid
        doc = read_pcomplex_grid.__doc__
        assert 'carrier differs per backend' in doc
        assert 'rams0.5' in doc


# s_mpiram extends the seabed past the last bathymetry node at its last depth.
# ``profl`` (``third_party/mpiramS/src/ram.f90:329``) lays the sediment out
# from the seafloor depth it interpolates at the current range; beyond the last
# breakpoint that depth must be the last tabulated one, the rule the march
# itself applies (``ram.f90:92-94``). uacpy's writer pads every table to
# ``rmax`` (``ram._mpirams.prepare_bathymetry``), so the check below drives the
# binary directly on a deck whose table stops short and compares it with the
# padded deck.
_SEABED_EXTENSION_DECK = """0.0
75.0  1000000.0
1.0
50.0
1.0
10.0
4 1
1000.0
1
1500.0
iso.ssp
0
0
1
bathy.bth
ranges.dat
300.0
4
0
0.0 0.0 200.0 200.0
1.2 1.2 1.2 1.2
0.5 0.5 5.0 5.0
"""




def _read_psif(path: Path) -> np.ndarray:
    with FortranFile(path, 'r') as f:
        hdr = f.read_reals('f8')
        nf, nzo, nr = (int(round(x)) for x in hdr[1:4])
        f.read_reals('f8')  # frequencies
        f.read_reals('f8')  # output ranges
        psif = np.empty((nzo, nf, nr), complex)
        for ir in range(nr):
            for ii in range(nzo):
                rec = f.read_reals('f8')
                psif[ii, :, ir] = rec[1::2] + 1j * rec[2::2]
    return psif


def _run_deck(exe: Path, work: Path, bathymetry: str) -> np.ndarray:
    work.mkdir()
    (work / 'in.pe').write_text(_SEABED_EXTENSION_DECK)
    (work / 'iso.ssp').write_text("-1 0\n0 1500\n500 1500\n")
    (work / 'ranges.dat').write_text("2000.0\n")
    (work / 'bathy.bth').write_text(bathymetry)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    subprocess.run([str(exe)], cwd=work, env=env, check=True,
                   capture_output=True, timeout=60)
    return _read_psif(work / 'psif.dat')


@pytest.mark.requires_binary
class TestSeabedBeyondTheLastBathymetryPoint:

    def test_seabed_beyond_the_last_breakpoint_follows_the_last_depth(
            self, tmp_path):
        exe = RAM(verbose=False)._exe
        # The table ends at 1.5 km, the output range is 2 km: the sloping seafloor
        # must continue at its final 200 m, which the padded deck states outright.
        short = _run_deck(exe, tmp_path / 'short', "0 100\n1500 200\n")
        padded = _run_deck(exe, tmp_path / 'padded', "0 100\n1500 200\n4000 200\n")
        scale = np.abs(padded).max()
        assert scale > 0
        rel = np.abs(short - padded).max() / scale
        assert rel < 1e-12, (
            f"field beyond the last bathymetry point differs from the padded deck "
            f"by {rel:.3e} (relative): the seabed was laid out from another depth")


@pytest.mark.requires_binary
def test_rams_level_follows_the_fluid_codes_in_a_sound_speed_gradient():
    """rams0.5 marches the dilatation and writes it raw (rams0.5.f:251,263);
    pressure is lambda*Delta with lambda = rho*c**2, so the wrapper multiplies
    by lambda(z)/lambda(z_s). Measured on this 1450->1550 m/s channel, raw
    rams minus ramgeo ran +0.59 dB near the surface to -0.44 dB near the bed;
    converted, every depth agrees to <0.08 dB (the 50 m/s shear residual)."""
    from uacpy.core.boundary import BoundaryProperties
    from uacpy.core.ssp import SoundSpeedProfile
    from uacpy.models import RAM
    ssp = SoundSpeedProfile.from_pairs([[0.0, 1450.0], [100.0, 1550.0]])
    src = Source(depths=50.0, frequencies=100.0)
    rcv = Receiver(depths=np.arange(5.0, 100.0, 10.0),
                   ranges=np.linspace(1000.0, 5000.0, 81))
    level = {}
    for backend, shear in (('rams', 50.0), ('ramgeo', 0.0)):
        env = Environment(bathymetry=100.0, ssp=ssp, bottom=BoundaryProperties(
            acoustic_type='half-space', sound_speed=1700.0, density=1.5,
            attenuation=0.5, shear_speed=shear))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tl = np.asarray(RAM(backend=backend).compute_field(env, src, rcv).tl)
        level[backend] = 10.0 * np.log10(np.nanmean(10.0 ** (-tl / 10.0),
                                                    axis=1))
    assert np.max(np.abs(level['rams'] - level['ramgeo'])) < 0.2


class TestTheAbsorbingLayerTopFollowsEachDeck:
    """Where RAM's absorbing layer starts, as each deck places it — the depth
    below which a RAM field is NaN (``_domain.mask_absorbing_layer``): 100 m
    of water deepening to 200 m at 10 km over a half-space, ``zmax`` 1000 m,
    and over a 60 m layer for the sediment-base floor."""

    FREQ = 100.0
    ZMAX = 1000.0

    @staticmethod
    def _sloping(bottom=None):
        return Environment(
            name='slope', bathymetry=[(0.0, 100.0), (10000.0, 200.0)],
            ssp=1500.0, bottom=bottom if bottom is not None else
            BoundaryProperties(acoustic_type='half-space', sound_speed=1700.0,
                               density=1.8, attenuation=0.5))

    def _top(self, kind, env, ranges):
        knobs = RAM(backend=kind, verbose=False)._knob_record()
        base = ram_collins.collins_deck_base(env, kind, self.ZMAX,
                                             knobs=knobs)
        width = ram_domain.absorbing_layer_thickness(env, self.FREQ,
                                                     knobs=knobs)
        return width, ram_collins.collins_absorber_top(
            env, base, ranges, self.FREQ, kind=kind, knobs=knobs)

    @pytest.mark.requires_binary
    def test_ramgeo_hangs_the_layer_from_the_local_seafloor(self):
        """One section, cut on the 100 m seafloor at r = 0: the block starts
        ``zmax − 100 − width`` under the seafloor, and ``matrc`` keeps that
        depth under the local seafloor as it deepens."""
        width, top = self._top('ramgeo', self._sloping(), [0.0, 5000.0])
        np.testing.assert_allclose(
            top, [100.0 + 900.0 - width, 150.0 + 900.0 - width], rtol=1e-12)

    @pytest.mark.requires_binary
    def test_rams_holds_the_layer_at_its_absolute_depth(self):
        width, top = self._top('rams', self._sloping(), [0.0, 5000.0])
        np.testing.assert_allclose(top, self.ZMAX - width, rtol=1e-12)

    @pytest.mark.requires_binary
    def test_the_layer_never_starts_inside_the_modelled_sediment(self):
        """A layer as deep as the domain's floor minus a few metres puts the
        ramp start at the sediment base, not ``zmax − width``."""
        env = self._sloping(SeabedColumn(
            layers=[SedimentLayer(thickness=880.0, sound_speed=1600.0,
                                  density=1.6, attenuation=0.2)],
            halfspace=BoundaryProperties(acoustic_type='half-space',
                                         sound_speed=1800.0, density=2.0,
                                         attenuation=0.5)))
        _, top = self._top('ramgeo', env, [0.0])
        np.testing.assert_allclose(top, [100.0 + 880.0], rtol=1e-12)

    @pytest.mark.requires_binary
    def test_mpirams_starts_the_layer_sedlayer_under_the_local_seafloor(self):
        import types
        env = self._sloping()
        knobs = RAM(backend='mpirams', verbose=False)._knob_record()
        engine = types.SimpleNamespace(zmax_frequency=self.FREQ)
        grid = types.SimpleNamespace(zmax=self.ZMAX, dz=0.5)
        span = ram_domain.absorber_span(env, self.FREQ, self.ZMAX,
                                        knobs=knobs)
        top = ram_mpirams.mpirams_absorber_top(env, engine, grid,
                                               [0.0, 5000.0], knobs=knobs)
        np.testing.assert_allclose(top, np.array([100.0, 150.0]) + span,
                                   rtol=1e-12)

    @pytest.mark.requires_binary
    def test_mpirams_under_earth_curvature_starts_the_layer_on_its_own_axis(
            self):
        """peramx maps the bathymetry onto the flat-earth axis
        (``peramx.f90:328-333``) but not ``sedlayer``, so the layer top is
        ``F⁻¹(F(seafloor) + sedlayer)``, not ``F⁻¹(seafloor + sedlayer)``:
        about seafloor²/(2·Re) deeper, 1.25 m under 4 km of water, a strip
        of solved seabed a mask from the second would NaN."""
        import types
        from uacpy.models.ram._domain import (flat_earth_depth,
                                              flat_earth_depth_inverse)
        env = Environment(name='deep', bathymetry=[(0.0, 1000.0),
                                                   (5000.0, 4000.0)],
                          ssp=1500.0)
        knobs = RAM(backend='mpirams', verbose=False,
                    earth_curvature=True)._knob_record()
        engine = types.SimpleNamespace(zmax_frequency=self.FREQ)
        grid = types.SimpleNamespace(zmax=6000.0, dz=0.5)
        sedlayer = ram_mpirams.mpirams_sedlayer(
            env, ram_domain.absorber_span(env, self.FREQ, 6000.0,
                                          knobs=knobs), 0.5)
        top = ram_mpirams.mpirams_absorber_top(env, engine, grid,
                                               [0.0, 5000.0], knobs=knobs)
        seafloor = np.array([1000.0, 4000.0])
        np.testing.assert_allclose(
            top, flat_earth_depth_inverse(flat_earth_depth(seafloor)
                                          + sedlayer), rtol=1e-12)
        shift = top - flat_earth_depth_inverse(seafloor + sedlayer)
        np.testing.assert_allclose(shift, seafloor ** 2 / (2 * 6378137.0),
                                   rtol=0.02)

    def test_the_mask_keeps_the_top_and_nans_below_it_per_bin(self):
        data = np.ones((3, 2, 2), dtype=complex)
        top = np.array([[150.0, 120.0], [150.0, 160.0]])     # (range, bin)
        with pytest.warns(UserWarning, match=r'4 of 12 samples lie inside'):
            out = ram_domain.mask_absorbing_layer(
                'RAM:ramgeo', data, [100.0, 150.0, 155.0], top)
        expected = np.ones((3, 2, 2), dtype=bool)
        expected[2, 0, 0] = False      # 155 m under the 150 m top
        expected[1:, 0, 1] = False     # 150 and 155 m under the 120 m top
        expected[2, 1, 0] = False      # 155 m under the 150 m top
        np.testing.assert_array_equal(np.isfinite(out), expected)
        assert np.isfinite(data).all()
