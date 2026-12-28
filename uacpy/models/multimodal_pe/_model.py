"""The :class:`MultimodalPE` engine class: its knobs, its declarations and
the protocol hooks that resolve, write, launch, read and assemble a run."""

import os
import warnings
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Optional, Union

import numpy as np

from uacpy.core._validate import whole_count
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.acoustics.arrays import element_directivity
from uacpy.core.boundary import BoundaryType
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ModelExecutionError,
    NumericsWarning, UnsupportedFeatureError,
)
from uacpy.core.results import Field, PhaseReference
from uacpy.core.run_settings import OutputSpec, RunMode
from uacpy.core.surface import Surface
from uacpy.io.multimodal_pe_reader import read_multimodal_pe_output
from uacpy.io.multimodal_pe_writer import write_multimodal_pe_input
from uacpy.io.refl_io import read_source_beam_pattern
from uacpy.models._band import BAND_MODES
from uacpy.models._budget import memory_budget
from uacpy.models._extract import (
    attach_output_paths, finish_broadband, mask_source_axis, result_kwargs,
)
from uacpy.models._knobs import boolean_knob, positive_finite
from uacpy.models._launch import (
    BinarySearch, Launch, openmp_thread_env, require_output, run_launch,
)
from uacpy.models._notices import give_notice
from uacpy.models._projection import ssp_from_the_surface
from uacpy.models._spec import EngineTraits, ModelSpec
from uacpy.models.base import (
    DEFAULT_RUN_TIMEOUT, PropagationModel, StageInputs, _host_options,
)
from uacpy.models.multimodal_pe._grid import (
    DEFAULT_ACCURACY, DEFAULT_ANGLE_MAX_DEG, numerator_degree, resolve_grid,
    spectral_band, step_error,
)
from uacpy.models.multimodal_pe._media import media_along_range
from uacpy.models.multimodal_pe._settings import MultimodalPESettings
from uacpy.models.pe_grid import DEFAULT_N_PADE
from uacpy.models.ram._domain import (
    mask_absorbing_layer, steepest_slope_deg, water_alpha_band,
)

# File root of the deck and of the output the binary writes next to it.
_BASE_NAME = 'multimodal_pe'

# Square complex matrices the solver holds: to diagonalise the first medium,
# and on a march, for each of the media it factorises together, one per Padé
# term, the two of the medium and one to assemble them.
_MODAL_MATRICES = 6
_MEDIA_TOGETHER = 4
_MATRICES_PER_MEDIUM = 3

# Work of a march, range steps x Padé terms x n_basis cubed summed over the
# launches, past which the run says it is long: about ten minutes on two
# threads with the reference LAPACK.
_LONG_MARCH = 3e12


class MultimodalPE(PropagationModel):
    """Multimodal parabolic equation: a wide-angle fluid PE on sine functions in depth.

    ``run`` returns a :class:`~uacpy.Field` of complex pressure in Pa re 1 m
    (``COHERENT_TL``, ``BROADBAND``) or received pressure in Pa
    (``TIME_SERIES``), one launch per frequency.

    Parameters
    ----------
    executable : str or Path, optional
        ``multimodal_pe``, made absolute at construction. Default is None: the
        one in ``uacpy/bin``.
    n_basis : int, optional
        Sine functions over the domain depth, at least 2. Default is None: 3
        per half wavelength of the slowest medium, more in water thinner than
        a wavelength.
    dr : float, optional
        Longest range step, m, positive; steps also end where the seabed or
        the sound speed changes. Default is None: the longest that meets
        ``accuracy`` and follows the seafloor.
    zmax : float, optional
        Depth of the domain, absorbing layer included, m, positive. Default is
        None: a wavelength below the deepest interface or receiver, plus the layer.
    absorber_width_wavelengths : float, optional
        Thickness of the absorbing layer, positive, in wavelengths of the
        fastest medium. Default is 4.0.
    absorber_strength : float, optional
        Damping at the floor of that layer, positive: ``σ`` of its stretching
        ``1 + iσx²``. Default is 30.0.
    n_pade : int, optional
        Padé terms per range step, 2 to 10. Default is 8.
    damp_evanescent : bool, optional
        Damp the steeply evanescent waves over a range step, with a Padé
        numerator one degree under its denominator. Default is True.
    c0 : float, optional
        Reference speed, m/s, positive. Default is None: the one that suits
        ``angle_max_deg`` best.
    angle_max_deg : float, optional
        Widest angle in the water ``c0`` and ``dr`` carry, degrees, in
        (0, 90). Default is None: 60.
    accuracy : float, optional
        Budget of accumulated Padé error ``dr`` is chosen under, positive.
        Default is None: 1e-3.
    use_tmpfs : bool, optional
        Work in a RAM-backed directory; refused beside ``work_dir``. Default is
        False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'`` (logs each launch's grid), or
        ``'debug'``. Default is False: warnings and errors only.
    work_dir : str or Path, optional
        Directory for the run's files. Default is None: a temporary one per
        run.
    cleanup : bool, optional
        Delete the run's files when it returns. Default is None: only a
        directory uacpy created.
    timeout : float or None, optional
        Wall-clock limit per launch, s; None for none. Default is 600.0.
    collapse : dict, optional
        Collapse method per feature MultimodalPE does not read (shear,
        altimetry), over the package defaults. Default is None.

    Raises
    ------
    ConfigurationError
        A knob out of range: ``value.not_a_number``, ``knob.not_finite``,
        ``knob.not_positive``, ``knob.not_a_whole_count``, ``knob.not_boolean``,
        ``pade.above_bound``, ``angle.out_of_range``; at run,
        ``zmax.above_the_media``, ``dr.too_many_steps`` and
        ``memory.exceeds_free``.
    UnsupportedFeatureError
        At run: ``feature.unsupported``, a vacuum, rigid or tabulated seabed.
    ExecutableNotFoundError
        ``executable.not_found``: the binary missing or not executable.
    ModelExecutionError
        The binary fails, exceeds ``timeout`` or returns a field that is not
        the run's.

    Warns
    -----
    FallbackWarning
        A feature collapsed; a sea surface that is not vacuum, or a sound-speed
        sample above 0 m, dropped; a knob the run does not use.
    NumericsWarning
        Receivers inside the absorbing layer, returned NaN; an automatic
        ``dr`` that misses ``accuracy``; a run of many large range steps; a peak
        memory over half the host's free memory.

    See Also
    --------
    uacpy.PropagationModel.run : The run protocol and the refusals every engine shares.
    RAM : The parabolic equation on a depth grid, cheaper at high frequency.
    Kraken : Normal modes, for the modes themselves.
    Scooter : Wavenumber integration, range independent.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> env = uacpy.Environment(
    ...     bathymetry=[(0.0, 100.0), (5000.0, 60.0)], ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.8,
    ...                                     attenuation=0.5))
    >>> source = uacpy.Source(depths=30.0, frequencies=50.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(5, 55, 10),
    ...                           ranges=np.linspace(1000, 5000, 5))
    >>> model = uacpy.MultimodalPE()
    >>> model.run_settings(env, source, receiver).engine.grids[0].n_basis
    54
    >>> model.run(env, source, receiver).dB.shape
    (10, 5)
    """

    # Declarative metadata (see PropagationModel / ModelSpec). Layers of any
    # sound speed, density and attenuation, constant in range over each step;
    # the sea surface is the zero of every sine function, so it is flat and
    # pressure-release.
    spec = ModelSpec(
        modes=(RunMode.COHERENT_TL, RunMode.BROADBAND, RunMode.TIME_SERIES),
        supports={
            'range_dependent_bathymetry',
            'range_dependent_ssp',
            'range_dependent_bottom',
            'layered_bottom',
            'source_beam_pattern',
        },
        traits=EngineTraits(
            consumes_run_t_start=True,
            # The domain starts at 0 m: a profile above it is written from
            # there, with its own notice (_project_environment).
            surface_at_first_ssp_depth=False,
            # ``env.absorption`` goes to the deck as dB/wavelength rows of the
            # water layer.
            consumes_volume_absorption=True,
            # The domain holds every sediment layer above its absorber.
            receivers_reach_sediment=True,
        ),
    )

    provenance_id = 'multimodal_pe'

    _BINARIES = MappingProxyType({
        'multimodal_pe': BinarySearch(('multimodal_pe',), ('multimodal_pe',)),
    })

    # Complex pressure, an outgoing wave as exp(-ikr), for the TL and H(f)
    # modes; the synthesised p(t) is real.
    outputs = MappingProxyType({
        RunMode.COHERENT_TL: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value,
            coherent=True),
        RunMode.BROADBAND: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value,
            coherent=True),
        RunMode.TIME_SERIES: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TIME_DOMAIN_NATIVE.value),
    })

    @classmethod
    def _per_launch_knob_values(cls, engine):
        """``n_basis``, ``dr`` and ``zmax`` over the frequencies solved."""
        return {name: [getattr(grid, name) for grid in engine.grids]
                for name in ('n_basis', 'dr', 'zmax')}

    def __init__(
        self,
        *,
        executable: Optional[Path] = None,
        n_basis: Optional[int] = None,
        dr: Optional[float] = None,
        zmax: Optional[float] = None,
        absorber_width_wavelengths: float = 4.0,
        absorber_strength: float = 30.0,
        n_pade: int = DEFAULT_N_PADE,
        damp_evanescent: bool = True,
        c0: Optional[float] = None,
        angle_max_deg: Optional[float] = None,
        accuracy: Optional[float] = None,
        use_tmpfs: bool = False,
        verbose: Union[bool, str] = False,
        work_dir: Optional[Path] = None,
        cleanup: Optional[bool] = None,
        timeout: Optional[float] = DEFAULT_RUN_TIMEOUT,
        collapse: Optional[Dict[str, str]] = None,
    ):
        """Store and check the knobs; the class docstring documents them.
        """
        super().__init__(**_host_options(locals()))

        self.n_basis = n_basis
        self.dr = dr
        self.zmax = zmax
        self.absorber_width_wavelengths = absorber_width_wavelengths
        self.absorber_strength = absorber_strength
        self.n_pade = n_pade
        self.damp_evanescent = damp_evanescent
        self.c0 = c0
        self.angle_max_deg = angle_max_deg
        self.accuracy = accuracy
        self._check_knobs()

        self._exe = self._resolve_executable(
            executable, lambda: self._find_binary('multimodal_pe'),
        )

    def _check_knobs(self) -> None:
        """Refuse a knob no run could use: a non-positive or non-finite
        length, speed or budget, a count that is no whole number, an
        ``n_pade`` past 10 or an ``angle_max_deg`` outside (0, 90)."""
        for name in ('dr', 'zmax', 'c0', 'accuracy', 'angle_max_deg'):
            positive_finite(name, getattr(self, name), optional=True)
        for name in ('absorber_width_wavelengths', 'absorber_strength'):
            positive_finite(name, getattr(self, name))
        if self.n_basis is not None:
            whole_count('n_basis', self.n_basis, 2)
        boolean_knob('damp_evanescent', self.damp_evanescent)
        # Past ten terms the Padé system is singular in double precision.
        if whole_count('n_pade', self.n_pade, 2) > 10:
            raise ConfigurationError(
                f"MultimodalPE: n_pade must be an integer in [2, 10]; got "
                f"{self.n_pade!r}.",
                code='pade.above_bound', parameter='n_pade')
        if self.angle_max_deg is not None and not self.angle_max_deg < 90.0:
            raise ConfigurationError(
                f"MultimodalPE: angle_max_deg is an angle from the "
                f"horizontal within (0, 90) degrees; got "
                f"{self.angle_max_deg!r}.",
                code='angle.out_of_range', parameter='angle_max_deg')

    # ── stages 1-2: the environment the solver reads ─────────────────────

    def _project_environment(self, env, *, request=None):
        """The sea surface made pressure-release and the sound-speed profile
        started at 0 m, where every sine function vanishes, each with its
        notice, then the shared projection."""
        kinds = sorted({str(node.acoustic_type) for node in env.surface.nodes})
        if kinds != ['vacuum']:
            env = env.copy()
            env.surface = Surface.coerce(None)
            warnings.warn(
                f"{self.model_name}: the sea surface has acoustic_type "
                f"{'/'.join(repr(kind) for kind in kinds)}, but the solver's "
                f"sine functions vanish at 0 m, a pressure-release surface, so "
                f"it is modelled as vacuum. For a rigid or ice-covered surface "
                f"use Kraken, Scooter or Bellhop.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        n_above = int(np.sum(np.asarray(env.ssp.depths) < 0.0))
        if n_above:
            env = env.copy()
            env.ssp = ssp_from_the_surface(env.ssp)
            warnings.warn(
                f"{self.model_name}: the sound-speed profile's {n_above} "
                f"sample(s) above 0 m are left out: the solver's domain starts "
                f"at 0 m, the speed there interpolated linearly in depth.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return super()._project_environment(env, request=request)

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2: refuse a seabed with no sound speed and density of its
        own (vacuum, rigid, tabulated reflection), which the projected depth
        operator has no form for."""
        for column in env.bottom.columns:
            kind = column.halfspace.acoustic_type
            if not BoundaryType.from_string(kind).is_geoacoustic:
                raise UnsupportedFeatureError(
                    self.model_name,
                    f"a bottom with acoustic_type={kind!r}: the solver takes "
                    f"the seabed as fluid layers over a half-space",
                    alternatives=[
                        'a geoacoustic half-space or layered bottom',
                        "Scooter / Kraken / Bellhop, which take 'rigid' and "
                        "'file' seabeds",
                    ])

    def _check_source_depths(self, env, source) -> float:
        """The deepest modelled interface, below which receivers warn. A source
        in the half-space is not refused: the domain is sized to hold it."""
        return self._max_receiver_depth(env)

    # ── stage 3: the settings of the run ─────────────────────────────────

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None
                                 ) -> MultimodalPESettings:
        """Stage 3: the reference speed and one grid per frequency, with the
        refusal of a domain or a memory use no run could take."""
        notices = []
        angle = (DEFAULT_ANGLE_MAX_DEG if self.angle_max_deg is None
                 else float(self.angle_max_deg))
        accuracy = (DEFAULT_ACCURACY if self.accuracy is None
                    else float(self.accuracy))
        c0, xi_min, xi_max = spectral_band(env, c0=self.c0,
                                           angle_max_deg=angle)
        self._note_unused_knobs(env, notices)
        grids = tuple(
            resolve_grid(env, source, receiver, float(f), c0=c0,
                         xi_min=xi_min, xi_max=xi_max, accuracy=accuracy,
                         knobs=self)
            for f in np.atleast_1d(settings.frequencies))
        largest = max(grids, key=lambda grid: grid.n_basis)
        matrices = _MODAL_MATRICES
        if env.is_range_dependent:
            matrices = max(matrices, min(_MEDIA_TOGETHER, _solver_threads()) * (
                self.n_pade + _MATRICES_PER_MEDIUM))
            self._note_march(env, grids, c0, xi_min, xi_max, accuracy, notices)
        n_depths, n_ranges = receiver.depths.size, receiver.ranges.size
        peak = (16 * largest.n_basis ** 2 * matrices
                + 8 * n_depths * (largest.n_basis + 2 * n_ranges))
        headroom = memory_budget(
            peak, model_name=self.model_name, what='projected matrices and field',
            detail=f"the solver's square matrices of {largest.n_basis} sine "
                   f"functions at {largest.frequency:g} Hz and its field on "
                   f"{n_depths} x {n_ranges} receivers take "
                   f"{peak / 2**30:.1f} GiB.",
            remediation="Lower the frequency, zmax or n_basis, or use RAM.")
        if headroom is not None:
            notices.append(headroom)
        return MultimodalPESettings(
            c0=c0, angle_max_deg=angle, accuracy=accuracy, xi_min=xi_min,
            xi_max=xi_max, grids=grids, peak_memory_bytes=peak,
            notices=tuple(notices))

    def _note_unused_knobs(self, env, notices) -> None:
        """One notice for the knobs of the range march the caller set and
        this run does not read: every one of them where the medium does not
        change with range (the solver evaluates its modes at each receiver),
        and those that only size ``dr`` beside a pinned ``dr``."""
        def unused(names, reason):
            given = [name for name in names if self._caller_set(name)]
            for name, default in (('n_pade', DEFAULT_N_PADE),
                                  ('damp_evanescent', True)):
                if name in given and getattr(self, name) == default:
                    given.remove(name)
            if given:
                give_notice(
                    notices,
                    f"{self.model_name}: {', '.join(given)} "
                    f"{'is' if len(given) == 1 else 'are'} not used: {reason}.",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        if not env.is_range_dependent:
            unused(('dr', 'n_pade', 'damp_evanescent', 'c0', 'angle_max_deg',
                    'accuracy'),
                   'the environment does not change with range, so there is '
                   'no range march')
        elif self._caller_set('dr'):
            unused(('accuracy',), 'it chooses dr, which is set')

    def _note_march(self, env, grids, c0, xi_min, xi_max, accuracy,
                    notices) -> None:
        """The notices of a range march: an automatic ``dr`` at its shortest
        that still misses ``accuracy``, and a run of many large steps."""
        if self.dr is None:
            worst, grid = max(
                ((step_error(2.0 * np.pi * grid.frequency / c0 * grid.dr,
                             self.n_pade, numerator_degree(
                                 self.n_pade, self.damp_evanescent),
                             xi_min, xi_max) * grid.n_steps, grid)
                 for grid in grids), key=lambda pair: pair[0])
            # The sections of the march add a step or so each to the count
            # dr was chosen with.
            if worst > 2.0 * accuracy:
                give_notice(
                    notices,
                    f"{self.model_name}: at {grid.frequency:g} Hz the "
                    f"automatic dr={grid.dr:.4g} m leaves an accumulated Padé "
                    f"error of {worst:.2g}, over accuracy={accuracy:g}. Raise "
                    f"n_pade ({self.n_pade}, at most 10) or lower "
                    f"angle_max_deg.",
                    NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
        if (steepest_slope_deg(env) > 0.0
                and sum(float(grid.n_steps) * self.n_pade * grid.n_basis**3
                        for grid in grids) > _LONG_MARCH):
            give_notice(
                notices,
                f"{self.model_name}: a long run: "
                f"{sum(grid.n_steps for grid in grids)} range steps over "
                f"{len(grids)} frequencies, each solving {self.n_pade} systems "
                f"of up to {max(grid.n_basis for grid in grids)} sine "
                f"functions. RAM is quicker here; a narrower band or lower "
                f"frequencies shorten it.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    # ── stages 4-5: write, launch, read, build the result ────────────────

    def _n_launches(self, settings) -> int:
        """One launch per frequency, all in one work directory: each is read
        before the next writes its deck."""
        return len(settings.engine.grids)

    def _prepare_launches(self, env, settings) -> Optional[dict]:
        """The water attenuation of the whole band
        (:func:`~uacpy.models.ram._domain.water_alpha_band`), evaluated once
        so an out-of-range notice is given once."""
        return water_alpha_band(env, settings.frequencies, float(env.depth))

    def _write_input(self, inputs: StageInputs) -> Path:
        """Stage 4: the deck of launch ``inputs.launch``."""
        engine = inputs.settings.engine
        grid = engine.grids[inputs.launch]
        media = media_along_range(
            inputs.env, grid, float(inputs.receiver.ranges.max()) or 1.0,
            inputs.prepared)
        self._log(f"{grid.frequency:g} Hz: {grid.n_basis} sine functions to "
                  f"{grid.zmax:.4g} m, {grid.n_steps} range step(s) of "
                  f"{grid.dr:.4g} m, {len(media)} medium/media")
        deck = inputs.work_dir / f'{_BASE_NAME}.in'
        write_multimodal_pe_input(
            deck,
            frequency=grid.frequency,
            c0=engine.c0,
            source_depth=float(inputs.source.depths[0]),
            absorber_top=grid.absorber_top,
            absorber_width=grid.zmax - grid.absorber_top,
            absorber_strength=self.absorber_strength,
            n_basis=grid.n_basis,
            n_pade=self.n_pade,
            numerator_degree=numerator_degree(self.n_pade,
                                              self.damp_evanescent),
            xi_band=(engine.xi_min, engine.xi_max),
            receiver_depths=inputs.receiver.depths,
            receiver_ranges=inputs.receiver.ranges,
            media=media,
            beam_pattern=_beam_amplitudes(inputs.source.beam_pattern),
        )
        return deck

    def _launch(self, inputs: StageInputs, deck: Path) -> None:
        """Stage 4: run the solver on the deck and require its output."""
        env, threads = openmp_thread_env()
        # The solver runs one factorisation per thread: a threaded LAPACK
        # (OpenBLAS, Accelerate) under them would start a pool in each. Its
        # threads sleep while they wait: on a busy host, spinning ones hold
        # the processors the others need.
        for name, value in (('OPENBLAS_NUM_THREADS', '1'),
                            ('VECLIB_MAXIMUM_THREADS', '1'),
                            ('OMP_WAIT_POLICY', 'passive')):
            env.setdefault(name, value)
        self._log(f"Executing: {self._exe} (cwd={inputs.work_dir}, {threads})")
        output = f'{_BASE_NAME}.out'
        run_launch(self._launch_context(), Launch(
            argv=(str(self._exe),), cwd=inputs.work_dir, env=env,
            timeout=self.timeout, stale_outputs=(output,),
            stdout_label=_BASE_NAME,
            checks=(lambda result: require_output(
                self.model_name, [inputs.work_dir / output],
                what=f'an output field ({output})', process=result),)))

    def _read_output(self, inputs: StageInputs, deck: Path) -> np.ndarray:
        """Stage 4: the complex pressure of the launch on the receiver grid."""
        pressure = read_multimodal_pe_output(
            inputs.work_dir / f'{_BASE_NAME}.out').pressure
        expected = (inputs.receiver.depths.size, inputs.receiver.ranges.size)
        if pressure.shape != expected or not np.isfinite(pressure).all():
            raise ModelExecutionError(
                self.model_name, 0,
                stderr=f"the output holds a {pressure.shape} field, not a "
                       f"finite one on the {expected} receiver grid.")
        return pressure

    def _to_result(self, inputs: StageInputs, deck: Path, raw):
        """Stage 5: the :class:`Field` of the run, ``raw`` being the pressure
        of its launch or the list of them for a band: NaN inside the absorbing
        layer and at range 0, and for ``TIME_SERIES`` its synthesis with the
        request's pulse."""
        settings = inputs.settings
        receiver = inputs.receiver
        raw = raw if self._n_launches(settings) > 1 else [raw]
        broadband = settings.run_mode in BAND_MODES
        frequencies = np.array(settings.frequencies, dtype=float)
        coords = {'depth': np.array(receiver.depths, dtype=float),
                  'range': np.array(receiver.ranges, dtype=float)}
        if broadband:
            coords['frequency'] = frequencies
        layer_top = np.broadcast_to(
            [grid.absorber_top for grid in settings.engine.grids],
            (coords['range'].size, len(raw)))
        pressure = mask_absorbing_layer(
            self.model_name, np.stack(raw, axis=-1), coords['depth'],
            layer_top)
        field = Field(
            data=pressure if broadband else pressure[:, :, 0],
            coords=coords,
            **result_kwargs(
                self.model_name, self.model_source, inputs.source,
                phase_reference=PhaseReference.TRAVELLING_WAVE.value,
                backend=_BASE_NAME,
                frequencies=frequencies if broadband else frequencies[0]))
        field = mask_source_axis(self.model_name, field, inputs.source)
        # The launches of a band share the work directory, so the paths are
        # the last frequency's files.
        attach_output_paths(
            field, inputs.work_dir, _BASE_NAME,
            primary_files=(('in_file', '.in'), ('out_file', '.out')),
            cleanup=self.cleanup)
        if settings.run_mode == RunMode.TIME_SERIES:
            field = finish_broadband(self.model_name, field, settings)
        return field


def _solver_threads() -> int:
    """How many threads the solver will start."""
    setting = openmp_thread_env()[0].get('OMP_NUM_THREADS', '').split(',')[0]
    return int(setting) if setting.strip().isdigit() else os.cpu_count() or 1


def _beam_amplitudes(beam_pattern) -> Optional[np.ndarray]:
    """``Source.beam_pattern`` as the deck's rows of angle (degrees, positive
    downward) and linear amplitude; a path is read as an ``.sbp`` table."""
    if beam_pattern is None:
        return None
    if isinstance(beam_pattern, Path):
        beam_pattern = np.asarray(read_source_beam_pattern(beam_pattern))
    angles = np.asarray(beam_pattern, dtype=float)[:, 0]
    return np.column_stack([angles, element_directivity(beam_pattern, angles)])
