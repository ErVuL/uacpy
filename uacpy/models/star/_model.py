"""The :class:`STAR` engine class: its knobs, its declarations and the
protocol hooks that resolve, write, launch, read and assemble a run."""

import warnings
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Optional, Union

import numpy as np

from uacpy.core._host_memory import (
    available_memory_bytes, total_memory_bytes,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.engine_defaults import STAR_TOLERANCE
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ModelExecutionError,
    NumericsWarning, UnsupportedFeatureError, ValidityWarning,
)
from uacpy.core.results import Field, PhaseReference
from uacpy.core.run_settings import OutputSpec, RunMode
from uacpy.io.star_reader import read_star_output
from uacpy.io.star_writer import ROW_FLUID, write_star_input
from uacpy.models._band import BAND_MODES
from uacpy.models._extract import (
    attach_output_paths, finish_broadband, mask_source_axis, result_kwargs,
)
from uacpy.models._knobs import positive_finite
from uacpy.models._launch import (
    BinarySearch, Launch, openmp_thread_env, require_output, run_launch,
)
from uacpy.models._notices import give_notice
from uacpy.models._spec import EngineTraits, ModelSpec
from uacpy.models._window import propagation_floor
from uacpy.models.base import (
    DEFAULT_RUN_TIMEOUT, PropagationModel, StageInputs, _host_options,
)
from uacpy.models.ram._domain import water_alpha_band
from uacpy.models.star._beam import axial_sources
from uacpy.models.star._mesh import (
    ORDER, SLAB_LENGTHS, build_mesh, is_geoacoustic, slowest_phase_speed,
)
from uacpy.models.star._settings import StarGrid, StarSettings

# File root of the deck and of the output the binary writes next to it.
_BASE_NAME = 'star'

# File root of the deck of the second mesh.
_SECOND_NAME = 'star_second'

# What lies behind the source.
_BEHIND_SOURCE = ('open', 'axis')

# Range (wavelengths) one element per wavelength carries with a phase error
# that does not show in the level. The error of elements of order 8 grows as the
# range times the 16th power of their size (Ainsworth, SIAM J. Numer. Anal. 42,
# 553-575, 2004).
_RANGE_AT_ONE_ELEMENT = 3000.0

# Share of the free memory the solver may fill; where that cannot be read, share
# of the memory installed, and bytes where neither can.
_MEMORY_SHARE = 0.75
_INSTALLED_SHARE = 0.25
_MEMORY_UNREADABLE = 2e9

# Amplitude error of a beam pattern past which the run says so.
_BEAM_ERROR = 0.1


class STAR(PropagationModel):
    """Two-way wave equation in fluids and solids that change with range.

    Experimental: its results and its interface may still change.

    ``run`` returns a :class:`~uacpy.Field` of complex pressure in Pa re 1 m
    (``COHERENT_TL``, ``BROADBAND``) or received pressure in Pa
    (``TIME_SERIES``), one launch per frequency. In a solid the pressure is
    minus the mean stress. The domain ends at the last receiver, or at 19
    wavelengths in water where that is farther: what lies beyond sends no echo
    back. A large mesh is solved on a CUDA device where
    there is one and the solver was built for it: the field's ``backend`` is
    then ``'star-cuda'`` instead of ``'star'``.

    Parameters
    ----------
    executable : str or Path, optional
        ``star``, made absolute at construction. Default is None: the one in
        ``uacpy/bin``.
    ice_thickness : float, optional
        Thickness of the cover where ``env.surface`` is a half-space, m,
        positive; air lies above it. Default is None: no cover.
    elements_per_wavelength : float, optional
        Elements per shortest local wavelength, positive. Default is None: 1,
        more past 3000 wavelengths of range.
    c_low : float, optional
        Slowest horizontal phase speed resolved, m/s, positive. Default is
        None: that of the fluids and of the interface waves the source excites.
    behind_source : {'open', 'axis'}, optional
        Where an echo that has come back to the source goes: ``'open'``, on
        behind it and out of the domain, as from features on one side;
        ``'axis'``, through the axis and out again, as from features that ring
        the source, and always from those within two wavelengths of it.
        Default is ``'open'``.
    tolerance : float, optional
        Relative residual of the wave equation the solver stops at, positive.
        Default is 1e-5.
    use_tmpfs : bool, optional
        Work in a RAM-backed directory; refused beside ``work_dir``. Default is
        False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'`` (logs each launch's mesh), or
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
        Collapse method per feature STAR does not read (interface roughness),
        over the package defaults. Default is None.

    Raises
    ------
    ConfigurationError
        A knob out of range: ``value.not_a_number``, ``knob.not_finite``,
        ``knob.not_positive``, ``choice.unknown``; at run, ``ice.no_thickness`` and
        ``ice.reaches_the_seafloor``.
    UnsupportedFeatureError
        At run: ``feature.unsupported``, a tabulated boundary, half-spaces of
        several kinds along the track, or a source in a solid.
    ExecutableNotFoundError
        ``executable.not_found``: the binary missing or not executable.
    ModelExecutionError
        The binary fails, does not converge, exceeds ``timeout`` or returns a
        field that is not the run's.

    Warns
    -----
    FallbackWarning
        A feature collapsed, an ``ice_thickness`` no cover uses, or a layer
        left out on a wall, where it is under 0.005 wavelength across.
    ValidityWarning
        A ``c_low`` above the slowest speed at the source and a receiver.
    NumericsWarning
        A beam pattern the source cannot form at its depth; a range solved in
        several sections, whose later ones send no echo back.

    See Also
    --------
    uacpy.PropagationModel.run : The run protocol and the refusals every engine shares.
    RAM : The parabolic equation, one way.
    OAST : Wavenumber integration, range independent, for elastic layers.
    Kraken : Normal modes.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> env = uacpy.Environment(
    ...     bathymetry=[(0.0, 100.0), (2000.0, 60.0)], ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(
    ...         sound_speed=3000.0, density=2.2, attenuation=0.1,
    ...         shear_speed=1700.0, shear_attenuation=0.2))
    >>> source = uacpy.Source(depths=30.0, frequencies=50.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(5, 55, 10),
    ...                           ranges=np.linspace(100, 2000, 20))
    >>> model = uacpy.STAR()
    >>> model.run_settings(env, source, receiver).engine.grids[0].n_slabs
    85
    >>> model.run(env, source, receiver).dB.shape
    (10, 20)
    """

    # Declarative metadata (see PropagationModel / ModelSpec). The elements
    # follow every interface, and each slab holds its own media, fluid or solid.
    spec = ModelSpec(
        modes=(RunMode.COHERENT_TL, RunMode.BROADBAND, RunMode.TIME_SERIES),
        supports={
            'altimetry',
            'range_dependent_bathymetry',
            'range_dependent_ssp',
            'range_dependent_bottom',
            'layered_bottom',
            'elastic_media',
            'source_beam_pattern',
        },
        traits=EngineTraits(
            consumes_run_t_start=True,
            # The mesh starts at the sea surface whatever the profile's first
            # depth.
            surface_at_first_ssp_depth=False,
            # ``env.absorption`` goes to the deck in the water's profile.
            consumes_volume_absorption=True,
            # The mesh holds every sediment layer.
            receivers_reach_sediment=True,
        ),
    )

    provenance_id = 'star'

    _BINARIES = MappingProxyType({
        'star': BinarySearch(('star',), ('star',)),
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
        """``c_low`` and ``elements_per_wavelength`` over the frequencies
        solved."""
        return {name: [getattr(grid, name) for grid in engine.grids]
                for name in ('c_low', 'elements_per_wavelength')}

    def __init__(
        self,
        *,
        executable: Optional[Path] = None,
        ice_thickness: Optional[float] = None,
        elements_per_wavelength: Optional[float] = None,
        c_low: Optional[float] = None,
        behind_source: str = 'open',
        tolerance: float = STAR_TOLERANCE,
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

        self.ice_thickness = ice_thickness
        self.elements_per_wavelength = elements_per_wavelength
        self.c_low = c_low
        self.behind_source = behind_source
        self.tolerance = tolerance
        self._check_knobs()

        self._exe = self._resolve_executable(
            executable, lambda: self._find_binary('star'),
        )

    def _check_knobs(self) -> None:
        """Refuse a knob no run could use: a non-positive or non-finite
        thickness, count, speed or tolerance, and an unknown
        ``behind_source``."""
        for name in ('ice_thickness', 'elements_per_wavelength', 'c_low'):
            positive_finite(name, getattr(self, name), optional=True)
        positive_finite('tolerance', self.tolerance)
        if self.behind_source not in _BEHIND_SOURCE:
            raise ConfigurationError(
                f"behind_source must be one of {list(_BEHIND_SOURCE)}; got "
                f"{self.behind_source!r}.",
                code='choice.unknown', parameter='behind_source')

    # ── stage 2: what the solver has no form for ─────────────────────────

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2: refuse a boundary given as a reflection table, kinds of
        half-space the mesh cannot close together, and an ice cover with no
        thickness or one that reaches the seafloor."""
        covers = {_kind(node) for node in env.surface.nodes}
        floors = {_kind(column.halfspace) for column in env.bottom.columns}
        for where, kinds in (('sea surface', covers), ('bottom', floors)):
            if None in kinds:
                raise UnsupportedFeatureError(
                    self.model_name,
                    f"a {where} given as a reflection table: the solver takes "
                    f"the media themselves",
                    alternatives=['Bellhop', 'Kraken', 'Scooter'])
        if len(floors) > 1 or ('rigid' in covers and len(covers) > 1):
            raise UnsupportedFeatureError(
                self.model_name,
                "half-spaces of several kinds along the track: every range "
                "must end on a vacuum, on a rigid floor or on a half-space, "
                "and a rigid sea surface must be rigid everywhere",
                alternatives=['a stiff half-space in place of the rigid one'],
                alternatives_label='boundaries')
        if 'half-space' not in covers:
            return
        if self.ice_thickness is None:
            raise ConfigurationError(
                f"{self.model_name}: the sea surface is a half-space, which "
                f"this engine reads as a cover of finite thickness.",
                remediation="Pass STAR(ice_thickness=...), in m.",
                code='ice.no_thickness', parameter='ice_thickness')
        shallowest = float(np.min(env.bathymetry.depths))
        if self.ice_thickness >= shallowest:
            raise ConfigurationError(
                f"{self.model_name}: ice_thickness={self.ice_thickness:g} m "
                f"reaches the seafloor, {shallowest:g} m deep at its "
                f"shallowest.",
                code='ice.reaches_the_seafloor', parameter='ice_thickness')

    # ── stage 3: the settings of the run ─────────────────────────────────

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None) -> StarSettings:
        """Stage 3: one mesh per frequency."""
        notices = []
        if self.ice_thickness is not None and not any(
                is_geoacoustic(node) for node in env.surface.nodes):
            give_notice(
                notices,
                f"{self.model_name}: ice_thickness is not used: no part of "
                f"the sea surface is a half-space.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        floor = self.c_low and propagation_floor(
            env, source.depths, receiver.depths, receiver.ranges)
        if floor and self.c_low > floor.speed:
            give_notice(
                notices,
                f"{self.model_name}: c_low = {self.c_low:.1f} m/s sets slabs "
                f"too long for the waves with a horizontal phase speed "
                f"between {floor.speed:.1f} and {self.c_low:.1f} m/s, which "
                f"propagate at both the source and a receiver. Lower c_low to "
                f"{floor.speed:.1f} m/s or below, or leave it unset.",
                ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
        grids, films = [], set()
        depth = float(source.depths[0])
        for f in np.atleast_1d(settings.frequencies):
            mesh, c_low, density = self._mesh(env, source, receiver, float(f))
            films.update(mesh.films)
            row = int(np.searchsorted(mesh.depths[0], depth, side='right')) - 1
            if not (0 <= row < mesh.kinds.shape[1]
                    and mesh.kinds[0, row] == ROW_FLUID):
                raise UnsupportedFeatureError(
                    self.model_name,
                    f"a source at {depth:g} m, outside the fluid media at "
                    f"range 0", alternatives=['OASP'], parameter='source')
            grids.append(StarGrid(
                frequency=float(f), c_low=c_low,
                elements_per_wavelength=density, n_slabs=mesh.kinds.shape[0],
                n_rows=mesh.kinds.shape[1], absorber_top=mesh.absorber_top))
        if films:
            give_notice(
                notices,
                f"{self.model_name}: a sediment layer of "
                f"{', '.join(f'{h:g}' for h in sorted(films))} m is left out "
                f"on the steep walls of the seafloor, where it is a film too "
                f"thin to act on the sound: a layer keeps its thickness in "
                f"depth, not across the wall.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        if source.beam_pattern is not None:
            worst = max(self._sources(env, source, float(f))[2]
                        for f in np.atleast_1d(settings.frequencies))
            if worst > _BEAM_ERROR:
                give_notice(
                    notices,
                    f"{self.model_name}: the beam pattern is formed to an "
                    f"amplitude error of {worst:.2g} within 80 degrees of the "
                    f"horizontal: the point sources that form it need two "
                    f"wavelengths of water on each side of the source.",
                    NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return StarSettings(grids=tuple(grids), notices=tuple(notices))

    def _mesh(self, env, source, receiver, frequency, alpha_band=None,
              slab_length=SLAB_LENGTHS[0]):
        """The mesh of one frequency, with its slowest phase speed and its
        elements per wavelength."""
        c_low = self.c_low or slowest_phase_speed(
            env, float(source.depths[0]), frequency, self.ice_thickness)
        max_range = float(np.max(receiver.ranges))
        density = self.elements_per_wavelength or max(
            1.0, (max_range * frequency / DEFAULT_SOUND_SPEED
                  / _RANGE_AT_ONE_ELEMENT) ** (1.0 / (2 * ORDER)))
        mesh = build_mesh(
            env, frequency, float(c_low), max_range,
            float(np.max(receiver.depths)), ice_thickness=self.ice_thickness,
            elements_per_wavelength=float(density), alpha_band=alpha_band,
            slab_length=slab_length)
        return mesh, float(c_low), float(density)

    def _sources(self, env, source, frequency):
        """The point sources of the run: their depths and amplitudes, and the
        amplitude error of the pattern they form."""
        depth = float(source.depths[0])
        wavelength = float(env.ssp.sound_speed_at(
            [depth], range=0.0)[0]) / frequency
        cover = self.ice_thickness if is_geoacoustic(
            env.surface.nodes[0]) else 0.0
        top = cover - (0.0 if env.altimetry is None
                       else float(env.altimetry.eval(range=0.0)))
        room = min(depth - top, float(env.bathymetry.eval(range=0.0)) - depth)
        return axial_sources(source.beam_pattern, depth, wavelength,
                             max(room, 0.0))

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
        """Stage 4: the deck of launch ``inputs.launch``, and beside it that
        of the mesh the solver turns to where its iterations stall."""
        grid = inputs.settings.engine.grids[inputs.launch]
        self._log(f"{grid.frequency:g} Hz: {grid.n_slabs} slabs of "
                  f"{grid.n_rows} elements")
        depths, amplitudes, _ = self._sources(inputs.env, inputs.source,
                                              grid.frequency)
        free = available_memory_bytes()
        memory = (_MEMORY_SHARE * free if free is not None
                  else _INSTALLED_SHARE * (total_memory_bytes() or 0)
                  or _MEMORY_UNREADABLE)
        decks = [inputs.work_dir / f'{name}.in'
                 for name in (_BASE_NAME, _SECOND_NAME)]
        for deck, slab_length in zip(decks, SLAB_LENGTHS):
            mesh, _, _ = self._mesh(inputs.env, inputs.source, inputs.receiver,
                                    grid.frequency, inputs.prepared,
                                    slab_length)
            write_star_input(
                deck, frequency=grid.frequency, order=ORDER,
                ranges=mesh.ranges, depths=mesh.depths, kinds=mesh.kinds,
                materials=mesh.materials, media=mesh.media,
                n_absorber=mesh.n_absorber, floor=mesh.floor,
                near_slabs=mesh.near_slabs, source_depths=depths,
                source_weights=amplitudes,
                open_slabs=(mesh.open_slabs if self.behind_source == 'open'
                            else 0),
                receiver_depths=inputs.receiver.depths,
                receiver_ranges=inputs.receiver.ranges,
                tolerance=self.tolerance,
                memory_gb=memory / 1e9)
        return decks[0]

    def _launch(self, inputs: StageInputs, deck: Path) -> None:
        """Stage 4: run the solver on the deck and require its output."""
        env, threads = openmp_thread_env()
        # Its parallel loops are short: threads that spin between them take the
        # processors from each other as soon as the machine is shared.
        env.setdefault('OMP_WAIT_POLICY', 'passive')
        self._log(f"Executing: {self._exe} (cwd={inputs.work_dir}, {threads})")
        output = f'{_BASE_NAME}.out'
        run_launch(self._launch_context(), Launch(
            argv=(str(self._exe),), cwd=inputs.work_dir, env=env,
            timeout=self.timeout, stale_outputs=(output,),
            stdout_label=_BASE_NAME,
            checks=(lambda result: require_output(
                self.model_name, [inputs.work_dir / output],
                what=f'an output field ({output})', process=result),)))

    def _read_output(self, inputs: StageInputs, deck: Path):
        """Stage 4: the ``star.out`` of the launch, on the receiver grid."""
        out = read_star_output(inputs.work_dir / f'{_BASE_NAME}.out')
        expected = (inputs.receiver.depths.size, inputs.receiver.ranges.size)
        if out.pressure.shape != expected:
            raise ModelExecutionError(
                self.model_name, 0,
                stderr=f"the output holds a {out.pressure.shape} field, not "
                       f"one on the {expected} receiver grid.")
        return out

    def _to_result(self, inputs: StageInputs, deck: Path, raw):
        """Stage 5: the :class:`Field` of the run, ``raw`` being the output of
        its launch or the list of them for a band: NaN outside the media and
        at range 0, and for ``TIME_SERIES`` its synthesis with the request's
        pulse."""
        settings = inputs.settings
        raw = raw if self._n_launches(settings) > 1 else [raw]
        sections = max(out.n_sections for out in raw)
        if sections > 1:
            warnings.warn(
                f"{self.model_name}: the range was solved in {sections} "
                f"sections to fit in memory: the field holds the echoes of "
                f"each section, not those a later one sends back to an "
                f"earlier one.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
        broadband = settings.run_mode in BAND_MODES
        frequencies = np.array(settings.frequencies, dtype=float)
        coords = {'depth': np.array(inputs.receiver.depths, dtype=float),
                  'range': np.array(inputs.receiver.ranges, dtype=float)}
        if broadband:
            coords['frequency'] = frequencies
        pressure = np.stack([out.pressure for out in raw], axis=-1)
        field = Field(
            data=pressure if broadband else pressure[:, :, 0],
            coords=coords,
            **result_kwargs(
                self.model_name, self.model_source, inputs.source,
                phase_reference=PhaseReference.TRAVELLING_WAVE.value,
                backend=(_BASE_NAME if not any(out.on_device for out in raw)
                         else f'{_BASE_NAME}-cuda'),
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


def _kind(props) -> Optional[str]:
    """``'vacuum'``, ``'rigid'`` or ``'half-space'``; None for a table."""
    if is_geoacoustic(props):
        return 'half-space'
    kind = str(props.acoustic_type)
    return kind if kind in ('vacuum', 'rigid') else None
