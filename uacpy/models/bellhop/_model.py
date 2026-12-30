"""The :class:`Bellhop` engine class: its knobs, its declarations and the
protocol hooks that validate, resolve, write, launch and read one Bellhop
deck (and, for a seabed routed through BOUNCE, the BOUNCE launch before
it)."""

import copy
import dataclasses
import warnings
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Optional, Union

import numpy as np

from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.environment import Bottom, BoundaryProperties, Environment
from uacpy.core.exceptions import (
    ConfigurationError, ExecutableNotFoundError, FallbackWarning,
    ModelExecutionError, NumericsWarning, UnsupportedFeatureError,
    ValidityWarning,
)
from uacpy.core.receiver import Receiver
from uacpy.core.results import PhaseReference, Result
from uacpy.core.run_settings import Notice, OutputSpec, RunMode
from uacpy.core.source import Source
from uacpy.io.bellhop_writer import (
    CERVENY_BEAM_TYPES, CERVENY_DEFAULTS, altimetry_file_needed,
    bathymetry_file_needed, write_bellhop_env_file,
)
from uacpy.io import oalib_writer
from uacpy.io.oalib_writer import (
    reject_biological_edges_under_neighbour_interp,
)
from uacpy.models._spec import EngineTraits, ModelSpec
from uacpy.models._stacking import _slabs_of
from uacpy.models.base import (
    DEFAULT_RUN_TIMEOUT, PropagationModel, StageInputs, _host_options,
)
from uacpy.models._projection import layered_bottom_notice
from uacpy.models.provenance import model_provenance
from uacpy.models._launch import AT_RECEIVER_MOVED_NOTE, run_prt_binary
from uacpy.models.bellhop._backend import (
    BELLHOP_BINARIES, _BELLHOP_OUTPUT_SUFFIXES, _bellhop_variant,
    arrivals_memory_bytes,
    build_command, find_bellhop_executable, has_no_device_signature,
    record_cuda_without_a_device, warn_on_engine_stdout_warnings,
)
from uacpy.models.bellhop._bounce_route import (
    _BounceKnobs, bounce_inputs, bounce_producer, bounce_route,
    bounce_route_notices, is_bounce_launch, prepare_bounce_launch,
    read_bounce_output, resolve_bounce_settings, tabulated_seabed,
)
from uacpy.models.bellhop._checks import (
    check_beam_pattern_spans_the_fan, check_beam_type_supports_receiver_grid,
    check_beam_type_supports_run_mode, check_component, check_knobs,
    reject_precalc_boundary, ray_box_notice,
    reject_source_on_the_top_boundary, reject_source_outside_the_medium,
    reject_unequal_paired_grid,
    warn_on_ignored_cerveny_knobs,
)
from uacpy.models._extract import add_run_note
from uacpy.models.bellhop._output import (
    assemble, chosen_beam_count, read_bellhop_output,
)
from uacpy.models._band import BAND_MODES
from uacpy.models._budget import work_dir_is_memory_backed
from uacpy.models.bellhop._plan import (
    band_origin, beam_type_run_mode_notice, carrier_source, deck_receiver, gaussian_beam_band_notice,
    geometry_notices, launch_source,
    line_source_sgb_notice, pad_receiver_ranges, pulse_samples,
    resolve_cerveny_knobs, resolve_fc, resolve_interp_ssp, resolve_ray_box,
    resolve_ray_step, ray_step_origin, ray_storage_remedy,
)
from uacpy.models.bellhop._settings import BellhopSettings
from uacpy.models.bellhop._synthesis import arrivals_run_settings, synthesise
from uacpy.models.bellhop._tables import (
    _RUN_MODE_TO_INFLUENCE_LETTER, grid_is_paired,
)
from uacpy.models._notices import message_notice
from uacpy.core.engine_defaults import BELLHOP_BEAM_SHIFT, BELLHOP_BEAM_TYPE, BELLHOP_GRID_TYPE, BELLHOP_INTERP_ALTIMETRY, BELLHOP_INTERP_BATHYMETRY, BELLHOP_LAUNCH_ANGLES_DEG, BELLHOP_N_BEAMS
from uacpy.models._knobs import boolean_knob, positive_finite

#: File root of every Bellhop deck and output.
_BASE_NAME = 'model'


def _resolved(value, default):
    """A knob as a run reads it: ``value``, or ``default`` when unset."""
    return default if value is None else value


class Bellhop(PropagationModel):
    """Ray and beam model: BELLHOP traces a fan of rays and sums beams along them.

    ``run`` returns a :class:`~uacpy.Field` of pressure in Pa re 1 m (loss in dB
    on ``INCOHERENT_TL`` and ``SEMICOHERENT_TL``), :class:`~uacpy.Rays` or
    :class:`~uacpy.Arrivals`.

    Parameters
    ----------
    executable : str or Path, optional
        Bellhop binary, made absolute at construction. Default is None: the one
        ``backend`` selects in ``uacpy/bin``.
    backend : {'fortran', 'cxx', 'cuda'}, optional
        Build to run; one not installed raises. Default is None: the first
        installed of cuda, cxx, fortran.
    dimension : {'2D', '3D'}, optional
        Propagation geometry; ``'3D'`` is refused. Default is ``'2D'``.
    beam_type : {'hat', 'hat_raycentered', 'gaussian', 'simple_gaussian', 'cerveny', 'cerveny_raycentered'}, optional
        Geometric hat beams (Cartesian or ray-centred), geometric Gaussian,
        simple Gaussian, or Cerveny Gaussian (Cartesian or ray-centred).
        Default is ``'hat'``.
    n_beams : int, optional
        Beams in the fan, at least 0; 0 lets BELLHOP choose. Default is 0.
    single_beam : int, optional
        Sum only this beam of the fan, 1 the lowest angle. Default is None:
        every beam.
    launch_angles_deg : tuple of float, optional
        Launch fan ``(min, max)``, degrees, ``min < max``. Default is
        ``(-80, 80)``.
    ray_step : float, optional
        Ray step, m, at least 0; 0 lets BELLHOP choose. Default is None:
        ``env.depth / 50``, or ``2 r_box / MaxN`` when coarser.
    z_box : float, optional
        Depth past which a ray is dropped, m. Default is None:
        1.2 x ``env.depth``.
    r_box : float, optional
        Range past which a ray is dropped, m. Default is None: 1.2 x
        the farthest receiver range, 10 km at range 0.
    fc : float, optional
        Frequency a ``BROADBAND`` / ``TIME_SERIES`` band is traced at, Hz,
        positive. Default is None: the band's centre, or the one frequency.
    grid_type : {'rectilinear', 'irregular'}, optional
        Receivers rectilinear, or paired depth by range after BELLHOP sorts each
        list. Default is ``'rectilinear'``.
    interp_ssp : {'linear', 'n2linear', 'pchip', 'spline', 'quad'}, optional
        Sound-speed interpolation. Default is None: ``'quad'`` over a
        range-dependent profile, ``'linear'`` otherwise.
    interp_bathymetry : {'linear', 'curvilinear'}, optional
        ``.bty`` interpolation, written for a range-dependent seafloor or
        bottom. Default is None: ``'linear'``.
    interp_altimetry : {'linear', 'curvilinear'}, optional
        ``.ati`` interpolation, written for an ``env.altimetry``. Default is
        None: ``'linear'``.
    beam_width_type : {'F', 'M', 'W'}, optional
        Cerveny beam width: space-filling, minimum at ``r_loop``, or WKB.
        Default is None: ``'F'``.
    beam_curvature : {'D', 'S', 'Z'}, optional
        Cerveny curvature at a boundary: doubling, standard or zeroing. Default
        is None: ``'S'``.
    eps_multiplier : float, optional
        Cerveny beam-width epsilon multiplier. Default is None: 1.0.
    r_loop : float, optional
        Range at which an ``'M'`` beam is narrowest, m. Default is None: 1000.0.
    n_image : int, optional
        Cerveny image count, at least 0. Default is None: 1.
    ib_win : int, optional
        Cerveny beam-windowing parameter, at least 0. Default is None: 5.
    component : {'pressure', 'vertical', 'horizontal'}, optional
        Cerveny ray-centred component; only ``'pressure'`` returns a field.
        Default is ``'pressure'``.
    beam_shift : bool, optional
        Displace the beam on reflection from a half-space boundary; a
        reflection table never displaces it. Default is False.
    auto_bounce : bool, optional
        Route a layered bottom through BOUNCE to a reflection table, kept as
        ``result.components['bounce']``. Default is None: True.
    use_tmpfs : bool, optional
        Work in a RAM-backed directory; refused beside ``work_dir``. Default is
        False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'``, or ``'debug'``. Default is False:
        warnings and errors only.
    work_dir : str or Path, optional
        Directory for the run's files. Default is None: a temporary one per run.
    cleanup : bool, optional
        Delete the run's files when it returns. Default is None: only a
        directory uacpy created.
    timeout : float or None, optional
        Wall-clock limit per launch, s; None for none. Default is 600.0.
    collapse : dict, optional
        Collapse method per feature Bellhop does not read. Default is None.

    Raises
    ------
    ConfigurationError
        A knob out of range: ``value.not_a_number``, ``knob.not_finite``,
        ``knob.not_positive``, ``knob.not_a_whole_count``, ``knob.not_boolean``;
        ``choice.unknown``: an ``interp_ssp``, ``beam_type``, ``grid_type``
        or ``component`` outside its set, and ``interp_ssp='analytic'``, the
        Munk curve hard-coded in ``misc/munk.f90``.
        Without a code: an unknown ``backend``, a fan not ascending, a ray box
        not positive, ``single_beam`` past ``n_beams``; at run, a Cerveny beam on
        ``INCOHERENT_TL`` / ``SEMICOHERENT_TL``, a mode or receiver grid the beam
        type cannot run, unequal paired lists, a source on or outside a boundary
        at range 0, a beam pattern narrower than the fan.
    UnsupportedFeatureError
        ``feature.unsupported``: ``dimension='3D'``, ``component``
        ``'vertical'`` or ``'horizontal'`` on ``'cerveny_raycentered'``, a
        ``'precalc'`` surface or bottom.
    ExecutableNotFoundError
        ``executable.not_found``: a binary, or the ``backend`` asked for,
        missing.
    ModelExecutionError
        A binary fails or exceeds ``timeout``.

    Warns
    -----
    FallbackWarning
        A feature collapsed; a layered bottom routed through BOUNCE, or
        flattened; a knob the run does not read; no CUDA device, so the next
        build runs; depth-varying absorption on a range-dependent SSP, read at
        range 0; an SSP short of the receivers.
    ValidityWarning
        A ray box short of the seafloor or a receiver; a first range at 0;
        ``'simple_gaussian'`` eigenrays, or a Fortran line source on
        ``'simple_gaussian'``; a ``'gaussian'`` band past half ``fc``.
    NumericsWarning
        A receiver outside the fan; a large eigenray file; an unfilled first
        range; a band on one BOUNCE table or with absorption off its law; a
        folding default grid; a full arrivals cell.
    IOWarning
        Diagnostics bellhopcxx or bellhopcuda print.

    See Also
    --------
    uacpy.PropagationModel.run : The run protocol and the refusals every engine shares.
    Bounce : The reflection table of a layered seabed.
    Kraken : Normal modes, at low frequency.

    Notes
    -----
    ``single_beam`` keeps the width the beam has in the full fan, which
    ``n_beams=1`` does not. The ``v_z`` of a Bellhop field is unreliable:
    take it from Kraken, Scooter or OASP.

    Examples
    --------
    >>> import uacpy
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
    ...                                     attenuation=0.5))
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[25.0, 75.0], ranges=[1000.0, 5000.0])
    >>> bellhop = uacpy.Bellhop()
    >>> bellhop.run_settings(env, source, receiver).engine.r_box
    6000.0
    >>> bellhop.run(env, source, receiver).dB.shape
    (2, 2)
    """

    # Declarative metadata (see PropagationModel / ModelSpec). Bellhop is the
    # ray engine: honours altimetry, range-dependent bathymetry/bottom,
    # elastic media and a native multi-source-depth grid. No collapse
    # override — uses the base DEFAULT_COLLAPSE unchanged. ``layered_bottom``
    # is False (ray model takes a single half-space per column).
    # ``range_dependent_ssp`` is *instance-dependent* (honoured only on the
    # 'quad' interp), so it is set in __init__ below, not here.
    spec = ModelSpec(
        modes=(
            RunMode.COHERENT_TL, RunMode.INCOHERENT_TL, RunMode.SEMICOHERENT_TL,
            RunMode.RAYS, RunMode.EIGENRAYS, RunMode.ARRIVALS,
            RunMode.BROADBAND, RunMode.TIME_SERIES,
        ),
        supports={
            'altimetry',
            'range_dependent_bathymetry',
            'range_dependent_bottom',
            'elastic_media',
            'source_beam_pattern',
        },
        source_types=frozenset({'point', 'line'}),
        traits=EngineTraits(
            consumes_run_t_start=True,
            # TopOpt position 4 carries env.absorption to the engine.
            consumes_volume_absorption=True,
            # The note on ReadSzRz's moved-receiver .prt line.
            prt_line_notes=(AT_RECEIVER_MOVED_NOTE,),
            # One deck carries every source depth in these modes and the
            # readers split the output by source depth (the .shd onto a
            # Field's source_depth axis, the .ray / .arr into a
            # ResultStack), so the base's per-depth loop stands aside.
            # EIGENRAYS (the .ray file cannot be split) and BROADBAND /
            # TIME_SERIES loop through the base.
            native_multi_depth_modes=frozenset({
                RunMode.COHERENT_TL, RunMode.INCOHERENT_TL,
                RunMode.SEMICOHERENT_TL, RunMode.RAYS, RunMode.ARRIVALS,
            }),
            # Stacked by the base's per-depth loop rather than by one deck:
            # the ``.ray`` file carries no per-source boundary to split on.
            python_stacked_modes=frozenset({RunMode.EIGENRAYS}),
            # TIME_SERIES synthesises p(t) by delay-and-sum from one arrivals
            # run, so the grid derived from the pulse only labels the result:
            # it is refused when the pulse has no usable band and never
            # announced.
            announced_band_modes=frozenset({RunMode.BROADBAND}),
            time_series_ignores_frequencies=(
                'synthesises p(t) by delay-and-sum from a single arrivals '
                'run at fc'),
        ),
    )
    provenance_id = 'acoustics_toolbox'

    # The TL modes return what influence.f90 writes into the .shd: complex
    # pressure for 'C', the incoherent / semicoherent magnitude sum stored as
    # real dB TL for 'I' / 'S' (as Kraken stores its INCOHERENT_TL). The
    # BROADBAND and TIME_SERIES syntheses are built from the arrivals run.
    outputs = MappingProxyType({
        RunMode.COHERENT_TL: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value,
            coherent=True),
        RunMode.INCOHERENT_TL: OutputSpec(
            'Field', kind='pressure', unit='dB', coherent=False),
        RunMode.SEMICOHERENT_TL: OutputSpec(
            'Field', kind='pressure', unit='dB', coherent=False),
        RunMode.RAYS: OutputSpec('Rays'),
        RunMode.EIGENRAYS: OutputSpec('Rays'),
        RunMode.ARRIVALS: OutputSpec('Arrivals'),
        RunMode.BROADBAND: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value,
            coherent=True),
        RunMode.TIME_SERIES: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TIME_DOMAIN_NATIVE.value),
    })

    _BINARIES = BELLHOP_BINARIES

    #: Catalogue entry per resolved engine. ``bellhopcxx`` and ``bellhopcuda``
    #: are one codebase under one copyright holder, so both credit one entry.
    _PROVENANCE_BY_BACKEND = {
        'fortran': 'acoustics_toolbox',
        'cxx': 'bellhopcxx',
        'cuda': 'bellhopcxx',
    }

    @property
    def model_source(self):
        """The catalogue entry of the build this instance resolved.

        ``'fortran'`` credits the Acoustics Toolbox, ``'cxx'`` and ``'cuda'`` the
        bellhopcxx port; None for a ``'custom'`` executable, which uacpy cannot name.
        """
        backend = getattr(self, '_resolved_backend', None)
        if backend == 'custom':
            return None
        return model_provenance(self._PROVENANCE_BY_BACKEND.get(
            backend, self.provenance_id))

    def select_backend(self, env=None, run_mode=None) -> str:
        """The Bellhop build that runs, resolved at construction; reads no file.

        Parameters
        ----------
        env : Environment, optional
            Accepted as ``Kraken.select_backend`` takes it; the build does not
            depend on it. Default is None.
        run_mode : RunMode, optional
            Accepted likewise; the build does not depend on it. Default is None.

        Returns
        -------
        str
            ``'fortran'``, ``'cxx'``, ``'cuda'``, or ``'custom'`` for an
            ``executable`` whose name says no build; it round-trips as ``backend``.
        """
        return self._resolved_backend

    @classmethod
    def _default_backend(cls) -> Optional[str]:
        """The build ``Bellhop()`` resolves: the first installed of CUDA,
        C++ and Fortran (:func:`find_bellhop_executable` with no backend),
        or ``None`` when none is installed."""
        try:
            return _bellhop_variant(find_bellhop_executable(
                None, model_name=cls.__name__))
        except ExecutableNotFoundError:
            return None

    def _repr_backend(self) -> Optional[str]:
        """The build this instance resolved (:meth:`select_backend`);
        ``None`` for a pinned ``executable=`` whose name says no build."""
        backend = getattr(self, '_resolved_backend', None)
        return backend if backend in BELLHOP_BINARIES else None

    def __init__(
        self,
        *,
        # Binary selection
        executable: Optional[Path] = None,
        backend: Optional[str] = None,
        dimension: str = '2D',
        # Ray fan and trace bounding box
        beam_type: str = BELLHOP_BEAM_TYPE,
        n_beams: int = BELLHOP_N_BEAMS,
        single_beam: Optional[int] = None,
        launch_angles_deg: tuple = BELLHOP_LAUNCH_ANGLES_DEG,
        ray_step: Optional[float] = None,
        z_box: Optional[float] = None,
        r_box: Optional[float] = None,
        # The frequency a band's rays are traced at
        fc: Optional[float] = None,
        # Receiver grid and environment interpolation
        grid_type: str = BELLHOP_GRID_TYPE,
        interp_ssp: Optional[str] = None,
        interp_bathymetry: Optional[str] = None,
        interp_altimetry: Optional[str] = None,
        # Cerveny beam shape (written only for the two Cerveny beam types)
        beam_width_type: Optional[str] = None,
        beam_curvature: Optional[str] = None,
        eps_multiplier: Optional[float] = None,
        r_loop: Optional[float] = None,
        n_image: Optional[int] = None,
        ib_win: Optional[int] = None,
        component: str = CERVENY_DEFAULTS['component'],
        beam_shift: bool = BELLHOP_BEAM_SHIFT,
        auto_bounce: Optional[bool] = None,
        # Standard plumbing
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

        # Run modes and capability flags come from the
        # class-level ``spec`` (applied by PropagationModel.__init__); the
        # range-dependent-SSP capability is read off ``interp_ssp``
        # (:attr:`_features`).
        self.beam_type = beam_type
        self.n_beams = n_beams
        self.single_beam = single_beam
        self.launch_angles_deg = launch_angles_deg
        self.ray_step = ray_step
        self.z_box = z_box
        self.r_box = r_box
        self.fc = fc
        self.grid_type = grid_type
        self.interp_ssp = interp_ssp
        self.interp_bathymetry = interp_bathymetry
        self.interp_altimetry = interp_altimetry
        self.beam_width_type = beam_width_type
        self.beam_curvature = beam_curvature
        self.eps_multiplier = eps_multiplier
        self.r_loop = r_loop
        self.n_image = n_image
        self.ib_win = ib_win
        self.component = component
        self.beam_shift = beam_shift
        self.auto_bounce = auto_bounce
        self.backend = backend
        self.dimension = dimension
        self._resolved_backend = "unknown"
        self._check_knobs()
        check_component(component=self.component, beam_type=self.beam_type)
        warn_on_ignored_cerveny_knobs(
            beam_type=self.beam_type, beam_width_type=self.beam_width_type,
            beam_curvature=self.beam_curvature,
            eps_multiplier=self.eps_multiplier, r_loop=self.r_loop,
            n_image=self.n_image, ib_win=self.ib_win)

        # A copy re-resolves the binary honoring ``backend=`` instead of
        # re-pinning the already-resolved path. A pinned path is read the
        # way an auto-picked one is — its basename says which engine it is,
        # and with it whether the .arr needs the pair-merge and whether the
        # CLI takes ``--<dim>``; a name matching no engine is 'custom'.
        self._exe = self._resolve_executable(
            executable, self._find_bellhop_executable,
        )
        if self.executable is not None:
            self._resolved_backend = _bellhop_variant(self._exe) or "custom"

        self._log(f"Using Bellhop {self._resolved_backend}: {self._exe}")

    def _validate_geometry(self, env, source, receiver, run_mode):
        """The shared geometry checks, then the refusal only Bellhop needs:
        :func:`~uacpy.models.bellhop._checks.reject_source_outside_the_medium`
        of a source on or outside a boundary at its own range. A source on
        or above the top boundary is refused first
        (:func:`~uacpy.models.bellhop._checks.reject_source_on_the_top_boundary`),
        so it gets no warning about the run it will not make."""
        reject_source_on_the_top_boundary(env, source)
        super()._validate_geometry(env, source, receiver, run_mode)
        reject_source_outside_the_medium(env, source)

    def _receiver_grid_is_paired(self, receiver) -> bool:
        """:func:`~uacpy.models.bellhop._tables.grid_is_paired` of this model's
        ``grid_type``."""
        return grid_is_paired(self.grid_type)

    def _find_bellhop_executable(self) -> Path:
        """:func:`~uacpy.models.bellhop._backend.find_bellhop_executable` for
        this model's ``backend`` and path search; :meth:`select_backend` is
        inferred
        from the name of the returned path."""
        path = find_bellhop_executable(self.backend,
                                       model_name=self.model_name)
        self._resolved_backend = _bellhop_variant(path) or 'fortran'
        return path

    # ── stage 1: the environment the engine runs on ────────────────────

    def _project_environment(self, env, *, request=None):
        """Stage 1: the environment Bellhop runs on.

        Without the BOUNCE route, the shared projection
        (:meth:`PropagationModel._project_environment`); a layered bottom
        with ``auto_bounce=False`` is flattened to a halfspace there, its one
        notice naming the knob that chose it. With the route, the water column and the surface
        are projected as Bellhop reads them and the seabed is kept as given:
        BOUNCE tabulates it (see
        :func:`~uacpy.models.bellhop._bounce_route.resolve_bounce_settings`)
        and the deck carries the table in its place."""
        if bounce_route(env, request, auto_bounce=self._auto_bounce) is None:
            projected, notices = self._environment_projection(env)
            if env.bottom.is_layered:
                # One notice for the one cause: the shared projection's
                # flattening notice is said with the knob that chose it.
                method = self._collapse['bottom_layers']
                kind = ('layered bottom (elastic)' if env.bottom.is_elastic
                        else 'layered bottom')
                notices = [
                    f"{self.model_name}: env.bottom is a {kind}; "
                    f"auto_bounce=False → flattened each column to a "
                    f"half-space (collapse['bottom_layers']={method!r}). The "
                    f"stack's interference structure is lost from the bottom "
                    f"reflection. Leave auto_bounce unset (True) or call "
                    f"run_with_bounce() to keep the layers via a BOUNCE "
                    f"table."
                    if message == layered_bottom_notice(self.model_name,
                                                        method)
                    else message for message in notices]
            for message in notices:
                warnings.warn(message, FallbackWarning,
                              skip_file_prefixes=USER_FRAME_SKIP)
            return projected
        stand_in = env.copy()
        stand_in.bottom = Bottom.from_halfspace(
            BoundaryProperties(acoustic_type='vacuum'))
        projected = super()._project_environment(stand_in, request=request)
        projected.bottom = copy.deepcopy(env.bottom)
        return projected

    # ── stage 2: the carriers this engine cannot run ───────────────────

    @property
    def _features(self) -> frozenset:
        """The spec's capabilities, ``range_dependent_ssp`` read off
        ``interp_ssp``. A range-dependent SSP is honoured natively only
        through the external 2-D ``.ssp`` file, which Bellhop reads on the
        ``'quad'`` interpolation; ``interp_ssp=None`` picks it for a
        range-dependent profile
        (:func:`~uacpy.io.oalib_writer.resolve_ssp_interp`). A pinned other
        scheme collapses the SSP to 1-D in ``_project_environment`` with the
        one warning per feature. Read off the knob at every use, so a
        reassigned ``interp_ssp`` is what the run honours."""
        declared = self._declared_features - {'range_dependent_ssp'}
        if self.interp_ssp is None or str(self.interp_ssp).lower() == 'quad':
            return declared | {'range_dependent_ssp'}
        return declared

    @_features.setter
    def _features(self, declared) -> None:
        """The set ``PropagationModel`` installs from the traits and the
        spec; the knob decides ``range_dependent_ssp`` (the getter)."""
        self._declared_features = frozenset(declared)

    @property
    def _auto_bounce(self) -> bool:
        """``auto_bounce`` as a run reads it: unset, a layered bottom is
        routed through BOUNCE, the manual's route ("elastic boundaries can
        be treated using BOUNCE to generate an equivalent reflection
        coefficient", ``doc/bellhop.htm``)."""
        return True if self.auto_bounce is None else bool(self.auto_bounce)

    def _check_knobs(self) -> None:
        """Refuse a knob no run could use
        (:func:`~uacpy.models.bellhop._checks.check_knobs`): also an unknown
        ``backend``, a ``dimension`` other than ``'2D'``, and a
        ``beam_shift`` / ``auto_bounce`` that is not a bool. Run at
        construction and again by every run, since the attributes can be
        reassigned in between: a ``backend`` reassigned on a model whose
        binary was found by the search resolves its binary again."""
        if self.backend is not None and self.backend not in BELLHOP_BINARIES:
            raise ConfigurationError(
                f"Bellhop(backend={self.backend!r}) is not a known backend. "
                f"Choose 'fortran', 'cxx', 'cuda', or None for automatic "
                f"selection (CUDA > C++ > Fortran)."
            )
        if self.dimension != '2D':
            raise UnsupportedFeatureError(
                'Bellhop',
                f"dimension={self.dimension!r} — the env writer produces "
                f"2D-format input files, so a '3D' (or any other) flag "
                f"would mis-drive the binary (silent 2D run on Fortran, "
                f"abort on cxx/cuda). The file layer a 3-D run needs is in "
                f"the package — uacpy.io.write_bty_3d / read_boundary_3d "
                f"(BELLHOP3D boundary grids), read_ssp_3d (hexahedral SSP) "
                f"and write_field3dflp / read_flp3d (FIELD3D decks)",
                alternatives=["'2D'"],
                alternatives_label='dimension values',
            )
        boolean_knob('Bellhop: beam_shift', self.beam_shift)
        boolean_knob('Bellhop: auto_bounce', self.auto_bounce, optional=True)
        positive_finite('Bellhop: fc (Hz)', self.fc, optional=True)
        if (getattr(self, '_exe', None) is not None
                and self.executable is None and self.backend is not None
                and self.backend != self._resolved_backend):
            self._exe = self._find_bellhop_executable()
        check_knobs(
            beam_type=self.beam_type, beam_width_type=self.beam_width_type,
            beam_curvature=self.beam_curvature, component=self.component,
            eps_multiplier=self.eps_multiplier, r_loop=self.r_loop,
            n_image=self.n_image, ib_win=self.ib_win,
            n_beams=self.n_beams, grid_type=self.grid_type,
            launch_angles_deg=self.launch_angles_deg,
            ray_step=self.ray_step, z_box=self.z_box, r_box=self.r_box,
            single_beam=self.single_beam, interp_ssp=self.interp_ssp)

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2, on the projected environment: a ``'precalc'`` boundary
        the deck would carry, a beam type whose
        influence routine cannot run the mode or index the receiver grid,
        an irregular grid of unequal depth and range lists, a source beam
        pattern narrower than the launch fan, an attenuation past the
        Acoustics-Toolbox ceiling (the deck writers' own refusal).
        Checked before the backend is chosen, so all three backends refuse
        alike: the ports implemented branches the Fortran lacks, which
        otherwise makes the answer depend on which binaries install.sh
        built."""
        reject_biological_edges_under_neighbour_interp(
            'Bellhop', env, self.interp_ssp)
        reject_precalc_boundary(env, include_bottom=bounce_route(
            env, request, auto_bounce=self._auto_bounce) is None)
        check_beam_type_supports_run_mode(run_mode, beam_type=self.beam_type)
        if run_mode != RunMode.RAYS:      # bellhop.f90:288 skips influence
            check_beam_type_supports_receiver_grid(
                receiver, beam_type=self.beam_type, grid_type=self.grid_type)
        reject_unequal_paired_grid(receiver, grid_type=self.grid_type)
        if source.beam_pattern is not None:
            check_beam_pattern_spans_the_fan(source.beam_pattern,
                                             launch_angles_deg=self.launch_angles_deg)
        oalib_writer._refuse_attenuation_past_at_ceiling(env, self.model_name)

    # ── stage 3: the settings of the deck ──────────────────────────────

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None) -> BellhopSettings:
        """Stage 3: every value the deck is written from, resolved once, the
        BOUNCE run of a routed seabed, and the notices of how the run
        will go; on BROADBAND where the band came from (the Source), on
        TIME_SERIES the pulse length the delay-and-sum convolves (read off
        the call, ``request``)."""
        mode = settings.run_mode
        kw = request.kwargs if request is not None else {}
        band = band_origin(mode, source)
        n_pulse = pulse_samples(mode, kw)
        run_type = _RUN_MODE_TO_INFLUENCE_LETTER[mode]
        fc, fc_origin = resolve_fc(source, mode, carrier=self.fc)
        z_box, z_box_origin, r_box, r_box_origin = resolve_ray_box(
            env, receiver, z_box=self.z_box, r_box=self.r_box)
        step = resolve_ray_step(env, ray_step=self.ray_step, r_box=r_box,
                                backend=self._resolved_backend)
        notices = geometry_notices(
            env, source, receiver, mode, launch_angles_deg=self.launch_angles_deg,
            grid_type=self.grid_type, beam_type=self.beam_type,
            n_beams=self.n_beams,
            model_name=self.model_name, ray_step=step,
            memory_backed=work_dir_is_memory_backed(self.scratch_policy()))
        for notice in (message_notice(ray_box_notice(env, receiver, mode,
                                                     z_box, r_box),
                                      ValidityWarning),
                       message_notice(beam_type_run_mode_notice(mode,
                                                             beam_type=self.beam_type),
                                   ValidityWarning),
                       message_notice(line_source_sgb_notice(
                                       source, mode, beam_type=self.beam_type,
                                       backend=self._resolved_backend, model_name=self.model_name),
                                   ValidityWarning),
                       message_notice(gaussian_beam_band_notice(
                                       mode, settings.frequencies, fc,
                                       beam_type=self.beam_type,
                                       model_name=self.model_name),
                                   ValidityWarning)):
            if notice is not None:
                notices.append(notice)
        bounce = bounce_origin = None
        knobs = _BounceKnobs()
        route = bounce_route(env, request, auto_bounce=self._auto_bounce)
        if route is not None:
            bounce_origin, knobs = route
            notices.extend(bounce_route_notices(
                env, mode, fc, bounce_origin, model_name=self.model_name))
            bounce, bounce_notices = resolve_bounce_settings(
                env, carrier_source(source, mode, fc), receiver,
                producer=self._bounce_producer(knobs),
                model_name=self.model_name)
            notices.extend(bounce_notices)
        interp_ssp = resolve_interp_ssp(
            env, interp_ssp=self.interp_ssp, log=self._log)
        interp_bathymetry, interp_altimetry, unused = (
            self._boundary_interpolation(env, request, route,
                                         given_env=given_env))
        notices.extend(unused)
        if (self.fc is not None and mode not in BAND_MODES
                and float(self.fc) != fc):
            # A single-frequency mode traces the source frequency; the knob
            # names the frequency a band is traced at.
            notices.append(Notice(
                "fc not used",
                f"{self.model_name}: fc={self.fc!r} is not used: a "
                f"{mode.name} run traces the source frequency, {fc:g} Hz.",
                FallbackWarning))
        cerveny = resolve_cerveny_knobs(
            beam_type=self.beam_type, beam_width_type=self.beam_width_type,
            beam_curvature=self.beam_curvature,
            eps_multiplier=self.eps_multiplier, r_loop=self.r_loop,
            n_image=self.n_image, ib_win=self.ib_win)
        deck_ranges, range_trim, pad_notice = pad_receiver_ranges(
            receiver, run_type, beam_type=self.beam_type,
            grid_type=self.grid_type, model_name=self.model_name,
            arrivals_result=mode == RunMode.ARRIVALS)
        if pad_notice is not None:
            notices.append(message_notice(pad_notice, NumericsWarning))
        return BellhopSettings(
            backend=str(self._resolved_backend),
            executable=(Path(self._exe).name
                        if self._resolved_backend == 'custom' else None),
            run_type=run_type,
            fc=fc,
            fc_origin=fc_origin,
            beam_type=self.beam_type,
            n_beams=self.n_beams,
            launch_angles_deg=tuple(self.launch_angles_deg),
            ray_step=float(step),
            ray_step_origin=ray_step_origin(
                step, ray_step=self.ray_step, r_box=r_box,
                backend=self._resolved_backend),
            z_box=float(z_box),
            z_box_origin=z_box_origin,
            r_box=float(r_box),
            r_box_origin=r_box_origin,
            interp_ssp=interp_ssp,
            interp_bathymetry=interp_bathymetry,
            interp_altimetry=interp_altimetry,
            **cerveny,
            deck_ranges=deck_ranges,
            range_trim=range_trim,
            band_origin=band,
            pulse_samples=n_pulse,
            bounce=bounce,
            bounce_origin=bounce_origin,
            bounce_c_low=knobs.c_low,
            bounce_c_high=knobs.c_high,
            bounce_rmax=knobs.rmax,
            notices=tuple(notices),
        )

    def _boundary_interpolation(self, env, request, route, *, given_env):
        """``(interp_bathymetry, interp_altimetry, notices)`` of a run on
        ``env``: the interpolation the deck's ``.bty`` and ``.ati`` carry —
        the constructor's, or for ``None`` 'linear'
        (:data:`~uacpy.core.engine_defaults.BELLHOP_INTERP_BATHYMETRY`,
        ``doc/ATI_BTY_File.htm``) — or ``None`` for a file the deck does not
        write (:func:`~uacpy.io.bellhop_writer.bathymetry_file_needed`,
        :func:`~uacpy.io.bellhop_writer.altimetry_file_needed`, on the
        seabed the deck carries: BOUNCE's table for a ``route``d one); and
        one notice per knob the caller set that the run does not use — an
        interpolation without its file, ``auto_bounce`` beside a bottom that
        is not layered — the caller's (``given_env``), since a layered one
        that ``auto_bounce=False`` flattened is a setting used — or on a
        ``run_with_bounce`` call, which routes the seabed whatever it
        says."""
        deck_env = (env if route is None
                    else tabulated_seabed(env, f'{_BASE_NAME}.brc'))
        bty = (_resolved(self.interp_bathymetry, BELLHOP_INTERP_BATHYMETRY)
               if bathymetry_file_needed(deck_env) else None)
        ati = (_resolved(self.interp_altimetry, BELLHOP_INTERP_ALTIMETRY)
               if altimetry_file_needed(deck_env) else None)
        unused = []
        if self.interp_bathymetry is not None and bty is None:
            unused.append((
                'interp_bathymetry',
                "the deck writes no .bty: neither the bathymetry nor the "
                "bottom varies with range"))
        if self.interp_altimetry is not None and ati is None:
            unused.append((
                'interp_altimetry',
                "the deck writes no .ati: the environment has no "
                "altimetry"))
        if self.auto_bounce is not None:
            if request is not None and request.engine_request is not None:
                unused.append((
                    'auto_bounce',
                    "run_with_bounce routes the seabed through BOUNCE "
                    "whatever it says"))
            elif not given_env.bottom.is_layered:
                unused.append((
                    'auto_bounce',
                    "the bottom is not layered, and Bellhop computes a "
                    "half-space's reflection natively "
                    "(Bellhop/bellhop.f90:694-712)"))
        return bty, ati, [Notice(
            f"{name} not used",
            f"{self.model_name}: {name}={getattr(self, name)!r} is not "
            f"used: {why}.", FallbackWarning) for name, why in unused]

    def _bounce_producer(self, knobs: _BounceKnobs):
        """:func:`~uacpy.models.bellhop._bounce_route.bounce_producer` with
        this model's verbosity, collapse policy, timeout and ``cleanup``."""
        return bounce_producer(knobs, verbose=self.verbose,
                               user_collapse=self._user_collapse,
                               timeout=self.timeout, cleanup=self.cleanup)

    # ── stage 4: BOUNCE (routed seabed), then the Bellhop deck ─────────

    def _n_launches(self, settings) -> int:
        """Two for a seabed routed through BOUNCE (the table, then the
        Bellhop run that reads it), one otherwise."""
        return 1 if settings.engine.bounce is None else 2

    def _prepare_launches(self, env, settings):
        """For a routed seabed, the BOUNCE producer and the environment it
        tabulates (:func:`~uacpy.models.bellhop._bounce_route.bounce_view`
        of ``env``, projected as Bounce projects it; its notices were said
        in stage 3)."""
        engine = settings.engine
        if engine.bounce is None:
            return None
        return prepare_bounce_launch(env, self._bounce_producer(_BounceKnobs(
            engine.bounce_c_low, engine.bounce_c_high, engine.bounce_rmax)))

    def _write_input(self, inputs: StageInputs) -> Path:
        """Stage 4. For a routed seabed, launch 0 is BOUNCE's own deck,
        written by :meth:`Bounce._write_input`. The Bellhop deck
        (``model.env``, plus ``model.sbp`` for a source beam pattern) is
        written from the settings, its seabed replaced by BOUNCE's ``.brc``
        table when routed; the writer takes the source type and the beam
        pattern from the Source and stages the ``.sbp``."""
        engine = inputs.settings.engine
        if is_bounce_launch(inputs):
            self._log("Running BOUNCE to compute reflection coefficients...")
            return inputs.prepared.producer._write_input(
                bounce_inputs(inputs))
        env = inputs.env
        if engine.bounce is not None:
            self._log("Running Bellhop with BOUNCE reflection coefficients...")
            env = tabulated_seabed(env, inputs.earlier[0].brc_file)
        source = launch_source(inputs)
        env_file = inputs.work_dir / f'{_BASE_NAME}.env'
        self._log(f"Writing environment file: {env_file}")
        write_bellhop_env_file(
            filepath=env_file,
            env=env,
            source=source,
            receiver=deck_receiver(inputs.receiver, engine),
            run_type=engine.run_type,
            beam_type=engine.beam_type,
            grid_type=self.grid_type,
            verbose=self.verbose,
            n_beams=engine.n_beams,
            single_beam=self.single_beam,
            launch_angles_deg=engine.launch_angles_deg,
            ray_step=engine.ray_step,
            z_box=engine.z_box,
            r_box=engine.r_box,
            beam_width_type=engine.beam_width_type,
            beam_curvature=engine.beam_curvature,
            eps_multiplier=engine.eps_multiplier,
            r_loop=engine.r_loop,
            n_image=engine.n_image,
            ib_win=engine.ib_win,
            # The deck carries the component only on the Cerveny beams
            # (ReadEnvironmentBell.f90:195-216); the constructor states it
            # is ignored elsewhere (check_component).
            component=(self.component
                       if self.beam_type in CERVENY_BEAM_TYPES else None),
            beam_shift=self.beam_shift,
            interp_ssp=engine.interp_ssp,
            interp_bathymetry=_resolved(engine.interp_bathymetry,
                                        BELLHOP_INTERP_BATHYMETRY),
            interp_altimetry=_resolved(engine.interp_altimetry,
                                       BELLHOP_INTERP_ALTIMETRY),
            # The ports refuse a reflection table that repeats an angle
            # (bellhopcuda src/module/reflcoef.hpp:135-141); the writer
            # stages a copied table for the binary named here.
            backend=engine.backend,
        )
        return env_file

    def _launch(self, inputs: StageInputs, deck: Path) -> None:
        """Stage 4: BOUNCE's own launch for launch 0 of a routed seabed;
        else the Bellhop binary on ``deck``, an ARRIVALS deck with the
        ports' ``-mem=`` budget sized from its grid.

        Bellhop reports most fatal errors in ``<base>.prt`` rather than on
        stderr. If the child exits non-zero, the tail of the .prt file (up to
        2000 chars) is appended to the raised ``ModelExecutionError`` so the
        diagnostic reaches the user instead of a blank stderr.

        The three mutually-exclusive outputs are cleared first: a pinned
        work_dir carries the previous run's ``.shd`` / ``.arr`` / ``.ray``,
        and this run writes only one of them.

        An auto-selected bellhopcuda that finds no CUDA device is launched
        again on the next installed binary
        (:meth:`_leave_cuda_without_a_device`).
        """
        if is_bounce_launch(inputs):
            inputs.prepared.producer._launch(bounce_inputs(inputs), deck)
            return
        engine = inputs.settings.engine
        self._log("Running Bellhop...")
        memory_bytes = None
        if engine.run_type == 'A':
            memory_bytes = arrivals_memory_bytes(
                inputs.source, deck_receiver(inputs.receiver, engine),
                grid_type=self.grid_type)
        base_name, work_dir = deck.stem, inputs.work_dir

        def command():
            # Read at each launch: a move off bellhopcuda changes both.
            return build_command(self._exe, base_name, backend=self._resolved_backend,
                                 dimension=self.dimension,
                                 memory_bytes=memory_bytes)

        try:
            result = run_prt_binary(
                self._launch_context(), command(), work_dir, base_name,
                stale_outputs=_BELLHOP_OUTPUT_SUFFIXES,
            )
        except ModelExecutionError as exc:
            if not self._leave_cuda_without_a_device(exc):
                raise
            result = run_prt_binary(
                self._launch_context(), command(), work_dir, base_name,
                stale_outputs=_BELLHOP_OUTPUT_SUFFIXES,
            )
        if self._resolved_backend in ('cuda', 'cxx'):
            warn_on_engine_stdout_warnings(
                result.stdout or '', model_name=self.model_name,
                backend=self._resolved_backend,
                ray_storage_remedy=ray_storage_remedy(
                    backend=self._resolved_backend, ray_step=engine.ray_step,
                    r_box=engine.r_box))

    def _leave_cuda_without_a_device(self, exc) -> bool:
        """Move an auto-selected bellhopcuda that found no CUDA device onto
        the next installed binary, and say whether it did.

        Only ``backend=None`` moves, and only on the no-device signature
        (:data:`~uacpy.models.bellhop._backend._CUDA_NO_DEVICE`): a CUDA
        build installed on a host, job or container with no visible GPU is
        still a working install, and bellhopcxx beside it runs the same
        deck. An explicit ``backend='cuda'`` and every other failure
        raise as they are. The finding is kept for the process, warned
        about once, and the result carries the backend that ran.
        """
        if (self.backend is not None or self._resolved_backend != 'cuda'
                or not has_no_device_signature(exc)):
            return False
        first = record_cuda_without_a_device()
        self._exe = self._resolve_executable(
            self.executable, self._find_bellhop_executable)
        if first:
            warnings.warn(
                f"Bellhop: bellhopcuda found no CUDA device on this host "
                f"(cudaErrorNoDevice), so this and every later "
                f"auto-selected Bellhop in this process runs "
                f"{self._resolved_backend} ({self._exe}). Pass backend='cxx' to choose "
                f"it directly.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return True

    def _read_output(self, inputs: StageInputs, deck: Path):
        """Stage 4: BOUNCE's reflection table (its own stage 5, stamped with
        its settings, as its ``run`` returns it) for launch 0 of a routed
        seabed; else the one output the Bellhop deck's run type writes, as
        its io reader returns it
        (:func:`~uacpy.models.bellhop._output.read_bellhop_output`)."""
        if is_bounce_launch(inputs):
            return read_bounce_output(inputs, deck)
        return read_bellhop_output(
            inputs.work_dir, deck.stem, inputs.settings.engine.run_type,
            model_name=self.model_name, grid_type=self.grid_type,
            backend=self._resolved_backend, exe=self._exe,
            single_beam=self.single_beam is not None)

    # ── stage 5 ─────────────────────────────────────────────────────────

    def _resynthesize_at(self, env, source, receiver, trace, settings):
        """The TIME_SERIES ``trace`` of one source depth summed again from
        the arrivals its trace holds (``components['arrivals']``) under
        ``settings`` (the common ``t_start`` of a multi-depth run), with no
        launch: the delay-and-sum reads the arrivals and the pulse alone
        (:func:`~uacpy.models.bellhop._synthesis.synthesise`)."""
        inputs = StageInputs(work_dir=None, env=env, source=source,
                             receiver=receiver, settings=settings)
        return synthesise(
            inputs, trace.components['arrivals'],
            model_name=self.model_name, provenance=self.model_source,
            backend=self._resolved_backend, grid_type=self.grid_type,
            beam_type=self.beam_type, log=self._log)

    def _to_result(self, inputs: StageInputs, deck, raw):
        """Stage 5: the Bellhop output assembled in the package's
        conventions (:func:`~uacpy.models.bellhop._output.assemble`), the
        result (every slab of a ray or arrival stack) carrying the BOUNCE
        table of a routed seabed as ``components['bounce']``; on BROADBAND /
        TIME_SERIES, the
        synthesis built from those arrivals
        (:func:`~uacpy.models.bellhop._synthesis.synthesise`)."""
        engine = inputs.settings.engine
        decks = deck if isinstance(deck, list) else [deck]
        raws = raw if isinstance(raw, list) else [raw]
        result = assemble(
            inputs.env, launch_source(inputs),
            inputs.receiver, raws[-1], inputs.work_dir, decks[-1].stem,
            engine.run_type, trim=engine.range_trim,
            model_name=self.model_name, provenance=self.model_source,
            backend=self._resolved_backend, cleanup=self.cleanup,
            grid_type=self.grid_type, beam_type=self.beam_type,
            log=self._log)
        if engine.bounce is not None:
            # The one table (BOUNCE reads no source depth) goes on the
            # result, and on every slab of a multi-depth ray or arrival
            # stack, whose ``components`` reads slab 0's.
            for slab in _slabs_of(result):
                slab._components = {**slab.components,
                                    'bounce': raws[0].result}
        if inputs.settings.run_mode in BAND_MODES:
            self._stamp_run_settings(result, arrivals_run_settings(
                inputs.settings, inputs.source,
                output=self.outputs[RunMode.ARRIVALS]))
            result = synthesise(
                inputs, result, model_name=self.model_name,
                provenance=self.model_source, backend=self._resolved_backend,
                grid_type=self.grid_type, beam_type=self.beam_type,
                log=self._log)
        # n_beams 0 leaves the count to the binary (angleMod.f90:38-51), so
        # the record holds 0; the number it traced is read off its .prt.
        chosen = (chosen_beam_count(inputs.work_dir, decks[-1].stem)
                  if engine.n_beams == 0 else None)
        if chosen is not None:
            add_run_note(result, f"n_beams: 0, so the binary chose {chosen} "
                                 f"beams (angleMod.f90:38-51), as its .prt "
                                 f"reports")
        return result

    def run_with_bounce(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        *,
        run_mode: Optional[RunMode] = None,
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
        rmax: Optional[float] = None,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> Result:
        """Run Bellhop on a BOUNCE reflection table of the environment's seabed.

        :meth:`~uacpy.PropagationModel.run` with the seabed routed through BOUNCE, on
        any bottom; both launches share the work directory, and
        ``run_settings.engine.bounce`` holds BOUNCE's settings.

        Parameters
        ----------
        env : Environment
            The environment; its bottom is tabulated.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode, optional
            Bellhop's mode for the field pass, as
            :meth:`~uacpy.PropagationModel.run` takes it. Default is None.
        c_low : float, optional
            Lowest phase speed of the table, m/s. Default is None: Bounce's, the
            lesser of 1400 m/s and the slowest water speed.
        c_high : float, optional
            Highest phase speed of the table, m/s; finite, it cuts steep angles.
            Default is None: 1e9 m/s, the full 0-90 degree span.
        rmax : float, optional
            Range the table's angular sampling is sized for, m. Default is None:
            the farthest receiver range, or 10 km at range 0.
        source_waveform : array_like, optional
            As :meth:`~uacpy.PropagationModel.run` takes it. Default is None.
        sample_rate : float, optional
            As :meth:`~uacpy.PropagationModel.run` takes it, Hz. Default is None.
        output_duration : float, optional
            As :meth:`~uacpy.PropagationModel.run` takes it, s. Default is None.
        t_start : float, optional
            As :meth:`~uacpy.PropagationModel.run` takes it, s. Default is None.

        Returns
        -------
        Result
            What :meth:`~uacpy.PropagationModel.run` returns: over several source
            depths, one Field with a ``source_depth`` axis or a ``ResultStack`` of
            rays or arrivals. Each carries BOUNCE's
            :class:`~uacpy.ReflectionCoefficient` as ``components['bounce']``.

        Warns
        -----
        ValidityWarning
            A ``c_low`` above the water speed at the seafloor, so the table starts
            above 0 degrees grazing.

        Notes
        -----
        It has no preview: ``run_settings`` and ``validate_inputs`` take none of
        ``c_low``, ``c_high``, ``rmax``, so ``result.run_settings.engine.bounce``
        states BOUNCE's settings only after the run.
        """
        call = self._check_call(
            env, source, receiver, run_mode,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start)
        return self._run_call(env, receiver, dataclasses.replace(
            call, engine_request=_BounceKnobs(
                c_low=c_low, c_high=c_high, rmax=rmax)))
