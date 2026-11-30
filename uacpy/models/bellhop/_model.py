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
    CERVENY_DEFAULTS, altimetry_file_needed, bathymetry_file_needed,
    write_bellhop_env_file,
)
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
    band_origin, beam_type_run_mode_notice, carrier_frequency,
    carrier_source, deck_receiver, gaussian_beam_band_notice,
    geometry_notices, launch_source,
    line_source_sgb_notice, pad_receiver_ranges, pulse_samples,
    resolve_cerveny_knobs, resolve_interp_ssp, resolve_ray_box,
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
    """
    Bellhop Gaussian beam/ray tracing model

    High-fidelity underwater acoustic ray tracing model developed by
    Michael B. Porter. Automatically detects and uses the fastest available
    version (bellhopcuda > bellhopcxx > Fortran).

    Performance comparison (``third_party/bellhopcuda/README.md``, "Speed"):
    - Fortran: baseline, single-threaded
    - bellhopcxx (C++): "the speedup in multithreaded mode roughly scales
      with the number of logical CPU cores"
    - bellhopcuda (CUDA): "typically about 10x-50x" on a consumer-grade GPU
      "for large runs with few receivers", "about 20x-100x" on a
      server-grade one

    The backends are not the same code. ``'fortran'`` is Porter's
    ``Acoustics-Toolbox`` BELLHOP; ``'cxx'`` and ``'cuda'`` are ports of
    ``A-New-BellHope``, a fork that deliberately fixes bugs and edge cases in
    it (``bellhopcuda/doc/accuracy.md:38-39``: results are compared "to our
    modified Fortran version, not to the original BELLHOP"). Measured over
    two 2-D scenarios, the ports agree with the Fortran to ~0.3 dB at p99
    with excursions of a few dB at interference nulls, and **no bias**
    (|signed mean| <= 0.0007 dB); ``'cxx'`` and ``'cuda'`` are identical to
    each other. uacpy builds them from its own fork of that port (upstream
    v1.5 plus a Francois-Garrison fix, ``third_party/MODIFICATIONS.md``).
    :attr:`Result.backend` records which binary ran.

    Notes
    -----
    Defaults auto-derived from inputs (no need to override unless tuning):

    - ``n_beams=0`` → Bellhop auto-picks the beam count.
    - ``ray_step=None`` → ``env.depth / 50``. Bellhop's own choice for a zero
      step is ``depth/10`` (``bellhop.f90:170-171``), which under-resolves a
      near-horizontal refracted ray: measured 26.56 dB max against a
      converged step on Munk 5000 m at 100 Hz. On a long shallow run the
      step is coarser, ``2 × r_box / MaxN``, so a ray crosses the box within
      half the build's per-ray limit (100 000 steps on bellhopcuda / cxx,
      1 000 000 on the Fortran build). A pinned ``ray_step=0`` asks for that
      choice and gets it.
    - ``z_box=None`` → ``1.2 × env.depth``.
    - ``r_box=None`` → ``1.2 × receiver.range_max`` (or 10 km if 0), uacpy
      guidance measured on an up-slope wedge
      (:data:`~uacpy.io.bellhop_writer.BELLHOP_RAY_BOX_FACTOR`).
    - ``TopOpt`` position 4 reads from ``env.absorption``
      (``Thorp`` → ``'T'``, ``Biological`` → ``'B'`` + layers,
      ``FrancoisGarrison`` / ``ConstantAbsorption`` / ``None`` → ``' '``,
      the first two carried in the SSP rows' ``alphaI``).
    - Bottom reflection: when ``env.bottom`` is layered and
      ``auto_bounce=True``, BOUNCE is invoked transparently to derive
      the ``.brc`` reflection coefficient table. An elastic halfspace
      needs no table — ``bellhop.f90:694-712`` evaluates the exact
      acousto-elastic reflection coefficient at each boundary hit.

    **Auto-route through BOUNCE.** ``Bellhop.run(...)`` detects a layered
    ``Bottom`` (sediment layers over the halfspace, anywhere along range),
    runs BOUNCE upstream to derive a ``.brc``
    reflection-coefficient table, and runs Bellhop on that table
    (``acoustic_type='file'``; one ``FallbackWarning``). The user's
    ``collapse={…}`` dict is forwarded to the spawned Bounce. Use
    :meth:`run_with_bounce` for explicit control over BOUNCE parameters.
    A non-layered elastic bottom runs natively: the halfspace's cp/cs pair
    is written to the deck (per range node on a long-format ``.bty``) and
    the ray tracer applies the exact acousto-elastic reflection
    coefficient, so no BOUNCE pass — which would also collapse a
    range-dependent bottom to one column — is interposed.

    Bellhop uses the global :data:`DEFAULT_COLLAPSE` policy without
    overrides — RD bathymetry / RD bottom / RD-SSP (when the model's
    ``interp_ssp='quad'``) are honoured natively.

    **Broadband amplitude approximation (BROADBAND / TIME_SERIES).** The
    arrival set is computed by a *single* ray trace at ``fc`` — the band
    centre unless ``carrier_frequency`` is set — and reused across the
    synthesised band (a Source listing the band, or the default band
    ``fc·(1 ± 0.25)`` around a
    one-frequency Source, :func:`~uacpy.models._band.broadband_band`). On the
    **BROADBAND** route the travel time ``Re(τ)`` is applied exactly per
    frequency (``exp(-i2πf·τ)``,
    :func:`~uacpy.acoustic_signal.arrival_grid_transfer_function`), so the *timing*
    and spreading of every arrival are correct at all frequencies.
    ``Im(τ)`` is traced at ``fc`` — ``Step.f90:73`` accumulates
    ``tau += hw/CMPLX(c, cimag)`` with ``cimag = alphaT·c²/ω``
    (``misc/AttenMod.f90:113``), so ``2π·fc·Im τ`` is minus the path
    integral of ``α(fc)`` — and both routes rescale it to each frequency by
    the environment's law
    (:func:`~uacpy.core.absorption.arrival_absorption_exponent`): by
    ``α(f)/α(fc)`` for Thorp and one Francois-Garrison water row (exact for
    Thorp; the Francois-Garrison pressure terms bend the ratio with depth,
    0.058 dB/km at worst over 5-15 kHz in a 5 km column), and linearly in
    ``f`` for a constant dB/wavelength (exact) and for every other law (a
    Biological layer, a Francois-Garrison profile, a table). A run whose
    band and water column put the scaling applied more than 0.05 dB/km off
    the law says so
    (:func:`~uacpy.models.bellhop._synthesis.warn_if_attenuation_extrapolates`).
    **TIME_SERIES** synthesises in the time domain instead
    (:meth:`Arrivals.synthesize_time_series <uacpy.core.results.Arrivals.synthesize_time_series>`),
    which delays each arrival exactly and filters it by the same rescaled
    absorption. What is held frequency-flat on *both* routes is the beam
    **amplitude**, and
    whether that matters is the beam type's: the default hat-shaped beams
    (``'G'``) carry no frequency in their width, and their bins equal a
    trace at each frequency (0.04-0.06 dB median at ±95 % of ``fc`` on a
    30 m sand guide, 0.01 dB on a Munk profile at ±90 %); a Gaussian beam
    (``'B'``) is floored at ``min(0.2·fc·τ, π·c/fc)`` (``influence.f90:563``),
    so its
    bins are first-order away from ``fc`` (mean energy +1.41 / -0.88 dB at
    ±50 % on the same sand guide), and a ``'B'`` band reaching more than
    50 % of ``fc`` from it warns
    (:func:`~uacpy.models.bellhop._plan.gaussian_beam_band_notice`); run
    sub-bands near their own ``fc`` there (Bellhop User Guide §9). The seabed
    **reflection coefficient** is likewise taken at ``fc`` alone: a native
    half-space is evaluated at ``fc``, and a layered bottom's BOUNCE table
    (``auto_bounce``) is tabulated at ``fc`` and reused for every bin. A
    half-space with attenuation in dB/λ has a frequency-independent R(θ),
    but a layer stack's nulls move with ``f·sinθ``, so a BROADBAND /
    TIME_SERIES run that routes through BOUNCE warns.

    Examples
    --------
    >>> bellhop = Bellhop()
    >>> result = bellhop.run(env, source, receiver, run_mode=RunMode.COHERENT_TL)

    Force a specific backend:

    >>> bellhop = Bellhop(backend='fortran')
    >>> bellhop_gpu = Bellhop(backend='cuda')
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
        """The catalogue entry for the binary this instance resolved.

        ``__init__`` auto-selects CUDA > C++ > Fortran among whatever
        ``install.sh`` built (:meth:`_find_bellhop_executable`), and the
        C++/CUDA ports are a separate codebase under a separate copyright
        holder — The Regents of the University of California / Scripps MPL,
        ``third_party/bellhopcuda/README.md`` — so the credit follows
        :meth:`select_backend`, the engine that runs, rather than the
        class-level :attr:`provenance_id`. Results therefore agree with themselves:
        ``result.backend`` and ``result.model_source`` name the same binary.

        A pinned ``executable=`` whose basename matches no engine resolves to
        the ``'custom'`` backend; uacpy cannot say what that binary is, so it
        carries no provenance and its results render no model credit rather
        than an invented one.
        """
        backend = getattr(self, '_resolved_backend', None)
        if backend == 'custom':
            return None
        return model_provenance(self._PROVENANCE_BY_BACKEND.get(
            backend, self.provenance_id))

    def select_backend(self, env=None, run_mode=None) -> str:
        """The Bellhop build that runs: ``'fortran'``, ``'cxx'``,
        ``'cuda'`` or ``'custom'`` (a pinned ``executable=`` uacpy cannot
        name), resolved at construction from ``backend=`` and the installed
        binaries (CUDA > C++ > Fortran). Round-trips with ``backend=``.
        ``env`` and ``run_mode`` are taken as ``Kraken.select_backend`` /
        ``RAM.select_backend`` take them, where they decide the binary; the
        Bellhop build does not depend on them.

        Parameters
        ----------
        env, run_mode : optional
            Taken as on Kraken and RAM; they do not change the build.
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
        carrier_frequency: Optional[float] = None,
        # Receiver grid and environment interpolation
        grid_type: str = BELLHOP_GRID_TYPE,
        interp_ssp: Optional[str] = None,
        interp_bathymetry: Optional[str] = None,
        interp_altimetry: Optional[str] = None,
        # Cerveny beam shape (written only for beam_type 'C' / 'R')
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
        """
        Parameters
        ----------
        executable : str or Path, optional
            Path to bellhop executable. Auto-detected if None.
        backend : str, optional
            Force a binary variant: ``'fortran'`` (bellhop), ``'cxx'``
            (bellhopcxx), or ``'cuda'`` (bellhopcuda). ``None`` (default)
            auto-selects, preferring CUDA > C++ > Fortran among whatever
            ``install.sh`` built (uacpy guidance: fastest first, after the
            speed-ups ``bellhopcuda/README.md`` reports under "Speed"). An explicitly requested variant that
            isn't installed raises :class:`ExecutableNotFoundError` naming
            the ``install.sh`` flag that builds it. Mirrors
            ``RAM(backend=...)``.
        dimension : {'2D', '3D'}, optional
            The propagation geometry, the binaries' own ``--2D`` / ``--3D``
            command-line flag (``bellhopcuda`` ``cmdline.cpp:186-191``).
            ``'2D'`` (default) is passed to the bellhopcxx / bellhopcuda CLIs
            as ``--2D`` (accepted, not required: without a flag they assume
            2D; the Fortran binary takes no flag). ``'3D'`` is the entry point
            of 3-D propagation and is refused: the env writer emits the
            2-D input format, which a ``--3D`` run would misread (a silent 2-D
            run on Fortran, an abort on cxx/cuda). The BELLHOP3D / FIELD3D
            *file* readers and writers it needs are in :mod:`uacpy.io` —
            ``write_bty_3d`` / ``read_boundary_3d``, ``read_ssp_3d``,
            ``write_field3dflp`` / ``read_flp3d``.
        beam_type : str, optional
            ``G`` geometric hat, Cartesian (default) | ``g`` geometric hat,
            ray-centered | ``B`` geometric Gaussian, Cartesian | ``R`` Cerveny
            ray-centered | ``C`` Cerveny Cartesian | ``S`` Bucker's simple
            Gaussian, Cartesian
            (``influence.f90:658``). Each letter selects one influence routine at
            ``bellhop.f90:296-311``; ``G`` is the ``CASE DEFAULT`` there, so an
            unrecognised letter would also run geometric-hat Cartesian —
            :func:`validate_beam_type` refuses one instead.

            **These letters are RunType(2:2) and share their alphabet with
            RunType(1:1), where the same characters mean something else:** ``C``
            is coherent TL in position 1 and Cerveny-Cartesian in position 2,
            ``S`` semi-coherent TL against Bucker's Gaussian, ``R`` a ray trace
            against Cerveny ray-centred. ``run_mode`` sets position 1 and
            ``beam_type`` position 2; they are never interchangeable.

            ``B`` and ``G`` are both GEOMETRIC beams (JKPS Sect. 3.3.5.5: the
            Gaussian replaces the hat shape function at the same fan-derived
            width, and "The beams serve simply to interpolate the field").
            ``G`` is BELLHOP's own default (``doc/bellhop.htm``,
            ``ReadEnvironmentBell.f90:393-395``); the Bellhop User Guide finds
            ``B`` "In general ... more accurate TL plots" and keeps ``G`` the
            default "since people are usually most familiar with that
            approach". Neither is right everywhere — measured against Kraken, ``G`` wins on a
            boundary-dominated Pekeris guide (1.4 vs 2.3 dB rms) and ``B`` on the
            Munk profile's shadow zones and caustics (2.7 vs 3.2 dB). ``G`` is
            the default because ``B``'s width floor (``πλ`` once the travel
            time exceeds ``5πλ/f``, ``influence.f90:563``) biases TL in a
            duct only a few ``πλ`` deep: on a 100 m channel at 200 Hz ``B``
            reads +2.55 dB above a wavenumber-integration reference where
            ``G`` reads +0.32 dB (+3.35 / −0.12 dB on Pekeris at 100 Hz). Pass
            ``beam_type='B'`` for finite caustics. Only ``G`` is exactly
            reciprocal (``B``
            differs by ~1 dB under source/receiver exchange, at every ray step and
            beam count tried); use ``G`` when a reciprocal field matters, e.g. to
            fill a source-receiver matrix from one half. The measurements are
            pinned in ``test_bellhop.py``; ``C``, ``R`` and ``g`` never write the
            first receiver-range column, which the wrapper pads for (see
            :func:`~uacpy.models.bellhop._plan.pad_receiver_ranges`).

            The Cerveny beams ``C`` and ``R`` run COHERENT_TL (and RAYS) only:
            their INCOHERENT_TL / SEMICOHERENT_TL level falls as
            ``n_beams**-0.5`` (4.8 dB per tripling of the beam count) and is
            refused, with the geometric beams as the remedy. ``S`` on a line
            source differs between the backends: the Fortran ``InfluenceSGB``
            applies the point-source launch weight ``sqrt(cos(alpha))``
            unconditionally (``influence.f90:665``, where every other routine
            tests ``RunType(4:4) == 'R'``), while bellhopcxx / bellhopcuda weight
            a line source by 1. Measured on a 100 m Pekeris guide (1700 m/s,
            1.8 g/cm³, 0.5 dB/λ; 300 Hz; line source at 50 m, receivers at
            20 / 50 / 80 m over 1-5 km), the mean TL sits 0.57 dB above
            Scooter's on ``backend='fortran'`` and 0.46 dB above it on
            ``'cxx'``, where ``'G'`` sits 0.07 dB below it on both; a
            COHERENT_TL run on the Fortran backend says so.
            ``'b'`` (geometric Gaussian, ray-centered) is rejected — the
            Fortran solver aborts on it and the C++/CUDA ports silently
            substitute the Cartesian beam.
        n_beams : int, optional
            Number of beams, ``>= 0``. Passing 0 defers to Bellhop's own
            estimate — ``angleMod.f90:38`` tests ``Nalpha == 0`` exactly,
            then takes ``MAX(INT(0.3 * Rmax * f / c0), 300)`` raised further
            by a beam-width-versus-depth rule (``angleMod.f90:44-50``); a
            ray-trace run gets 50. Default ``0``, as ``doc/bellhop.htm``
            advises: "use 0 to have the program calculate a value
            automatically, but conservatively".
        single_beam : int, optional
            Trace and sum only beam number ``single_beam`` (1 = the lowest
            launch angle) of the ``n_beams`` fan: ``TopOpt(6:6) = 'I'`` with
            the index after ``NBeams`` (``angleMod.f90:32-33``,
            ``bellhop.f90:265``). The Bellhop User Guide §6.2, "Plotting a
            single beam": "It is sometimes useful to be able to plot an
            individual beam in the sum." The beam keeps the width it has in
            the full fan, which ``n_beams=1`` does not give (a one-beam fan has
            no angle step). ``None`` (default) sums every beam. Refused past a
            pinned ``n_beams`` (``angleMod.f90:80-83`` stops on it); with
            ``n_beams=0`` the binary checks it against the count it picks.
        launch_angles_deg : tuple, optional
            Launch angle limits (min, max) in degrees, min < max.
            Default ``(-80, 80)``, uacpy guidance (no value in the manual:
            the Bellhop User Guide leaves the fan to "what part of the field
            the user is interested in seeing"); a receiver whose direct path
            needs a steeper launch is warned about.
        ray_step : float, optional
            Ray step size in meters, ``>= 0``, written to the deck as given:
            ``0`` lets BELLHOP choose its own ``depth/10``
            (``bellhop.f90:170-171``; the Bellhop User Guide: "BELLHOP will
            make an automatic selection of about a tenth of the water
            depth"). ``None`` (default) is ``env.depth / 50``, uacpy
            guidance measured on the Munk case
            (:data:`~uacpy.models.bellhop._plan._STEP_PER_DEPTH`), or
            ``2 × r_box / MaxN`` when that is coarser (the factor 2 is uacpy
            guidance): the selected build
            stores at most ``MaxN`` steps per ray (100 000 on bellhopcuda /
            cxx, ``bhc/structs.hpp:66``; 1 000 000 on Fortran BELLHOP,
            ``bellhopMod.f90:4``) and cuts a longer ray short, and the
            manual ties the step to the "range of receivers"
            (:data:`~uacpy.models.bellhop._plan._RAY_STEP_HEADROOM`).
            A pinned step is written as given.
            ``doc/bellhop.htm`` asks for a convergence check: "If you use
            STEP=0.0 BELLHOP will use a default step-size and tell you what
            it picked. You should then halve the step size until the results
            are convergent to your required accuracy."
        z_box, r_box : float, optional
            Ray-trace bounding box (m); rays are dropped once they leave it.
            ``None`` (default) ⇒ ``1.2 ×`` the receiver extent
            (``z_box = 1.2 × env.depth``, ``r_box = 1.2 × range_max``, or
            10 km when the receiver range is 0), uacpy guidance measured on
            an up-slope wedge, whose returning paths turn back from beyond
            the farthest receiver
            (:data:`~uacpy.io.bellhop_writer.BELLHOP_RAY_BOX_FACTOR`;
            ``doc/bellhop.htm``'s "say 1%" is the documented alternative).
            Box%r is a horizontal-range cut-off; do not enlarge it past a
            range-dependent SSP's defined extent. A ``z_box`` at or above the seafloor, or an ``r_box``
            short of the farthest receiver, runs as given with a notice that
            BELLHOP drops the rays leaving it (``bellhop.f90:571-572``) on
            every mode but RAYS, where the box sets the extent of the trace.
        carrier_frequency : float, optional
            The frequency (Hz) the rays of a BROADBAND / TIME_SERIES band
            are traced at, once, for the whole band: the deck's frequency,
            which everything sized from it reads (the automatic ``n_beams``
            of ``angleMod.f90:38-51``, the attenuation ``Im(τ)`` is traced
            with, the BOUNCE table of a routed seabed). Positive and finite.
            ``None`` (default) is the centre of a Source band,
            ``(min + max)/2``, or a one-frequency Source's own frequency. A
            single-frequency mode traces the source frequency, so a value
            other than it is not used there, and the run says so.
        grid_type : str, optional
            ``'R'`` rectilinear (default, BELLHOP's own: ``doc/bellhop.htm``
            OPTION(5:5)) | ``'I'`` irregular: the i-th depth
            pairs with the i-th range after BELLHOP sorts both lists
            (``SourceReceiverPositions.f90:224``, ``:268``), so the pairs always run
            shallow-near to deep-far. Arbitrary (depth, range) points: run
            ``'R'`` and sample with ``Field.at``.
        interp_ssp : str, optional
            SSP connection scheme. ``None`` (default) auto-picks
            ``'quad'`` for a range-dependent ``env.ssp`` and ``'linear'``
            otherwise. Explicit values: ``'linear'``, ``'pchip'``,
            ``'spline'``, ``'quad'``, ``'n2linear'``, written as given
            whatever ``env.ssp.kind`` says (over an isovelocity profile
            every scheme gives the same constant).
            ``'analytic'`` is **not** accepted: AT's ``'A'`` profile is a
            hard-coded Munk curve on a fixed 5000 m grid (``misc/munk.f90``)
            that ignores ``env.ssp``, so it is refused with that explanation
            (:func:`~uacpy.io.oalib_writer.resolve_ssp_topopt`).
        interp_bathymetry, interp_altimetry : str, optional
            ``.bty`` / ``.ati`` interpolation, ``'linear'`` or
            ``'curvilinear'``. ``None`` (default) is ``'linear'``, the
            manual's advice for both boundary files ("Generally the
            piecewise linear option should be selected",
            ``doc/ATI_BTY_File.htm``). A ``.bty`` is written only for a
            bathymetry or a bottom that varies with range, an ``.ati`` only
            for an ``env.altimetry``; a value set beside neither gives a
            notice that the run does not use it.
        beam_width_type : {'F', 'M', 'W'}, optional
            Cerveny beam width type (``ReadEnvironmentBell.f90:178-181``):
            'F' = space-filling, 'M' = minimum width, 'W' = WKB beams.
            Only used when ``beam_type`` ∈ ('C', 'R')
            (``bellhop.f90:373-390``). ``None`` (default) is ``'F'``, uacpy
            guidance measured against KRAKENC: the toolbox's Cerveny decks
            write ``'M'``, which with ``r_loop`` 1 km reads twice the error
            on a Pekeris guide
            (:data:`~uacpy.io.bellhop_writer.CERVENY_DEFAULTS`).
        beam_curvature : {'D', 'S', 'Z'}, optional
            Curvature condition applied on a boundary reflection
            (``ReadEnvironmentBell.f90:202-210``, ``bellhop.f90:667-672``).
            ``'D'`` curvature doubling | ``'S'`` standard curvature |
            ``'Z'`` curvature zeroing. ``None`` (default) is ``'S'``,
            BELLHOP's built-in (``bellhopMod.f90:25``).
        eps_multiplier : float, optional
            Beam-width epsilon multiplier. Cerveny only, like the three
            below (used when ``beam_type ∈ {C, R}``). ``None`` (default) is
            ``1.0``, BELLHOP's built-in (``bellhopMod.f90:23``).
        r_loop : float, optional
            Range (m) at which the 'M' beam width is chosen (minimal there,
            ``bellhop.f90:378-380``). ``None`` (default) is ``1000.0``,
            uacpy guidance (BELLHOP has no built-in value; the toolbox's
            calib decks write 1 km, its 100 km decks 25-100 km).
        n_image : int, optional
            Number of images. ``None`` (default) is ``1``, BELLHOP's
            built-in (``bellhopMod.f90:22``).
        ib_win : int, optional
            Beam-windowing parameter. ``None`` (default) is ``5``, BELLHOP's
            built-in (``bellhopMod.f90:22``). A Cerveny knob set on any other
            beam type is not used, and the constructor says so.
        component : {'P', 'V', 'H'}, optional
            Reserved: only 'P' (pressure, the default) returns a field.
            The letter selects the component the Cerveny **ray-centred**
            influence routine computes (influence.f90:120-130): 'P'
            pressure, 'V' and 'H' the vertical and horizontal components of
            the pressure gradient (Pa/m), assembled beam by beam from each
            ray's normal and tangential derivatives. That routine is
            ``beam_type='R'`` alone — every other beam type ignores the
            letter (with a warning), and 'V'/'H' on 'R' is refused: a
            pressure gradient is not the radial or vertical particle
            velocity (m/s) a :class:`Field` holds. Derive those from the
            pressure field with :meth:`Field.particle_velocity`.
        beam_shift : bool, optional
            When True, sets RunType position 7 to 'S' enabling beam-shift
            on boundary reflections. Default: False, BELLHOP's own
            (``ReadEnvironmentBell.f90:159-165``).
        auto_bounce : bool, optional
            ``None`` (default) is ``True``. When ``env`` carries a *layered* ``Bottom``
            (sediment layers Bellhop's ray tracer cannot mesh), ``run(...)``
            auto-routes through BOUNCE to derive a ``.brc`` reflection-
            coefficient table and runs Bellhop on that table
            (``acoustic_type='file'``), attaching the in-memory
            :class:`ReflectionCoefficient` as
            ``result.components['bounce']``. Elastic half-spaces
            (shear, range-dependent included) never route: Bellhop applies
            the exact acousto-elastic reflection coefficient natively
            (``Bellhop/bellhop.f90:694-712``). Set ``False`` to skip the
            auto-route — Bellhop then collapses the layered bottom via its
            own ``collapse={…}`` policy, with one ``FallbackWarning``.
            ``run_with_bounce(...)`` always uses BOUNCE regardless; a value
            set beside a bottom that is not layered, or on a
            ``run_with_bounce`` call, gives a notice that the run does not
            use it. The
            route is the manual's: "elastic boundaries can be treated using
            BOUNCE to generate an equivalent reflection coefficient"
            (``doc/bellhop.htm``).
        use_tmpfs, verbose, work_dir, cleanup, timeout, collapse : optional
            Standard plumbing (see :class:`PropagationModel`).
        """
        super().__init__(**_host_options(locals()))

        # Run modes, capability flags and collapse defaults come from the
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
        self.carrier_frequency = carrier_frequency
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
        positive_finite('Bellhop: carrier_frequency (Hz)',
                        self.carrier_frequency, optional=True)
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
            single_beam=self.single_beam)

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2, on the projected environment: a ``'precalc'`` boundary
        the deck would carry, a beam type whose
        influence routine cannot run the mode or index the receiver grid,
        an irregular grid of unequal depth and range lists, a source beam
        pattern narrower than the launch fan.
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
        fc, fc_origin = carrier_frequency(source, mode,
                                          carrier=self.carrier_frequency)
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
        if (self.carrier_frequency is not None and mode not in BAND_MODES
                and float(self.carrier_frequency) != fc):
            # A single-frequency mode traces the source frequency; the knob
            # names the frequency a band is traced at.
            notices.append(Notice(
                "carrier_frequency not used",
                f"{self.model_name}: carrier_frequency="
                f"{self.carrier_frequency!r} is not used: a {mode.name} run "
                f"traces the source frequency, {fc:g} Hz.", FallbackWarning))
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
                       if self.beam_type.upper() in ('C', 'R') else None),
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
        """
        Run Bellhop using BOUNCE-generated reflection coefficients.

        Runs BOUNCE first to compute the reflection coefficient of the
        environment's seabed, then Bellhop on the resulting ``.brc`` table.
        This provides accurate handling of elastic/layered bottoms that
        Bellhop cannot model directly.

        It is :meth:`run` with the seabed routed through BOUNCE: the same
        argument checks, source-depth loop, source weights and
        ``result.run_settings``, whose ``engine.bounce`` holds the settings
        BOUNCE ran with. Both launches share the run's work directory.

        This route has no preview: :meth:`run_settings`,
        :meth:`validate_inputs` and :meth:`projected_environment` take no
        ``c_low`` / ``c_high`` / ``rmax`` and route a seabed through BOUNCE
        only when it is layered and ``auto_bounce`` is on. The BOUNCE
        settings of a call with pinned BOUNCE knobs, on a bottom that is not
        layered, or on ``Bellhop(auto_bounce=False)`` are therefore read from
        ``result.run_settings.engine.bounce`` after it runs, and on
        ``Bellhop(auto_bounce=False)`` the projected environment has the
        layered seabed flattened to a half-space where this call keeps the
        layers. On a layered bottom with the three knobs unset and
        ``auto_bounce`` on (the default),
        ``run_settings(env, source, receiver).engine.bounce`` is the record
        this call writes; with ``auto_bounce=False`` ``run_settings`` routes
        nothing through BOUNCE and holds no such record.

        Parameters
        ----------
        env : Environment
            Ocean environment (bottom properties define the layer stack)
        source : Source
            Acoustic source
        receiver : Receiver
            Receiver array
        run_mode : RunMode, optional
            Bellhop mode for the second (field) pass; same values ``run()``
            takes. Keyword-only, like every argument after ``receiver``, so
            it cannot bind to a BOUNCE knob by position.
        c_low : float, optional
            Minimum phase velocity for the reflection table (m/s). ``None``
            (default) is resolved by :class:`~uacpy.Bounce` itself, as
            ``min(DEFAULT_C_MIN, min(env.ssp))`` — bounce.htm's "lowest speed
            in the problem" — which keeps the table's grazing wedge intact in
            cold or fresh water too; a value above the water sound speed at
            the seafloor starts the table above 0° grazing, as Bounce's
            ``ValidityWarning`` says.
        c_high : float, optional
            Maximum phase velocity for the reflection table (m/s). ``None``
            (default) is Bounce's ``DEFAULT_C_MAX_UNBOUNDED``, which zeroes
            BOUNCE's ``kMin`` and so tabulates the full 0-90° grazing span.
            AT's bounce.htm: CMax must be ~1e9 "for a full 90 degree
            calculation"; a finite value stops the table at the grazing
            angle ``acos(c_water / CMax)`` (``kMin = ω/CMax``, bounce.f90:45,
            and θ = ATAN2(kz, kx) from the horizontal, :195-200), and
            RefCoef.f90:144-149 then returns R = 0 for every steeper ray.
        rmax : float, optional
            Maximum range for angular resolution (m). ``None`` (default) is
            resolved by Bounce: ``receiver.range_max``, the range the table
            is propagated to (bounce.htm: "RMax should be the maximum range
            to which you are propagating"), or its 10 km fallback when every
            receiver sits at r = 0 (the same fallback Bellhop's own ``r_box``
            takes).
        source_waveform, sample_rate, output_duration, t_start : optional
            Keyword-only; passed to the field pass as :meth:`run` takes them.

        Returns
        -------
        result : Result
            What :meth:`run` returns for the same call: for a multi-depth
            ``Source``, one Field over ``source_depth`` in a field mode and
            a ``ResultStack`` (one slab per source depth) of rays or
            arrivals. The result (every slab of a stack) carries BOUNCE's
            :class:`ReflectionCoefficient` as ``components['bounce']``.
        """
        call = self._check_call(
            env, source, receiver, run_mode,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start)
        return self._run_call(env, source, receiver, dataclasses.replace(
            call, engine_request=_BounceKnobs(
                c_low=c_low, c_high=c_high, rmax=rmax)))
