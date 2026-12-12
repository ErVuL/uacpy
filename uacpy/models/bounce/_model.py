"""The :class:`Bounce` engine class: its knobs, its declarations and
the protocol hooks that validate, resolve, write, launch and read one BOUNCE
deck."""

from pathlib import Path
from types import MappingProxyType
from typing import Dict, Optional, Sequence, Union

import numpy as np

from uacpy.models._band import frequencies_text
from uacpy.models._launch import (
    BinarySearch, attach_prt_tail, require_output, run_prt_binary,
)
from uacpy.models.base import (
    DEFAULT_RUN_TIMEOUT, PropagationModel, _host_options,
)
from uacpy.core.source import VALID_SOURCE_TYPES
from uacpy.models._spec import (
    _SINGLE_FREQUENCY_MODES, EngineTraits, ModelSpec,
)
from uacpy.core.run_settings import Notice, OutputSpec, RunMode
from uacpy.core.acoustics.boundaries import critical_angle_deg
from uacpy.core.boundary import BoundaryType
from uacpy.core.results import PhaseReference, ReflectionCoefficient
from uacpy.models._defaults import DEFAULT_C_MIN
from uacpy.models._knobs import whole_counts
from uacpy.core.exceptions import (
    ConfigurationError,
    FallbackWarning,
    ModelExecutionError,
    UnsupportedFeatureError,
)
from uacpy.models._window import refuse_inverted_window
from uacpy.io.refl_io import (
    read_reflection_coefficient, dedupe_reflection_file, _scale_irc_impedance,
)
from uacpy.io import oalib_writer
from uacpy.io.oalib_writer import (
    reject_unsupported_ssp_interp, single_profile_ssp_interp,
    write_bounce_input_file,
)
from uacpy.models.bounce._plan import (
    check_knobs, refuse_precalc_seabed,
    refuse_too_few_angles, refuse_unsized_table,
    c_low_above_the_water_notice, resolve_c_high, resolve_c_low,
    resolve_n_mesh,
    resolve_rmax, tabulated_angle_count,
)
from uacpy.models.bounce._settings import BounceSettings
from uacpy.models._extract import attach_output_paths, result_kwargs

# BOUNCE always writes both tables, so both are cleared before a launch — but a
# tabulated seabed makes one of them an *input* too: write_bottom_section stages
# the user's table there and misc/RefCoef.f90:39 ('F' -> .brc) / :94 ('P' ->
# .irc) open it with STATUS='OLD' before ComputeReflectionCoefficient rewrites
# it. That one must survive the pre-launch sweep. A 'precalc' seabed (.irc) is
# refused before the launch (``Bounce._validate_engine``), so only the .brc is
# ever staged.
_STAGED_TABLE_SUFFIX = {'file': '.brc'}
_BOUNCE_OUTPUTS = ('.brc', '.irc')

# File root of every deck and table one run writes.
_BASE_NAME = 'bounce_run'


class Bounce(PropagationModel):
    """Plane-wave reflection model: BOUNCE tabulates a layered seabed's reflection coefficient.

    ``run`` (``REFLECTION``, the only mode) returns a
    :class:`~uacpy.ReflectionCoefficient` over grazing angle at the Source's one
    frequency, and writes the ``.brc`` / ``.irc`` tables that a pinned
    ``work_dir`` keeps (``result.metadata['brc_file']``).

    Parameters
    ----------
    executable : str or Path, optional
        The ``bounce`` binary, made absolute at construction. Default is None:
        the one in ``uacpy/bin``.
    c_low : float, optional
        Lowest phase speed tabulated, m/s, positive, below ``c_high``; above the
        seafloor water speed the table starts above 0°. Default is None:
        ``min(1400, min(env.ssp))``.
    c_high : float, optional
        Highest phase speed tabulated, m/s; a finite value stops the table at
        ``acos(c0 / c_high)``. Default is None: 1e9 m/s, the full 0-90° span.
    rmax : float, optional
        Range, m, positive, the angular sampling is sized for; refused beside
        ``n_angles``. Default is None: ``receiver.range_max``, or 10 km at 0.
    n_angles : int, optional
        Angles the deck tabulates (``NkTab``), at least 2; it sets ``rmax``.
        Default is None: the count ``rmax`` gives.
    n_mesh : int or sequence of int, optional
        Points per sediment medium, one count or one per medium; 0 is the
        reader's 20 per wavelength. Default is None: 100 per wavelength of each
        medium's slowest wave, at least 100.
    interp_ssp : {'linear', 'n2linear', 'pchip', 'spline'}, optional
        Sound-speed interpolation of the sediment media; ``'quad'`` is refused.
        Default is None: ``'linear'``.
    use_tmpfs : bool, optional
        Work in a RAM-backed directory; refused beside ``work_dir``. Default is
        False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'`` (logs the resolved ``rmax``), or
        ``'debug'``. Default is False: warnings and errors only.
    work_dir : str or Path, optional
        Directory for the run's files; pin it to keep the tables. Default is
        None: a temporary one per run, removed with its tables.
    cleanup : bool, optional
        Delete the run's files when it returns. Default is None: only a
        directory uacpy created.
    timeout : float or None, optional
        Wall-clock limit per launch, s; None for none. Default is 600.0.
    collapse : dict, optional
        Collapse method per feature Bounce does not read (range dependence),
        over the package defaults. Default is None.

    Raises
    ------
    ConfigurationError
        A knob out of range: ``value.not_a_number``, ``knob.not_finite``,
        ``knob.not_positive``, ``knob.not_a_whole_count``, ``knob.not_boolean``,
        ``c_low.not_below_c_high`` (again at run, against a derived bound);
        ``choice.unknown``: at run, an unknown ``interp_ssp``, and
        ``interp_ssp='analytic'``, the Munk curve hard-coded in
        ``misc/munk.f90``; ``attenuation.above_ceiling``: at run, a seabed
        attenuation the deck writes over the AT solvers' 54.6 dB/λ.
        Without a code: ``n_angles`` beside ``rmax``; at run, a Source of
        several frequencies, ``receiver=None``
        with neither ``rmax`` nor ``n_angles``, an ``n_angles`` no ``RMax``
        the deck carries gives, fewer
        than two angles, an ``n_mesh`` under the reader's floor or not one per
        medium.
    UnsupportedFeatureError
        ``feature.unsupported``: ``interp_ssp='quad'``; at run, a ``'precalc'``
        seabed.
    ExecutableNotFoundError
        ``executable.not_found``: the binary missing or not executable.
    ModelExecutionError
        The binary fails or exceeds ``timeout``.

    Warns
    -----
    FallbackWarning
        A feature collapsed (a range-dependent bottom to its median column);
        any ``env.absorption``, which a BOUNCE deck omits with the water;
        ``n_mesh`` or ``interp_ssp`` over a bare half-space.
    ValidityWarning
        ``c_low`` above the water speed at the seafloor, naming the first
        tabulated angle.

    See Also
    --------
    uacpy.PropagationModel.run : The run protocol and the refusals every engine shares.
    uacpy.OASR : Reflection over a band of frequencies, and transmission.
    Bellhop : Reads the ``.brc`` table, and runs BOUNCE itself over a layered seabed.
    uacpy.ReflectionCoefficient : The ``REFLECTION`` result.

    Notes
    -----
    Rows below the water speed read back as one, so a table can hold fewer
    than ``n_angles`` angles. The ``.brc`` feeds Bellhop, Scooter and Kraken
    (``krakenc``); the ``.irc`` feeds Kraken and Scooter.

    Examples
    --------
    >>> import uacpy
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1600.0, shear_speed=400.0,
    ...                                     density=1.8, attenuation=0.2,
    ...                                     shear_attenuation=0.5))
    >>> source = uacpy.Source(depths=50.0, frequencies=50.0)
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[5000.0])
    >>> bounce = uacpy.Bounce()
    >>> bounce.run_settings(env, source, receiver).engine.n_angles
    178
    >>> type(bounce.run(env, source, receiver)).__name__
    'ReflectionCoefficient'
    """

    # ``consumes_volume_absorption`` stays at the default False: the deck
    # omits the water column and ``env.absorption`` with it
    # (``write_bounce_input_file``), so no law reaches the engine. The flag
    # also gates the lossless-water notice, which would quote ``rmax`` as a
    # propagation distance where it sizes the table's angular resolution.

    # Declarative metadata read and validated by PropagationModel. BOUNCE
    # emits only plane-wave reflection coefficients; it consumes layered and
    # elastic seabed columns natively (so those env shapes are *not*
    # collapsed) but handles no range dependence. It produces ONE BRC used
    # across the whole receiver-range axis, so a range-dependent bottom is
    # reduced to its most-representative single column (median).
    spec = ModelSpec(
        modes=(RunMode.REFLECTION,),
        supports={'layered_bottom', 'elastic_media'},
        # Reflection coefficients are independent of source geometry, so
        # rejecting one would break reusing a Source across models.
        source_types=VALID_SOURCE_TYPES,
        traits=EngineTraits(
            none_receiver_modes=frozenset({RunMode.REFLECTION}),
            # A reflection coefficient: no water column is marched.
            surface_at_first_ssp_depth=False,
            # BOUNCE writes one frequency into the ``.env`` and returns one
            # table, so its REFLECTION takes a single frequency; the base
            # rule refuses a multi-frequency Source (OASR's REFLECTION
            # sweeps, so the mode stays out of the package-wide set).
            single_frequency_modes=(_SINGLE_FREQUENCY_MODES
                                    | {RunMode.REFLECTION}),
        ),
    )
    provenance_id = 'acoustics_toolbox'

    _BINARIES = MappingProxyType({
        'bounce': BinarySearch(('bounce',), ('oalib',),
                               'Acoustics-Toolbox/Kraken'),
    })

    #: The settings' ``n_angles`` is the count the deck tabulates, which
    #: follows from the recorded ``rmax``; as a knob it would re-derive
    #: ``rmax`` instead (:meth:`from_run_settings`).
    _UNPINNED_FIELDS = frozenset({'n_angles'})
    # The .brc table as ``misc/RefCoef.f90`` reads it back: |R| and a phase
    # in the travelling-wave convention every AT consumer applies.
    outputs = MappingProxyType({
        RunMode.REFLECTION: OutputSpec(
            'ReflectionCoefficient',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value),
    })
    def __init__(
        self,
        *,
        executable: Optional[Path] = None,
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
        rmax: Optional[float] = None,
        n_angles: Optional[int] = None,
        n_mesh: Optional[Union[int, Sequence[int]]] = None,
        interp_ssp: Optional[str] = None,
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
        self.interp_ssp = interp_ssp

        self.c_low = c_low
        self.c_high = c_high
        self.rmax = rmax
        self.n_angles = n_angles
        self.n_mesh = n_mesh
        self._check_knobs()

        # Run modes and capability flags come from the
        # class-level ``spec`` (applied by PropagationModel.__init__).
        self._exe = self._resolve_executable(
            executable, lambda: self._find_binary('bounce'),
        )

    def _multi_frequency_refusal(self, mode, source) -> Exception:
        """The base rule's refusal of a multi-frequency Source, naming
        Bounce's remedies (it has no broadband mode)."""
        src_freqs = np.atleast_1d(source.frequencies)
        return ConfigurationError(
            f"Bounce tabulates the reflection coefficient at one "
            f"frequency; got {len(src_freqs)}: "
            f"{frequencies_text(src_freqs)}. Loop "
            f"over single-frequency Sources, or use OASR for a "
            f"multi-frequency reflection sweep."
        )

    def _check_knobs(self) -> None:
        """Refuse a knob no run could use
        (:func:`~uacpy.models.bounce._plan.check_knobs`), and
        ``interp_ssp='quad'``: BOUNCE meshes only the seabed stack —
        write_bounce_input_file emits no water column and no .ssp — so the
        range-dependent 'quad' scheme has no file to read and ERROUTs at
        NMedia. UnsupportedFeatureError, the type every AT wrapper raises
        for 'quad' (oalib_writer.reject_unsupported_ssp_interp). Run at
        construction and again by every run (stage 2)."""
        if self.interp_ssp is not None and str(self.interp_ssp).lower() in (
                'q', 'quad', 'quadratic'):
            raise UnsupportedFeatureError(
                'Bounce',
                "interp_ssp='quad' — BOUNCE reflection decks carry no water "
                "column, so no .ssp file is written for the quad scheme to "
                "read and the binary stops at NMedia",
                alternatives=["'linear' (default)", "'n2linear'", "'pchip'",
                              "'spline'"],
                alternatives_label='SSP interpolations',
            )
        check_knobs(c_low=self.c_low, c_high=self.c_high,
                    rmax=self.rmax, n_angles=self.n_angles)
        # The deck's NPTS is a point count per medium, 0 handing the mesh to
        # the reader (doc/bounce.htm).
        whole_counts('Bounce', 'n_mesh', self.n_mesh, 0)

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2: the refusals of carriers BOUNCE cannot run — on the
        projected environment, so ``validate_inputs`` refuses what ``run``
        refuses.

        - ``receiver=None`` with nothing else to size the table
          (``rmax`` and ``n_angles`` both unset);
        - a ``'precalc'`` (``.irc``) seabed, which the binary cannot re-read
          and rewrite in one launch;
        - an ``interp_ssp`` the BOUNCE deck cannot carry (an unknown name,
          ``'analytic'``), the deck writer's own refusal;
        - an attenuation past the Acoustics-Toolbox ceiling in the seabed
          media the deck writes, the deck writer's own refusal (the deck
          omits the water column and the surface).
        """
        refuse_unsized_table(receiver, rmax=self.rmax,
                             n_angles=self.n_angles)
        refuse_precalc_seabed(self.model_name, env)
        reject_unsupported_ssp_interp('Bounce', self.interp_ssp)
        oalib_writer._refuse_attenuation_past_at_ceiling(
            env, self.model_name, bounce=True)

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None) -> BounceSettings:
        """Stage 3: every setting of the deck, resolved once, and the
        refusals of a deck BOUNCE cannot run.

        ``c_low`` reads the environment as given (``given_env``; see
        :func:`~uacpy.models.bounce._plan.resolve_c_low`), and everything
        else the projected ``env`` the deck is written from. Refused: a
        window with ``c_low`` at or above ``c_high``, fewer than two
        tabulated angles, a ``c_low`` above the water speed at the
        seafloor, a sediment layer that needs more mesh than one medium
        holds.
        """
        c_low = resolve_c_low(given_env, c_low=self.c_low)
        c_high, c_high_origin = resolve_c_high(self.c_high)
        refuse_inverted_window('Bounce', c_low, c_high,
                               c_low=self.c_low, c_high=self.c_high,
                               c_high_origin=c_high_origin)
        frequency = float(np.atleast_1d(source.frequencies)[0])
        rmax, rmax_origin = resolve_rmax(
            receiver, frequency, c_low, n_angles=self.n_angles,
            rmax=self.rmax, c_high=c_high)
        self._log(f"rmax = {rmax:.1f} m (from {rmax_origin})")
        n_angles = tabulated_angle_count(rmax, frequency, c_low,
                                         c_high=c_high)
        # NkTab is bounded below only. No upper cap: the binary holds four
        # NkTab-length tables (xTab/fTab/gTab/ITab, bounce.f90:52) — tens of
        # bytes per tabulated angle, ~5 MB at a count whose Green's-function
        # cube costs Scooter gigabytes (the sibling Scooter guards with
        # ``scooter._plan.reject_oversized_green_cube``) — and refuses a
        # failed allocation itself through its IAllocStat test.
        refuse_too_few_angles(n_angles, frequency, c_low, rmax=rmax,
                              rmax_origin=rmax_origin, c_high=c_high)
        self._log(f"NkTab = {n_angles} tabulated angles", level='debug')
        seabed_type = env.bottom.halfspace_at(range=0.0).acoustic_type
        n_mesh = resolve_n_mesh(env, frequency, self.n_mesh)
        self._log(f"mesh points per medium = {n_mesh}", level='debug')
        notices = [c_low_above_the_water_notice(env, c_low)]
        if env.absorption is not None:
            # Every law acts in the water, which a BOUNCE deck omits
            # (write_bounce_input_file writes no TopOpt(4) letter either).
            notices.append(Notice(
                "env.absorption not used",
                f"{self.model_name}: env.absorption "
                f"({type(env.absorption).__name__}) is not used: it acts in "
                f"the water, and a BOUNCE deck omits the water column.",
                FallbackWarning))
        if self._caller_set('n_mesh') and not n_mesh:
            notices.append(Notice(
                "n_mesh not used",
                f"{self.model_name}: n_mesh={self.n_mesh!r} is not used: the "
                f"seabed is a bare half-space, and BOUNCE meshes the sediment "
                f"layers only.", FallbackWarning))
        if self._caller_set('interp_ssp') and not n_mesh:
            notices.append(Notice(
                "interp_ssp not used",
                f"{self.model_name}: interp_ssp={self.interp_ssp!r} is not "
                f"used: the seabed is a bare half-space, so the BOUNCE deck "
                f"carries no sediment medium whose speeds it interpolates "
                f"(the deck omits the water column).", FallbackWarning))
        return BounceSettings(
            c_low=c_low,
            c_low_origin=('Bounce(c_low=…)' if self.c_low is not None else
                          f"min({DEFAULT_C_MIN:g}, min(env.ssp))"),
            c_high=c_high,
            c_high_origin=c_high_origin,
            rmax=rmax,
            rmax_origin=rmax_origin,
            n_angles=n_angles,
            n_mesh=tuple(n_mesh),
            interp_ssp=single_profile_ssp_interp(self.interp_ssp),
            staged_table_suffix=_STAGED_TABLE_SUFFIX.get(seabed_type),
            notices=tuple(n for n in notices if n is not None),
        )

    def _write_input(self, inputs) -> Path:
        """Stage 4: the BOUNCE deck, written by
        :func:`~uacpy.io.oalib_writer.write_bounce_input_file` from the
        resolved settings.

        BOUNCE uses the KRAKEN ENV format plus ``cLow``/``cHigh`` and
        ``RMax`` (in km, converted from ``rmax``). It does NOT call
        ``ReadSzRz``: its Fortran driver reads only TopOpt, SSP, BotOpt,
        cLow/cHigh, RMax, so the deck carries no source or receiver depth
        block and ``inputs.receiver`` is not read here.
        """
        deck = inputs.work_dir / f'{_BASE_NAME}.env'
        self._log(f"Writing input file: {deck}")
        engine = inputs.settings.engine
        write_bounce_input_file(
            deck, inputs.env, inputs.source,
            interp_ssp=self.interp_ssp,
            n_mesh=list(engine.n_mesh),
            c_low=engine.c_low,
            c_high=engine.c_high,
            rmax=engine.rmax,
            verbose=self.verbose,
        )
        return deck

    def _launch(self, inputs, deck: Path) -> None:
        """Stage 4: run ``bounce`` on the deck through the shared
        binary-launch helper. The table a ``'file'`` seabed staged next to
        the deck as input (``inputs.settings.engine.staged_table_suffix``, see
        :data:`_STAGED_TABLE_SUFFIX`) is kept out of the stale-output sweep,
        so the binary can still read it."""
        self._log("Running...")
        base_name = deck.stem
        staged = inputs.settings.engine.staged_table_suffix
        run_prt_binary(
            self._launch_context(), [str(self._exe), base_name],
            inputs.work_dir, base_name,
            stale_outputs=tuple(s for s in _BOUNCE_OUTPUTS if s != staged))

    def _read_output(self, inputs, deck: Path) -> ReflectionCoefficient:
        """Stage 4: the ``.brc`` table as
        :func:`~uacpy.io.refl_io.read_reflection_coefficient` returns it,
        after the two corrections the tables need where they are made."""
        base_name = deck.stem
        work_dir = inputs.work_dir
        # A missing or empty .brc means the binary died silently; the
        # raised error carries the .prt tail with the actual cause.
        brc_file = require_output(
            self.model_name, [work_dir / f'{base_name}.brc'],
            what='a reflection-coefficient table (.brc)',
            prt_base=base_name, work_dir=work_dir,
        )
        # Normalise the raw BOUNCE table before it is read back into the
        # ReflectionCoefficient result: bellhopcuda's strict monotonicity
        # check rejects the duplicate near-zero angles bounce.f90 emits when
        # many high-c samples round to the same kx, and the phase column
        # needs unwrapping because the incrementing branch of the Fortran's
        # own unwrap (Kraken/bounce.f90:219) cannot fire. Staging repeats
        # this for the consumer's copy; the rewrite is idempotent.
        dedupe_reflection_file(brc_file)
        # The .irc's g column carries the deck's density scale, which is
        # relative to the water's; the consumer applies it on the
        # absolute scale, so it is rescaled once, here, where the file
        # is made (see _scale_irc_impedance).
        irc_file = work_dir / f'{base_name}.irc'
        if irc_file.exists() and irc_file.stat().st_size > 0:
            _scale_irc_impedance(irc_file, float(inputs.env.water_density))

        self._log(f"Reading output: {brc_file}")
        table = read_reflection_coefficient(str(brc_file))
        if table.angles_deg.size == 0:
            # The deck asked for n_angles rows and the binary wrote none:
            # that is an outcome of the run, not a bad configuration, so
            # it is a ModelExecutionError carrying the .prt tail the
            # message points at.
            engine = inputs.settings.engine
            exc = ModelExecutionError(
                self.model_name, return_code=0, stdout=None,
                stderr=(
                    f"Bounce produced an empty reflection-coefficient "
                    f"table — {brc_file.name} has no angle rows, although "
                    f"the deck asked for {engine.n_angles} (RMax = "
                    f"{engine.rmax:g} m, from {engine.rmax_origin})."
                ),
            )
            attach_prt_tail(exc, work_dir, base_name)
            raise exc
        return table

    def _to_result(self, inputs, deck: Path,
                   raw: ReflectionCoefficient) -> ReflectionCoefficient:
        """Stage 5: the :class:`ReflectionCoefficient` — ``theta`` (grazing
        angles, degrees), ``R`` (magnitude) and ``phi`` (phase, radians) in
        the phase convention of ``inputs.settings.output`` — and, when the
        work directory outlives the run, the ``brc_file`` / ``irc_file`` paths
        a consumer reads through ``acoustic_type='file'`` / ``'precalc'``.
        The deck's window and RMax are the run settings'
        (``run_settings.engine``), and the table carries its compressional
        critical angle (:func:`_critical_angle_deg`) as
        ``critical_angle_deg``."""
        settings = inputs.settings
        engine = settings.engine
        table = ReflectionCoefficient(
            angles_deg=raw.angles_deg,
            magnitude=raw.magnitude,
            phase=raw.phase,
            critical_angle_deg=_critical_angle_deg(inputs.env, engine),
            **result_kwargs(
                self.model_name, self.model_source, inputs.source,
                frequencies=float(settings.frequencies[0]),
                phase_reference=settings.output.phase_reference,
            ),
        )
        attach_output_paths(
            table, inputs.work_dir, deck.stem,
            primary_files=(
                ('brc_file', '.brc'),
                ('irc_file', '.irc'),
            ),
            cleanup=self.cleanup,
        )
        self._log("Simulation complete")
        return table


def _critical_angle_deg(env, engine) -> Optional[float]:
    """The table's compressional critical grazing angle,
    ``arccos(c0 / c_p)`` (Jensen et al., *Computational Ocean Acoustics*,
    sect. 1.6.1), from the speeds the deck states: ``c0`` its top
    half-space, the water at the seafloor
    (:func:`~uacpy.io.oalib_writer.write_bounce_input_file`), which
    ``bounce.f90:186-187`` takes as the reference speed, and ``c_p`` the
    seabed half-space's. NaN for a half-space slower than the water (sect.
    1.6.1: "a critical angle only exists when the sound speed of the second
    medium is higher than that of the first"); ``None`` for a deck with
    sediment media (``engine.n_mesh`` not empty), whose apparent critical
    angle moves with frequency (sect. 1.6.3, Fig. 1.26: "from around 33.6°
    at low frequencies to 14.6° at high frequencies"), and for a seabed with
    no compressional speed (vacuum, rigid, a tabulated file)."""
    halfspace = env.bottom.halfspace_at(range=0.0)
    if (engine.n_mesh or not BoundaryType.from_string(
            halfspace.acoustic_type).is_geoacoustic):
        return None
    c0 = float(np.atleast_1d(env.ssp.sound_speed_at(float(env.depth)))[0])
    return critical_angle_deg(float(halfspace.sound_speed), c0)
