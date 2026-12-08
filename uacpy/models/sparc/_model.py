"""The :class:`SPARC` engine class: its knobs, its declarations and the
protocol hooks that refuse, validate, resolve, write, launch, read and
assemble one SPARC run."""

import dataclasses
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Optional, Sequence, Union

import numpy as np

from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, UnsupportedFeatureError,
)
from uacpy.core.results import PhaseReference
from uacpy.core.run_settings import Notice, OutputSpec, RunMode
from uacpy.io.grn_reader import read_grn_file
from uacpy.io.oalib_reader import read_rts_file
from uacpy.io.oalib_writer import (
    write_sparc_env_file, write_sparc_source_time_series,
    reject_unsupported_ssp_interp,
    reject_biological_edges_under_neighbour_interp, reject_coarse_at_mesh,
    single_profile_ssp_interp, SOURCE_TYPE_CODE as _SOURCE_TYPE_CODE,
)
from uacpy.models._band import BandResolution
from uacpy.models._spec import EngineTraits, ModelSpec
from uacpy.models._window import c_low_floor_notice, resolve_window
from uacpy.models._launch import (
    AT_RECEIVER_MOVED_NOTE, BinarySearch, require_output, run_prt_binary,
)
from uacpy.models.base import (
    DEFAULT_RUN_TIMEOUT, PropagationModel, _host_options,
)
from uacpy.models.sparc._extract import (
    _output_times, launch_receiver, require_deck_time_grid,
    scale_to_unit_source_level, stack_traces, warn_on_truncated_window,
)
from uacpy.models._band import (
    ARRIVALS_RECORD_FACTOR, BAND_EDGE_KNOBS, arrivals_record, pulse_length,
)
from uacpy.models.sparc._plan import (
    _LOOPED_TIME_SERIES_MODES, check_knobs,
    checked_n_mesh,
    lossless_march_notice, profile_speed_bounds, range_alias_notice,
    refuse_too_few_wavenumbers, reject_halfspace_bottom,
    reject_oversized_snapshot, reject_reflection_table_bottom,
    refuse_band_pass_overflow, resolve_n_time_samples, resolve_rmax,
    resolve_run_bases, SPARC_C_HIGH_UNBOUNDED,
)
from uacpy.models.sparc._pulse import (
    _validate_pulse_type, band_limit_notice, deck_frequency,
    frequencies_span_notice, resolve_pulse_band, resolve_pulse_type,
    short_series_notice, source_series_rows,
)
from uacpy.models.sparc._settings import SparcSettings
from uacpy.core.engine_defaults import (
    SPARC_CONSISTENT_MASS, SPARC_CONVECTION_VELOCITY, SPARC_IMPLICITNESS,
    SPARC_OUTPUT_MODE,
)
from uacpy.models._extract import (
    attach_output_paths, mask_unresolvable_depths, stamp_result,
)
from uacpy.models._checks import (
    require_timeseries_signal, total_media_depth, warn_ignored_run_kwargs,
)


class SPARC(PropagationModel):
    """Time-marched wavenumber-integration model: SPARC marches a source pulse in time.

    ``run`` (``TIME_SERIES`` only) returns a :class:`~uacpy.Field` of received
    pressure, Pa from a unit source at 1 m; its ``frequencies``
    hold the deck frequency, its ``band`` the pulse band.

    Parameters
    ----------
    executable : str or Path, optional
        ``sparc.exe``, made absolute at construction. Default is None: the one
        in ``uacpy/bin``.
    c_low : float, optional
        Lowest phase speed, m/s, positive, below ``c_high``. Default is None:
        0.90 x the slowest speed of any medium.
    c_high : float, optional
        Highest phase speed, m/s, positive. Default is None: 1e7 m/s.
    n_mesh : int or sequence of int, optional
        Mesh points per medium (a total), one count or one per medium, water
        first; 0 is AT's automatic mesh. Default is None:
        20 points per wavelength at ``freq_max``, at least 10.
    interp_ssp : {'linear', 'n2linear', 'pchip', 'spline'}, optional
        Sound-speed interpolation, written as given. Default is None:
        ``'linear'``.
    output_mode : {'R', 'D', 'S'}, optional
        Output geometry: one launch per receiver depth (``'R'``) or range
        (``'D'``), or one grid snapshot (``'S'``). Default is ``'R'``.
    pulse_type : str, optional
        Four-letter pulse code: shape (``PRASHNGFBM``), post-process, sign,
        filter; shapes ``'F'`` / ``'B'`` march ``source_waveform``. Default is
        None: ``'FN+B'`` with a ``source_waveform``, else ``'PN+B'``.
    n_time_samples : int, optional
        Output samples over ``[0, time_max]``, at least 2. Default is None:
        ``floor(8 freq_max time_max) + 2``.
    march_start : float, optional
        Time the march begins, s, at most 0; output times do not move. Default
        is -0.1.
    courant_factor : float, optional
        Factor on the stable time step, positive; at most 1 unless
        ``implicitness`` is 0.25 or more. Default is 0.999.
    consistent_mass : float, optional
        The deck's ``ALPHA``, finite: 0 a lumped, 1 a consistent mass matrix.
        Default is None: 0.0.
    implicitness : float, optional
        The deck's ``BETA``, finite: 0 explicit, 0.25 implicit and
        unconditionally stable. Default is None: 0.0.
    convection_velocity : float, optional
        The deck's convection velocity ``V``, m/s, finite. Default is None: 0.0.
    max_launches : int, optional
        Cap, at least 1, on the launches of ``'R'`` (one per receiver depth) or
        ``'D'`` (one per range). Default is None: no cap.
    rmax_factor : float, optional
        ``RMax``, the range period of the wavenumber sum, over the farthest
        receiver range ``r``; at least 1. Default is None:
        ``RMax = r + 1.2 c_fast time_max``.
    freq_min : float, optional
        Low edge of the pulse band, Hz, at least 0. Default is None: the span
        of a Source's frequencies, the waveform's band, or 0 for a canned pulse.
    freq_max : float, optional
        High edge of the pulse band, Hz, positive, above ``freq_min``. Default
        is None: the Source's span, the waveform's band, or a canned pulse's
        support on deck frequency ``f``: ``2f`` for ``'R'``, ``2.5f`` for
        ``'A'``, else ``3f``.
    carrier_frequency : float, optional
        The deck's one frequency, Hz, positive, for attenuation and a canned
        pulse. Default is None: the centre of the Source's frequencies.
    window_sound_speed : float, optional
        Speed, m/s, positive, sizing the automatic record ``time_max``.
        Default is None: the slowest speed of ``env.ssp``.
    timeout : float or None, optional
        Wall-clock limit per launch, s; None for none. Default is 600.0.
    use_tmpfs : bool, optional
        Work in a RAM-backed directory; refused beside ``work_dir``. Default is
        False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'``, or ``'debug'``. Default is False:
        warnings and errors only.
    work_dir : str or Path, optional
        Directory for the run's files. Default is None: a temporary one per
        run.
    cleanup : bool, optional
        Delete the run's files when it returns. Default is None: only a
        directory uacpy created.
    collapse : dict, optional
        Collapse method per feature SPARC does not read, over the package
        defaults. Default is None.

    Raises
    ------
    ConfigurationError
        A knob out of range: ``value.not_a_number``, ``knob.not_a_number``
        (``courant_factor=None``), ``knob.not_finite``,
        ``knob.not_positive``, ``knob.negative``, ``knob.not_a_whole_count``,
        ``knob.not_boolean``, ``c_low.not_below_c_high`` and
        ``freq_min.not_below_freq_max`` (both also at run, against a derived
        bound); at run, ``band_knob.beside_source_band``. Without a code: an
        unknown ``output_mode`` or ``pulse_type``, a positive ``march_start``,
        ``courant_factor`` past 1 under ``implicitness`` below 0.25,
        ``rmax_factor`` below 1, a non-finite ``consistent_mass``,
        ``implicitness`` or ``convection_velocity``; at run, a half-space
        seabed, an unknown
        ``interp_ssp``, a waveform the pulse cannot take (beside a canned
        ``pulse_type``; for ``'F'`` / ``'B'`` missing, not 1-D, under two
        samples or over the point cap), ``n_time_samples`` under 2, a band-pass
        index overflow, fewer than two wavenumbers, a mesh off the binary's
        limits, a snapshot over the free memory.
    UnsupportedFeatureError
        ``feature.unsupported``, at run: ``COHERENT_TL``, a reflection-table
        seabed, ``interp_ssp='quad'``, a looped axis over ``max_launches``.
    ExecutableNotFoundError
        ``executable.not_found``: the binary missing or not executable.
    ModelExecutionError
        The binary fails or exceeds ``timeout``.

    Warns
    -----
    FallbackWarning
        A feature collapsed (shear, roughness, range dependence); attenuation,
        ignored by the march; a lone ``sample_rate`` beside a canned pulse;
        ``window_sound_speed`` or ``max_launches`` unused; a Source band, which
        sets only the pulse band's edges.
    ValidityWarning
        ``c_low`` above the slowest speed at a source and a receiver;
        receivers below the mesh, returned NaN.
    NumericsWarning
        An output grid whose Nyquist is under ``freq_max``; a trace ringing at
        the record's end; a range alias inside the record; a pulse band cut
        short; a waveform shorter than ``1/(freq_max - freq_min)``; a snapshot
        over half the free memory.

    See Also
    --------
    uacpy.PropagationModel.run : The run protocol and the refusals every engine shares.
    Scooter : The same finite-element solver per frequency, with attenuation.

    Examples
    --------
    >>> import uacpy
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(acoustic_type='rigid'))
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[1000.0, 2000.0])
    >>> engine = uacpy.SPARC().run_settings(env, source, receiver).engine
    >>> engine.pulse_type, engine.freq_max, engine.time_max
    ('PN+B', 300.0, 4.0)
    >>> engine.n_time_samples, engine.rmax
    (9602, 9200.0)
    """

    # Declarative metadata (see PropagationModel / ModelSpec). SPARC:
    # range-independent time-marched FFP. Honours a multi-layer fluid
    # bottom; elastic_media is False because the march reads cp alone, so
    # shear is collapsed to fluid up front with the uniform warning. Single
    # solve over the spectrum →
    # mean SSP / median bottom column represent the path.
    spec = ModelSpec(
        # The native time series only: a CW level extracted from the pulse
        # march is not quantitative, so no TL mode is offered.
        modes=(RunMode.TIME_SERIES,),
        supports={'layered_bottom'},
        traits=EngineTraits(
            # TopOpt position 4 writes env.absorption into the deck, but the
            # march drops every imaginary sound speed (sparc.f90:221, see the
            # class docstring), so the engine does not honour it.
            consumes_volume_absorption=False,
            # The note on ReadSzRz's moved-receiver .prt line.
            prt_line_notes=(AT_RECEIVER_MOVED_NOTE,),
            # Meshes through the sediment stack.
            receivers_reach_sediment=True,
            # None: the base notices state how a grid derived from the pulse
            # folds a late arrival onto a record ``1/Δf`` long, and SPARC
            # marches in time over its own ``[0, time_max]`` record, folding
            # nothing. SPARC states its own band
            # (:meth:`_resolve_engine_settings`).
            announced_band_modes=frozenset(),
            # ``output_duration`` is the end of SPARC's own record
            # (``time_max``), not zero padding of the pulse, so the time
            # settings keep the pulse unpadded — the series STSFIL carries.
            pads_pulse_to_output_duration=False,
        ),
    )
    provenance_id = 'acoustics_toolbox'

    #: The settings' ``n_mesh`` is one count per medium; unpinned, it is
    #: derived from the environment and band top of the call, and the pulse
    #: band edges from the span of a multi-frequency Source, so a model
    #: rebuilt from the settings derives them again from its own call
    #: (:meth:`from_run_settings`) instead of pinning them beside that
    #: Source, which is refused; a pinned knob is replayed as given.
    _UNPINNED_FIELDS = frozenset({'n_mesh', 'freq_min', 'freq_max'})

    #: The pulse band the deck carries: a Source listing several
    #: frequencies is the band itself.
    _BAND_KNOBS = BAND_EDGE_KNOBS

    _BINARIES = MappingProxyType({
        'sparc': BinarySearch(('sparc.exe',), ('oalib',),
                              'Acoustics-Toolbox/Scooter'),
    })

    outputs = MappingProxyType({
        RunMode.TIME_SERIES: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TIME_DOMAIN_NATIVE.value),
    })

    def __init__(
        self,
        *,
        executable: Optional[Path] = None,
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
        n_mesh: Optional[Union[int, Sequence[int]]] = None,
        interp_ssp: Optional[str] = None,
        output_mode: str = SPARC_OUTPUT_MODE,
        pulse_type: Optional[str] = None,
        n_time_samples: Optional[int] = None,
        march_start: float = -0.1,
        courant_factor: float = 0.999,
        consistent_mass: Optional[float] = None,
        implicitness: Optional[float] = None,
        convection_velocity: Optional[float] = None,
        max_launches: Optional[int] = None,
        rmax_factor: Optional[float] = None,
        freq_min: Optional[float] = None,
        freq_max: Optional[float] = None,
        carrier_frequency: Optional[float] = None,
        window_sound_speed: Optional[float] = None,
        timeout: Optional[float] = DEFAULT_RUN_TIMEOUT,
        use_tmpfs: bool = False,
        verbose: Union[bool, str] = False,
        work_dir: Optional[Path] = None,
        cleanup: Optional[bool] = None,
        collapse: Optional[Dict[str, str]] = None,
    ):
        """Store and check the knobs; the class docstring documents them.
        """
        super().__init__(**_host_options(locals()))

        self.c_low = c_low
        self.c_high = c_high
        self.n_mesh = n_mesh
        self.interp_ssp = interp_ssp
        self.output_mode = output_mode
        self.pulse_type = (None if pulse_type is None
                           else _validate_pulse_type(pulse_type))
        self.n_time_samples = n_time_samples
        self.march_start = march_start
        self.courant_factor = courant_factor
        self.consistent_mass = consistent_mass
        self.implicitness = implicitness
        self.convection_velocity = convection_velocity
        self.max_launches = max_launches
        self.rmax_factor = rmax_factor
        # Pulse band (``freq_min``/``freq_max``) and ``window_sound_speed`` (used for
        # the travel-time window when ``output_duration`` is unset) default to
        # ``None`` and are resolved at ``run()`` time (see
        # :func:`~uacpy.models.sparc._pulse.resolve_pulse_band` and
        # :func:`~uacpy.models.sparc._plan.profile_speed_bounds`).
        self.freq_min = float(freq_min) if freq_min is not None else None
        self.freq_max = float(freq_max) if freq_max is not None else None
        # Kept as given: check_knobs refuses a non-number with its code.
        self.carrier_frequency = carrier_frequency
        self.window_sound_speed = (
            float(window_sound_speed) if window_sound_speed is not None else None
        )
        self._check_knobs()

        # Run modes, capability flags and collapse defaults come from the
        # class-level ``spec`` (applied by PropagationModel.__init__).
        self._exe = self._resolve_executable(
            executable, lambda: self._find_binary('sparc'),
        )

    @property
    def _supported_source_types(self) -> frozenset:
        """The source geometries a run honours, read off ``output_mode`` at
        each run (the knob can be reassigned): only the snapshot (``'S'``)
        runs a Hankel transform, so only it honours every geometry; the
        range- and depth-native ``'R'`` / ``'D'`` take the spec's."""
        if vars(self).get('output_mode') == 'S':
            return frozenset(_SOURCE_TYPE_CODE)
        return vars(self)['_spec_source_types']

    @_supported_source_types.setter
    def _supported_source_types(self, value) -> None:
        # The base applies the spec's geometries here in ``__init__``.
        vars(self)['_spec_source_types'] = frozenset(value)

    def _refuse_run_mode(self, run_mode) -> None:
        """Refuse ``COHERENT_TL`` by name, so the refusal points at a model
        that does compute CW TL; the generic run-mode error can only list
        SPARC's own modes."""
        if run_mode == RunMode.COHERENT_TL:
            raise UnsupportedFeatureError(
                model_name='SPARC',
                feature=(
                    'RunMode.COHERENT_TL — SPARC is a time-marched FFP for '
                    '"transient sources, that is, pulses" (doc/sparc.htm), '
                    'whose outputs are the .RTS receiver time series and the '
                    ".GRN Green's function, and the "
                    'CW field extracted from them is not quantitative '
                    '(no contour offset on the wavenumber sum, a grid sized '
                    'for the whole pulse band, and a per-wavenumber band-pass '
                    'that a scalar source-spectrum deconvolution cannot undo)'
                ),
                alternatives=[
                    'Scooter for wavenumber-integration CW transmission loss',
                    'Kraken for normal-mode CW transmission loss',
                    'SPARC with run_mode=TIME_SERIES for its native p(t)',
                ],
            )

    # ── stage 2: the carriers SPARC cannot run ─────────────────────────

    def _check_time_series_request(self, call) -> None:
        """Stage 2: the waveform pair of the pulse SPARC marches, and the
        run keywords a pinned knob overrides.

        A pulse read from STSFIL (``pulse_type`` opening with ``'F'`` /
        ``'B'``, or unpinned with a ``source_waveform``) needs a usable
        waveform pair (:meth:`_require_source_time_series`); a canned pulse
        ignores a lone ``sample_rate``, with a warning. The deck carries one
        pulse, one band and one record, so a run keyword that sets what a
        pinned knob already pins is refused, naming both: a
        ``source_waveform`` beside a pinned canned ``pulse_type``. (A Source
        band beside both pinned band edges is refused by
        :meth:`_validate_engine`.) The record end is ``run(output_duration=)``
        alone. A missing pair is
        legal for a canned pulse, so the synthesising engines' rule (a
        TIME_SERIES run needs a pulse) does not apply.
        """
        kw = call.kwargs
        pulse, _origin = resolve_pulse_type(kw['source_waveform'],
                                            pulse_type=self.pulse_type)
        if pulse[0] in 'FB':
            self._require_source_time_series(kw['source_waveform'],
                                             kw['sample_rate'])
        elif kw['source_waveform'] is not None:
            raise ConfigurationError(
                f"SPARC(pulse_type={self.pulse_type!r}) pins a canned pulse "
                f"and run(source_waveform=) gives a waveform to march; the "
                f"deck carries one pulse (PULSE(1:1), doc/sparc.htm), so the "
                f"two contradict each other.",
                remediation=(
                    "Drop source_waveform= to march the canned pulse, or "
                    "leave pulse_type unset (or pass one opening with 'F') "
                    "to march the waveform."))
        else:
            warn_ignored_run_kwargs(
                self.model_name, call.mode,
                reason=(
                    "SPARC builds p(t) from its native pulse_type over its "
                    "own time grid at source.frequencies"
                ),
                sample_rate=kw['sample_rate'],
            )

    def _check_knobs(self) -> None:
        """Refuse a knob no run could use
        (:func:`~uacpy.models.sparc._plan.check_knobs`)."""
        check_knobs(c_low=self.c_low, c_high=self.c_high,
                    output_mode=self.output_mode,
                    pulse_type=self.pulse_type,
                    march_start=self.march_start, freq_min=self.freq_min,
                    freq_max=self.freq_max,
                    courant_factor=self.courant_factor,
                    max_launches=self.max_launches, n_mesh=self.n_mesh,
                    n_time_samples=self.n_time_samples,
                    rmax_factor=self.rmax_factor,
                    window_sound_speed=self.window_sound_speed,
                    carrier_frequency=self.carrier_frequency,
                    consistent_mass=self.consistent_mass,
                    implicitness=self.implicitness,
                    convection_velocity=self.convection_velocity)

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2: the refusals of carriers SPARC cannot run — on the
        projected environment, so ``validate_inputs`` refuses what ``run``
        refuses.

        - a half-space seabed
          (:func:`~uacpy.models.sparc._plan.reject_halfspace_bottom`);
        - a reflection-table seabed (``'file'`` / ``'precalc'``);
        - an ``interp_ssp`` the SPARC deck cannot carry.

        A pinned ``freq_min`` / ``freq_max`` beside a Source listing several
        frequencies is refused before this (:attr:`_BAND_KNOBS`): the deck
        carries one band, the span of those frequencies.
        """
        reject_halfspace_bottom(env)
        reject_reflection_table_bottom(env)
        reject_unsupported_ssp_interp('SPARC', self.interp_ssp)
        reject_biological_edges_under_neighbour_interp(
            'SPARC', env, self.interp_ssp)

    def _require_source_time_series(self, source_waveform,
                                    sample_rate) -> None:
        """Refuse the waveform pair of a pulse read from STSFIL; returns
        nothing. The series STSFIL carries is the run's
        ``settings.time.source_waveform``
        (:func:`~uacpy.models._band.time_settings`).

        Raises :class:`ConfigurationError` when a pulse read from STSFIL
        (a ``pulse_type`` opening with ``'F'`` / ``'B'``) is run without
        both ``source_waveform`` and ``sample_rate``, when the waveform is
        not one real finite series, or when it has fewer than two samples
        (``tslib/sourceMod.f90:47`` takes the step as ``TF(2) - TF(1)``).
        The value checks are the shared
        :func:`~uacpy.models._checks.require_timeseries_signal` ones.
        """
        pulse, _origin = resolve_pulse_type(source_waveform,
                                            pulse_type=self.pulse_type)
        letter = pulse[0]
        if source_waveform is None or sample_rate is None:
            raise ConfigurationError(
                f"SPARC(pulse_type={pulse!r}): the leading "
                f"{letter!r} makes the binary read its source time series "
                f"from a file (tslib/sourceMod.f90:44-46), so run() needs "
                f"both source_waveform (a 1-D pressure series) and "
                f"sample_rate (Hz); got source_waveform="
                f"{'None' if source_waveform is None else 'given'}, "
                f"sample_rate={sample_rate!r}.",
                remediation=(
                    f"SPARC(pulse_type={pulse!r}).run(env, source, "
                    f"receiver, source_waveform=pulse, sample_rate=fs), or a "
                    f"canned pulse_type such as 'PN+B'."
                ),
            )
        require_timeseries_signal(
            self.model_name, RunMode.TIME_SERIES, source_waveform, sample_rate)
        waveform = np.atleast_1d(np.asarray(source_waveform))
        if waveform.ndim != 1:
            raise ConfigurationError(
                f"SPARC: source_waveform must be a 1-D series (it is written "
                f"once per source depth into STSFIL); got shape "
                f"{waveform.shape}.",
                remediation="source_waveform=np.ravel(pulse)",
            )
        if waveform.size < 2:
            raise ConfigurationError(
                f"SPARC: source_waveform has {waveform.size} sample(s); the "
                f"binary takes its time step from the first two "
                f"(tslib/sourceMod.f90:47, TF(2) - TF(1)).",
                remediation="Pass a series of at least 2 samples.",
            )

    # ── stage 3: the settings of the deck ──────────────────────────────

    def _requested_frequencies(self, mode, source, time):
        """The Source's frequencies when it lists several (their span sets
        the pulse band), or ``None``: the band is resolved with the record it
        pads the pulse to, in :meth:`_resolve_engine_settings`, and
        :meth:`_marched_frequencies` then records the result's
        ``frequencies``. SPARC states its band itself, so no notice."""
        frequencies = np.atleast_1d(np.asarray(source.frequencies,
                                               dtype=float))
        if frequencies.size == 1:
            return BandResolution(None)
        return BandResolution(frequencies)

    def _marched_frequencies(self, settings):
        """What the result carries: ``[deck_frequency]``, the frequency the
        deck reads — SPARC marches in time, not over frequency bins; the band
        edges are ``settings.engine.freq_min`` / ``freq_max`` and the result's
        :attr:`~uacpy.core.results.Field.band`."""
        return np.array([settings.engine.deck_frequency])

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None) -> SparcSettings:
        """Stage 3: every setting of the deck(s), resolved once from the
        projected ``env``, and the refusals of a deck SPARC cannot run.

        Refused: an STSFIL series over the binary's point cap, a looped axis
        over a pinned ``max_launches``,
        ``n_time_samples < 2``, a band-pass index past the INTEGER range
        (``refuse_band_pass_overflow``), fewer than two wavenumbers, a
        snapshot table over the memory this host has free, a mesh over
        ``sparc.f90``'s static storage.
        """
        time = settings.time
        pulse, pulse_type_origin = resolve_pulse_type(time.source_waveform,
                                                 pulse_type=self.pulse_type)
        run_bases = resolve_run_bases(receiver, output_mode=self.output_mode,
                                      max_launches=self.max_launches)

        r_ref = float(receiver.ranges.max())

        # Time output window (s), anchored on the farthest receiver (r_ref)
        # — not on rmax, a wavenumber-sampling knob (Δk ≈ 2π/RMax) derived
        # from this window below.
        #
        # The auto window is the shared TIME_SERIES rule (as on every
        # engine with output_duration unset, decision 2026-10-24 #41):
        # ARRIVALS_RECORD_FACTOR times the record that holds the arrivals
        # the inputs bound and the pulse (_band.arrivals_record), opened at
        # emission, where SPARC's march starts: to r_ref at the slowest
        # speed the profile carries, plus the run's source_waveform (a
        # canned wavelet's length is not counted). That is an estimate, not
        # a bound on the last arrival: in a guide the tail is set by the
        # slowest modal GROUP velocity, which goes to zero at cutoff, and
        # SPARC's vacuum/rigid boundaries (sparc.f90:101-104) leave that
        # tail undamped. An arrival past time_max is simply absent from p(t)
        # with nothing in the output to say so, hence the post-run
        # ``warn_on_truncated_window`` check on the trace that comes back.
        # ``window_sound_speed`` pins the speed; DEFAULT_SOUND_SPEED is only
        # the fallback for an environment that declares no usable speed at
        # all. The record keeps the speed the window was sized at (None when
        # run(output_duration=) sets it).
        c_slow, c_fast = profile_speed_bounds(env,
                                              window_sound_speed=self.window_sound_speed)
        if time.output_duration is not None:
            time_max, time_max_origin = (time.output_duration,
                                   'run(output_duration=…)')
            window_sound_speed = None
        else:
            pulse_duration = (0.0 if time.source_waveform is None
                              else pulse_length(time.source_waveform,
                                                time.sample_rate))
            bound = arrivals_record(receiver.ranges, pulse_duration, 0.0,
                                    c_max=c_fast, c_min=c_slow, t_start=0.0)
            time_max = 0.0 if bound is None else bound.estimated_record
            window_sound_speed = c_slow
            time_max_origin = (
                f"{ARRIVALS_RECORD_FACTOR:g} × the record from emission to "
                f"the farthest receiver's arrival at "
                + ("SPARC(window_sound_speed=…)"
                   if self.window_sound_speed is not None
                   else "the slowest SSP speed")
                + " plus the pulse")

        # RMax is the range period of SPARC's direct Δk sum (Δk ≈ 2π/RMax);
        # unpinned, it keeps the range replica out of [0, time_max]
        # (``resolve_rmax``). Every launch of the 'R' / 'D' loops shares
        # it, so all of them share one output time grid.
        rmax, margin, margin_origin = resolve_rmax(
            r_ref, c_fast, time_max, rmax_factor=self.rmax_factor)

        # The band the deck marches, measured on the pulse padded to that
        # record (one decider, which also says where each edge came from).
        deck, deck_origin = deck_frequency(source,
                                           carrier=self.carrier_frequency)
        band = resolve_pulse_band(
            deck, settings.frequencies, time, time_max,
            pinned_f_min=self.freq_min, pinned_f_max=self.freq_max,
            pulse_type=self.pulse_type, model_name=self.model_name,
            deck_name=('carrier_frequency'
                       if self.carrier_frequency is not None
                       else 'source.frequencies[0]'))
        freq_min, freq_max = band.freq_min, band.freq_max
        notices = [frequencies_span_notice(band, settings.frequencies,
                                           deck, deck_origin)]
        # A knob the caller set that this run does not read gets a notice:
        # ``window_sound_speed`` sizes only the automatic ``time_max``, and
        # ``max_launches`` caps only the looped 'R' / 'D' axes.
        if (self._caller_set('window_sound_speed')
                and time.output_duration is not None):
            notices.append(Notice(
                "window_sound_speed not used",
                f"{self.model_name}: window_sound_speed="
                f"{self.window_sound_speed!r} is not used: it sizes the "
                f"automatic time_max, and time_max is {time_max_origin}.",
                FallbackWarning))
        if self._caller_set('max_launches') and self.output_mode == 'S':
            notices.append(Notice(
                "max_launches not used",
                f"{self.model_name}: max_launches={self.max_launches!r} is "
                f"not used: output_mode='S' runs one snapshot launch, and "
                f"the cap applies to the looped axis of 'R' and 'D'.",
                FallbackWarning))
        n_source_depths = (1 if settings.depth_loop == 'per_depth' else
                           int(np.atleast_1d(np.asarray(source.depths)).size))
        sts_samples, sts_rows = source_series_rows(
            pulse, time.source_waveform, n_source_depths)
        notices.append(short_series_notice(
            pulse, time.source_waveform, time.sample_rate, freq_min,
            freq_max))
        notices.append(range_alias_notice(rmax, r_ref, c_fast, time_max))

        n_time_samples, grid_notice = resolve_n_time_samples(freq_max, time_max,
                                               n_time_samples=self.n_time_samples)
        notices.append(grid_notice)

        # Refuse a wavenumber count the binary cannot march. sparc.f90:116
        # computes Nk = INT( 1000.0*RMax_km*(kMax-kMin)/(2π) ) with
        # kMin = 2π·fMin/cHigh and kMax = 2π·fMax/cLow, which reduces to
        # rmax·(fMax/cLow − fMin/cHigh). Nk <= 0 runs the march loop
        # (sparc.f90:269) zero times, so every output comes back all-zero at
        # exit 0, and :265 reads k(Nk) out of bounds first. Nk = 1 is a
        # single-sample spectrum; require >= 2, the floor bounce.f90's own
        # tabulation needs (Deltak divides by NkTab - 1 at :172).
        # An inverted window (one pinned bound past the derived other) is
        # refused here, before ReadEnvironmentMod.f90:135 stops the binary.
        window = resolve_window(env, c_low=self.c_low, c_high=self.c_high,
                                c_high_unbounded=SPARC_C_HIGH_UNBOUNDED,
                                model_name='SPARC')
        c_low_res, c_high_res = window.c_low, window.c_high
        refuse_band_pass_overflow(
            pulse, freq_max=freq_max, c_low=c_low_res, c_high=c_high_res,
            deck_frequency=deck,
            sts_rows=sts_rows, sample_rate=time.sample_rate)
        nk = int(rmax * (freq_max / c_low_res - freq_min / c_high_res))
        refuse_too_few_wavenumbers(nk, rmax, freq_min, freq_max, c_low_res,
                                   c_high_res)
        notices.append(c_low_floor_notice(
            env, source, receiver, c_low_res, run_mode=settings.run_mode,
            model_name='SPARC', spectrum='wavenumbers',
            edge_text=("the top of its wavenumber grid, k_max = "
                      "2π·f_max/c_low for the whole band (sparc.f90:112)"),
            wavenumber_edge=2.0 * np.pi * freq_max / c_low_res,
            unset_text=" (0.90 × the slowest speed of the problem)"))
        notices.append(reject_oversized_snapshot(
            receiver, nk, n_time_samples, output_mode=self.output_mode))
        notices.append(band_limit_notice(band))
        notices.append(lossless_march_notice(env))
        if self.n_mesh is not None:
            reject_coarse_at_mesh('SPARC', self.n_mesh, env, deck)
        n_mesh = checked_n_mesh(env, freq_max, pinned_n_mesh=self.n_mesh)

        notices = [n for n in notices if n is not None]
        return SparcSettings(
            pulse_type=pulse,
            pulse_type_origin=pulse_type_origin,
            deck_frequency=deck,
            deck_frequency_origin=deck_origin,
            freq_min=freq_min, freq_max=freq_max,
            freq_min_origin=band.freq_min_origin, freq_max_origin=band.freq_max_origin,
            time_max=time_max, time_max_origin=time_max_origin,
            window_sound_speed=window_sound_speed,
            n_time_samples=int(n_time_samples),
            rmax=rmax,
            rmax_factor=margin,
            rmax_factor_origin=margin_origin,
            c_low=c_low_res, c_high=c_high_res,
            c_low_origin=window.c_low_origin,
            c_high_origin=window.c_high_origin,
            n_wavenumbers=nk,
            n_mesh=n_mesh,
            interp_ssp=single_profile_ssp_interp(self.interp_ssp),
            output_mode=self.output_mode,
            run_bases=run_bases,
            march_start=float(self.march_start),
            courant_factor=float(self.courant_factor),
            consistent_mass=float(
                SPARC_CONSISTENT_MASS if self.consistent_mass is None
                else self.consistent_mass),
            implicitness=float(
                SPARC_IMPLICITNESS if self.implicitness is None
                else self.implicitness),
            convection_velocity=float(
                SPARC_CONVECTION_VELOCITY if self.convection_velocity is None
                else self.convection_velocity),
            sts_samples=sts_samples,
            sts_rows=sts_rows,
            notices=tuple(n for n in notices if n is not None),
        )

    # ── stage 4: decks, launches, outputs ──────────────────────────────

    def _n_launches(self, settings) -> int:
        """One launch per receiver depth (``'R'``), per receiver range
        (``'D'``), or one (``'S'``): one per ``settings.engine.run_bases``
        entry."""
        return len(settings.engine.run_bases)

    def _write_input(self, inputs) -> Path:
        """Stage 4, per launch: the SPARC deck of launch ``inputs.launch``,
        written by :func:`~uacpy.io.oalib_writer.write_sparc_env_file` from
        the resolved settings, preceded on the first launch by ``STSFIL``
        when the pulse is read from file.

        One STSFIL per work directory: ``sparc.f90:525`` calls SOURCE in
        every output mode's march, and ``sourceMod.f90:97`` opens the fixed
        name in the cwd — the work directory every launch of the R/D loops
        shares.

        SPARC extends ReadEnvironmentMod format with:
        - Output mode in TopOpt (5th character: R=horizontal, D=vertical, S=snapshot)
        - Limited bottom types (only vacuum and rigid, no halfspace)
        - Time-domain pulse parameters
        - Time output parameters
        - Integration parameters
        """
        settings = inputs.settings
        engine = settings.engine
        work_dir = inputs.work_dir
        if engine.sts_rows and inputs.launch == 0:
            write_sparc_source_time_series(
                work_dir / 'STSFIL', inputs.source,
                settings.time.source_waveform, settings.time.sample_rate,
                engine.sts_rows)
        deck = work_dir / f'{engine.run_bases[inputs.launch]}.env'
        receiver, _value = launch_receiver(inputs)
        # The deck's frequency record holds one value, the centre of the
        # Source's frequencies (engine.deck_frequency); a Source band sets
        # only the pulse band edges, which frequencies_span_notice says.
        write_sparc_env_file(
            deck, inputs.env, dataclasses.replace(
                inputs.source,
                frequencies=np.array([engine.deck_frequency])),
            receiver,
            interp_ssp=self.interp_ssp,
            output_mode=engine.output_mode,
            n_mesh=engine.n_mesh,
            rmax=engine.rmax,
            c_low=engine.c_low, c_high=engine.c_high,
            pulse_type=engine.pulse_type,
            freq_min=engine.freq_min, freq_max=engine.freq_max,
            n_time_samples=engine.n_time_samples,
            time_max=engine.time_max,
            march_start=engine.march_start, courant_factor=engine.courant_factor,
            consistent_mass=engine.consistent_mass,
            implicitness=engine.implicitness,
            convection_velocity=engine.convection_velocity,
        )
        return deck

    def _launch(self, inputs, deck: Path) -> None:
        """Stage 4, per launch: run ``sparc.exe`` on ``deck`` — one receiver
        depth (``'R'``), one receiver range (``'D'``), or the whole grid
        (``'S'``)."""
        engine = inputs.settings.engine
        n = len(engine.run_bases)
        if engine.output_mode == 'S':
            self._log("Computing snapshot (whole field per output time)...")
        else:
            spec = _LOOPED_TIME_SERIES_MODES[engine.output_mode]
            if inputs.launch == 0:
                self._log(spec['opening'].format(n=n))
            _receiver, value = launch_receiver(inputs)
            self._log(spec['step'].format(i=inputs.launch + 1, n=n,
                                          value=value))
        self._run_sparc(deck.stem, inputs.work_dir)

    def _run_sparc(self, base_name: str, work_dir: Path):
        """
        Run SPARC as a subprocess (600 s timeout by default).

        Delegates to ``PropagationModel._run_subprocess`` (which raises the
        child stack limit — required because ``MARCH`` declares twelve
        automatic ``COMPLEX(NTot1)`` arrays, ``sparc.f90:354-355``, which
        gfortran puts on the stack). On failure, appends the ``.prt`` tail to
        the raised ``ModelExecutionError`` for easier diagnosis. Override via
        the ``timeout`` constructor kwarg.
        """
        run_prt_binary(
            self._launch_context(), [str(self._exe), base_name], work_dir,
            base_name, stale_outputs=('.grn', '.rts'))

    def _read_output(self, inputs, deck: Path):
        """Stage 4, per launch: the snapshot ``.grn`` as
        :func:`~uacpy.io.grn_reader.read_grn_file` returns it
        (``output_mode='S'``), or the launch's :func:`read_rts_file` record,
        checked to carry the deck's output time grid.

        A missing or empty file means the binary died silently; the raised
        error carries the ``.prt`` tail with the actual cause.
        """
        engine = inputs.settings.engine
        work_dir = inputs.work_dir
        base_name = deck.stem
        if engine.output_mode == 'S':
            grn_file = require_output(
                self.model_name, [work_dir / f'{base_name}.grn'],
                what='a snapshot file (.grn)',
                prt_base=base_name, work_dir=work_dir,
            )
            return read_grn_file(grn_file)
        rts_file = require_output(
            self.model_name, [work_dir / f'{base_name}.rts'],
            what='a time-series file (.rts)',
            prt_base=base_name, work_dir=work_dir,
        )
        rts_data = read_rts_file(rts_file)
        require_deck_time_grid(
            rts_data, _output_times(engine.time_max, engine.n_time_samples), work_dir,
            base_name, model_name=self.model_name)
        return rts_data

    # ── stage 5: the result ────────────────────────────────────────────

    def _to_result(self, inputs, deck: Path, raw):
        """Stage 5: ``p(z, r, t)`` on the deck's output time grid — the
        per-launch traces stacked (``'R'`` / ``'D'``) or the snapshot
        transformed onto the receiver ranges (``'S'``) — at the package's
        unit-source level
        (:func:`~uacpy.models.sparc._extract.scale_to_unit_source_level`),
        stamped
        with ``frequencies = [deck_frequency]`` (the frequency the deck
        reads; SPARC has no frequency bins) and the marched band as
        ``band = (freq_min, freq_max)``, with depths below the modelled
        media masked."""
        settings = inputs.settings
        engine = settings.engine
        source = inputs.source
        env = inputs.env
        band = (engine.freq_min, engine.freq_max)
        if engine.output_mode == 'S':
            result = raw.snapshot_to_time_field(
                np.atleast_1d(inputs.receiver.ranges),
                source_type=source.source_type,
            )
            stamp_result(
                self.model_name, self.model_source, result, source,
                backend='sparc',
                frequencies=settings.frequencies,
                phase_reference=settings.output.phase_reference)
            result = result.replace(band=band)
        else:
            # One launch hands over its record, several their list.
            runs = raw if isinstance(raw, list) else [raw]
            result = stack_traces(inputs, runs, band=band,
                                  model_name=self.model_name,
                                  provenance=self.model_source)
        attach_output_paths(
            result, inputs.work_dir, engine.run_bases[0],
            primary_files=(
                ('grn_file', '.grn'),
                ('rts_file', '.rts'),
            ),
            cleanup=self.cleanup,
        )
        pinned = settings.time.output_duration is not None
        warn_on_truncated_window(
            result, pinned_by=engine.time_max_origin if pinned else None)
        self._log("Simulation complete")
        scale_to_unit_source_level(result, env, source)
        return mask_unresolvable_depths(
            self.model_name, result, inputs.receiver, total_media_depth(env))
