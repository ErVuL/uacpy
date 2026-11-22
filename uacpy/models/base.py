"""Base class for acoustic propagation models.

:class:`PropagationModel` holds the contracts every wrapper in
:mod:`uacpy.models` inherits, grouped as: construction + spec application,
run-mode / run-kwarg resolution, broadband and time-series grid derivation,
work-dir setup and logging, input validation, the ``compute_*`` convenience
wrappers, executable lookup and subprocess launch, environment projection,
output-path bookkeeping, result stamping, depth policy, ``__repr__`` (a
binary's ``.prt`` is read by :mod:`uacpy.models._launch`).

The module-level code these read lives beside this module, one concern per
module: the collapse policy and the roughness helpers
(:mod:`~uacpy.models._projection`), :class:`~uacpy.models._spec.ModelSpec`
(:mod:`~uacpy.models._spec`), the TIME_SERIES grid a pulse implies
(:mod:`~uacpy.models._band`), the work directory and its
:class:`~uacpy.models._workspace.FileManager` (:mod:`~uacpy.models._workspace`),
the binary launch (:mod:`~uacpy.models._launch`), the source-depth stack
(:mod:`~uacpy.models._stacking`), the level conventions
(:mod:`~uacpy.models._conventions`), the notices a run states once
(:mod:`~uacpy.models._notices`), what a result records of how it was
computed (:mod:`~uacpy.models._extract`), and the introspection behind
``copy`` / ``__repr__`` (:mod:`~uacpy.models._introspect`).

``run()`` itself belongs to :class:`PropagationModel`: it is the template
method that validates the carrier triple, splits a multi-depth ``Source``
into one run per depth (or lets an engine that stacks them natively through),
applies a single source's ``weights`` to the field that comes back, and
stamps the weights on a stack.

Every engine subclasses :class:`PropagationModel` and supplies only the
stage hooks: ``run()`` projects the environment and checks the call (stages 1-2,
the engine's refusals in ``_validate_engine``), resolves every setting once
(stage 3, the engine's in ``_resolve_engine_settings``), then writes the
deck, launches the binary, reads its output and builds the result
(``_write_input``, ``_launch``, ``_read_output``, ``_to_result``) and stamps
it.
"""

import inspect
import warnings
from abc import ABC, ABCMeta, abstractmethod
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import (Any, Dict, List, Mapping, Optional, Self,
                    Tuple, Union)

import numpy as np

from uacpy._log import _log_enabled, log_message
from uacpy.core.environment import Environment
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ProvenanceWarning,
    UnsupportedFeatureError,
)
from uacpy.core.receiver import Receiver
from uacpy.core.results import (
    Arrivals, Covariance, Field, Modes, Rays, ReflectionCoefficient, Replicas,
    Result, ResultStack,
)
from uacpy.core.source import Source
from uacpy.models.provenance import MODEL_PROVENANCE, model_provenance
from uacpy.core.run_settings import (
    OutputSpec, RunMode, RunSettings, TimeSettings, WaveguideSpeeds,
)
from uacpy.models._registry import engines_running
from uacpy.models._band import (
    ESTIMATED_RECORD_ORIGIN, BandResolution, arrivals_record,
    arrivals_record_notice, check_run_frequencies, frequencies_text,
    pad_waveform_to_duration, pulse_length,
    refuse_a_record_shorter_than_the_pulse, refuse_a_record_stated_twice,
    resolve_band, time_settings,
)
from uacpy.models._checks import (
    check_carrier_types, check_run_signature, check_source_depths,
    evaluate_absorption_over_the_band,
    reject_unsupported_run_kwargs, require_timeseries_signal, speed_bounds,
    total_media_depth, validate_geometry, warn_if_the_surface_sits_above_0_m,
    warn_ignored_run_kwargs, warn_receivers_within_a_wavelength,
)
from uacpy.models._extract import (
    _settings_as_run, check_output_contract, run_notes_of, stamp_environment,
)
from uacpy.core._records import _plain
from uacpy.models._knobs import (
    is_positive_finite, is_real_number, read_numeric_knobs,
    refuse_unknown_knob,
)
from uacpy.models._replay import (check_recorded_per_launch,
                                  model_from_run_settings)
from uacpy.models._introspect import (
    _collect_init_params, model_copy, model_repr,
)
from uacpy.models._launch import (
    BinarySearch, LaunchContext, _is_runnable, executable_not_found,
    run_subprocess,
)
from uacpy.models._notices import (
    _INSIDE_RUN, _WARNED_MODEL_PROVENANCE, _warn_if_volume_absorption_is_missing,
)
from uacpy.models._projection import (absent_feature_notices,
                                      environment_projection)
from uacpy.models._spec import _CAPABILITY_FLAGS, EngineTraits, ModelSpec
from uacpy.models._stacking import (
    _slabs_of, refuse_a_weight_the_output_cannot_take, run_depth_loop,
)
from uacpy.models._workspace import (
    FileManager, ScratchPolicy, _effective_work_dir, scratch_subdir,
    setup_file_manager,
)

# ``warnings.warn(..., skip_file_prefixes=USER_FRAME_SKIP)`` reports the first
# frame outside the uacpy library — a warning raised from a nested helper in a
# model, or in an io / core layer a model delegates to, still points at the
# user's ``run()`` / constructor call. Hand-counted ``stacklevel`` cannot do
# that: it breaks the moment a check moves one frame deeper, and collapses
# distinct call sites onto one uacpy line in the warnings module's dedup key.
# The set is defined in ``core`` so io and core layers warn the same way
# without importing a model; :mod:`uacpy.core._warn_frames` carries the rest —
# why ``tests`` / ``examples`` are excluded, and why each directory entry ends
# at a separator.
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.models._host import (
    check_host_parameters, refuse_tmpfs_beside_a_work_dir, set_host_options,
)

#: s — how long one engine launch may run before it is stopped; every
#: engine's ``timeout`` default. uacpy guidance: a wall-clock guard on the
#: host, not a numerical setting — no engine reads a time limit.
DEFAULT_RUN_TIMEOUT = 600.0

#: The traits of a class that declares no spec.
_DEFAULT_TRAITS = EngineTraits()

#: Passes of the TIME_SERIES record estimate (:meth:`PropagationModel.
#: _record_the_arrivals`): the band the padded record derives moves the
#: estimate, so it is sized again on that band until it holds; uacpy
#: guidance, a bound on a Python fixed point (no engine runs), and a record
#: that has not settled by then is said in the record's notice.
_RECORD_SIZING_PASSES = 3

#: The optional keywords of ``run()`` / ``run_settings()`` /
#: ``validate_inputs()``, in signature order.
_RUN_KEYWORDS = ('frequencies', 'source_waveform', 'sample_rate',
                 'output_duration', 't_start')

#: The keywords only a TIME_SERIES run reads.
_TIME_SERIES_KEYWORDS = frozenset({'source_waveform', 'sample_rate',
                                   'output_duration', 't_start'})

#: The stage-4/5 hooks every engine implements, in the order
#: :meth:`PropagationModel._run_engine` calls them.
_STAGE_HOOKS = ('_write_input', '_launch', '_read_output', '_to_result')

#: Every member of :class:`PropagationModel` an engine may override, by the
#: stage that reads it: docs/DEV.md §2.2 lists each with its default and the
#: engines that override it. The four of :data:`_STAGE_HOOKS` are abstract.
_ENGINE_HOOKS = (
    # construction, identity and the rebuilt model
    'model_source', '_check_knobs', '_default_backend', '_repr_backend',
    '_per_launch_knob_values',
    # stage 1: the call's own arguments and the environment the engine reads
    '_default_run_mode', '_default_run_mode_for', '_refuse_run_mode',
    '_normalise_env', '_project_environment',
    # stage 2: the carriers against the resolved mode
    '_check_time_series_request', '_multi_frequency_refusal',
    '_validate_geometry', '_check_source_depths', '_max_receiver_depth',
    '_source_below_domain_note', '_receiver_grid_is_paired',
    '_validate_engine',
    # stage 3: the settings
    '_requested_frequencies', '_record_knob',
    '_resolve_engine_settings', '_announce_engine_settings',
    '_marched_frequencies',
    # stages 4-5: the launches and the result
    '_n_launches', '_prepare_launches', '_resynthesize_at',
) + _STAGE_HOOKS


def _traits_features(traits: EngineTraits) -> frozenset:
    """The capabilities an engine's traits state rather than its spec:
    ``volume_attenuation`` (``consumes_volume_absorption``) and
    ``multi_source_depth`` (a non-empty ``native_multi_depth_modes``)."""
    return frozenset(
        name for name, carried in (
            ('volume_attenuation', traits.consumes_volume_absorption),
            ('multi_source_depth', bool(traits.native_multi_depth_modes)))
        if carried)


@dataclass(frozen=True)
class _RunCall:
    """A run call after its own arguments are checked: the run mode,
    resolved once, the keywords the engine is handed (``t_start`` dropped
    where the mode cannot place a record), and the environment the engine
    runs on: the caller's, projected onto what the engine reads. ``env`` is
    ``None`` until stage 1 projects it
    (:meth:`PropagationModel._check_carriers_of_call`). ``engine_request``
    is what an engine's own entry point asked for beyond :meth:`run`'s
    keywords (the BOUNCE knobs of ``Bellhop.run_with_bounce``), ``None``
    from ``run``."""
    mode: 'RunMode'
    kwargs: Dict[str, object]
    env: Optional['Environment'] = None
    engine_request: object = None


@dataclass(frozen=True)
class StageInputs:
    """What the stage-4/5 hooks of a :class:`PropagationModel` read for one
    launch of its engine.

    Attributes
    ----------
    work_dir : Path
        The launch's work directory: a pinned ``work_dir`` (or its
        ``source_depth_*`` subdirectory), or a fresh temporary one.
    env : Environment
        The environment the engine runs on: the caller's, projected onto
        what the engine reads.
    source : Source
        The source of this launch: one depth of a per-depth loop, the unit
        copy of a weighted one-depth source, or the call's own.
    receiver : Receiver or None
        The call's receiver.
    settings : RunSettings
        The call's resolved settings; ``settings.engine`` holds the
        engine's own.
    launch : int
        Which of the call's :meth:`PropagationModel._n_launches` launches these
        inputs are for, from 0.
    earlier : tuple
        What :meth:`PropagationModel._read_output` returned for the launches
        before this one, in order — a deck that depends on an earlier
        launch's output reads it here. Every launch runs in the same
        ``work_dir``.
    prepared : object
        What :meth:`PropagationModel._prepare_launches` built once for every
        launch of the call (``None`` by default).
    """
    work_dir: Path
    env: 'Environment'
    source: 'Source'
    receiver: Optional['Receiver']
    settings: RunSettings
    launch: int = 0
    earlier: Tuple = ()
    prepared: Any = None


class _ConstructedModel(ABCMeta):
    """Reads every numeric knob of a constructor call by the package's one
    rule for numbers before the constructor runs
    (:func:`~uacpy.models._knobs.read_numeric_knobs`), and marks an engine
    constructed once its whole constructor chain has returned, so
    :meth:`PropagationModel.__setattr__` lets the constructors create
    attributes and refuses an unknown public one afterwards."""

    def __call__(cls, *args, **kwargs):
        args, kwargs = read_numeric_knobs(cls, args, kwargs)
        model = super().__call__(*args, **kwargs)
        vars(model)['_constructed'] = True
        return model

    @property
    def __signature__(cls):
        """The constructor's own parameters, so ``inspect.signature`` and
        ``help`` show the engine's knobs instead of this ``__call__``'s
        ``(*args, **kwargs)``."""
        params = list(inspect.signature(cls.__init__).parameters.values())
        return inspect.Signature(params[1:])


class PropagationModel(ABC, metaclass=_ConstructedModel):
    """
    Abstract base class for acoustic propagation models.

    Provides the common interface and shared utilities (subprocess runner,
    executable lookup, input validation, range-dependent handling) for all
    propagation models.

    :meth:`run` owns the order of a call, and the engine supplies only
    what is its own:

    1. normalise — :meth:`run` checks the call's own arguments and projects
       the environment onto what the engine reads
       (:meth:`_project_environment`, driven by ``spec``), once per call;
    2. validate — the carrier refusals of :meth:`validate_inputs` on the
       projected environment, the engine's own in :meth:`_validate_engine`;
    3. resolve settings — :meth:`_resolve_engine_settings` returns the
       engine's frozen :class:`~uacpy.core.run_settings.EngineSettings` and
       raises the refusals of settings the engine cannot run;
    4. execute — in a fresh work directory, :meth:`_write_input` writes the
       deck with the io writers, :meth:`_launch` runs the binary and
       :meth:`_read_output` reads what it wrote with the io readers;
    5. extract — :meth:`_to_result` builds the result, whose class and
       conventions :func:`~uacpy.models._extract.check_output_contract`
       holds to the engine's
       :attr:`outputs` entry for the mode;
    6. stamp — :meth:`run` records the settings on the result, and the
       environment's ``location``, ``transect``, ``date`` and
       ``data_sources`` (:func:`~uacpy.models._extract.stamp_environment`).

    :meth:`validate_inputs` runs stages 1-3 and :meth:`run_settings`
    returns their record, so both refuse exactly what :meth:`run` refuses
    before it launches. The source-depth loop and the weights are
    :func:`~uacpy.models._stacking.run_depth_loop`'s; each source it hands
    on is one :meth:`_run_engine` call, whose launches share one work
    directory. The four stage hooks are abstract, so a class that does not
    implement them (``PropagationModel``, ``OASES``) is a base, not a model.

    Parameters
    ----------
    use_tmpfs : bool, optional
        Use a RAM-backed filesystem for I/O. Default is False. Refused
        beside a pinned ``work_dir`` (the two contradict each other: a
        named directory cannot be relocated to ``/dev/shm``), at
        construction and through ``.copy(work_dir=…)``.
    verbose : bool or str, optional
        Status-output gate. ``False`` (default) prints only ``WARN`` and
        ``ERROR``. ``True`` or ``'info'`` also prints ``INFO``. ``'debug'``
        additionally prints ``DEBUG`` (per-subprocess command lines,
        grid-resolution choices, etc.). See :mod:`uacpy._log`.
    work_dir : str or Path, optional
        Working directory for files. If ``None``, a temporary directory is
        created per run.
    cleanup : bool, optional
        Delete the run's scratch files when ``run()`` returns. ``None``
        (default) resolves to ``work_dir is None``, i.e. uacpy removes only
        directories it created. ``cleanup=False`` with an unpinned
        ``work_dir`` keeps the temp directory (and the ``*_file`` metadata
        paths that point into it); the caller then owns its removal.
    timeout : float or None, optional
        Wall-clock limit (s) on each binary launch, a positive finite
        number, or ``None`` for no limit (``subprocess``'s own; anything
        else is refused at construction); a run that exceeds it is killed
        and raises :class:`ModelExecutionError` with ``timed_out`` set.
        Default 600.0 (uacpy guidance).
    collapse : dict, optional
        Per-feature policies applied when an environment carries a feature
        this model does not read (``'bathymetry'``, ``'ssp'``,
        ``'bottom_range'``, ``'bottom_layers'``, ``'altimetry'``,
        ``'surface'``, ``'elastic'``); any subset overrides
        ``DEFAULT_COLLAPSE``, and the resolved policy is what
        ``_project_environment`` applies. See :meth:`_project_environment`.
        A key that reduces nothing in a run (the model reads the feature
        natively, or the environment does not have it) gets a
        ``FallbackWarning``.

    Attributes
    ----------
    model_name : str
        Name of the model (class name).
    use_tmpfs : bool
        Whether tmpfs is used.
    verbose : bool or str
        Verbose-output gate (see constructor).
    """

    # The leading positional run() parameters every wrapper must carry, in
    # order. Anything a wrapper adds beyond these must be keyword-only (after
    # a bare ``*``) and no wrapper may use ``**kwargs`` — an unknown keyword
    # has to fail with TypeError at the call site, not be silently swallowed.
    _RUN_POSITIONAL = ('self', 'env', 'source', 'receiver', 'run_mode')

    # Declarative metadata. A concrete model declares a :class:`ModelSpec`
    # (``__init_subclass__`` refuses one without it); the base validates it at
    # class-definition time and applies it in ``__init__`` over the defaults
    # below. What the engine does with the parts of a call the base decides is
    # the spec's ``traits`` (:class:`EngineTraits`), read through
    # :attr:`_traits`.
    spec: Optional['ModelSpec'] = None

    # Provenance/licence: ``id`` of this engine's entry in
    # :data:`uacpy.models.provenance.MODEL_PROVENANCE`. Kept off :class:`ModelSpec`
    # (which is about run behaviour) because provenance is an orthogonal axis —
    # the same separation the data layer keeps between its carriers and
    # :mod:`uacpy.data.sources`. Surfaced via :attr:`provenance` / :attr:`citation`;
    # a ``commercial_use=False`` engine (OASES) warns once at construction.
    provenance_id: Optional[str] = None

    #: What each run mode returns — result class, quantity, unit, phase
    #: convention, coherence — declared once per engine as
    #: ``{RunMode: OutputSpec}``. ``run_settings(...).output`` reads it, and a
    #: run checks every result it builds against it. Empty
    #: on the base.
    outputs: 'Mapping[RunMode, OutputSpec]' = MappingProxyType({})

    #: The binaries the engine launches, by backend — the ``backend=`` value
    #: that runs each, or the engine's name in lower case for a one-binary
    #: engine — and where each is looked for (:class:`BinarySearch`). The
    #: engine's own lookup (:meth:`_find_binary`) and
    #: :func:`uacpy.models.engine_status` read the same entries. Empty on the
    #: base.
    _BINARIES: 'Mapping[str, BinarySearch]' = MappingProxyType({})

    # The capabilities an instance carries, names of
    # :data:`~uacpy.models._spec._CAPABILITY_FLAGS`: set by ``__init__``,
    # then read off the spec by :meth:`_apply_spec`.
    _features: frozenset

    @property
    def _traits(self) -> EngineTraits:
        """This class's :class:`EngineTraits`: ``spec.traits``, or the
        defaults on a class that declares no spec."""
        return self.spec.traits if self.spec is not None else _DEFAULT_TRAITS

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        spec = cls.__dict__.get('spec')
        if spec is not None:
            if not isinstance(spec, ModelSpec):
                raise TypeError(
                    f"{cls.__name__}.spec must be a ModelSpec, got "
                    f"{type(spec).__name__}."
                )
            spec.validate(cls.__name__)
        if cls.provenance_id is not None:
            if cls.provenance_id not in MODEL_PROVENANCE:
                raise ConfigurationError(
                    f"{cls.__name__}.provenance_id = {cls.provenance_id!r} is not a known "
                    f"model source. Valid: {sorted(MODEL_PROVENANCE)}."
                )
        check_host_parameters(cls, inspect.signature(PropagationModel.__init__))
        # (attribute name, function) — the attribute name is what the
        # messages below quote, because a ``run`` declared as a lambda has
        # ``__name__ == '<lambda>'``.
        bodies = ([('run', cls.__dict__['run'])] if 'run' in cls.__dict__
                  else [])
        hooks = [name for name in _STAGE_HOOKS if name in cls.__dict__]
        declares_abstract = any(getattr(value, '__isabstractmethod__', False)
                                for value in cls.__dict__.values())
        if declares_abstract or not (bodies or hooks):
            # Abstract: an intermediate base that leaves the stage hooks to
            # its own subclasses (OASES). Nothing below
            # applies, and the two declarations required of a concrete
            # wrapper are its subclasses' to make.
            return

        # A subclass that defines the stage hooks (or its own ``run``) is
        # a model a user can hold — and both declarations below are
        # load-bearing at that point. Without
        # ``spec`` the class silently takes the base defaults
        # (COHERENT_TL only, no env-shape support, point sources), which are
        # nobody's real answer; without ``provenance_id`` the licence and citation
        # machinery is skipped entirely, so an engine that must warn on use
        # would not (``_warn_restricted_provenance`` returns on a ``None``
        # provenance). Both are checked here rather than at ``__init__`` so a
        # missing declaration fails on import.
        missing = [name for name in ('spec', 'provenance_id')
                   if getattr(cls, name, None) is None]
        if missing:
            seen = ' or '.join([f"{name}()" for name, _ in bodies]
                               + [f"{name}()" for name in hooks])
            raise TypeError(
                f"{cls.__name__} defines {seen} but declares no "
                f"{' or '.join(missing)}. A concrete model must set both: "
                f"``spec = ModelSpec(...)`` for its run modes, env-shape "
                f"support and source geometries, and ``provenance_id = '<id>'`` "
                f"naming its engine in MODEL_PROVENANCE so licence and citation "
                f"metadata reach the user."
            )

        for name, body in bodies:
            check_run_signature(cls, name, body)

    def __setattr__(self, name: str, value) -> None:
        """Assign ``name``; on a constructed engine, a public name it does
        not already carry is refused
        (:func:`~uacpy.models._knobs.refuse_unknown_knob`), since no run
        would read it."""
        if vars(self).get('_constructed'):
            refuse_unknown_knob(self, name)
        super().__setattr__(name, value)

    def __init__(
        self,
        *,
        use_tmpfs: bool = False,
        verbose: Union[bool, str] = False,
        work_dir: Optional[Path] = None,
        cleanup: Optional[bool] = None,
        timeout: Optional[float] = DEFAULT_RUN_TIMEOUT,
        collapse: Optional[Dict[str, str]] = None,
    ):
        self.model_name = self.__class__.__name__
        set_host_options(self, use_tmpfs=use_tmpfs, verbose=verbose,
                         work_dir=work_dir, cleanup=cleanup, timeout=timeout,
                         collapse=collapse)

        # The defaults a class with no spec keeps: one run mode, no
        # capability (:data:`~uacpy.models._spec._CAPABILITY_FLAGS`) but
        # those its traits state, point sources.
        self._supported_modes: List[RunMode] = [RunMode.COHERENT_TL]
        self._features = _traits_features(self._traits)
        self._supported_source_types: frozenset = frozenset({'point'})

        # When the subclass declares a ModelSpec, apply it now (after the
        # defaults above and after ``_user_collapse`` is populated, so the
        # collapse precedence DEFAULT ← spec ← user override holds). An
        # engine whose knob decides a capability reads it off the knob
        # (Bellhop's ``_features``).
        if self.spec is not None:
            self._apply_spec()
        # Independent of spec: a model may declare ``provenance_id`` without one.
        self._warn_restricted_provenance()

    @property
    def model_source(self):
        """The engine's :class:`~uacpy.models.provenance.ModelProvenance` (authorship
        + licence + citation), or ``None`` if the class declares no
        :attr:`provenance_id`."""
        return model_provenance(self.provenance_id)

    @property
    def citation(self) -> str:
        """The engine's bibliographic citation string (``''`` if unknown):
        this engine's own reference where its source entry is shared by
        several engines (:meth:`ModelProvenance.citation_for`)."""
        src = self.model_source
        return src.citation_for(self.model_name) if src is not None else ''

    def _warn_restricted_provenance(self) -> None:
        """Emit a one-time ``ProvenanceWarning`` for a licence-restricted engine.

        Mirrors the non-commercial fetch warning in ``data/`` (CRUST1.0's):
        a ``commercial_use=False`` source — OASES — must never be used
        silently. Deduplicated per source ``id`` per process so a
        parameter sweep warns once, not on every instance.
        """
        src = self.model_source
        if src is None or src.commercial_use or src.id in _WARNED_MODEL_PROVENANCE:
            return
        _WARNED_MODEL_PROVENANCE.add(src.id)
        warnings.warn(
            f"{self.model_name} uses {src.name} ({src.license}). {src.note} "
            f"Cite: {src.citation}",
            ProvenanceWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    def _apply_spec(self) -> None:
        """Install :attr:`spec`'s metadata onto this instance.

        Sets ``_supported_modes`` and ``_features`` from the
        declarative manifest and layers the spec's collapse defaults via
        :meth:`_set_collapse_defaults` (so user overrides still win). The
        spec is already validated in ``__init_subclass__``.
        """
        spec = self.spec
        if spec.modes:
            self._supported_modes = list(spec.modes)
        # The two capabilities the traits state are refused in the spec
        # itself (ModelSpec.validate, at class definition).
        self._features = (frozenset(spec.supports)
                          | _traits_features(self._traits))
        self._supported_source_types = frozenset(spec.source_types)
        if spec.collapse:
            self._set_collapse_defaults(spec.collapse)

    def _set_collapse_defaults(self, defaults: Dict[str, str]) -> None:
        """Install model-specific collapse defaults (``spec.collapse``,
        from :meth:`_apply_spec`).

        Each ``(key, value)`` is applied only when the user did not pass
        an explicit value for ``key`` in ``Model(collapse={...})``, so
        user overrides always win. Use it to express physics-aware
        defaults that differ from the global ``DEFAULT_COLLAPSE``.
        """
        for key, value in defaults.items():
            if key not in self._user_collapse:
                self._collapse[key] = value

    def _resolve_run_mode(
        self,
        run_mode: Optional[Union['RunMode', str]],
        *,
        default: Optional['RunMode'] = None,
    ) -> 'RunMode':
        """Take ``default`` for ``None`` — the model's default mode for the
        call, as :meth:`_default_run_mode_for` decides it, the one place
        that does — and then validate that ``run_mode`` is in
        ``_supported_modes``. Raises :class:`UnsupportedFeatureError`
        otherwise.

        Strings matching a :class:`RunMode` value (e.g. ``'coherent_tl'``)
        are coerced to the corresponding enum member; any other string is
        refused with :class:`ConfigurationError` (naming the member when it
        is a member's name, ``'COHERENT_TL'``).

        A mode the model does not run goes to :meth:`_refuse_run_mode`
        first, so an engine can refuse it with a message of its own.
        """
        if run_mode is None:
            run_mode = default
        if isinstance(run_mode, str):
            try:
                run_mode = RunMode(run_mode)
            except ValueError:
                message = (
                    f"{self.model_name}: run_mode={run_mode!r} must be a "
                    f"RunMode member or its string value, one of "
                    f"{[m.value for m in RunMode]}.")
                named = RunMode.__members__.get(run_mode.upper())
                if named is not None:
                    message += (
                        f" {run_mode!r} is the name of RunMode.{named.name}; "
                        f"pass RunMode.{named.name} or {named.value!r}.")
                raise ConfigurationError(message) from None
        if not self.supports_mode(run_mode):
            self._refuse_run_mode(run_mode)
            runners = engines_running(run_mode)
            raise UnsupportedFeatureError(
                self.model_name,
                str(run_mode) + (f" (run by {', '.join(runners)})"
                                 if runners else ''),
                alternatives=[str(m) for m in self._supported_modes],
                alternatives_label='run modes',
            )
        return run_mode

    def _refuse_run_mode(self, run_mode: 'RunMode') -> None:
        """Engine hook: raise a refusal of ``run_mode`` more specific than
        the generic :class:`UnsupportedFeatureError`, which follows when this
        returns. Called only for a mode this model does not run. The base
        adds nothing."""

    @property
    def supported_modes(self) -> List[RunMode]:
        """List of run modes supported by this model."""
        return self._supported_modes

    def supports_mode(self, mode: RunMode) -> bool:
        """Return True if the model supports ``mode``.

        Parameters
        ----------
        mode : RunMode
            The run mode asked about.
        """
        return mode in self._supported_modes

    @property
    def supported_features(self) -> List[str]:
        """Environment-shape features this *instance* carries into its deck.

        The env-shape twin of :attr:`supported_modes`. Names are the
        ``_CAPABILITY_FLAGS`` vocabulary (``'range_dependent_ssp'``,
        ``'layered_bottom'``, …); a feature listed here survives
        ``_project_environment`` untouched, one that is not is collapsed or
        dropped with a warning.

        Read from the instance, not from ``spec.supports``: a model may
        resolve a flag from its own constructor arguments (``Bellhop`` turns
        ``range_dependent_ssp`` off for ``interp_ssp='linear'``), and the
        class-level declaration cannot know that.
        """
        return sorted(self._features)

    def supports_feature(self, name: str) -> bool:
        """Return True if this instance carries env-shape feature ``name``.

        Parameters
        ----------
        name : str
            An env-shape capability of ``_CAPABILITY_FLAGS``.

        Raises
        ------
        ConfigurationError
            For a name outside ``_CAPABILITY_FLAGS`` — a typo would
            otherwise answer ``False``, which reads as a real "no".
        """
        if name not in _CAPABILITY_FLAGS:
            raise ConfigurationError(
                f"{type(self).__name__}.supports_feature: unknown capability "
                f"{name!r}; expected one of {sorted(_CAPABILITY_FLAGS)}."
            )
        return name in self._features

    def copy(self, **overrides) -> Self:
        """Return a new instance with the same configuration plus ``overrides``.

        A model's knobs are its constructor arguments, so a parameter
        sweep boils down to "instantiate the model again with one knob
        changed." This helper does that without forcing the caller to
        re-type every other argument, and leaves this instance as it is
        (reassigning a knob, ``model.dr = 1.0``, changes this one)::

            base = RAM(dr=2.0, dz=0.5, n_pade=8)
            for dr in (1.0, 2.0, 4.0):
                run_one(base.copy(dr=dr), env, source, receiver)

        Implementation: walks ``__init__`` along the MRO (so the host
        options a subclass declares keyword-only and forwards to
        ``super().__init__`` are included; no engine constructor takes
        ``**kwargs``, :func:`~uacpy.models._host.check_host_parameters`
        refuses one), pulls each parameter's current value off the instance
        (uacpy models store every constructor arg as ``self.<name>``),
        merges ``overrides``, and instantiates.

        Parameters
        ----------
        **overrides
            Keyword arguments to override on the new instance.

        Returns
        -------
        Self
            A fresh instance of the same concrete class. ``Self`` rather than
            ``PropagationModel``: ``OASP(...).copy()`` is an ``OASP``, and
            declaring the base class discards that at every call site.

        Raises
        ------
        ConfigurationError
            If ``overrides`` includes a key that isn't a parameter of
            the constructor.
        """
        return model_copy(self, overrides)

    def run(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: Optional[RunMode] = None,
        *,
        frequencies: Optional[np.ndarray] = None,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> Result:
        """Run the propagation model.

        Every wrapper takes the same first four parameters in the same
        order: the common ``Environment`` / ``Source`` / ``Receiver``
        triple, followed by the optional ``run_mode``.

        Model configuration is the **constructor's knobs** — every model
        knob (e.g. ``RAM(dr=2.0, dz=0.5, n_pade=8)``,
        ``Bellhop(beam_type='B', n_beams=500)``) is a constructor argument
        kept as an attribute of the same name, and none is a ``run()``
        argument. A knob may be reassigned on the instance; this call
        checks every knob again, so the new value is validated here. To
        sweep parameters, instantiate one model per parameter set
        (:meth:`copy`).

        ``run()`` accepts a fixed keyword-only set: ``frequencies``,
        ``source_waveform``, ``sample_rate``, ``output_duration``,
        ``t_start``. ``output_duration`` and ``t_start`` describe the
        TIME_SERIES record the caller wants — its length and the time of its
        first sample, in seconds after emission — and mean that on every
        engine: ``t_start=None`` opens the record just before the earliest
        arrival (Bellhop from the arrivals, the IFFT engines from the range
        and the fastest sound speed). An engine that cannot place its record
        (SPARC, whose output always starts at emission) warns that
        ``t_start`` is ignored. Every
        TIME_SERIES-capable wrapper (Bellhop, Scooter, Kraken,
        OASP, OASSP, RAM) consumes ``source_waveform`` and ``sample_rate``;
        SPARC marches ``source_waveform`` (as its STSFIL series) when its
        ``pulse_type`` is unpinned, and otherwise marches its own pulse.
        ``output_duration`` is the desired output time
        window (seconds); when given, the IFFT-based wrappers zero-pad
        the source waveform internally so the auto-derived broadband
        grid is tight enough (``Δf = 1/output_duration``), and unset they
        estimate it from the inputs (see Parameters), Bellhop
        takes it as its arrival reception's record length, and SPARC
        takes it as the end of its own record, ``time_max``. Models
        with a broadband path consume ``frequencies`` as an explicit
        override for ``source.frequencies``. No other kwargs are accepted —
        passing one raises :class:`TypeError`.

        One rule decides what a keyword the resolved mode does not read
        costs. A keyword that no mode of this model reads (the waveform
        keywords and ``t_start`` on a model without ``TIME_SERIES``,
        ``frequencies`` on one without a broadband path) raises
        :class:`UnsupportedFeatureError`. A keyword the model reads on
        another mode is dropped with a ``FallbackWarning`` — except
        ``frequencies`` passed with a single-frequency ``run_mode`` (the
        TL modes, ``RAYS`` / ``EIGENRAYS`` / ``ARRIVALS``, ``MODES``), which
        raises :class:`ConfigurationError` on every engine except OASP, which
        consumes it — the value pins the frequency sweep its solver always
        runs. A single-frequency run takes its frequency from
        ``source.frequencies``.

        Every setting the call resolves — the run mode, the frequency grid,
        the source-depth loop, the weights, the time-series request — is
        decided once, before anything is launched, and recorded on the
        returned result as ``result.run_settings``.
        :meth:`run_settings` returns the same record without running, and
        :meth:`validate_inputs` raises what this call would raise before
        launching.

        A subclass may override ``run`` to extend it, but the override must
        call ``super().run(...)`` and let it do the running: the argument
        checks, the resolution of the settings, the source-depth loop, the
        weights and the stamp all happen here, and an override that goes
        around them returns results those guarantees do not cover.

        Parameters
        ----------
        env : Environment
            Ocean environment.
        source : Source
            Acoustic source.
        receiver : Receiver
            Receiver grid.
        run_mode : RunMode, optional
            Output type to compute. ``None`` selects the model's natural
            default (typically ``RunMode.COHERENT_TL``), or ``BROADBAND``
            when ``frequencies=`` has more than one element on a model with
            that mode (a ``Source`` listing several frequencies does not
            switch it). Each wrapper's :attr:`supported_modes` lists what it
            accepts.
        frequencies : array-like, optional
            Keyword-only. Explicit broadband frequency grid (Hz), overriding
            ``source.frequencies`` for models with a broadband path.
        source_waveform : array-like, optional
            Keyword-only. Source time series for ``RunMode.TIME_SERIES``
            synthesis (consumed with ``sample_rate``).
        sample_rate : float, optional
            Keyword-only. Sample rate (Hz) of ``source_waveform``.
        output_duration : float, optional
            Keyword-only. Desired output time-window length (s); IFFT-based
            wrappers zero-pad so ``Δf = 1/output_duration``. A TIME_SERIES
            result's ``frequencies`` stamp is that same grid, so it changes
            when ``output_duration`` does — it records the frequencies the
            engine actually propagated for this call, not a property of the
            environment. Unset, the IFFT-based wrappers (Kraken, Scooter,
            RAM, OASP, OASSP) run once on a record estimated from the
            inputs:
            :data:`~uacpy.models._band.ARRIVALS_RECORD_FACTOR` (3, uacpy
            guidance) times the record that holds the arrivals the inputs
            bound — from just before the nearest receiver range at the
            fastest speed of the waveguide to the farthest at the slowest,
            plus the pulse (the start is Jensen et al., *Computational Ocean
            Acoustics*, sect. 8.2.1.3, eq. 8.15, ``t_min ≤ r/c_max``; the end
            is uacpy's bound from the inputs). One run on it held the
            response in 58 of 63 measured cases; the fold warning measured
            on the trace says
            when it is short and names a longer ``output_duration`` (the
            same section finds the window at short range "by trial and
            error"). ``run_settings.time.output_duration`` /
            ``output_duration_origin`` record the record used. SPARC, whose
            record opens at emission, takes the same factor times the record
            from emission to that latest arrival as its ``time_max``. A value
            set here is the record, passed as given; the trace's ``time``
            axis holds the record synthesised, ``1/Δf`` of the grid, which a
            ``FallbackWarning`` states when it differs (OASP's and OASSP's
            own power-of-two ladder; a pulse band of fewer than 9 bins on
            the record, subdivided so it resolves an arrival). On the IFFT
            wrappers a band the call names — ``frequencies=``, a
            multi-element ``Source.frequencies``, RAM's ``record_duration`` —
            fixes the record, ``1/Δf``, so a value beside it is refused,
            naming both.
        t_start : float, optional
            Keyword-only. Time (s after emission) of the first sample of the
            TIME_SERIES record; ``None`` opens it just before the earliest
            arrival.

        Returns
        -------
        result : Result
            One of the typed :mod:`uacpy.core.results` subclasses
            (``Field``, ``Arrivals``, ``Modes``, …) determined by
            ``run_mode`` and the model. When ``source`` carries several
            depths, a field mode (the TL modes, ``BROADBAND``,
            ``TIME_SERIES``) returns ONE ``Field`` on every model, its
            leading ``source_depth`` axis holding the unit-amplitude field
            of each source (the engine runs once per depth with the same
            environment, receiver and keywords, or carries every depth in
            one deck); ``field.superpose()`` adds them with
            ``source.weights`` (DOCUMENTATION.md §8). The traces of a
            ``TIME_SERIES`` run share one time axis. Bellhop's ``RAYS`` /
            ``ARRIVALS`` / ``EIGENRAYS`` return a :class:`ResultStack` of
            one result per source depth, and Kraken's ``MODES`` one
            ``Modes`` tabulated at every depth; the other modes raise
            ``ConfigurationError``. Every result records the ``env``'s
            ``location``, ``transect``, ``date`` and ``data_sources``
            under those names (each slab and component included).
        """
        call = self._check_call(
            env, source, receiver, run_mode, frequencies=frequencies,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start)
        return self._run_call(env, source, receiver, call)

    def run_settings(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: Optional[RunMode] = None,
        *,
        frequencies: Optional[np.ndarray] = None,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> RunSettings:
        """The settings :meth:`run` would use for this call, without running.

        Takes exactly the arguments of :meth:`run` and runs the same code up
        to the point where ``run`` would launch the engine: the argument
        checks, :meth:`validate_inputs`, and the resolution of the run mode,
        the frequency grid, the source-depth loop, the source weights and the
        time-series request. It raises what ``run`` raises before launching,
        and emits the warnings ``run`` emits up to that point. What only
        writing the deck or running the engine finds comes from ``run``
        alone: an absorption law's validity notice given while a deck writer
        evaluates the law (RAM's water-attenuation table, the
        Acoustics-Toolbox writers), a refusal a deck writer raises on its own
        inputs (the OASES programs check theirs in stage 3, so those are
        raised here too), the fold of a TIME_SERIES record and the engine's
        own messages.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode, optional
            Output type; ``None`` is the model's natural default, as
            :meth:`run` resolves it (``BROADBAND`` for a multi-element
            ``frequencies=`` on a model with that mode).
        frequencies : array_like, optional
            The synthesis frequency grid (Hz), in place of the derived one.
        source_waveform : ndarray, optional
            Source time series, sampled at ``sample_rate``.
        sample_rate : float, optional
            Sample rate (Hz) of ``source_waveform``.
        output_duration : float, optional
            Record length (s).
        t_start : float, optional
            Time (s after emission) of the first sample; ``None`` opens the
            record just before the earliest arrival.

        Returns
        -------
        RunSettings
            Immutable; ``print()`` shows one line per setting. The result of
            the matching ``run`` carries the settings it was produced with as
            ``result.run_settings``. Where the engine's result is computed on
            a frequency grid of its own (a lattice of its own, say),
            ``result.run_settings`` records what the engine used and says so
            in its ``notes``.

        Examples
        --------
        >>> print(Kraken().run_settings(env, source, receiver,
        ...                             frequencies=[90.0, 100.0, 110.0]))
        """
        call = self._check_call(
            env, source, receiver, run_mode, frequencies=frequencies,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start)
        call = self._check_carriers_of_call(env, source, receiver, call)
        return self._resolve_settings(env, source, receiver, call)

    def projected_environment(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: Optional[RunMode] = None,
        *,
        frequencies: Optional[np.ndarray] = None,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> Environment:
        """The environment :meth:`run` would run the engine on for this
        call, without running.

        An engine that cannot read a feature of ``env`` (range-dependent
        bathymetry on Scooter, say) runs on a copy with that feature
        collapsed, after a ``FallbackWarning``; the result keeps no record
        of it. This method returns that copy, so whatever is read beside
        the result afterwards — a seafloor drawn under a TL map, the
        seafloor and seabed density a quantity derived from the field
        reads — is the environment the engine used, not the one it was
        given.

        Takes exactly the arguments of :meth:`run`, because the projection
        may depend on the call (its run mode: Kraken's ``MODES`` reduces a
        range-dependent environment to one profile), and runs ``run``'s own
        stages 1 and 2: the argument checks, the run
        mode, the engine's reduction of the environment for that mode, the
        projection onto what the engine reads, and the carriers checked
        against it. It launches nothing and resolves no settings, and gives
        the warnings and raises the refusals ``run`` gives in those stages:
        one ``FallbackWarning`` per feature collapsed, in the same order. A
        refusal only the settings find (stage 3) comes from ``run``,
        :meth:`run_settings` and :meth:`validate_inputs`, and the
        lossless-water notice, which states how a run will go, from ``run``
        and ``run_settings`` alone.

        When nothing is collapsed it returns a copy of ``env`` with the same
        content, never ``env`` itself. On Bellhop's BOUNCE route the layered
        seabed is kept as given: BOUNCE tabulates it in its place, and the
        reductions of that table (one column of a range-dependent seabed,
        say) are made and reported in stage 3, by ``run`` and
        :meth:`run_settings`, not by this method. ``Bellhop.run_with_bounce``
        has no preview here (see its docstring). Kraken's range segments
        and RAM's profile updates step the range dependence this
        environment keeps inside the run, so near a step the seafloor the
        engine used can differ from this one's by up to one segment.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode, optional
            Output type; ``None`` is the model's natural default, as
            :meth:`run` resolves it (``BROADBAND`` for a multi-element
            ``frequencies=`` on a model with that mode).
        frequencies : array_like, optional
            The synthesis frequency grid (Hz), in place of the derived one.
        source_waveform : ndarray, optional
            Source time series, sampled at ``sample_rate``.
        sample_rate : float, optional
            Sample rate (Hz) of ``source_waveform``.
        output_duration : float, optional
            Record length (s).
        t_start : float, optional
            Time (s after emission) of the first sample; ``None`` opens the
            record just before the earliest arrival.

        Returns
        -------
        Environment
            A new environment, the one ``run`` hands the engine; editing it
            never reaches ``env``.

        Examples
        --------
        >>> env_run = model.projected_environment(env, source, receiver)
        >>> tl = model.run(env, source, receiver)
        >>> tl.plot(env=env_run)      # the seafloor the engine ran on
        """
        call = self._check_call(
            env, source, receiver, run_mode, frequencies=frequencies,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start, announce=False)
        return self._check_carriers_of_call(env, source, receiver, call).env

    # ── a producer another engine runs ──────────────────────────────────

    def _producer_settings(self, env, source, receiver, mode, *,
                           frequencies=None):
        """``(settings, notices)`` of this model run by another engine as a
        producer (Bellhop's BOUNCE table, the OASES mean field): stages 1-3
        of a call with no TIME_SERIES keywords, saying nothing. The
        lossless-water notice is skipped (``announce=False``), the notices
        of the environment projection are returned for the caller to
        record, and the stage-3 notices stay on ``settings.engine`` for the
        caller's :meth:`_announce_engine_settings`. The projection is the
        pure :meth:`_environment_projection`; no producer engine overrides
        :meth:`_project_environment`."""
        call = self._check_call(
            env, source, receiver, mode, frequencies=frequencies,
            source_waveform=None, sample_rate=None, output_duration=None,
            t_start=None, announce=False)
        normalised = self._normalise_env(env, call.mode)
        self._check_time_series_keywords(call)
        projected, notices = self._environment_projection(normalised)
        self._check_carriers(projected, source, receiver, call.mode,
                             request=call)
        settings = self._resolve_settings(
            env, source, receiver, dataclasses.replace(call, env=projected),
            announce=False)
        return settings, notices

    def _run_producer_launch(self, inputs: StageInputs, deck):
        """Stages 4-6 of a producer's launch after its binary: the output
        read, the result assembled, checked against the output contract and
        stamped with ``inputs.settings`` — what the producer's own
        :meth:`run` returns for that launch."""
        raw = self._read_output(inputs, deck)
        result = self._to_result(inputs, deck, raw)
        check_output_contract(self.model_name, result, inputs.settings)
        return self._stamp_run_settings(result, inputs.settings)

    # ── stages of a run ─────────────────────────────────────────────────

    def _run_call(self, env, source, receiver, call: _RunCall):
        """:meth:`run` after :meth:`_check_call`: stages 1-6 of ``call``.
        An engine's own entry point (``Bellhop.run_with_bounce``) checks its
        call with :meth:`_check_call`, sets its ``engine_request`` and runs
        it here."""
        call = self._check_carriers_of_call(env, source, receiver, call)
        token = _INSIDE_RUN.set(True)
        try:
            settings = self._resolve_settings(env, source, receiver, call)
            result, settings = self._execute_call(env, source, receiver,
                                                  call, settings)
            stamp_environment(result, env)
            return self._stamp_run_settings(result, settings)
        finally:
            _INSIDE_RUN.reset(token)

    def _check_carriers_of_call(self, env, source, receiver,
                                call: _RunCall) -> _RunCall:
        """Stages 1-2 after :meth:`_check_call`, for :meth:`run`,
        :meth:`run_settings`, :meth:`validate_inputs` and
        :meth:`projected_environment`: the engine's own
        reduction of the environment for the mode (:meth:`_normalise_env`),
        the TIME_SERIES keywords (:meth:`_check_time_series_keywords`), then
        the projection of the environment and the carriers checked against
        it, both handed ``request=call``. Returns ``call`` carrying the
        projected environment. A ``collapse=`` key whose feature the
        caller's ``env`` does not carry gets a ``FallbackWarning`` first
        (:func:`~uacpy.models._projection.absent_feature_notices`): it
        reduces nothing."""
        for message in absent_feature_notices(
                env, model_name=self.model_name,
                user_collapse=self._user_collapse):
            warnings.warn(message, FallbackWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        env = self._normalise_env(env, call.mode)
        self._check_time_series_keywords(call)
        projected = self._project_environment(env, request=call)
        self._check_carriers(projected, source, receiver, call.mode,
                             request=call)
        return dataclasses.replace(call, env=projected)

    def _normalise_env(self, env, mode):
        """Engine hook, stage 1: the environment ``mode`` reads, before the
        shared projection. The base returns ``env``; Kraken's MODES reduces a
        range-dependent environment to one profile by the collapse policy
        (``kraken._checks.modes_single_profile``; by default the deepest
        bathymetry, the median seabed, the SSP by its track mean, the
        surface at r = 0)."""
        return env

    def _check_time_series_keywords(self, call: _RunCall) -> None:
        """Stage 2 on a model that declares ``TIME_SERIES``: in
        ``TIME_SERIES`` the pulse pair is refused when missing or unusable
        (:meth:`_check_time_series_request`); in any other mode the
        TIME_SERIES keywords are dropped with one warning, ``BROADBAND``
        naming its own reason. Once per call, whatever the source-depth
        loop."""
        if RunMode.TIME_SERIES not in self._supported_modes:
            return
        kw = call.kwargs
        if call.mode == RunMode.TIME_SERIES:
            self._check_time_series_request(call)
            return
        reason = None
        if call.mode == RunMode.BROADBAND:
            reason = ('BROADBAND returns the transfer function H(f); the '
                      'source pulse and time-axis keywords apply to '
                      'TIME_SERIES only')
        warn_ignored_run_kwargs(
            self.model_name, call.mode, reason=reason,
            source_waveform=kw['source_waveform'],
            sample_rate=kw['sample_rate'],
            output_duration=kw['output_duration'])

    def _check_time_series_request(self, call: _RunCall) -> None:
        """Engine hook, stage 2 of a ``TIME_SERIES`` call: refuse a missing
        or unusable pulse pair
        (:func:`~uacpy.models._checks.require_timeseries_signal`). SPARC,
        which can march a pulse of its own, decides otherwise."""
        kw = call.kwargs
        require_timeseries_signal(
            self.model_name, call.mode, kw['source_waveform'],
            kw['sample_rate'])

    def _check_call(self, env, source, receiver, run_mode, *, frequencies,
                    source_waveform, sample_rate, output_duration,
                    t_start, announce: bool = True) -> _RunCall:
        """Check a call's own arguments and resolve its run mode, once.

        The part of a run that needs no environment projection: the carrier
        types, the lossless-water notice, ``t_start`` / ``output_duration`` /
        ``frequencies`` (refused by the rule a ``Source`` applies to its own
        frequencies), the run mode (resolved here and nowhere else in the
        call), and the
        one keyword rule (see :meth:`run`). Shared by :meth:`run`,
        :meth:`run_settings`, :meth:`validate_inputs` and
        :meth:`projected_environment`, so all of them refuse the same calls
        with the same exceptions. ``announce=False`` (the
        :meth:`validate_inputs` and :meth:`projected_environment` paths, and
        the producers an engine runs itself) skips
        the lossless-water notice, which states how a run will go rather than
        refusing it.
        """
        check_carrier_types(
            self.model_name, env, source, receiver,
            allow_none_receiver=bool(self._traits.none_receiver_modes))
        if announce and self._traits.consumes_volume_absorption:
            _warn_if_volume_absorption_is_missing(env, source, receiver)
        if t_start is not None:
            # One real number by the package's rule (a bool or text is not).
            if not (is_real_number(t_start)
                    and np.isfinite(float(t_start))):
                raise ConfigurationError(
                    f"{self.model_name}.run: t_start must be a finite time in "
                    f"seconds after emission; got {t_start!r}.",
                    remediation=(
                        "Pass the record's start in seconds, or None to "
                        "place it from the arrivals. t_start='reduced' (each "
                        "range its own record) belongs to "
                        "Field.synthesize_time_series and "
                        "Field.impulse_response on a BROADBAND result."))
            t_start = float(t_start)
        if output_duration is not None:
            # A NaN, a non-positive duration, a bool or text is refused:
            # padding only lengthens the pulse, so the record would come back
            # shorter than asked with nothing said.
            if not is_positive_finite(output_duration):
                raise ConfigurationError(
                    f"{self.model_name}.run: output_duration must be a "
                    f"positive number of seconds; got {output_duration!r}.")
        mode = self._resolve_run_mode(
            run_mode, default=self._default_run_mode_for(frequencies))
        if receiver is None and mode not in self._traits.none_receiver_modes:
            # The type check above admitted None for the modes that take
            # it; any other mode refuses it as the wrong carrier.
            check_carrier_types(self.model_name, env, source, receiver)
        kwargs = dict(frequencies=frequencies, source_waveform=source_waveform,
                      sample_rate=sample_rate, output_duration=output_duration,
                      t_start=t_start)
        # A keyword no mode of this model reads is refused as such first:
        # the single-mode refusal below points at the modes that read
        # frequencies=, which such a model does not have.
        never = self._run_keywords_never_consumed()
        reject_unsupported_run_kwargs(
            self.model_name,
            **{name: value for name, value in kwargs.items() if name in never})
        if (frequencies is not None
                and not self._traits.consumes_single_mode_frequencies
                and mode in self._traits.single_frequency_modes):
            raise ConfigurationError(
                f"{self.model_name}.run(run_mode={mode.name}) takes its "
                f"frequency from source.frequencies; frequencies= "
                f"applies to BROADBAND and TIME_SERIES runs.",
                remediation=(
                    "Drop frequencies=, or set the frequency on the "
                    "Source, e.g. Source(depths=..., frequencies=f)."))
        if frequencies is not None:
            check_run_frequencies(frequencies, model_name=self.model_name)
        if (mode == RunMode.TIME_SERIES and output_duration is not None
                and self._traits.synthesises_by_ifft):
            # The trace is the inverse FFT of H(f) on the band: a band the
            # call names fixes its record, 1/Δf, as output_duration= does.
            source_band = np.atleast_1d(source.frequencies)
            if frequencies is not None:
                refuse_a_record_stated_twice(
                    self.model_name, output_duration, 'frequencies=',
                    grid=frequencies)
            elif source_band.size > 1:
                refuse_a_record_stated_twice(
                    self.model_name, output_duration,
                    f"Source.frequencies ({source_band.size} values)",
                    grid=source_band,
                    duration_route=("a single-frequency Source with "
                                    "output_duration="))
        if t_start is not None and mode != RunMode.TIME_SERIES:
            warn_ignored_run_kwargs(
                self.model_name, mode,
                reason='it places the TIME_SERIES record', t_start=t_start)
            kwargs['t_start'] = None
        elif t_start is not None and not self._traits.consumes_run_t_start:
            warn_ignored_run_kwargs(
                self.model_name, mode,
                reason=(f"{self.model_name} cannot place its output record; "
                        f"it starts at emission"),
                t_start=t_start)
            kwargs['t_start'] = None
        return _RunCall(mode=mode, kwargs=kwargs)

    def _run_keywords_never_consumed(self) -> frozenset:
        """The optional run keywords no mode of this model reads: the
        TIME_SERIES keywords without ``TIME_SERIES``, and ``frequencies``
        without a broadband path (``BROADBAND`` / ``TIME_SERIES``) or OASP's
        single-mode sweep."""
        modes = set(self._supported_modes)
        consumed = set()
        if RunMode.TIME_SERIES in modes:
            consumed |= _TIME_SERIES_KEYWORDS
        if (RunMode.TIME_SERIES in modes or RunMode.BROADBAND in modes
                or self._traits.consumes_single_mode_frequencies):
            consumed.add('frequencies')
        return frozenset(_RUN_KEYWORDS) - consumed

    def _check_carriers(self, env, source, receiver, mode, *,
                        request=None) -> None:
        """The carrier-level refusals and warnings of :meth:`validate_inputs`
        for a resolved ``mode``: the source's frequencies and geometry type,
        the source/receiver geometry (:meth:`_validate_geometry`), the
        engine's knobs and the ``use_tmpfs`` / ``work_dir`` pair again
        (:meth:`_check_knobs`,
        :func:`~uacpy.models._host.refuse_tmpfs_beside_a_work_dir`: the
        attributes can be reassigned after construction), and the engine's
        own refusals (:meth:`_validate_engine`, handed ``request``)."""
        if (mode in self._traits.single_frequency_modes
                and len(source.frequencies) > 1):
            raise self._multi_frequency_refusal(mode, source)

        if source.source_type not in self._supported_source_types:
            # ``Source`` has already validated the geometry name, so what
            # fails here is this model's coverage of a legal Source — the
            # "try another model" case ``UnsupportedFeatureError`` names.
            raise UnsupportedFeatureError(
                self.model_name,
                f"Source(source_type={source.source_type!r})",
                alternatives=[repr(t)
                              for t in sorted(self._supported_source_types)],
                alternatives_label='source geometries',
            )

        self._validate_geometry(env, source, receiver, mode)
        refuse_tmpfs_beside_a_work_dir(self.model_name,
                                       use_tmpfs=self.use_tmpfs,
                                       work_dir=self.work_dir)
        self._check_knobs()
        self._validate_engine(env, source, receiver, mode, request=request)

    def _multi_frequency_refusal(self, mode, source) -> Exception:
        """Engine hook: the exception :meth:`_check_carriers` raises for a
        multi-frequency Source on a single-frequency ``mode``. The base
        decides when the rule applies; this names the remedy for the
        product ``mode`` gives — ``BROADBAND`` / ``TIME_SERIES`` for a field
        or arrivals, one run per frequency for modes (with
        :meth:`~uacpy.core.results.Modes.dispersion` across them) and for
        rays — and an engine without those modes names its own
        alternative."""
        broadband = ("For broadband H(f) use RunMode.BROADBAND, and for "
                     "time-domain p(t) use RunMode.TIME_SERIES.")
        if mode is RunMode.MODES:
            remedy = ("Run one MODES run per frequency; "
                      "Modes.dispersion([modes_1, modes_2, ...]) gives the "
                      "phase and group speeds against frequency.")
        elif mode in (RunMode.RAYS, RunMode.EIGENRAYS):
            remedy = f"Run one {mode.name} run per frequency."
        elif mode is RunMode.ARRIVALS:
            remedy = f"Run one ARRIVALS run per frequency. {broadband}"
        else:
            remedy = broadband
        return ConfigurationError(
            f"{self.model_name}.run(run_mode={mode.name}) takes a "
            f"single source frequency; got {len(source.frequencies)}: "
            f"{frequencies_text(source.frequencies)}. {remedy}"
        )

    def _check_knobs(self) -> None:
        """Engine hook: refuse a knob no run could use. The engine's
        constructor calls it, and :meth:`_check_carriers` calls it again on
        every run, before :meth:`_validate_engine`, since the attributes can
        be reassigned in between (shared validators:
        :mod:`uacpy.models._knobs`). The base has no knob to check."""

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Engine hook: the refusals that need only the carriers and the
        resolved ``run_mode`` — a bottom type the engine's deck cannot spell,
        a configuration this engine cannot run. Called last by
        :meth:`_check_carriers`, so a batch checked up front with
        :meth:`validate_inputs` fails where ``run`` would. ``env`` is the
        projected environment, and the checks that need the engine's
        settings (its grid, its window) are refusals of
        :meth:`_resolve_engine_settings`, which ``validate_inputs`` runs too.
        ``request`` is the checked call (see :meth:`_resolve_engine_settings`),
        ``None`` when the hook is called on its own. The base adds
        nothing."""

    def _resolve_settings(self, env, source, receiver, call: _RunCall, *,
                          announce: bool = True) -> RunSettings:
        """Resolve every setting of a checked call, once: the frequency grid,
        the time-series request, the source-depth loop, the weights and the
        speed bounds of the environment the engine runs on (``call.env``,
        projected in stage 1). The output contract is the engine's
        :attr:`outputs` entry for the mode, and the engine's own part comes
        from :meth:`_resolve_engine_settings`, whose refusals come before the
        weights-not-applied notice. ``announce=False`` (the
        :meth:`validate_inputs` path) skips that notice, which states how a
        run will go rather than refusing it.

        First, on an engine whose TIME_SERIES ignores ``frequencies=``
        (``spec.traits.time_series_ignores_frequencies``), the warning that
        it is dropped; then the band, resolved once
        (:meth:`_requested_frequencies`), whose notice is given on the modes
        the engine announces (``spec.traits.announced_band_modes``) and
        whose refusals come whatever ``announce`` says. Last, on an engine
        that reads the water's absorption, the law evaluated over the
        run's frequencies at the profile's depths, as its deck evaluates it
        (:func:`~uacpy.models._checks.evaluate_absorption_over_the_band`),
        so a value the law refuses is refused before anything launches."""
        kw = call.kwargs
        ignored = self._traits.time_series_ignores_frequencies
        if (announce and call.mode == RunMode.TIME_SERIES and ignored
                and kw['frequencies'] is not None):
            warnings.warn(
                f"{self.model_name}.run(run_mode=TIME_SERIES) {ignored}; the "
                f"supplied frequencies= is ignored. Use run_mode=BROADBAND for "
                f"an explicit H(f) grid.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
        mode = call.mode
        n_depths = int(source.depths.size)
        if n_depths == 1:
            depth_loop = 'single'
        elif ((mode in self._FIELD_MODES
               and mode not in self._traits.native_multi_depth_modes)
              or mode in self._traits.python_stacked_modes):
            depth_loop = 'per_depth'
        else:
            depth_loop = 'engine'
        weighted = not source.has_unit_weights
        weights_applied = mode in self._FIELD_MODES
        time = None
        if mode == RunMode.TIME_SERIES:
            time = time_settings(
                kw, pads_pulse=self._traits.pads_pulse_to_output_duration)
        band = self._requested_frequencies(
            mode, source, self._call_frequencies(call), time)
        time, band = self._record_the_arrivals(call, source, receiver, time,
                                               band)
        if (announce and band.notice is not None
                and mode in self._traits.announced_band_modes):
            warnings.warn(band.notice, FallbackWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        if announce and self._traits.surface_at_first_ssp_depth:
            warn_if_the_surface_sits_above_0_m(self.model_name, call.env)
        if receiver is not None and mode not in self._NO_RANGE_AXIS_MODES:
            warn_receivers_within_a_wavelength(
                self.model_name, call.env,
                (source.frequencies if band.frequencies is None
                 else band.frequencies), receiver)
        level = getattr(source, 'source_level_dB', None)
        settings = RunSettings(
            model=self.model_name,
            run_mode=mode,
            frequencies=band.frequencies,
            source_depths=source.depths,
            source_type=source.source_type,
            source_level_dB=None if level is None else float(level),
            depth_loop=depth_loop,
            source_weights=source.weights if weighted else None,
            weights_applied=weights_applied,
            time=time,
            waveguide=WaveguideSpeeds(*speed_bounds(call.env)),
            output=self.outputs.get(mode),
        )
        refuse_a_weight_the_output_cannot_take(source, settings,
                                               model_name=self.model_name)
        engine = self._resolve_engine_settings(
            call.env, source, receiver, settings, given_env=env,
            request=call)
        if engine is not None:
            engine = dataclasses.replace(
                engine, knobs=self._given_knobs())
            settings = settings._replace(engine=engine)
            if announce:
                # A rebuilt model's per-launch comparison is said by the
                # first resolution that announces, so validate_inputs()
                # leaves it to the run.
                check_recorded_per_launch(self, engine)
                self._announce_engine_settings(
                    call.env, source, receiver, settings)
        if announce and weighted and not weights_applied:
            # Rays, arrivals, mode shapes, a reflection table: there is no
            # pressure field for a complex amplitude to scale, and silently
            # dropping the weights would let the same Source mean two things
            # on two modes.
            warnings.warn(
                f"{self.model_name}: Source(weights="
                f"{source.weights.tolist()}) is not applied in the "
                f"{mode.name} mode — a weight scales a pressure field, "
                f"and this mode returns none. Run a TL, BROADBAND or "
                f"TIME_SERIES mode for a weighted field.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        settings = settings._replace(
            frequencies=self._marched_frequencies(settings))
        # The IFFT synthesis of a TIME_SERIES trace reads the pulse and the
        # marched grid, both fixed now, so its record-length refusal is
        # raised before anything launches (an engine whose trace is its own
        # — Bellhop's delay-and-sum, SPARC's march — synthesises nothing).
        if self._traits.synthesises_by_ifft:
            refuse_a_record_shorter_than_the_pulse(
                settings, model_name=self.model_name)
        if self._traits.consumes_volume_absorption:
            evaluate_absorption_over_the_band(call.env, settings.frequencies)
        return settings

    def _record_the_arrivals(self, call, source, receiver,
                             time: Optional[TimeSettings],
                             band: BandResolution):
        """``(time, band)`` of a TIME_SERIES call whose record the run
        estimates: with ``output_duration`` unset, on an engine whose trace
        is the inverse FFT of H(f), the pulse is zero-padded to
        :data:`~uacpy.models._band.ARRIVALS_RECORD_FACTOR` times the record
        that holds the arrivals the inputs bound
        (:attr:`~uacpy.models._band.ArrivalsRecord.estimated_record`,
        Jensen et al., *Computational Ocean Acoustics*, sect. 8.2.1.3),
        ``time.output_duration`` records that length, and the band is
        resolved again on it, its notice stating the record and the solves
        (:func:`~uacpy.models._band.arrivals_record_notice`). The band of
        the waveform sets the lead the synthesis places before the first
        arrival, so the record is re-sized until the grid it derives no
        longer lengthens it. The run is made once on that record.

        Unchanged: another mode; a record the caller sized
        (``output_duration=``), named by a band (``frequencies=``, a
        multi-element ``source.frequencies``) or by an engine knob
        (:meth:`_record_knob`); an engine whose trace is
        not an inverse FFT (``spec.traits``); no usable pulse or grid; and
        a pulse already longer than the record."""
        kw = call.kwargs
        if (call.mode != RunMode.TIME_SERIES or time is None
                or kw['output_duration'] is not None
                or not self._traits.synthesises_by_ifft
                or self._call_frequencies(call) is not None
                or np.atleast_1d(source.frequencies).size > 1
                or time.source_waveform is None or time.sample_rate is None
                or band.frequencies is None or receiver is None
                or self._record_knob() is not None):
            return time, band
        pulse = np.asarray(time.source_waveform, dtype=float).ravel()
        fs = float(time.sample_rate)
        c_min, c_max = speed_bounds(call.env)
        sized, frequencies = time, band.frequencies
        settled = False
        # One check more than the passes: the last record sized is checked
        # against the band it derives, with no further pass.
        for sizing in range(_RECORD_SIZING_PASSES + 1):
            record = arrivals_record(
                receiver.ranges, pulse_length(pulse, fs),
                float(np.ptp(frequencies)) if np.size(frequencies) > 1
                else 0.0,
                c_max=c_max, c_min=c_min, t_start=time.t_start)
            held = np.asarray(sized.source_waveform).size / fs
            if record is None or record.estimated_record <= held:
                settled = True
                break
            if sizing == _RECORD_SIZING_PASSES:
                break
            bounds = record
            sized = dataclasses.replace(
                time, output_duration=float(record.estimated_record),
                output_duration_origin=ESTIMATED_RECORD_ORIGIN,
                source_waveform=np.asarray(pad_waveform_to_duration(
                    pulse, fs, record.estimated_record), dtype=float))
            resized = self._requested_frequencies(
                call.mode, source, None, sized)
            if resized.frequencies is None:
                return time, band
            frequencies, notice = resized.frequencies, resized.notice
        if sized is time:
            return time, band
        text = arrivals_record_notice(self.model_name, bounds, frequencies)
        if not settled:
            text += (f" The estimate grew with its band on each of the "
                     f"{_RECORD_SIZING_PASSES} passes; the last record is "
                     f"used.")
        return sized, BandResolution(
            frequencies, text if notice is None else f"{text} {notice}")

    def _record_knob(self) -> Optional[str]:
        """Engine hook: the engine knob that fixes the TIME_SERIES record,
        as the notices name it, so the run does not estimate the record
        from the inputs (:meth:`_record_the_arrivals`); ``None`` when no
        knob fixes it. An engine with such a knob refuses it beside
        ``output_duration=`` in its :meth:`_check_time_series_request`
        (:func:`~uacpy.models._band.refuse_a_record_stated_twice`). The base
        has no such knob."""
        return None

    @classmethod
    def from_run_settings(cls, run_settings) -> 'PropagationModel':
        """The model that re-runs the run ``run_settings`` records.

        Every knob the record states is taken as it was given, and every
        value the run derived once (a phase-speed window, a grid step, a
        backend) is pinned as an explicit knob, so the re-run does not
        depend on the rules that derived them. A value derived per launch —
        one per range segment or per frequency, which no single knob holds
        — is left to the same rule; the model keeps the recorded values
        and its first run warns (:class:`~uacpy.core.exceptions.
        ProvenanceWarning`) naming each it now derives differently.

        A few recorded values are not pinned, because the run takes them
        from the call or composes them from other knobs, and as explicit
        knobs they would conflict with what they come from; the re-run
        derives them again from its own call:

        - every OASES model's ``options``: the option line is composed from
          the other knobs, which are pinned;
        - OASR's ``reflection_type``: read from a raw ``options=`` line when
          one was given;
        - OASP's ``freq_min`` / ``freq_max`` / ``fc``: the band edges
          follow ``run(frequencies=…)`` and ``fc`` is the centre of that
          band or of the Source's frequencies (a pinned ``fc`` beside a
          band changes nothing computed and draws a notice);
        - RAM's ``stability_range``: by default the farthest receiver of
          the call;
        - RAM's ``q_factor`` / ``record_duration``: the ``(fc, Q, T)`` sweep
          follows the call's frequencies, and a pinned pair would march the
          whole sweep instead of the requested bins;
        - Kraken's ``mode_coupling``: ``'none'`` on a range-independent run,
          which is no knob value;
        - Bounce's ``n_angles``: the count the deck tabulates, which follows
          from the recorded ``rmax``, as a knob it would re-derive ``rmax``;
        - SPARC's ``n_mesh``: by default one count per medium, derived from
          the call's environment and band top, which a pin would hold to
          the recorded environment's media;
        - OASS / OASSP's ``spectral_exponent``: by default OASES' own 2.5,
          which as a pin under the Gaussian spectrum would draw the notice
          that the run does not use it.

        Kraken's ``c_high`` under ``leaky_modes`` is not pinned either: it
        is recorded per launch, and the unbounded upper speed
        ``leaky_modes`` sets is left to ``leaky_modes`` again. (Each engine
        lists its own unpinned fields in ``_UNPINNED_FIELDS``, its per-launch
        values in ``_per_launch_knob_values``.)

        Parameters
        ----------
        run_settings : RunSettings
            ``result.run_settings`` of the run to repeat (or a record read
            back with ``RunSettings.from_dict``). Called on
            ``PropagationModel``, it builds the engine the record names.

        Returns
        -------
        PropagationModel
            A new model of the engine that wrote the record. Host settings
            that cannot change a result (``work_dir``, ``verbose``,
            ``cleanup``, ``timeout``, the binary's path) are this machine's
            defaults.

        Raises
        ------
        ConfigurationError
            A record of another engine, one with no engine settings, or one
            naming a knob the engine does not take.

        Examples
        --------
        >>> tl = Kraken().run(env, source, receiver)
        >>> again = Kraken.from_run_settings(tl.run_settings).run(
        ...     env, source, receiver)
        """
        return model_from_run_settings(cls, run_settings)

    #: Settings fields named after a knob that :meth:`from_run_settings`
    #: does not pin: values the run takes from the call itself (a band edge
    #: ``run(frequencies=…)`` sets, a range from the receiver) or composes
    #: from other knobs (an OASES option line), which as an explicit knob
    #: would conflict with what they were derived from.
    _UNPINNED_FIELDS: frozenset = frozenset()

    @classmethod
    def _per_launch_knob_values(cls, engine) -> Dict[str, list]:
        """Engine hook: the values each knob the run derives per launch
        took, in launch order, from the settings record ``engine``: one per
        range segment (Kraken), one per frequency (RAM). A knob whose
        values all agree is pinned as one; the base has none."""
        return {}

    #: The constructor knobs that name a binary's path. A path is the
    #: machine's (the binary's kind is the settings' ``backend``), so it is
    #: neither recorded in the settings nor shown by ``__repr__``; an engine
    #: with a second binary declares it here too (Kraken's
    #: ``field_executable``).
    _BINARY_PATH_KNOBS = frozenset({'executable'})

    @classmethod
    def _unrecorded_knobs(cls) -> frozenset:
        """The knobs a settings record leaves out: the host options
        (:data:`_HOST_OPTIONS`), which cannot change a result — where
        scratch files go, how loud the log is, the timeout — except
        ``collapse``, which decides the environment the engine solves and so
        is recorded; and this engine's binary paths
        (:attr:`_BINARY_PATH_KNOBS`)."""
        return ((frozenset(_HOST_OPTIONS) - {'collapse'})
                | cls._BINARY_PATH_KNOBS)

    def _caller_set(self, name) -> bool:
        """Whether the caller set knob ``name``: given, and not a value a
        model rebuilt from a run's record took from what that run derived
        (``models/_replay.py``, ``_pinned_from_record``). A notice about
        the caller's choice reads this, so a re-run says what the recorded
        run said."""
        return (getattr(self, name) is not None
                and name not in getattr(self, '_pinned_from_record', ()))

    def _given_knobs(self) -> Dict[str, Any]:
        """Every constructor knob of this model by name, as given (``None``
        where the run derives it), in plain types: the ``knobs`` its
        settings record carries beside the resolved fields. The host options
        and binary paths (:meth:`_unrecorded_knobs`) are left out."""
        unrecorded = self._unrecorded_knobs()
        return {name: _plain(getattr(self, name))
                for name, _default in _collect_init_params(type(self))
                if name not in unrecorded and hasattr(self, name)}

    def _resolve_engine_settings(self, env, source, receiver,
                                 settings: RunSettings, *, given_env,
                                 request: Optional[_RunCall] = None):
        """Engine hook: the engine's own resolved settings (its grids,
        windows, beams, the binary it launches) as an
        :class:`~uacpy.core.run_settings.EngineSettings`, computed from the
        carriers and the shared ``settings``, and the refusals of settings
        the engine cannot run (a grid with too few points, say). ``env`` is
        the environment the engine runs on — projected in stage 1 — and
        ``given_env`` the one the caller passed, for a rule that reads the
        problem as given. ``request`` is the checked call (its run mode and
        the keywords the user passed), the one way the hook sees what the
        user asked for rather than what the base resolved from it. Pure:
        writes no file and starts no process. ``None`` (the base) for an
        engine with no settings of its own."""
        return None

    def _announce_engine_settings(self, env, source, receiver,
                                  settings: RunSettings) -> None:
        """Stage 3, after :meth:`_resolve_engine_settings`: one warning per
        notice the engine's settings recorded, its ``message`` as the
        ``category`` it carries (:class:`~uacpy.core.run_settings.Notice`)
        (``settings.engine.notices``: a window that drops paths the geometry
        needs, a knob the binary overrides). Called by :meth:`run` and
        :meth:`run_settings`, never by :meth:`validate_inputs`, which states
        only what is refused. The conditions themselves are decided by
        :meth:`_resolve_engine_settings`; this hook only presents them. An
        engine overrides it only to announce a nested producer's settings
        before its own."""
        for notice in settings.engine.notices:
            warnings.warn(notice.message, notice.category,
                          skip_file_prefixes=USER_FRAME_SKIP)

    def _call_frequencies(self, call: _RunCall):
        """The call's ``frequencies=`` as the band rules read it: ``None`` on
        a TIME_SERIES run of an engine whose TIME_SERIES ignores it
        (``spec.traits.time_series_ignores_frequencies``)."""
        if (call.mode == RunMode.TIME_SERIES
                and self._traits.time_series_ignores_frequencies):
            return None
        return call.kwargs['frequencies']

    def _requested_frequencies(self, mode, source, frequencies,
                               time: Optional[TimeSettings]) -> BandResolution:
        """Engine hook, stage 3: the frequency grid (Hz) the call asks for
        and the notice that states it, as a
        :class:`~uacpy.models._band.BandResolution` — by the base rules
        (:func:`~uacpy.models._band.resolve_band`), resolved once. ``frequencies``
        is the call's keyword as the band rules read it
        (:meth:`_call_frequencies`). Stage 3 gives the notice on the modes the
        engine announces (``spec.traits.announced_band_modes``), resolves the
        engine's own settings from the grid, and :meth:`_marched_frequencies`
        records the grid the engine propagates. A TIME_SERIES grid's notice
        names the solves of a large grid for the engines that solve each of
        its bins, not for one whose TIME_SERIES ignores ``frequencies=``,
        and states no record of its own under a knob that pins the record
        (:meth:`_record_knob`)."""
        return resolve_band(
            mode, source, frequencies, time,
            model_name=self.model_name,
            solves_each_bin=(
                self._traits.time_series_ignores_frequencies is None),
            record_knob=self._record_knob())

    def _marched_frequencies(self, settings: RunSettings):
        """Engine hook, the end of stage 3: the frequency grid (Hz) the
        engine propagates for the resolved ``settings`` — what
        ``settings.frequencies`` records. The base returns the requested grid;
        an engine that propagates a grid of its own (SPARC's deck frequency,
        OASP's FFT ladder, OASSP's mean-field bins) returns that."""
        return settings.frequencies

    def _execute_call(self, env, source, receiver, call: _RunCall,
                      settings: RunSettings):
        """Stages 4-5 of a checked call with its resolved ``settings``, on
        the projected environment: one :meth:`_run_engine` per call of the
        engine, inside the source-depth loop and the weights of
        :func:`~uacpy.models._stacking.run_depth_loop`. Returns the result
        and the settings it ran with (the loop may sum every depth's trace
        again at one record start, :meth:`_resynthesize_at`)."""
        return run_depth_loop(
            source, settings,
            lambda single, ran: self._run_engine(call.env, single, receiver,
                                                 ran),
            pad_time_axes=call.kwargs.get('output_duration') is None,
            model_name=self.model_name, verbose=self.verbose,
            scratch_subdir=lambda name: scratch_subdir(self, name),
            resynthesize_at=lambda i, trace, ran: self._resynthesize_at(
                call.env, source.at_depth(i), receiver, trace, ran))

    def _resynthesize_at(self, env, source, receiver, trace,
                         settings: RunSettings):
        """Engine hook, stage 5: the TIME_SERIES ``trace`` one depth's run
        returned, summed again under ``settings`` (a common ``t_start`` the
        source-depth loop chose, :func:`~uacpy.models._stacking.
        run_per_source_depth`) from the output that run already holds, with
        no launch; ``None`` when the engine cannot, which the loop refuses.
        The base cannot."""
        return None

    def _run_engine(self, env, source, receiver, settings: RunSettings):
        """Stages 4-5 for one call of the engine: in a fresh work directory
        (a pinned one is claimed), for each of the :meth:`_n_launches`
        launches write the deck, launch the binary and read its output —
        launch ``i`` seeing the outputs of the launches before it as
        ``inputs.earlier`` — then build the result and check it against the
        declared output contract. Every launch shares the one directory,
        which is let go once, on every exit path (wiped iff ``cleanup``).

        ``_to_result`` receives the deck and the output of the one launch,
        or the lists of every launch's when there are more; its ``inputs``
        are the first launch's."""
        n_launches = self._n_launches(settings)
        prepared = self._prepare_launches(env, settings)
        fm = self._setup_file_manager()
        try:
            first = StageInputs(work_dir=fm.work_dir, env=env, source=source,
                                receiver=receiver, settings=settings,
                                prepared=prepared)
            decks, raws = [], []
            for launch in range(n_launches):
                inputs = dataclasses.replace(first, launch=launch,
                                             earlier=tuple(raws))
                deck = self._write_input(inputs)
                self._launch(inputs, deck)
                decks.append(deck)
                raws.append(self._read_output(inputs, deck))
            if n_launches == 1:
                result = self._to_result(first, decks[0], raws[0])
            else:
                result = self._to_result(first, decks, raws)
        finally:
            fm.finish()
        check_output_contract(self.model_name, result, settings)
        return result

    def _n_launches(self, settings: RunSettings) -> int:
        """How many binary launches one call makes, all in one work
        directory (:meth:`_run_engine`), decided from the resolved
        ``settings`` — a band marched one frequency per launch, a producer
        run and the run that reads its output. One by default."""
        return 1

    def _prepare_launches(self, env, settings: RunSettings):
        """What every launch of the call reads and is built once, before
        the first (a deck shared by a band's launches, say): handed to each
        launch as ``inputs.prepared``. ``None`` by default."""
        return None

    @abstractmethod
    def _write_input(self, inputs: StageInputs) -> Path:
        """Stage 4: write the input deck(s) into ``inputs.work_dir`` with
        the io writers, from ``inputs.settings``, and return the path of the
        deck :meth:`_launch` hands the binary."""

    @abstractmethod
    def _launch(self, inputs: StageInputs, deck: Path) -> None:
        """Stage 4: run the binary on ``deck`` in ``inputs.work_dir``,
        as a :class:`~uacpy.models._launch.Launch` through
        :func:`~uacpy.models._launch.run_launch`
        (:func:`~uacpy.models._launch.run_prt_binary` for a binary that
        writes a ``.prt``), with the engine's :meth:`_launch_context`."""

    @abstractmethod
    def _read_output(self, inputs: StageInputs, deck: Path):
        """Stage 4: read what the binary wrote with the io readers and
        return it as they return it; raise :class:`ModelExecutionError`
        when the binary wrote nothing usable."""

    @abstractmethod
    def _to_result(self, inputs: StageInputs, deck: Path, raw):
        """Stage 5: the result built from ``raw`` in the package's
        conventions — its class and conventions those of
        ``inputs.settings.output``, its identity from
        :func:`~uacpy.models._extract.result_kwargs` — with the output paths
        attached (:func:`~uacpy.models._extract.attach_output_paths`)."""

    def _stamp_run_settings(self, result, settings: RunSettings):
        """Stage 6: record on ``result`` (every slab of a ``ResultStack``)
        the run mode and the settings this call ran with, and on a
        ``Field`` the coherence its mode declares
        (``settings.output.coherent``, ``None`` where the question has no
        answer, as on a time trace). Returns ``result``.

        Where the engine's body chose the frequency grid itself, the
        stamped settings carry the grid the result was computed on, with a
        note naming what the base rules had resolved; the notes stage 5 left
        on the result (:func:`~uacpy.models._extract.add_run_note`) follow."""
        slabs = _slabs_of(result)
        if slabs:
            settings = _settings_as_run(settings, slabs[0])
            notes = run_notes_of(slabs)
            if notes:
                settings = settings._replace(notes=settings.notes + notes)
        spec = settings.output
        for slab in slabs:
            slab.run_mode = settings.run_mode
            slab._run_settings = settings
            if spec is not None and spec.result_type == 'Field':
                slab._coherent = (None if slab.kind != 'pressure'
                                  or spec.coherent is None
                                  else bool(spec.coherent))
        return result

    # Modes that evaluate nothing on the receiver range axis, so a receiver
    # whose ranges are all 0 m is a legal input: mode shapes and plane-wave
    # reflection coefficients read no receiver range, a ray fan is bounded
    # by ``r_box`` (which falls back to 10 km), and the OASN array products
    # ignore ``receiver.ranges`` outright.
    _NO_RANGE_AXIS_MODES: 'frozenset[RunMode]' = frozenset({
        RunMode.RAYS, RunMode.MODES, RunMode.REFLECTION,
        RunMode.COVARIANCE, RunMode.REPLICA,
    })

    # Modes whose result is a gridded ``Field`` of pressure. A multi-depth
    # ``Source`` in one of these runs once per depth through
    # ``_stacking.run_per_source_depth`` and returns one ``Field`` over
    # ``source_depth`` that ``Field.superpose`` sums; every other mode returns something
    # (mode shapes, rays, a reflection table, an array product) that has no
    # per-source linear sum, so ``_validate_geometry`` refuses the extra
    # depths there unless the model stacks them itself.
    _FIELD_MODES: 'frozenset[RunMode]' = frozenset({
        RunMode.COHERENT_TL, RunMode.INCOHERENT_TL, RunMode.SEMICOHERENT_TL,
        RunMode.BROADBAND, RunMode.TIME_SERIES,
    })

    def _default_run_mode(self) -> RunMode:
        """The mode ``run(run_mode=None)`` resolves to: the first declared
        mode (``spec.modes``)."""
        return self._supported_modes[0]

    def _default_run_mode_for(self, frequencies) -> RunMode:
        """The mode ``run(run_mode=None, frequencies=...)`` resolves to:
        ``BROADBAND`` for a ``frequencies=`` vector of more than one element
        on an engine that has that mode, else :meth:`_default_run_mode`. A
        ``Source`` listing several frequencies does not switch it."""
        if (frequencies is not None and np.size(frequencies) > 1
                and RunMode.BROADBAND in self._supported_modes):
            return RunMode.BROADBAND
        return self._default_run_mode()

    def _stacks_source_depths(self, mode) -> bool:
        """Whether a multi-depth ``Source`` is legal in ``mode``: a field
        mode (the base loops, or the engine batches them), a mode the engine
        batches into one deck, or one this model stacks by its own loop."""
        return (mode in self._FIELD_MODES
                or mode in self._traits.native_multi_depth_modes
                or mode in self._traits.python_stacked_modes)

    def scratch_policy(self) -> ScratchPolicy:
        """Where this model's runs put their scratch files and what happens
        to them: the pinned ``work_dir`` (``None`` for a fresh temporary
        directory per run), whether the files are kept (``cleanup=False``)
        and whether a RAM-backed directory was asked for (``use_tmpfs``).
        ``run_parallel`` reads it to decide which work dirs a batch leaves
        behind."""
        return ScratchPolicy(
            pinned_dir=(None if self.work_dir is None
                        else Path(self.work_dir)),
            keeps_files=self.cleanup is False,
            on_tmpfs=bool(self.use_tmpfs))

    def _setup_file_manager(self) -> FileManager:
        """This run's :class:`~uacpy.models._workspace.FileManager`
        (:func:`~uacpy.models._workspace.setup_file_manager`): the pinned
        ``work_dir`` — or its per-depth subdirectory while a per-depth loop
        is inside one depth (:func:`~uacpy.models._workspace.
        _effective_work_dir`) — claimed for this thread, or a fresh temp dir,
        wiped at the end iff ``cleanup``."""
        return setup_file_manager(
            _effective_work_dir(self), model_name=self.model_name,
            use_tmpfs=self.use_tmpfs, cleanup=self.cleanup)

    def _log(self, message: str, level: str = "info"):
        """Emit a tagged line through :func:`uacpy._log.log_message`.
        ``WARN`` / ``ERROR`` always print; ``INFO`` / ``DEBUG`` only when
        ``self.verbose``."""
        log_message(
            self.model_name, message,
            verbose=self.verbose, level=level,
        )

    def validate_inputs(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: Optional[Union['RunMode', str]] = None,
        *,
        frequencies: Optional[np.ndarray] = None,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> None:
        """
        Raise what :meth:`run` would raise for this call before launching.

        Takes exactly the arguments of :meth:`run` and runs the same checks,
        in the same order: the carrier types, ``t_start`` and
        ``output_duration``, the run mode (resolved as ``run()`` resolves it,
        ``frequencies=`` included), the keyword rule, and then the carriers
        against the resolved mode — the source's frequencies and geometry
        type, the source/receiver geometry, and the engine's own refusals of
        a carrier it cannot run (a bottom type its deck cannot spell, say).
        So a batch checked with it up front fails where ``run`` would.

        Parameters
        ----------
        env : Environment
            Environment to validate against.
        source : Source
            Source to validate.
        receiver : Receiver
            Receiver to validate.
        run_mode : RunMode or str, optional
            Run mode, resolved as ``run()`` resolves it: ``None`` stands for
            the model's default mode and a value string (``'coherent_tl'``)
            for its enum member. Single-frequency modes (``COHERENT_TL``,
            ``RAYS``, ``MODES``, …) refuse a Source with more than one
            frequency.
        frequencies, source_waveform, sample_rate, output_duration, t_start
            Keyword-only, as :meth:`run` takes them.

        Raises
        ------
        UnsupportedFeatureError
            If ``run_mode`` is not a mode this model runs, or a keyword is
            one no mode of this model reads.
        InvalidDepthError
            If source depths exceed the model's resolvable depth.
        ConfigurationError
            If source/receiver depths are negative, if ``run_mode`` is a
            single-frequency mode and ``source`` carries multiple
            frequencies (or ``frequencies=`` is passed), if
            ``source.source_type`` is outside ``_supported_source_types``,
            or if ``source.beam_pattern`` is set on a model that does not
            read one.

        Notes
        -----
        The source/receiver geometry checks — including the source's angular
        geometry, i.e. its beam pattern — live in :meth:`_validate_geometry`,
        which checks none on a REFLECTION run (Bounce's and OASR's, whose
        tables read no geometry); an engine's own refusals live in
        :meth:`_validate_engine`.

        The checks read the environment projected from ``env``, as
        ``run()``'s do, and the run's settings are resolved too, so the
        refusals of settings the engine cannot run (a grid too coarse, a
        window too narrow) come from here as well. The warnings of that
        projection and of the geometry checks (an environment collapsed to
        what the engine can run, a source at the surface) fire as in
        ``run()``; the notices of how the run will go (the resolved
        settings', the band's, a rebuilt model's re-derived per-launch
        values) are ``run()``'s and ``run_settings()``'s alone.
        """
        call = self._check_call(
            env, source, receiver, run_mode, frequencies=frequencies,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start, announce=False)
        call = self._check_carriers_of_call(env, source, receiver, call)
        self._resolve_settings(env, source, receiver, call, announce=False)

    def _validate_geometry(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: 'RunMode',
    ) -> None:
        """Check the source/receiver geometry against what the model resolves
        for the resolved ``run_mode``
        (:func:`~uacpy.models._checks.validate_geometry`). A REFLECTION run
        reads no geometry and checks none, so one ``Source`` — its depths
        and its beam pattern included — can be reused across models.
        """
        validate_geometry(self, env, source, receiver, run_mode)

    def _check_source_depths(self, env: 'Environment',
                             source: 'Source') -> float:
        """Refuse a source depth this model cannot resolve; return the
        resolvable depth (:meth:`_max_receiver_depth`).

        The source injects energy into the medium, so it must sit within
        what the model resolves — placing it below is a hard error, and so
        is a negative depth. Receivers are outputs: ones below the
        resolvable depth are accepted and return the model's below-domain
        value (transmitted / evanescent field, or NaN inside a PE absorbing
        layer); :meth:`_validate_geometry`'s warning helpers surface that
        rather than rejecting it.
        """
        return check_source_depths(self, env, source)

    def _receiver_grid_is_paired(self, receiver: 'Receiver') -> bool:
        """Whether this model's deck pairs ``receiver.depths[i]`` with
        ``receiver.ranges[i]`` instead of spanning their Cartesian product.

        Returns ``False`` here because every wrapper but one writes a
        rectilinear grid; Bellhop overrides it for ``grid_type='I'``
        (``RunType(5:5)='I'``). The paired flag lives on the model rather
        than on :class:`Receiver` because the same Receiver written to a
        rectilinear deck genuinely does span the product.
        """
        return False

    def compute_field(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        *,
        run_mode: Optional['RunMode'] = None,
    ) -> Field:
        """Compute the pressure field on the receiver grid (thin wrapper
        around ``run``): the coherent complex pressure by default, whose
        ``.tl`` / ``.dB`` give the transmission loss, or the real dB field
        of an ``INCOHERENT_TL`` / ``SEMICOHERENT_TL`` run.

        Parameters
        ----------
        env : Environment
            Ocean environment.
        source : Source
            Acoustic source.
        receiver : Receiver
            Receiver grid. Required — depth/range resolution is a physical
            decision and is not auto-generated.
        run_mode : RunMode or str, optional
            ``COHERENT_TL`` (default), ``INCOHERENT_TL`` or
            ``SEMICOHERENT_TL``, or its value string (``'coherent_tl'``)
            as ``run()`` accepts. Other modes raise — call ``model.run()``
            directly for those.

        Returns
        -------
        result : Field
            The pressure field. A ``Source`` with more than one depth gives
            one Field with a leading ``source_depth`` axis, from every
            model: an engine whose ``spec.traits.native_multi_depth_modes``
            lists the mode writes every depth into one deck; every other
            engine runs once per depth
            (:func:`~uacpy.models._stacking.run_per_source_depth`).
            ``field.superpose()`` adds the sources' complex pressure with
            ``source.weights``.

        Examples
        --------
        >>> bellhop = Bellhop()
        >>> rcv = uacpy.Receiver(depths=np.linspace(0, env.depth, 50),
        ...                       ranges=np.linspace(100, 10_000, 100))
        >>> field = bellhop.compute_field(env, source, rcv)
        """
        # Every ``compute_*`` names the engines that run its mode, read from
        # the engine registry when the refusal is raised (every engine module
        # is importable by then), so a new engine joins the advice without
        # an edit here.
        self._require_mode(RunMode.COHERENT_TL, "pressure field computation")
        tl_modes = (
            RunMode.COHERENT_TL, RunMode.INCOHERENT_TL, RunMode.SEMICOHERENT_TL,
        )
        # ``run()``'s one reading of the argument (a RunMode, its value
        # string, or None for COHERENT_TL), then the TL-only membership
        # compute_field adds.
        run_mode = self._resolve_run_mode(run_mode,
                                          default=RunMode.COHERENT_TL)
        if run_mode not in tl_modes:
            got = run_mode.name
            raise ConfigurationError(
                f"compute_field() got run_mode={got}; only COHERENT_TL / "
                f"INCOHERENT_TL / SEMICOHERENT_TL (or their value strings "
                f"{[m.value for m in tl_modes]}) are accepted. Call "
                f"{self.model_name}.run(run_mode=…) for other modes."
            )
        return self.run(env, source, receiver, run_mode=run_mode)

    def compute_rays(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Union[Rays, ResultStack]:
        """Compute ray paths (thin wrapper around ``run``).

        ``receiver`` is required — the receiver grid defines the ray-box
        extent and recording locations and is not auto-generated.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        result : Rays or ResultStack
            Ray paths, or a :class:`ResultStack` of them over source depth:
            the reader splits a multi-depth ``.ray`` into one slab per
            source depth (``uacpy/io/oalib_reader.py``), so a run over a
            ``Source`` with more than one depth hands back a
            ``ResultStack`` over ``source_depth``.

        Examples
        --------
        >>> bellhop = Bellhop()
        >>> rcv = uacpy.Receiver(depths=np.array([env.depth / 2]),
        ...                       ranges=np.linspace(0, 10_000, 50))
        >>> rays = bellhop.compute_rays(env, source, rcv)
        """
        self._require_mode(RunMode.RAYS, "ray path computation")
        return self.run(env, source, receiver, run_mode=RunMode.RAYS)

    def compute_arrivals(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Union[Arrivals, ResultStack]:
        """
        Compute the arrival structure (convenience wrapper around ``run``).

        Parameters
        ----------
        env : Environment
            Ocean environment.
        source : Source
            Acoustic source.
        receiver : Receiver
            Receiver array.

        Returns
        -------
        result : Arrivals or ResultStack
            Arrival data, or a :class:`ResultStack` of it over source depth:
            the reader splits a multi-depth ``.arr`` into one slab per
            source depth (``uacpy/io/oalib_reader.py``), so a run over a
            ``Source`` with more than one depth hands back a
            ``ResultStack`` over ``source_depth``.

        Raises
        ------
        UnsupportedFeatureError
            If the model does not support arrival computation.

        Examples
        --------
        >>> bellhop = Bellhop()
        >>> arrivals = bellhop.compute_arrivals(env, source, receiver)
        """
        self._require_mode(RunMode.ARRIVALS, "arrival computation")
        return self.run(env, source, receiver, run_mode=RunMode.ARRIVALS)

    def compute_modes(
        self,
        env: Environment,
        source: Source,
    ) -> Modes:
        """
        Compute normal modes (convenience wrapper around ``run``).

        Parameters
        ----------
        env : Environment
            Ocean environment. A range-dependent env is collapsed to range-
            independent (with a warning) before the mode solve.
        source : Source
            Acoustic source (used for frequency).

        Returns
        -------
        result : Modes
            The modes.

        Raises
        ------
        UnsupportedFeatureError
            If the model does not support mode computation.

        Notes
        -----
        This is the one ``compute_*`` wrapper that takes no ``receiver``:
        normal modes are receiver-independent depth eigenfunctions, so there is
        nothing for the caller to position. It is ``run(env, source, None,
        run_mode=RunMode.MODES)``: the engine builds the depth grid the modes
        are tabulated on, and ``run_settings`` with the same arguments
        previews it. How many modes are kept is the model's own setting
        (``Kraken(n_modes=...)``), as every other run reads it.

        Examples
        --------
        >>> kraken = Kraken(n_modes=50)
        >>> modes = kraken.compute_modes(env, source)
        >>> wavenumbers = modes.k
        >>> mode_shapes = modes.phi
        """
        self._require_mode(RunMode.MODES, "normal mode computation")
        return self.run(env, source, None, run_mode=RunMode.MODES)

    def compute_eigenrays(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Union[Rays, ResultStack]:
        """Compute eigenrays — rays that arrive at the receiver(s).

        Thin wrapper around ``run(run_mode=RunMode.EIGENRAYS)``. Returns
        the raw :class:`Rays` from the solver — or, for a multi-depth
        ``Source``, a ``ResultStack`` of them over ``source_depth``
        (one eigenray deck per depth: the ``.ray`` file carries no
        per-source boundary to split on).
        For a single-point target build a 1-point ``Receiver`` first:

        >>> receiver = uacpy.Receiver(depths=[30.0], ranges=[2000.0])
        >>> rays = bellhop.compute_eigenrays(env, source, receiver)
        >>> close = rays.top_n_by_miss(8).truncate_at_receiver()
        >>> direct = rays.filter_by_bounces(kind='direct')
        >>> within = rays.filter_by_miss_distance(max_miss=15.0)

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        """
        self._require_mode(RunMode.EIGENRAYS, "eigenray computation")
        return self.run(env, source, receiver, run_mode=RunMode.EIGENRAYS)

    def compute_reflection(
        self,
        env: Environment,
        source: Source,
        receiver: Optional[Receiver] = None,
    ) -> ReflectionCoefficient:
        """Compute plane-wave reflection coefficients.

        Dispatches to ``run(run_mode=RunMode.REFLECTION)``. Models that
        do not declare ``RunMode.REFLECTION`` in ``supported_modes``
        (everything except Bounce and OASR) raise
        :class:`UnsupportedFeatureError`.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source (its frequency).
        receiver : Receiver, optional
            Not read for its geometry: a reflection table is a plane-wave
            quantity of the seabed. Bounce sizes its angular sampling for
            the farthest range when one is given; without one (``None``,
            the default) ``Bounce(rmax=)`` or ``n_angles=`` sizes it.
        """
        self._require_mode(RunMode.REFLECTION, "reflection coefficient computation")
        return self.run(env, source, receiver, run_mode=RunMode.REFLECTION)

    def compute_time_series(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        *,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        frequencies: Optional[np.ndarray] = None,
        t_start: Optional[float] = None,
    ) -> Field:
        """Compute time-domain pressure p(t) at the receiver(s).

        Forwards ``source_waveform``, ``sample_rate``, ``output_duration``,
        ``frequencies`` and ``t_start`` to
        ``run(run_mode=RunMode.TIME_SERIES)``. ``output_duration`` is the
        record's length and ``t_start`` the time of its first sample
        (seconds after emission; ``None`` opens it just before the earliest
        arrival) — on every engine that can place its record.
        ``frequencies`` sets the synthesis grid outright — its spacing
        ``Δf`` makes the record ``1/Δf`` long, so on the IFFT engines
        ``output_duration`` beside it is refused, naming both. Unset, the
        IFFT engines
        (RAM, Scooter, Kraken, OASP, OASSP) run once on a record estimated
        from the inputs (see :meth:`run`), and the fold warning names a
        longer ``output_duration=`` when the trace shows the record was
        short. ``output_duration`` (seconds) sets the record: the IFFT
        engines' synthesis window, and Bellhop's delay-and-sum window over
        its arrivals — e.g. the length of an animation. SPARC marches
        ``source_waveform`` when its ``pulse_type`` is unpinned (its own
        pulse otherwise) and takes ``output_duration`` as the end of its
        own record, ``time_max``; it cannot place ``t_start``. Every other
        TIME_SERIES model requires the waveform/rate.

        ``sample_rate`` is the rate of ``source_waveform`` (Hz) and of the
        returned trace on every engine: Bellhop places each arrival on that
        rate's samples, and the IFFT synthesizers (Kraken, Scooter, RAM,
        OASP, OASSP) sum the band at ``t_start + n/sample_rate`` exactly,
        ``sample_rate/Δf`` samples per record (the next whole number above
        it when that is not whole). A record ``1/Δf`` shorter than the
        waveform is refused rather than returned folded.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        source_waveform : ndarray, optional
            Source time series, sampled at ``sample_rate``.
        sample_rate : float, optional
            Sample rate (Hz) of ``source_waveform``.
        output_duration : float, optional
            Record length (s).
        frequencies : array_like, optional
            The synthesis frequency grid (Hz), in place of the derived one.
        t_start : float, optional
            Time (s after emission) of the first sample; ``None`` opens the
            record just before the earliest arrival.

        Returns
        -------
        result : Field
            The time-domain ``Field``; for a multi-depth ``Source`` one
            Field with a leading ``source_depth`` axis (one run per depth,
            every trace on one time axis); ``field.superpose()`` sums the
            traces with ``source.weights``.
        """
        self._require_mode(RunMode.TIME_SERIES, "time-series computation")
        return self.run(
            env, source, receiver,
            run_mode=RunMode.TIME_SERIES,
            source_waveform=source_waveform,
            sample_rate=sample_rate,
            output_duration=output_duration,
            frequencies=frequencies,
            t_start=t_start,
        )

    def compute_transfer_function(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        *,
        frequencies: Optional[np.ndarray] = None,
    ) -> Field:
        """Compute broadband complex transfer function H(f).

        Dispatches to ``run(run_mode=RunMode.BROADBAND)``. Pass
        ``frequencies=`` to override ``source.frequencies`` for the
        sweep.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        frequencies : array_like, optional
            The sweep (Hz), in place of ``source.frequencies``.

        Returns
        -------
        result : Field
            The ``H(f)`` ``Field``; for a multi-depth ``Source`` one Field
            with a leading ``source_depth`` axis (one run per depth);
            ``field.superpose()`` adds them with ``source.weights``.
        """
        self._require_mode(RunMode.BROADBAND, "broadband transfer-function computation")
        return self.run(
            env, source, receiver,
            run_mode=RunMode.BROADBAND,
            frequencies=frequencies,
        )

    def compute_covariance(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Covariance:
        """Compute hydrophone-array covariance matrix C(f, i, j).

        Dispatches to ``run(run_mode=RunMode.COVARIANCE)``. Two models
        declare this mode: OASN returns the noise-field covariance, OASS the
        reverberant-field covariance.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        """
        self._require_mode(RunMode.COVARIANCE, "covariance-matrix computation")
        return self.run(env, source, receiver, run_mode=RunMode.COVARIANCE)

    def compute_replicas(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Replicas:
        """Compute replica fields at the array elements per candidate
        source position (matched-field-processing templates).

        Dispatches to ``run(run_mode=RunMode.REPLICA)``. OASN is the one
        model declaring this mode.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        """
        self._require_mode(RunMode.REPLICA, "replica-field computation")
        return self.run(env, source, receiver, run_mode=RunMode.REPLICA)

    def compute_reverberation(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Field:
        """Compute the scattered (reverberant) field from rough interfaces.

        Dispatches to ``run(run_mode=RunMode.REVERBERATION)``; OASS is the
        model declaring this mode. The environment must carry the rough
        interface the scattering kernel acts on.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source.
        receiver : Receiver
            The receiver grid.
        """
        self._require_mode(RunMode.REVERBERATION, "reverberation computation")
        return self.run(env, source, receiver,
                        run_mode=RunMode.REVERBERATION)

    def _resolve_executable(self, executable, find, *,
                            label: Optional[str] = None) -> Path:
        """Store the user's ``executable`` arg verbatim and return the binary
        as an absolute path.

        Keeps ``self.executable`` exactly as passed (``None`` when
        auto-detected) so ``copy()`` / ``__repr__`` — which read every
        constructor knob off ``self.<param>`` — round-trip the *intent*: a
        clone re-resolves the binary instead of re-pinning an
        already-resolved absolute path.

        Parameters
        ----------
        executable : str or Path, optional
            The user's constructor argument, verbatim.
        find : callable
            Zero-argument callable that locates the binary when
            ``executable`` is ``None`` (typically a :meth:`_find_binary`
            closure).
        label : str, optional
            Model label for :class:`ExecutableNotFoundError`. Defaults to
            ``self.model_name``.
        """
        self.executable = Path(executable) if executable is not None else None
        # Every launch runs with ``cwd=`` a scratch directory, and POSIX
        # resolves a relative program path against the child's cwd, so the
        # returned launch path is absolute.
        exe = (self.executable.expanduser().resolve()
               if self.executable is not None else find())
        if not _is_runnable(exe):
            raise executable_not_found(
                label or self.model_name, exe,
                keyword='executable' if self.executable is not None else None,
                reason=(None if not exe.exists() else
                        'not an executable file' if not exe.is_file() else
                        'the execute permission is not set'),
            )
        return exe

    def _find_binary(self, backend: str) -> Path:
        """The binary of ``backend``, searched where :attr:`_BINARIES`
        declares it (:meth:`~uacpy.models._launch.BinarySearch.find`)."""
        return self._BINARIES[backend].find(self.model_name)

    @classmethod
    def _default_backend(cls) -> Optional[str]:
        """The backend whose binary a construction with neither
        ``backend=`` nor ``executable=`` resolves: the first entry of
        :attr:`_BINARIES`, ``None`` for a class that declares none. Read
        off the declaration; nothing is constructed."""
        return next(iter(cls._BINARIES), None)

    def _repr_backend(self) -> Optional[str]:
        """The backend :meth:`__repr__` names when ``backend=`` was left
        ``None``: ``None`` here, where the backend is chosen per
        environment at run (Kraken, RAM) or the engine has one binary."""
        return None

    def _launch_context(self) -> LaunchContext:
        """This engine's side of a binary launch
        (:class:`~uacpy.models._launch.LaunchContext`): its name, its launch
        seam :meth:`_run_subprocess`, the child's stdout logged when the
        ``debug`` level prints, and the ERROUT messages its traits call
        benign (``spec.traits.benign_fortran_fatals``). An engine launches
        with :func:`~uacpy.models._launch.run_launch` or, for a binary that
        writes a ``.prt``, :func:`~uacpy.models._launch.run_prt_binary`."""
        return LaunchContext(
            model_name=self.model_name, run=self._run_subprocess,
            log=self._log if _log_enabled(self.verbose, 'debug') else None,
            benign_fatals=self._traits.benign_fortran_fatals,
            prt_line_notes=self._traits.prt_line_notes)

    def _run_subprocess(
        self,
        cmd,
        cwd,
        timeout: Optional[float] = None,
        env: Optional[dict] = None,
    ):
        """Run a binary through :func:`~uacpy.models._launch.run_subprocess`
        with this model's name, verbosity and ``timeout`` (unless one is
        given). Every launch of every engine passes here, the one place a
        run can be stopped before its binary starts."""
        return run_subprocess(
            self.model_name, cmd, cwd,
            timeout=self.timeout if timeout is None else timeout,
            verbose=self.verbose, env=env)

    def _project_environment(self, env: 'Environment', *,
                             request=None) -> 'Environment':
        """Return :meth:`_environment_projection`'s copy of ``env``, with
        every unsupported feature collapsed, after one ``FallbackWarning`` per
        dropped feature, in the order the features are collapsed.
        ``request`` is the checked call (Bellhop reads its
        ``engine_request``), ``None`` when the hook is called on its own.

        A subclass that overrides this calls ``super()`` (Kraken) or warns
        what :meth:`_environment_projection` returns (Bellhop, which says one
        of those notices with the knob behind it), rather than reimplementing
        the projection.
        """
        projected, notices = self._environment_projection(env)
        for message in notices:
            warnings.warn(message, FallbackWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        return projected

    def _environment_projection(self, env: 'Environment'):
        """``(projected, notices)``: :func:`~uacpy.models._projection.
        environment_projection` of ``env`` for this model — its capabilities
        (:attr:`supported_features`) and its resolved collapse policy. Pure:
        warns nothing, so a nested model's projection can be computed again
        without repeating what was said."""
        return environment_projection(
            env, model_name=self.model_name,
            supported=frozenset(self.supported_features),
            collapse=self._collapse, user_collapse=self._user_collapse)

    def _max_receiver_depth(self, env: 'Environment') -> float:
        """Deepest receiver depth this model can resolve the field at: the
        seafloor, or the deepest modelled interface when
        ``spec.traits.receivers_reach_sediment``
        (:func:`~uacpy.models._checks.total_media_depth`).

        The value gates source and receiver depths asymmetrically in
        :meth:`_validate_geometry`: a source below it raises, a receiver
        below it only warns. Changing it therefore changes which source
        placements are legal, not just which receivers warn.
        """
        if self._traits.receivers_reach_sediment:
            return total_media_depth(env)
        return float(env.depth)

    def _source_below_domain_note(self, env: 'Environment',
                                  resolvable_depth: float):
        """Extra paragraph for the source-below-``_max_receiver_depth``
        error, or ``None``.

        The generic message states the depth and the limit; a model whose
        limit sits above what its engine can compute overrides this to say
        which of the two it is, so the user is not left reading a numerical
        limit as a physical one.
        """
        return None

    def _require_mode(self, mode: RunMode, what: str) -> None:
        """Refuse ``what``, a ``compute_*`` wrapper's task, on a model that
        does not run ``mode``, naming the engines that do."""
        if not self.supports_mode(mode):
            raise UnsupportedFeatureError(
                self.model_name, what, alternatives=engines_running(mode))

    def __repr__(self) -> str:
        """``ClassName(arg=val, …)`` showing only constructor params whose
        current value differs from the constructor default. A ``backend=``
        left ``None`` shows the backend the instance resolved at
        construction (:meth:`_repr_backend`), when it resolves one.

        Walks ``__init__`` along the MRO (subclasses forward their host
        options to ``super().__init__``, so the union of named parameters
        across the chain is the full configuration surface). Reads each
        param off ``self.<name>`` — the same contract that powers
        ``model.copy``. Ndarrays and long sequences are summarised so
        the result stays one-line-readable even when a model has many
        knobs.
        """
        return model_repr(self)


#: The host options (:mod:`uacpy.models._host`): the keyword parameters of
#: :meth:`PropagationModel.__init__`, their one declaration. Every engine's
#: constructor repeats them (checked when its class is defined) and forwards
#: them with :func:`_host_options`; :func:`~uacpy.models._host.
#: set_host_options` validates and stores them.
_HOST_OPTIONS = tuple(
    inspect.signature(PropagationModel.__init__).parameters)[1:]


def _host_options(namespace) -> Dict[str, Any]:
    """The host options (:data:`_HOST_OPTIONS`) among ``namespace`` — an
    engine constructor's ``locals()`` before its first statement — as
    :meth:`PropagationModel.__init__` takes them:
    ``super().__init__(**_host_options(locals()))``."""
    return {name: namespace[name] for name in _HOST_OPTIONS}
