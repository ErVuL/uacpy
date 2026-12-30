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
    ESTIMATED_RECORD_ORIGIN, BandResolution,
    arrivals_record, arrivals_record_notice, frequencies_text,
    pad_waveform_to_duration, pulse_length, resolve_band,
    source_carrying_band, source_with_ascending_band, time_settings,
    weigh_band_measurement,
)
from uacpy.models._checks import (
    check_carrier_types, check_run_signature, check_source_depths,
    evaluate_absorption_over_the_band, refuse_a_band_not_stated_once,
    reject_unsupported_run_kwargs, require_timeseries_signal, speed_bounds,
    total_media_depth, validate_geometry, warn_if_the_surface_sits_above_0_m,
    warn_ignored_run_kwargs, warn_receivers_within_a_wavelength,
)
from uacpy.models._extract import (
    _settings_as_run, check_output_contract, run_notes_of, stamp_environment,
)
from uacpy.core._records import _plain
from uacpy.core._validate import real_scalar_or_none
from uacpy.models._knobs import (
    count_knob_names, read_numeric_knobs, refuse_unknown_knob, stored_count,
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
_RUN_KEYWORDS = ('source_waveform', 'sample_rate', 'output_duration',
                 't_start')

#: The keywords only a TIME_SERIES run reads.
_TIME_SERIES_KEYWORDS = frozenset({'source_waveform', 'sample_rate',
                                   'output_duration', 't_start'})

#: The stage-4/5 hooks every engine implements, in the order
#: :meth:`PropagationModel._run_engine` calls them.
_STAGE_HOOKS = ('_write_input', '_launch', '_read_output', '_to_result')

#: Every member of :class:`PropagationModel` an engine may override, by the
#: stage that reads it: docs/DEV.md §2.2 lists each with its default and the
#: engines that override it. The four of :data:`_STAGE_HOOKS` are abstract.
#: Bellhop's ``_features`` and SPARC's ``_supported_source_types`` are not
#: hooks: properties over the attributes ``__init__`` sets.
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
    '_requested_frequencies',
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
    where the mode cannot place a record), the Source every later stage
    reads, and the environment the engine runs on: the caller's, projected
    onto what the engine reads. ``source`` is the caller's with its
    frequencies in ascending order
    (:func:`~uacpy.models._band.source_with_ascending_band`), the caller's
    own object when they already ascend; the stages read it here and are
    handed no other. A Source without frequencies (a TIME_SERIES run whose
    waveform states the band) is replaced in stage 3 by one listing the
    band resolved from the waveform
    (:func:`~uacpy.models._band.source_carrying_band`), the one the engine's
    settings and launches read. ``env`` is
    ``None`` until stage 1 projects it
    (:meth:`PropagationModel._check_carriers_of_call`). ``engine_request``
    is what an engine's own entry point asked for beyond :meth:`run`'s
    keywords (the BOUNCE knobs of ``Bellhop.run_with_bounce``), ``None``
    from ``run``."""
    mode: 'RunMode'
    kwargs: Dict[str, object]
    source: 'Source'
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
    """Base class of every propagation engine: one run protocol, constructor knobs.

    An engine is configured by keyword-only constructor knobs kept as same-named
    attributes; :meth:`copy` sweeps them, :meth:`run` runs one call.

    Parameters
    ----------
    use_tmpfs : bool, optional
        Work in a RAM-backed directory, ``/dev/shm``; refused beside
        ``work_dir``. Default is False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'`` adds INFO, ``'debug'`` adds DEBUG
        (command lines, grid choices). Default is False: WARN and ERROR only.
    work_dir : str or Path, optional
        Directory for the run's files. Default is None: a temporary one per
        run.
    cleanup : bool, optional
        Delete the run's files when it returns; ``False`` leaves a temporary
        directory to the caller. Default is None: only one uacpy created.
    timeout : float or None, optional
        Wall-clock limit per launch, s, positive; a launch past it is killed
        with ``ModelExecutionError``. None for no limit. Default is 600.0.
    collapse : dict, optional
        Collapse method per feature the engine does not read, over the
        defaults: ``'bathymetry'`` ``'max'``, ``'ssp'`` ``'mean'``,
        ``'bottom_range'`` ``'median'``, ``'bottom_layers'`` ``'halfspace'``,
        ``'altimetry'`` ``'drop'``, ``'surface'`` ``'r0'``, ``'elastic'``
        ``'fluid'``. Default is None.

    Attributes
    ----------
    model_name : str
        The class name.

    Raises
    ------
    ConfigurationError
        ``knob.unknown`` (assigning an attribute that is no knob),
        ``knob.not_boolean`` (``use_tmpfs``, ``cleanup``),
        ``value.not_a_number`` (``timeout``); without a code, ``use_tmpfs``
        beside ``work_dir``, a ``timeout`` not positive and finite, an
        unknown ``verbose``, collapse key or method.

    Warns
    -----
    FallbackWarning
        A ``collapse`` key that reduces nothing in a run.

    See Also
    --------
    uacpy.models.ModelSpec : The declarations an engine class makes.
    uacpy.models.RunSettings : The record of what one run resolved.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
    >>> band = uacpy.Source(depths=50.0, frequencies=[90.0, 100.0, 110.0])
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[1000.0, 2000.0])
    >>> settings = uacpy.Kraken().run_settings(env, band, receiver)
    >>> settings.run_mode
    <RunMode.BROADBAND: 'broadband'>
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
        would read it. A count knob is stored as the ``int`` a whole number
        is, one per medium as a tuple
        (:func:`~uacpy.models._knobs.stored_count`), at construction and on
        every later assignment alike."""
        if vars(self).get('_constructed'):
            refuse_unknown_knob(self, name)
        if name in count_knob_names(type(self)):
            value = stored_count(value)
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

        # When the subclass declares a ModelSpec, apply it now, over the
        # defaults above. An engine whose knob decides a capability reads
        # it off the knob (Bellhop's ``_features``).
        if self.spec is not None:
            self._apply_spec()
        # Independent of spec: a model may declare ``provenance_id`` without one.
        self._warn_restricted_provenance()

    @property
    def model_source(self):
        """The engine's ``ModelProvenance``: authors, licence and citation.

        None when the class names no ``provenance_id``.
        """
        return model_provenance(self.provenance_id)

    @property
    def citation(self) -> str:
        """The engine's own bibliographic reference, ``''`` when unknown.
        """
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

        Sets ``_supported_modes``, ``_features`` and
        ``_supported_source_types`` from the declarative manifest. The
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
                    f"RunMode member or its string value; "
                    f"{self.model_name} runs "
                    f"{[m.value for m in self._supported_modes]}.")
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
        """The run modes this engine runs, its default first.
        """
        return self._supported_modes

    def supports_mode(self, mode: RunMode) -> bool:
        """Whether this engine runs ``mode``.

        Parameters
        ----------
        mode : RunMode
            The run mode asked about.

        Returns
        -------
        bool
            True when ``mode`` is in :attr:`supported_modes`.
        """
        return mode in self._supported_modes

    @property
    def supported_features(self) -> List[str]:
        """The environment features this instance reads.

        Such as ``'range_dependent_ssp'``; any other is collapsed with a warning.
        """
        return sorted(self._features)

    def supports_feature(self, name: str) -> bool:
        """Whether this instance reads environment feature ``name``.

        Parameters
        ----------
        name : str
            A feature name, as :attr:`supported_features` lists them.

        Returns
        -------
        bool
            True when the feature reaches the engine uncollapsed.

        Raises
        ------
        ConfigurationError
            A name that is no feature, which would otherwise read as False.
        """
        if name not in _CAPABILITY_FLAGS:
            raise ConfigurationError(
                f"{type(self).__name__}.supports_feature: unknown capability "
                f"{name!r}; expected one of {sorted(_CAPABILITY_FLAGS)}."
            )
        return name in self._features

    def copy(self, **overrides) -> Self:
        """A new engine with this one's knobs, ``overrides`` replacing some.

        Parameters
        ----------
        **overrides
            Constructor knobs to change.

        Returns
        -------
        PropagationModel
            An instance of the same class; this one is left as it is.

        Raises
        ------
        ConfigurationError
            ``knob.unknown``: a key that is not a constructor knob. An
            override the constructor refuses keeps the constructor's
            refusal and code.
        """
        return model_copy(self, overrides)

    def run(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: Optional[RunMode] = None,
        *,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> Result:
        """Run the engine once and return its result.

        Every setting is resolved before the launch and recorded as
        ``result.run_settings``; a keyword only another mode reads is dropped.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies``, in any order, are the run's (one on a
            band mode centres the engine's default band, 128 bins over ``0.5·fc``;
            OASP and OASSP march their own ladder, on a band from the bin at or
            below the lowest frequency, their settings keeping
            ``requested_frequencies`` and ``marched_frequencies``). Left unset,
            ``source_waveform`` states the band of a ``TIME_SERIES`` run.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode or str, optional
            What to compute, a member or its value string. Default is None: the
            engine's first mode, ``BROADBAND`` for several frequencies,
            ``TIME_SERIES`` for none.
        source_waveform : array_like, optional
            Source time series of a ``TIME_SERIES`` run (Bellhop, Kraken, Scooter,
            SPARC, RAM, MultimodalPE, STAR, OASP, OASSP) beside a Source
            without frequencies; the band is derived from it. Default is None.
        sample_rate : float, optional
            Rate of ``source_waveform`` and of the returned trace, Hz; given with
            it. Default is None.
        output_duration : float, optional
            Record length of a ``TIME_SERIES`` run, s; the band's frequency step is
            its inverse. Default is None: three times the record holding the
            arrivals the inputs bound and the pulse.
        t_start : float, optional
            Time of the first sample, s after emission. Default is None: just
            before the earliest arrival.

        Returns
        -------
        Result
            The ``outputs`` class of the mode: a :class:`~uacpy.Field` for the
            field modes, with a leading ``source_depth`` axis for several depths,
            a :class:`~uacpy.ResultStack` of rays or arrivals per depth, a
            :class:`~uacpy.Modes`. It records ``env``'s ``location``,
            ``transect``, ``date`` and ``data_sources``.

        Raises
        ------
        ConfigurationError
            ``carriers.wrong_type``, ``source.multiple_depths``,
            ``source.above_surface``, ``receiver.above_surface``,
            ``receiver.no_positive_range``, ``beam_pattern.unsupported``,
            ``time_series.signal_missing``, ``source_waveform.not_a_real_pulse``,
            ``run.band_stated_twice`` (Source frequencies and a
            ``source_waveform``), ``source.no_frequencies`` (a Source without
            frequencies and no ``source_waveform``, or on a mode other than
            ``TIME_SERIES``), ``frequencies.not_equispaced``,
            ``reflection_file.not_irc``, ``attenuation.above_ceiling`` (a seabed,
            surface or constant water attenuation over the AT solvers' 54.6 dB/λ),
            ``value.not_a_number`` / ``value.not_finite`` / ``value.not_positive``
            (``t_start``, ``output_duration``), ``source_waveform.no_band`` (a
            waveform under two samples or all zero), ``memory.exceeds_free`` (more
            than the host reports free), ``weights.no_phase`` (a weight on a dB
            output), ``weights.complex_on_real`` (a complex ``Source`` weight
            on a ``TIME_SERIES`` trace), ``weights.no_phase_reference`` (a
            complex weight on an output with no phase reference); without a
            code, several frequencies on a single-frequency mode, an unknown
            mode string.
        UnsupportedFeatureError
            ``feature.unsupported`` (a mode the engine does not run),
            ``run_keyword.unsupported`` (a keyword no mode of it reads),
            ``surface.precalc_unsupported``.
        InvalidDepthError
            ``depth.beyond_domain``: a source below the deepest seafloor.
        OutputContractError
            ``output.contract_broken``: the result read back is not the class,
            ``kind`` or unit the run settings declare.
        ModelExecutionError
            The binary fails or exceeds ``timeout``.
        TypeError
            A keyword outside the signature.

        Warns
        -----
        FallbackWarning
            A feature collapsed; a keyword this mode does not read; a record
            longer than ``output_duration`` asked; ``t_start`` on SPARC.

        See Also
        --------
        run_settings : The same resolution, without the launch.
        uacpy.Field.synthesize_time_series : Several signals from one ``BROADBAND`` run.
        """
        call = self._check_call(
            env, source, receiver, run_mode,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start)
        return self._run_call(env, receiver, call)

    def run_settings(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: Optional[RunMode] = None,
        *,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> RunSettings:
        """The settings :meth:`run` would use for this call, without running.

        It raises and warns as ``run`` does up to the launch; what only the deck
        writers or the engine find comes from ``run`` alone.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies``, in any order, are the run's (one on a
            band mode centres the engine's default band, 128 bins over ``0.5·fc``;
            OASP and OASSP their own ladder). Left unset, ``source_waveform`` states
            the band of a ``TIME_SERIES`` run.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode or str, optional
            What to compute, a member or its value string. Default is None: the
            engine's first mode, ``BROADBAND`` for several frequencies,
            ``TIME_SERIES`` for none.
        source_waveform : array_like, optional
            Source time series of a ``TIME_SERIES`` run (Bellhop, Kraken, Scooter,
            SPARC, RAM, MultimodalPE, STAR, OASP, OASSP) beside a Source
            without frequencies; the band is derived from it. Default is None.
        sample_rate : float, optional
            Rate of ``source_waveform`` and of the returned trace, Hz; given with
            it. Default is None.
        output_duration : float, optional
            Record length of a ``TIME_SERIES`` run, s; the band's frequency step is
            its inverse. Default is None: three times the record holding the
            arrivals the inputs bound and the pulse.
        t_start : float, optional
            Time of the first sample, s after emission. Default is None: just
            before the earliest arrival.

        Returns
        -------
        RunSettings
            The record ``run`` stamps on its result as ``result.run_settings``.
        """
        call = self._check_call(
            env, source, receiver, run_mode,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start)
        call = self._check_carriers_of_call(env, receiver, call)
        return self._resolve_settings(env, receiver, call)[0]

    def projected_environment(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
        run_mode: Optional[RunMode] = None,
        *,
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> Environment:
        """The environment :meth:`run` hands the engine for this call.

        It is ``env`` with each feature the engine does not read collapsed. It runs ``run``'s first two stages, so it warns and refuses as they do. A
        range-stepping engine (Kraken's segments, RAM's updates) can differ from it
        by one step.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies``, in any order, are the run's (one on a
            band mode centres the engine's default band, 128 bins over ``0.5·fc``;
            OASP and OASSP their own ladder). Left unset, ``source_waveform`` states
            the band of a ``TIME_SERIES`` run.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode or str, optional
            What to compute, a member or its value string. Default is None: the
            engine's first mode, ``BROADBAND`` for several frequencies,
            ``TIME_SERIES`` for none.
        source_waveform : array_like, optional
            Source time series of a ``TIME_SERIES`` run (Bellhop, Kraken, Scooter,
            SPARC, RAM, MultimodalPE, STAR, OASP, OASSP) beside a Source
            without frequencies; the band is derived from it. Default is None.
        sample_rate : float, optional
            Rate of ``source_waveform`` and of the returned trace, Hz; given with
            it. Default is None.
        output_duration : float, optional
            Record length of a ``TIME_SERIES`` run, s; the band's frequency step is
            its inverse. Default is None: three times the record holding the
            arrivals the inputs bound and the pulse.
        t_start : float, optional
            Time of the first sample, s after emission. Default is None: just
            before the earliest arrival.

        Returns
        -------
        Environment
            A new environment, a copy when nothing is collapsed; Bellhop's BOUNCE
            route keeps the layered seabed, which stage 3 reduces.

        Warns
        -----
        FallbackWarning
            One per feature collapsed, in ``run``'s order.
        """
        call = self._check_call(
            env, source, receiver, run_mode,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start, announce=False)
        return self._check_carriers_of_call(env, receiver, call).env

    # ── a producer another engine runs ──────────────────────────────────

    def _producer_settings(self, env, source, receiver, mode):
        """``(settings, notices)`` of this model run by another engine as a
        producer (Bellhop's BOUNCE table, the OASES mean field): stages 1-3
        of a call with no TIME_SERIES keywords, saying nothing; the band it
        runs is ``source.frequencies``. The
        lossless-water notice is skipped (``announce=False``), the notices
        of the environment projection are returned for the caller to
        record, and the stage-3 notices stay on ``settings.engine`` for the
        caller's :meth:`_announce_engine_settings`. The projection is the
        pure :meth:`_environment_projection`; no producer engine overrides
        :meth:`_project_environment`."""
        call = self._check_call(
            env, source, receiver, mode,
            source_waveform=None, sample_rate=None, output_duration=None,
            t_start=None, announce=False)
        normalised = self._normalise_env(env, call.mode)
        self._check_time_series_keywords(call)
        projected, notices = self._environment_projection(normalised)
        self._check_carriers(projected, call.source, receiver, call.mode,
                             request=call)
        settings, _ = self._resolve_settings(
            env, receiver, dataclasses.replace(call, env=projected),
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

    def _run_call(self, env, receiver, call: _RunCall):
        """:meth:`run` after :meth:`_check_call`: stages 1-6 of ``call``,
        on its Source (``call.source``).
        An engine's own entry point (``Bellhop.run_with_bounce``) checks its
        call with :meth:`_check_call`, sets its ``engine_request`` and runs
        it here."""
        call = self._check_carriers_of_call(env, receiver, call)
        # A run started by one of the launches is inside this one; stage 3
        # is not, as in run_settings(), so it gives the notices of the
        # caller's run (a Source without frequencies has its lossless-water
        # notice there).
        settings, call = self._resolve_settings(env, receiver, call)
        token = _INSIDE_RUN.set(True)
        try:
            result, settings = self._execute_call(env, receiver, call,
                                                  settings)
            stamp_environment(result, env)
            return self._stamp_run_settings(result, settings)
        finally:
            _INSIDE_RUN.reset(token)

    def _check_carriers_of_call(self, env, receiver,
                                call: _RunCall) -> _RunCall:
        """Stages 1-2 after :meth:`_check_call`, for :meth:`run`,
        :meth:`run_settings`, :meth:`validate_inputs` and
        :meth:`projected_environment`: the engine's own
        reduction of the environment for the mode (:meth:`_normalise_env`),
        the TIME_SERIES keywords (:meth:`_check_time_series_keywords`), then
        the projection of the environment and the carriers (the call's
        Source, ``call.source``) checked against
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
        self._check_carriers(projected, call.source, receiver, call.mode,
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
        ``sample_rate`` and ``output_duration`` given are dropped with one
        warning, ``BROADBAND`` naming its own reason (a ``source_waveform``
        there is refused in stage 1,
        :func:`~uacpy.models._checks.refuse_a_band_not_stated_once`). Once
        per call, whatever the source-depth loop."""
        if RunMode.TIME_SERIES not in self._supported_modes:
            return
        kw = call.kwargs
        if call.mode == RunMode.TIME_SERIES:
            self._check_time_series_request(call)
            return
        reason = None
        if call.mode == RunMode.BROADBAND:
            reason = ('BROADBAND returns the transfer function H(f); the '
                      'time-axis keywords apply to TIME_SERIES only')
        warn_ignored_run_kwargs(
            self.model_name, call.mode, reason=reason,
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

    def _check_call(self, env, source, receiver, run_mode, *,
                    source_waveform, sample_rate, output_duration,
                    t_start, announce: bool = True) -> _RunCall:
        """Check a call's own arguments and resolve its run mode, once.

        The part of a run that needs no environment projection: the carrier
        types, the Source's band put in ascending order (the returned
        call's ``source``, which every later stage reads:
        :func:`~uacpy.models._band.source_with_ascending_band`), the
        lossless-water notice (stage 3 gives it for a Source without
        frequencies, once the waveform's band is known), ``t_start`` /
        ``output_duration``, the run mode (resolved here and nowhere else in
        the call, from the ``Source``'s frequencies when ``run_mode`` is
        ``None``), the one keyword rule (see :meth:`run`), and the band
        stated once: the Source's frequencies or a ``source_waveform``
        (:func:`~uacpy.models._checks.refuse_a_band_not_stated_once`).
        Shared by :meth:`run`,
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
        # Ascending is the order a deck needs: Scooter sizes its wavenumber
        # grid once, from ``freqVec( Nfreq )``, the deck's last frequency
        # (``Scooter/scooter.f90:67-69``), which must be the band's highest.
        source = source_with_ascending_band(source)
        if (announce and self._traits.consumes_volume_absorption
                and source.frequencies is not None):
            _warn_if_volume_absorption_is_missing(env, source, receiver)
        if t_start is not None:
            # One real number by the package's rule (a bool or text is not).
            # One sentence for both refusals; the code says which it is.
            number = real_scalar_or_none(t_start)
            refusal = (f"{self.model_name}.run: t_start must be a finite "
                       f"time in seconds after emission; got {t_start!r}.")
            remediation = (
                "Pass the record's start in seconds, or None to place it "
                "from the arrivals. t_start='reduced' (each range its own "
                "record) belongs to Field.synthesize_time_series and "
                "Field.impulse_response on a BROADBAND result.")
            if number is None:
                raise ConfigurationError(refusal, remediation,
                                         code='value.not_a_number',
                                         parameter='t_start')
            if not np.isfinite(number):
                raise ConfigurationError(refusal, remediation,
                                         code='value.not_finite',
                                         parameter='t_start')
            t_start = float(t_start)
        if output_duration is not None:
            # A NaN, a non-positive duration, a bool or text is refused:
            # padding only lengthens the pulse, so the record would come back
            # shorter than asked with nothing said.
            number = real_scalar_or_none(output_duration)
            refusal = (f"{self.model_name}.run: output_duration must be a "
                       f"positive number of seconds; got "
                       f"{output_duration!r}.")
            if number is None:
                raise ConfigurationError(refusal, code='value.not_a_number',
                                         parameter='output_duration')
            if not np.isfinite(number):
                raise ConfigurationError(refusal, code='value.not_finite',
                                         parameter='output_duration')
            if number <= 0:
                raise ConfigurationError(refusal, code='value.not_positive',
                                         parameter='output_duration')
        mode = self._resolve_run_mode(
            run_mode, default=self._default_run_mode_for(source))
        if receiver is None and mode not in self._traits.none_receiver_modes:
            # The type check above admitted None for the modes that take
            # it; any other mode refuses it as the wrong carrier.
            check_carrier_types(self.model_name, env, source, receiver)
        kwargs = dict(source_waveform=source_waveform,
                      sample_rate=sample_rate, output_duration=output_duration,
                      t_start=t_start)
        never = self._run_keywords_never_consumed()
        reject_unsupported_run_kwargs(
            self.model_name,
            **{name: value for name, value in kwargs.items() if name in never})
        refuse_a_band_not_stated_once(self.model_name, source, mode,
                                      source_waveform)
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
        return _RunCall(mode=mode, kwargs=kwargs, source=source)

    def _run_keywords_never_consumed(self) -> frozenset:
        """The optional run keywords no mode of this model reads: the
        TIME_SERIES keywords without ``TIME_SERIES``."""
        consumed = set()
        if RunMode.TIME_SERIES in self._supported_modes:
            consumed |= _TIME_SERIES_KEYWORDS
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
                and source.n_frequencies > 1):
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

    def _resolve_settings(self, env, receiver, call: _RunCall, *,
                          announce: bool = True
                          ) -> Tuple[RunSettings, _RunCall]:
        """Resolve every setting of a checked call, once: the frequency grid,
        the time-series request, the source-depth loop, the weights and the
        speed bounds of the environment the engine runs on (``call.env``,
        projected in stage 1), for the call's Source (``call.source``).
        The output contract is the engine's
        :attr:`outputs` entry for the mode, and the engine's own part comes
        from :meth:`_resolve_engine_settings`, whose refusals come before the
        weights-not-applied notice. ``announce=False`` (the
        :meth:`validate_inputs` path) skips that notice, which states how a
        run will go rather than refusing it. Returns the settings and the
        call the launches read.

        First the band, resolved once (:meth:`_requested_frequencies`),
        whose notice is given on the modes the engine announces
        (``spec.traits.announced_band_modes``). A Source without frequencies
        is then replaced by one listing the band the waveform implies
        (:func:`~uacpy.models._band.source_carrying_band`): the call this
        returns carries it, and the engine's settings and launches read it,
        as they read a Source listing a band; its lossless-water notice,
        which stage 1 could not give, is given here. Last, on an engine
        that reads the water's absorption, the law evaluated over the
        run's frequencies at the profile's depths, as its deck evaluates it
        (:func:`~uacpy.models._checks.evaluate_absorption_over_the_band`),
        so a value the law refuses is refused before anything launches."""
        kw = call.kwargs
        mode = call.mode
        source = call.source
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
                kw, pads_pulse=self._traits.pads_pulse_to_output_duration,
                model_name=self.model_name)
        band = self._requested_frequencies(mode, source, time)
        time, band = self._record_the_arrivals(call, receiver, time, band)
        if (announce and band.notice is not None
                and mode in self._traits.announced_band_modes):
            warnings.warn(band.notice, FallbackWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
        source = source_carrying_band(source, band.frequencies)
        if source is not call.source:
            call = dataclasses.replace(call, source=source)
            if announce and self._traits.consumes_volume_absorption:
                _warn_if_volume_absorption_is_missing(env, source, receiver)
        if announce and self._traits.surface_at_first_ssp_depth:
            warn_if_the_surface_sits_above_0_m(self.model_name, call.env)
        near_field = (receiver is not None
                      and mode not in self._NO_RANGE_AXIS_MODES)
        wavelength_frequencies = (source.frequencies if band.frequencies is None
                                  else band.frequencies)
        if near_field and wavelength_frequencies is not None:
            warn_receivers_within_a_wavelength(
                self.model_name, call.env, wavelength_frequencies, receiver)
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
        if near_field and wavelength_frequencies is None:
            # A Source without frequencies whose band the engine resolves
            # with its own settings (SPARC's pulse band): the frequencies it
            # marches.
            warn_receivers_within_a_wavelength(
                self.model_name, call.env, settings.frequencies, receiver)
        if self._traits.consumes_volume_absorption:
            evaluate_absorption_over_the_band(call.env, settings.frequencies)
        return settings, call

    def _record_the_arrivals(self, call, receiver,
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
        longer lengthens it. The run is made once on that record. Each
        record is weighed against the free memory before the pulse is
        padded to it (:func:`~uacpy.models._band.weigh_band_measurement`).

        Unchanged: another mode; a record the caller sized
        (``output_duration=``); an engine whose trace is not an inverse FFT
        (``spec.traits``); no usable pulse or grid; and a pulse already
        longer than the record."""
        kw = call.kwargs
        source = call.source
        if (call.mode != RunMode.TIME_SERIES or time is None
                or kw['output_duration'] is not None
                or not self._traits.synthesises_by_ifft
                or time.source_waveform is None or time.sample_rate is None
                or band.frequencies is None or receiver is None):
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
            weigh_band_measurement(pulse, fs, record.estimated_record,
                                   model_name=self.model_name)
            sized = dataclasses.replace(
                time, output_duration=float(record.estimated_record),
                output_duration_origin=ESTIMATED_RECORD_ORIGIN,
                source_waveform=np.asarray(pad_waveform_to_duration(
                    pulse, fs, record.estimated_record), dtype=float))
            resized = self._requested_frequencies(call.mode, source, sized)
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

    @classmethod
    def from_run_settings(cls, run_settings) -> 'PropagationModel':
        """The engine that re-runs the run ``run_settings`` records.

        Each knob the record states is pinned, derived values included (a window,
        a grid step, a backend); host settings are this machine's defaults.

        Parameters
        ----------
        run_settings : RunSettings
            ``result.run_settings``, or a record from ``RunSettings.from_dict``;
            on ``PropagationModel`` it builds the engine the record names.

        Returns
        -------
        PropagationModel
            A new engine. A value composed from other knobs or derived per launch
            is derived again: OASES ``options``, OASR's ``reflection_type``, the
            ``fc`` a band sets (OASP), RAM's
            ``stability_range``, Kraken's ``mode_coupling`` and leaky ``c_high``,
            Bounce's ``n_angles``, SPARC's ``n_mesh``, OASS's and OASSP's
            ``spectral_exponent``.

        Raises
        ------
        ConfigurationError
            A record of another engine, with no engine settings, or naming a knob
            the engine does not take.

        Warns
        -----
        ProvenanceWarning
            At the first run, each per-launch value now derived differently.
        """
        return model_from_run_settings(cls, run_settings)

    #: Settings fields named after a knob that :meth:`from_run_settings`
    #: does not pin: values the run takes from the call itself (a band edge
    #: the Source's frequencies set, a range from the receiver) or composes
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

    def _requested_frequencies(self, mode, source,
                               time: Optional[TimeSettings]) -> BandResolution:
        """Engine hook, stage 3: the frequency grid (Hz) the call asks for
        and the notice that states it, as a
        :class:`~uacpy.models._band.BandResolution` — by the base rules
        (:func:`~uacpy.models._band.resolve_band`) on ``source.frequencies``
        and the pulse, resolved once. Stage 3 gives the notice on the modes the
        engine announces (``spec.traits.announced_band_modes``), resolves the
        engine's own settings from the grid, and :meth:`_marched_frequencies`
        records the grid the engine propagates. A TIME_SERIES grid's notice
        names the solves of a large grid for the engines that solve each of
        its bins, not for one whose TIME_SERIES is not synthesised from the
        grid (``spec.traits.time_series_ignores_frequencies``)."""
        return resolve_band(
            mode, source, time,
            model_name=self.model_name,
            solves_each_bin=(
                self._traits.time_series_ignores_frequencies is None))

    def _marched_frequencies(self, settings: RunSettings):
        """Engine hook, the end of stage 3: the frequency grid (Hz) the
        engine propagates for the resolved ``settings`` — what
        ``settings.frequencies`` records. The base returns the requested grid;
        an engine that propagates a grid of its own (SPARC's deck frequency,
        OASP's FFT ladder, OASSP's mean-field bins) returns that."""
        return settings.frequencies

    def _execute_call(self, env, receiver, call: _RunCall,
                      settings: RunSettings):
        """Stages 4-5 of a checked call with its resolved ``settings``, on
        the projected environment and the call's Source (``call.source``):
        one :meth:`_run_engine` per call of the
        engine, inside the source-depth loop and the weights of
        :func:`~uacpy.models._stacking.run_depth_loop`. Returns the result
        and the settings it ran with (the loop may sum every depth's trace
        again at one record start, :meth:`_resynthesize_at`)."""
        source = call.source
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

    def _default_run_mode_for(self, source) -> RunMode:
        """The mode ``run(run_mode=None)`` resolves to for ``source``:
        ``BROADBAND`` for a ``Source`` listing more than one frequency and
        ``TIME_SERIES`` for one listing none (its band is the source
        waveform's), each on an engine that has that mode, else
        :meth:`_default_run_mode`."""
        if (source.n_frequencies > 1
                and RunMode.BROADBAND in self._supported_modes):
            return RunMode.BROADBAND
        if (source.frequencies is None
                and RunMode.TIME_SERIES in self._supported_modes):
            return RunMode.TIME_SERIES
        return self._default_run_mode()

    def _stacks_source_depths(self, mode) -> bool:
        """Whether a multi-depth ``Source`` is legal in ``mode``: a field
        mode (the base loops, or the engine batches them), a mode the engine
        batches into one deck, or one this model stacks by its own loop."""
        return (mode in self._FIELD_MODES
                or mode in self._traits.native_multi_depth_modes
                or mode in self._traits.python_stacked_modes)

    def scratch_policy(self) -> ScratchPolicy:
        """Where this engine's runs put their files, and whether they are kept.

        ``work_dir``, ``cleanup`` and ``use_tmpfs``, as ``run_parallel`` reads them.

        Returns
        -------
        ScratchPolicy
            The pinned directory (None for a fresh one per run) and the two flags.
        """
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
        source_waveform: Optional[np.ndarray] = None,
        sample_rate: Optional[float] = None,
        output_duration: Optional[float] = None,
        t_start: Optional[float] = None,
    ) -> None:
        """Raise what :meth:`run` would raise for this call, launching nothing.

        The checks run in ``run``'s order and on the projected environment, the
        settings' refusals included; the notices of how a run goes are not given.
        What only the deck writers or the engine find comes from ``run`` alone.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies``, in any order, are the run's (one on a
            band mode centres the engine's default band, 128 bins over ``0.5·fc``;
            OASP and OASSP their own ladder). Left unset, ``source_waveform`` states
            the band of a ``TIME_SERIES`` run.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode or str, optional
            What to compute, a member or its value string. Default is None: the
            engine's first mode, ``BROADBAND`` for several frequencies,
            ``TIME_SERIES`` for none.
        source_waveform : array_like, optional
            Source time series of a ``TIME_SERIES`` run (Bellhop, Kraken, Scooter,
            SPARC, RAM, MultimodalPE, STAR, OASP, OASSP) beside a Source
            without frequencies; the band is derived from it. Default is None.
        sample_rate : float, optional
            Rate of ``source_waveform`` and of the returned trace, Hz; given with
            it. Default is None.
        output_duration : float, optional
            Record length of a ``TIME_SERIES`` run, s; the band's frequency step is
            its inverse. Default is None: three times the record holding the
            arrivals the inputs bound and the pulse.
        t_start : float, optional
            Time of the first sample, s after emission. Default is None: just
            before the earliest arrival.

        Raises
        ------
        ConfigurationError
            As :meth:`run`, a Source ``source_type`` outside the engine's types and
            a ``beam_pattern`` on an engine that reads none included.
        UnsupportedFeatureError
            As :meth:`run`.
        InvalidDepthError
            As :meth:`run`.
        """
        call = self._check_call(
            env, source, receiver, run_mode,
            source_waveform=source_waveform, sample_rate=sample_rate,
            output_duration=output_duration, t_start=t_start, announce=False)
        call = self._check_carriers_of_call(env, receiver, call)
        self._resolve_settings(env, receiver, call, announce=False)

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
        rectilinear grid; Bellhop overrides it for ``grid_type='irregular'``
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
        """:meth:`run` on a TL mode: complex pressure, or loss in dB.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.
        run_mode : RunMode or str, optional
            ``COHERENT_TL``, ``INCOHERENT_TL`` or ``SEMICOHERENT_TL``; another
            raises. Default is None: ``COHERENT_TL``.

        Returns
        -------
        Field
            The field, with a leading ``source_depth`` axis for several depths.

        Raises
        ------
        ConfigurationError
            A ``run_mode`` that is not a TL mode.
        UnsupportedFeatureError
            An engine without ``COHERENT_TL``, or a TL mode it does not run.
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
        """:meth:`run` on ``RAYS``: the ray paths.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        Rays or ResultStack
            The rays, or a stack of them over ``source_depth``.
        """
        self._require_mode(RunMode.RAYS, "ray path computation")
        return self.run(env, source, receiver, run_mode=RunMode.RAYS)

    def compute_arrivals(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Union[Arrivals, ResultStack]:
        """:meth:`run` on ``ARRIVALS``: amplitude, delay and angles per arrival.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        Arrivals or ResultStack
            The arrivals, or a stack of them over ``source_depth``.

        Raises
        ------
        UnsupportedFeatureError
            An engine without ``ARRIVALS``.
        """
        self._require_mode(RunMode.ARRIVALS, "arrival computation")
        return self.run(env, source, receiver, run_mode=RunMode.ARRIVALS)

    def compute_modes(
        self,
        env: Environment,
        source: Source,
    ) -> Modes:
        """:meth:`run` on ``MODES``, with no receiver.

        A range-dependent ``env`` is collapsed to one profile.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source, for its frequency.

        Returns
        -------
        Modes
            The modes, as many as the engine keeps (``Kraken(n_modes=...)``).

        Raises
        ------
        UnsupportedFeatureError
            An engine without ``MODES``.
        """
        self._require_mode(RunMode.MODES, "normal mode computation")
        return self.run(env, source, None, run_mode=RunMode.MODES)

    def compute_eigenrays(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Union[Rays, ResultStack]:
        """:meth:`run` on ``EIGENRAYS``: the rays that reach the receivers.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        Rays or ResultStack
            The eigenrays, or a stack of them over ``source_depth``.
        """
        self._require_mode(RunMode.EIGENRAYS, "eigenray computation")
        return self.run(env, source, receiver, run_mode=RunMode.EIGENRAYS)

    def compute_reflection(
        self,
        env: Environment,
        source: Source,
        receiver: Optional[Receiver] = None,
    ) -> ReflectionCoefficient:
        """:meth:`run` on ``REFLECTION``: the seabed's reflection coefficient.

        The plane-wave coefficient over angle, on Bounce and OASR.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source, for its frequency.
        receiver : Receiver, optional
            Bounce sizes its angle sampling for the farthest range. Default is
            None: ``Bounce(rmax=)`` or ``n_angles`` sizes it.

        Returns
        -------
        ReflectionCoefficient
            The table over angle.

        Raises
        ------
        UnsupportedFeatureError
            An engine without ``REFLECTION``.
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
        t_start: Optional[float] = None,
    ) -> Field:
        """:meth:`run` on ``TIME_SERIES``: received pressure in Pa on a time axis.

        Run by Bellhop, Kraken, Scooter, SPARC, RAM, MultimodalPE, STAR, OASP
        and OASSP. The IFFT engines sum the band at ``t_start + n / sample_rate``.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source, without ``frequencies`` beside a ``source_waveform``; with
            them only for SPARC's canned pulse.
        receiver : Receiver
            The receiver grid.
        source_waveform : array_like, optional
            Source time series, which states the band. Default is None, which
            only SPARC's canned pulse accepts.
        sample_rate : float, optional
            Rate of ``source_waveform`` and of the trace, Hz. Default is None.
        output_duration : float, optional
            Record length, s; the band's frequency step is its inverse. Default
            is None: estimated from the inputs.
        t_start : float, optional
            Time of the first sample, s after emission. Default is None: just
            before the earliest arrival.

        Returns
        -------
        Field
            The traces, on one time axis, with a leading ``source_depth`` axis for
            several depths.
        """
        self._require_mode(RunMode.TIME_SERIES, "time-series computation")
        return self.run(
            env, source, receiver,
            run_mode=RunMode.TIME_SERIES,
            source_waveform=source_waveform,
            sample_rate=sample_rate,
            output_duration=output_duration,
            t_start=t_start,
        )

    def compute_transfer_function(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Field:
        """:meth:`run` on ``BROADBAND``: the transfer function ``H(f)``.

        Over ``source.frequencies``, or the engine's default band around one.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        Field
            Complex pressure on a trailing ``frequency`` axis, with a leading
            ``source_depth`` axis for several depths.
        """
        self._require_mode(RunMode.BROADBAND, "broadband transfer-function computation")
        return self.run(
            env, source, receiver,
            run_mode=RunMode.BROADBAND,
        )

    def compute_covariance(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Covariance:
        """:meth:`run` on ``COVARIANCE``: the array covariance ``C(f, i, j)``.

        Of the noise field on OASN, of the reverberant field on OASS.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        Covariance
            The covariance matrices.
        """
        self._require_mode(RunMode.COVARIANCE, "covariance-matrix computation")
        return self.run(env, source, receiver, run_mode=RunMode.COVARIANCE)

    def compute_replicas(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Replicas:
        """:meth:`run` on ``REPLICA``: the array field per candidate source.

        OASN's matched-field replicas, one per candidate source position.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        Replicas
            The replica fields.
        """
        self._require_mode(RunMode.REPLICA, "replica-field computation")
        return self.run(env, source, receiver, run_mode=RunMode.REPLICA)

    def compute_reverberation(
        self,
        env: Environment,
        source: Source,
        receiver: Receiver,
    ) -> Field:
        """:meth:`run` on ``REVERBERATION``: the field scattered by rough interfaces.

        OASS scatters off the rough interfaces ``env`` carries.

        Parameters
        ----------
        env : Environment
            The environment.
        source : Source
            The source; its ``frequencies`` are the run's.
        receiver : Receiver
            The receiver grid.

        Returns
        -------
        Field
            The scattered field.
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
