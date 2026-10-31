"""The declarative manifest of a model class: :class:`ModelSpec`, the
:class:`EngineTraits` it carries, and the capability-flag vocabulary its
``supports`` field is drawn from."""

from dataclasses import dataclass, field, fields
from typing import Optional

from uacpy.core.exceptions import ConfigurationError
from uacpy.core._repr import FieldsRepr
from uacpy.core.run_settings import RunMode
# Source geometries a model may declare via ``ModelSpec.source_types``.
# 'point'  -> AT 'R', cylindrical spreading applied
# 'line'   -> AT 'X', Cartesian spreading
# 'scaled' -> AT 'S', point source with cylindrical spreading removed
# Declared with Source itself, so both layers validate against one set.
from uacpy.core.source import VALID_SOURCE_TYPES
from uacpy.models._projection import (
    DEFAULT_COLLAPSE, VALID_COLLAPSE_METHODS,
)


# Capability-flag names a model may advertise, the names its ``_features``
# set holds (``supports_feature(name)``); the question each answers is "does
# this env *shape* — or this source feature — work with this model?".
# Declaring one is a promise: ``_project_environment`` then leaves that
# feature in the env and emits no warning, so the model's deck writer has to
# carry it — nothing downstream re-checks. A flag left False whose feature
# is present in the env on ``run()`` is collapsed by ``_project_environment``
# with one ``FallbackWarning`` per dropped feature.
#
# The list is intentionally bounded. Add a flag ONLY for a question of the
# form "does this env shape work with this model?". Niche numerical-method
# requirements (3-D, broadband, specific SSP interp scheme,
# volume-attenuation formula) belong in the stage-2 checks of a run
# (``_validate_engine``), not here.
# ``PropagationModel.__init__`` sets every flag False before
# :meth:`PropagationModel._apply_spec` reads them off the spec.
_CAPABILITY_FLAGS: frozenset = frozenset({
    'altimetry',
    'range_dependent_bathymetry',
    'range_dependent_ssp',
    'range_dependent_bottom',
    'layered_bottom',
    'elastic_media',
    # Derived, like 'volume_attenuation' below: read off
    # ``spec.traits.native_multi_depth_modes`` (non-empty -> True), never declared in
    # ``spec.supports``, so the whole-model flag and the per-mode table
    # cannot disagree. An engine writes one source-depth grid into a single
    # deck in the modes that table lists. Every other engine and mode reads
    # one source depth per deck: in a field mode ``run()`` loops over the
    # depths in Python and joins the fields on a source_depth axis
    # (:func:`~uacpy.models._stacking.run_per_source_depth`); in any other
    # mode the models that read source geometry raise from
    # ``_validate_geometry``. Bounce accepts a multi-depth ``Source`` without
    # raising because it reads no source geometry at all: the shared
    # ``_checks.validate_geometry`` checks none on a REFLECTION run; the
    # extra depths reach no deck.
    'multi_source_depth',
    'source_beam_pattern',
    # Surface sigma(1). SPARC's GetPar (Scooter/sparc.f90:177) and Bounce's
    # elastic branch (Kraken/bounce.f90:104) ERROUT on a non-zero
    # SSP%sigma; Kraken consumes it (Kraken/kraken.f90:902) and Scooter in
    # its vacuum-boundary impedance (Scooter/scooter.f90:309).
    'rough_surface',
    # Seabed sigma(NMedia+1). Kraken/KrakenC feed it to the
    # Kuperman-Ingenito interfacial-roughness perturbation
    # (Kraken/Scattering.f90:8, Kraken/kraken.f90:902); Bellhop's solver
    # ignores the value and RAM's PE format has nowhere to put it.
    'rough_bottom',
    # Declarative ONLY: unlike every other flag this one drives no branch in
    # ``_project_environment`` -- ``env.absorption`` passes through untouched
    # -- and it is NOT read from ``spec.supports``. It mirrors
    # ``spec.traits.consumes_volume_absorption`` so there is one source of
    # truth for "does this engine honour env.absorption", the question OASR,
    # Bounce and SPARC answer no to.
    'volume_attenuation',
})


#: Modes that consume exactly one source frequency. A multi-frequency Source
#: passed to one of these is a configuration error — the user should pick
#: BROADBAND/TIME_SERIES, or REFLECTION/COVARIANCE/REPLICA for the OASES
#: family that genuinely supports multi-freq sweeps.
_SINGLE_FREQUENCY_MODES: frozenset = frozenset({
    RunMode.COHERENT_TL, RunMode.INCOHERENT_TL, RunMode.SEMICOHERENT_TL,
    RunMode.RAYS, RunMode.EIGENRAYS, RunMode.ARRIVALS, RunMode.MODES,
})


@dataclass(frozen=True)
class EngineTraits:
    """What an engine does with the parts of a call the base class decides:
    which run keywords it reads, which source-depth stacks it builds itself,
    which band notices it gives, how deep its field reaches, and which of its
    binary's fatal messages describe a result. Declared once per class as
    ``spec.traits``; a spec without traits takes these defaults.

    Fields
    ------
    consumes_volume_absorption : bool
        The engine carries ``env.absorption`` through to its deck. Off by
        default, so an engine that ignores volume attenuation (Bounce, OASR,
        SPARC) cannot advise a user to set it.
    none_receiver_modes : frozenset of RunMode
        The run modes where ``run(env, source, None)`` is legal: an output
        with no receiver geometry — Bounce's reflection table, where
        ``rmax=`` can stand in, and Kraken's MODES, whose depth grid the
        engine builds itself. Any other mode refuses ``None`` as the wrong
        carrier type.
    consumes_run_t_start : bool
        A TIME_SERIES run places its output record where
        ``run(t_start=...)`` asks: the engines that synthesise through
        :func:`~uacpy.models._extract.finish_broadband` or Bellhop's
        delay-and-sum.
    consumes_single_mode_frequencies : bool
        ``run(frequencies=...)`` means something on a single-frequency run
        mode: OASP, whose solver always runs a frequency sweep that the
        value pins. Every other engine takes a single-frequency run's
        frequency from ``source.frequencies`` alone, so ``run()`` refuses the
        keyword there.
    time_series_ignores_frequencies : str or None
        ``None`` when a TIME_SERIES run reads ``frequencies=``; otherwise
        what the engine does instead, which the warning dropping the keyword
        quotes (Bellhop, whose delay-and-sum labels its trace with the grid
        the pulse implies).
    pads_pulse_to_output_duration : bool
        ``run(output_duration=...)`` zero-pads the pulse the time settings
        record, as the IFFT synthesis reads it. False for SPARC, whose
        ``output_duration`` is the end of its own record (``time_max``) and
        whose STSFIL carries the pulse unpadded.
    surface_at_first_ssp_depth : bool
        The engine puts a flat sea surface at the profile's first depth, as
        Kraken, Scooter and SPARC take their top boundary
        (``misc/sspMod.f90:355``), Bellhop its
        (``Bellhop/ReadEnvironmentBell.f90:88``) and OASES its first water
        record (``oaseun31.f:56-57``), so a profile starting above 0 m is a water
        column starting there, which the run says
        (:func:`~uacpy.models._checks.warn_if_the_surface_sits_above_0_m`).
        False for RAM, whose grid starts at 0 m, and for the reflection
        engines (BOUNCE, OASR), which march no water column.
    receivers_reach_sediment : bool
        The engine resolves the field THROUGH the sediment layers it is
        given (Kraken, Scooter, SPARC, OASES mesh them as media; RAM marches
        its PE through them down to its absorbing layer), so a receiver — or
        a buried source — inside the seabed is a supported geometry down to
        the deepest interface. Ray models stop at the seafloor.
    native_multi_depth_modes : frozenset of RunMode
        Modes in which the engine writes every source depth into one deck
        and its reader splits the output by source depth (a Field's
        ``source_depth`` axis, a ``ResultStack`` of rays or arrivals); the
        base's per-depth loop stands aside for these.
    python_stacked_modes : frozenset of RunMode
        Modes outside the field modes in which the engine returns a
        ``ResultStack`` over the source depths anyway, by looping in Python
        rather than in one deck (Bellhop's eigenrays, whose ``.ray`` file
        carries no per-source boundary). Legal input, just not one launch.
    announced_band_modes : frozenset of RunMode
        The modes whose band, derived by the base rules, the engine
        propagates, so stage 3 announces the notice that band carries (the
        TIME_SERIES grid derived from the pulse). An engine that derives or
        runs its band otherwise (a time-marching record, a delay-and-sum
        labelled by the grid, an FFT ladder of its own) leaves the mode
        out; the refusal of a pulse with no usable band applies whatever
        this says.
    single_frequency_modes : frozenset of RunMode
        Modes that consume exactly one source frequency
        (:data:`_SINGLE_FREQUENCY_MODES` unless the engine declares more).
    benign_fortran_fatals : tuple of str
        ERROUT messages that describe a physical outcome the wrapper models
        explicitly, rather than a run failure. Which messages are benign is
        solver-specific, so each engine declares its own.
    prt_line_notes : tuple of (str, str)
        ``(line, note)`` pairs: the note uacpy adds to a ``.prt`` warning
        line holding ``line`` when it relays the binary's warnings
        (:func:`~uacpy.models._launch.warn_on_prt_warnings`) — a line its
        handling overrides, or one whose consequence the source states.
        Which lines a binary prints is solver-specific, so each engine
        declares its own.
    """

    consumes_volume_absorption: bool = False
    none_receiver_modes: frozenset = frozenset()
    consumes_run_t_start: bool = False
    consumes_single_mode_frequencies: bool = False
    time_series_ignores_frequencies: Optional[str] = None
    pads_pulse_to_output_duration: bool = True
    surface_at_first_ssp_depth: bool = True
    receivers_reach_sediment: bool = False
    native_multi_depth_modes: frozenset = frozenset()
    python_stacked_modes: frozenset = frozenset()
    announced_band_modes: frozenset = frozenset({RunMode.TIME_SERIES,
                                                 RunMode.BROADBAND})
    single_frequency_modes: frozenset = _SINGLE_FREQUENCY_MODES
    benign_fortran_fatals: tuple = ()
    prt_line_notes: tuple = ()

    @property
    def synthesises_by_ifft(self) -> bool:
        """Whether a TIME_SERIES trace is the inverse FFT of ``H(f)`` on
        the band: the run reads ``frequencies=``
        (``time_series_ignores_frequencies`` is ``None``) and zero-pads the
        pulse to ``output_duration`` (``pads_pulse_to_output_duration``).
        False for Bellhop's delay-and-sum and SPARC's time march."""
        return (self.time_series_ignores_frequencies is None
                and self.pads_pulse_to_output_duration)

    def validate(self, model_name: str) -> None:
        """Fail loudly at class-definition time on malformed traits: a mode
        set holding anything but :class:`RunMode` members, or a message
        list that is not a tuple of strings (``prt_line_notes``: of
        ``(str, str)`` pairs)."""
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name.endswith('_modes'):
                if not isinstance(value, frozenset) or not all(
                        isinstance(m, RunMode) for m in value):
                    raise TypeError(
                        f"{model_name}.spec.traits.{f.name} must be a "
                        f"frozenset of RunMode members; got {value!r}.")
        if not (isinstance(self.benign_fortran_fatals, tuple) and all(
                isinstance(m, str) for m in self.benign_fortran_fatals)):
            raise TypeError(
                f"{model_name}.spec.traits.benign_fortran_fatals must be a "
                f"tuple of strings; got {self.benign_fortran_fatals!r}.")
        if not (isinstance(self.prt_line_notes, tuple) and all(
                isinstance(p, tuple) and len(p) == 2
                and all(isinstance(t, str) for t in p)
                for p in self.prt_line_notes)):
            raise TypeError(
                f"{model_name}.spec.traits.prt_line_notes must be a tuple "
                f"of (str, str) pairs; got {self.prt_line_notes!r}.")


@dataclass(frozen=True)
class ModelSpec(FieldsRepr):
    """Declarative per-model metadata read by :class:`PropagationModel`.

    Consolidates the *static* facts about a model — the run modes it
    emits, the environment shapes it handles natively and its
    physics-aware collapse defaults — into one block the
    base class reads and **validates at class-definition time**, instead
    of scattering them across ``__init__``. The model stays a
    ``PropagationModel`` subclass, so all generic machinery (collapse
    application, validation, file manager, subprocess, ``copy()``) is
    inherited unchanged; the spec only supplies metadata.

    Precedence is preserved: ``collapse`` here layers on top of
    :data:`DEFAULT_COLLAPSE` but never overrides an explicit
    ``Model(collapse={...})`` user value (same rule as
    :meth:`PropagationModel._set_collapse_defaults`). A subclass may still
    set an instance-dependent flag in ``__init__`` *after* ``super().__init__``
    for the rare case a capability depends on a constructor argument.

    Fields
    ------
    modes : sequence of RunMode
        Run modes the model emits. Becomes ``self._supported_modes``; the
        first entry is the default when ``run_mode=None`` (``COHERENT_TL``
        on Kraken, whose list opens with it), except that a
        multi-element ``frequencies=`` runs ``BROADBAND`` on every model
        that lists it (``PropagationModel._default_run_mode_for``).
    supports : iterable of str
        Capability-flag names (subset of :data:`_CAPABILITY_FLAGS`) the
        model honours natively. Every flag not listed defaults ``False``
        and its env feature is collapsed by ``_project_environment``.
    source_types : frozenset of str
        Source geometries (subset of :data:`VALID_SOURCE_TYPES`) the model
        honours. Becomes ``self._supported_source_types``; a ``Source``
        carrying anything else is rejected by ``validate_inputs``.
    collapse : dict
        Per-model collapse defaults overriding :data:`DEFAULT_COLLAPSE`.
    traits : EngineTraits
        What the engine does with the parts of a call the base decides
        (:class:`EngineTraits`); the defaults when not declared.

    Provenance/licence is intentionally *not* here: it is an orthogonal axis
    (who wrote the engine, under what licence) from the run-behaviour fields
    above, and the codebase already keeps dataset provenance in a separate
    catalogue (:mod:`uacpy.data.sources`) rather than folding it into the
    carriers. Models declare it the same way — a ``provenance_id`` class
    attribute naming an entry of
    :data:`uacpy.models.provenance.MODEL_PROVENANCE`.

    Binary resolution is *not* here either: it is the class's
    :attr:`~uacpy.models.base.PropagationModel._BINARIES`, one search per
    backend, which the model's own lookup and
    :func:`uacpy.models.engine_status` both read. Each model resolves
    ``self._exe`` in its own ``__init__``; multi-binary models (Kraken's
    krakenc, RAM's Collins backends) look the binary of the backend a run
    dispatches to up at ``run()`` time.
    """

    modes: tuple = ()
    supports: frozenset = frozenset()
    source_types: frozenset = frozenset({'point'})
    collapse: dict = field(default_factory=dict)
    traits: EngineTraits = EngineTraits()

    _REPR_FIELDS = ('modes', 'supports', 'source_types')

    def validate(self, model_name: str) -> None:
        """Fail loudly at class-definition time on a malformed spec.

        Parameters
        ----------
        model_name : str
            The class the spec belongs to, named in the refusal.
        """
        for m in self.modes:
            if not isinstance(m, RunMode):
                raise TypeError(
                    f"{model_name}.spec.modes must contain RunMode members; "
                    f"got {m!r}."
                )
        bad_flags = set(self.supports) - _CAPABILITY_FLAGS
        if bad_flags:
            raise ConfigurationError(
                f"{model_name}.spec.supports has unknown capability flags: "
                f"{sorted(bad_flags)}. Valid: {sorted(_CAPABILITY_FLAGS)}."
            )
        if 'volume_attenuation' in self.supports:
            raise ConfigurationError(
                f"{model_name}.spec.supports must not list "
                f"'volume_attenuation': it mirrors the class attribute "
                f"spec.traits.consumes_volume_absorption, so declaring it "
                f"here would give the same question two answers."
            )
        if 'multi_source_depth' in self.supports:
            raise ConfigurationError(
                f"{model_name}.spec.supports must not list "
                f"'multi_source_depth': it is read off "
                f"spec.traits.native_multi_depth_modes (the modes whose deck "
                f"carries every source depth), so declaring it here would "
                f"give the same question two answers."
            )
        bad_types = set(self.source_types) - VALID_SOURCE_TYPES
        if bad_types:
            raise ConfigurationError(
                f"{model_name}.spec.source_types has unknown geometries: "
                f"{sorted(bad_types)}. Valid: {sorted(VALID_SOURCE_TYPES)}."
            )
        if not self.source_types:
            raise ConfigurationError(
                f"{model_name}.spec.source_types is empty; every model must "
                f"accept at least one source geometry."
            )
        unknown = set(self.collapse) - set(DEFAULT_COLLAPSE)
        if unknown:
            raise ConfigurationError(
                f"{model_name}.spec.collapse has unknown keys: "
                f"{sorted(unknown)}. Valid keys: {sorted(DEFAULT_COLLAPSE)}."
            )
        for key, value in self.collapse.items():
            if value not in VALID_COLLAPSE_METHODS[key]:
                raise ConfigurationError(
                    f"{model_name}.spec.collapse[{key!r}] = {value!r} is "
                    f"invalid. Valid: {sorted(VALID_COLLAPSE_METHODS[key])}."
                )
        if not isinstance(self.traits, EngineTraits):
            raise TypeError(
                f"{model_name}.spec.traits must be an EngineTraits, got "
                f"{type(self.traits).__name__}.")
        self.traits.validate(model_name)
