"""The run modes, and the settings a model run resolves once, before
anything is launched.

:class:`RunMode` names what a run computes.
:meth:`~uacpy.models.base.PropagationModel.run` decides every fact about a
call in one place — the run mode, the frequency grid, the source-depth loop,
the source weights, the time-series request — and records them in a
:class:`RunSettings`. :meth:`~uacpy.models.base.PropagationModel.run_settings`
returns that record without launching anything, and every result a run
returns carries the one it was produced with, as the read-only
``result.run_settings``.

Every object here is immutable: dataclasses are frozen and their arrays are
read-only copies. None of them holds a carrier (an ``Environment``,
``Source`` or ``Receiver``): the settings travel on results, which carry no
carriers.

This module imports nothing above ``core``, so ``uacpy.core.results``
rebuilds a stamped result's settings from its ``to_dict`` form without
loading a model.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from uacpy.core import exceptions as _exceptions
from uacpy.core._export import (
    _resolve_class, require_extra, saved_class_path,
)
from uacpy.core._records import FrozenMapping, FrozenRecord, array_summary
from uacpy.core._repr import build, extent
from uacpy.core.exceptions import ConfigurationError, UACPYWarning

__all__ = [
    'RunMode', 'RunSettings', 'TimeSettings', 'WaveguideSpeeds', 'OutputSpec',
    'EngineSettings', 'Notice', 'DEPTH_LOOPS',
]


class RunMode(str, Enum):
    """What a run computes; a member equals its value string.

    ``RunMode.COHERENT_TL == 'coherent_tl'``; a result read back from a file
    holds the member. An engine runs the modes its ``supported_modes`` lists.

    Parameters
    ----------
    *values : str
        A member's value string, such as ``'coherent_tl'``.

    Attributes
    ----------
    COHERENT_TL
        Complex pressure, Pa re 1 m.
    INCOHERENT_TL
        Loss in dB of the incoherent mode or ray sum, real.
    SEMICOHERENT_TL
        Loss in dB, incoherent but for the source's surface image (Bellhop).
    RAYS
        Ray paths (Bellhop).
    EIGENRAYS
        The rays that reach the receivers (Bellhop).
    ARRIVALS
        Amplitude, delay and angles of each arrival (Bellhop).
    MODES
        Mode wavenumbers and shapes (Kraken).
    COVARIANCE
        Array covariance of a noise or reverberant field (OASN, OASS).
    REPLICA
        Replica fields per candidate source position (OASN).
    TIME_SERIES
        Received pressure, Pa, on a time axis.
    BROADBAND
        Complex pressure on a frequency axis, the transfer function.
    REFLECTION
        Plane-wave reflection coefficient (Bounce, OASR).
    REVERBERATION
        Field scattered by rough interfaces (OASS).

    See Also
    --------
    uacpy.PropagationModel.run : Takes the mode as ``run_mode``.

    Examples
    --------
    >>> import uacpy
    >>> uacpy.RunMode('modes') is uacpy.RunMode.MODES
    True
    """
    COHERENT_TL = 'coherent_tl'          # Coherent transmission loss
    INCOHERENT_TL = 'incoherent_tl'      # Incoherent (averaged) TL
    # Incoherent beam sum (Bellhop/influence.f90:139-141, same as 'I') with a
    # Lloyd-mirror source directivity folded into the launch amplitude
    # (Bellhop/bellhop.f90:276-278).
    SEMICOHERENT_TL = 'semicoherent_tl'

    RAYS = 'rays'                        # Ray paths only
    EIGENRAYS = 'eigenrays'              # Eigenrays (specific paths)
    ARRIVALS = 'arrivals'                # Arrival structure

    MODES = 'modes'                      # Normal modes (Kraken depth eigenfunctions)

    # Frequency-domain array products. COVARIANCE → C(f, i, j) hydrophone ×
    # hydrophone matrix, declared by two OASES sub-models: OASN builds it from
    # the noise sources, OASS from the reverberant field (REVCOV, product
    # letter 'a').
    # REPLICA → OASN alone: Green's-function samples at the array elements per
    # candidate source position. See core/results.Covariance and
    # core/results.Replicas.
    COVARIANCE = 'covariance'
    REPLICA = 'replica'

    # Time-domain pressure p(t) at the receiver(s). Models that compute a
    # broadband transfer function natively (Bellhop, RAM, Scooter,
    # Kraken, OASES) require ``source_waveform=`` + ``sample_rate=``;
    # SPARC marches p(t) directly: ``source_waveform`` itself when its
    # ``pulse_type`` is unpinned, else its own pulse.
    TIME_SERIES = 'time_series'

    # Broadband complex transfer function H(f).
    BROADBAND = 'broadband'

    REFLECTION = 'reflection'            # Plane-wave reflection coefficients (Bounce, OASR)

    # Scattered / reverberant field from rough interfaces (OASS; OASSP emits
    # its scattered field through BROADBAND / TIME_SERIES instead). Unlike
    # every other mode this is a two-stage run: the scattering kernel is a
    # post-processor over a .rhs written by a preceding OAST/OASR mean-field
    # run with option 's'.
    REVERBERATION = 'reverberation'


#: How ``RunSettings.depth_loop`` names the three ways a run treats the
#: source depths: one depth; one engine run per depth, stacked by the base
#: class; every depth handed to the engine, which stacks them itself (one
#: deck, or its own loop).
DEPTH_LOOPS = ('single', 'per_depth', 'engine')


@dataclass(frozen=True, eq=False)
class TimeSettings(FrozenRecord):
    """The TIME_SERIES request of a run.

    Attributes
    ----------
    source_waveform : ndarray or None
        The source pulse (Pa), zero-padded to ``output_duration`` when that
        is longer, as the synthesis uses it; ``None`` when the run was given
        none (SPARC then marches its own ``pulse_type``).
    sample_rate : float or None
        Sample rate (Hz) of ``source_waveform``.
    output_duration : float or None
        The record length (s): the caller's, else, on the engines that
        synthesise the trace by inverse FFT, the one the run estimated from
        its inputs, ``models._band.ARRIVALS_RECORD_FACTOR`` (3, uacpy
        guidance) times the record that holds the arrivals the inputs bound
        (``models._band.arrivals_record``, JKPS sect. 8.2.1.3). The trace is
        ``1/Δf`` of the grid it is synthesised from, which can be longer
        than this record — OASP's and OASSP's own FFT ladder (``NX`` a power
        of two), or a pulse band of fewer than 9 bins on the record,
        subdivided so it resolves an arrival: a ``FallbackWarning`` gives
        its length, and the result's ``time`` axis holds it.
    output_duration_origin : str or None
        Where ``output_duration`` came from: ``None`` for the caller's value
        (or no record); else how the run estimated the record
        (``models._band.ESTIMATED_RECORD_ORIGIN``).
    t_start : float or None
        The time (s after emission) of the record's first sample; ``None``
        opens the record just before the earliest arrival.
    """

    source_waveform: Optional[np.ndarray] = None
    sample_rate: Optional[float] = None
    output_duration: Optional[float] = None
    output_duration_origin: Optional[str] = None
    t_start: Optional[float] = None

    _ARRAY_FIELDS = ('source_waveform',)

    def __post_init__(self):
        self._freeze_arrays()

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TimeSettings':
        return cls(**d)

    def summary(self) -> str:
        bits = []
        if self.source_waveform is not None:
            # The pulse is stored zero-padded to the record on the padding
            # engines, so the length it was given is not kept: what is
            # counted is its run to the last nonzero sample, which a pulse
            # given with trailing zeros ends before.
            n = int(self.source_waveform.size)
            nonzero = np.flatnonzero(self.source_waveform)
            signal = int(nonzero[-1]) + 1 if nonzero.size else n
            bits.append(f"pulse {n} samples" if signal == n else
                        f"pulse {signal} samples to its last nonzero one, "
                        f"zero-padded to {n}")
        if self.sample_rate is not None:
            bits.append(f"at {self.sample_rate:g} Hz")
        if self.output_duration is not None:
            bits.append(f"record {self.output_duration:g} s")
        bits.append('t_start auto' if self.t_start is None
                    else f"t_start {self.t_start:g} s")
        return ', '.join(bits)

    def __repr__(self) -> str:
        return build('TimeSettings', [self.summary()])


@dataclass(frozen=True, eq=False)
class WaveguideSpeeds(FrozenRecord):
    """Slowest and fastest compressional speeds (m/s) of the environment
    the engine ran on: water column plus every geoacoustic bottom layer."""

    c_min: float
    c_max: float

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'WaveguideSpeeds':
        return cls(**d)

    def summary(self) -> str:
        return f"c {self.c_min:g}-{self.c_max:g} m/s"

    def __repr__(self) -> str:
        return build('WaveguideSpeeds',
                     [f"c={extent([self.c_min, self.c_max], 'm/s')}"])


@dataclass(frozen=True, eq=False)
class OutputSpec(FrozenRecord):
    """What a run returns, fixed before the engine is launched.

    Attributes
    ----------
    result_type : str
        Name of the result class (``'Field'``, ``'Modes'``, ``'Rays'``, …).
    kind : str or None
        The quantity (``'pressure'``, …) for a ``Field``.
    unit : str or None
        ``'Pa'`` or ``'dB'`` for a ``Field``.
    phase_reference : str or None
        The phase convention of complex pressure
        (:class:`~uacpy.core.results.PhaseReference` value).
    coherent : bool or None
        Whether a pressure field is a coherent sum; ``None`` for anything
        that is not a pressure field.
    """

    result_type: str
    kind: Optional[str] = None
    unit: Optional[str] = None
    phase_reference: Optional[str] = None
    coherent: Optional[bool] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'OutputSpec':
        return cls(**d)

    def summary(self) -> str:
        bits = [self.result_type]
        for name in ('kind', 'unit', 'phase_reference'):
            value = getattr(self, name)
            if value is not None:
                bits.append(str(value))
        if self.coherent is not None:
            bits.append('coherent' if self.coherent else 'incoherent')
        return ' '.join(bits)

    def __repr__(self) -> str:
        return build('OutputSpec', [self.summary()])


class Notice(NamedTuple):
    """One condition of a run's settings, as its settings record it
    (``note``, a short line of ``print(settings)``, or ``None``) and as the
    run warns of it (``message``, announced once by ``run`` and
    ``run_settings``, as a ``category`` warning). A stage-3 resolver returns
    it, or ``None`` when there is nothing to say."""
    note: Optional[str]
    message: str
    category: type

    def __repr__(self) -> str:
        return build('Notice', [None if self.note is None else repr(self.note),
                                repr(self.message), self.category.__name__])


def _saved_notice(item) -> Notice:
    """``item`` as a :class:`Notice`: one already, or the ``{note, message,
    category}`` dict :meth:`EngineSettings.to_dict` writes, ``category`` the
    name of a uacpy warning class (any other name is refused)."""
    if isinstance(item, Notice):
        return item
    category = (getattr(_exceptions, str(item.get('category')), None)
                if isinstance(item, Mapping) else None)
    if not (isinstance(category, type) and issubclass(category, UACPYWarning)):
        raise ConfigurationError(
            f"EngineSettings.from_dict: the notice {item!r} is not a "
            f"{{note, message, category}} record naming a uacpy warning "
            f"class.",
            remediation="Read only records this version wrote; re-run the "
                        "computation to get its record.")
    return Notice(item.get('note'), item['message'], category)


def _block(name: str, lines) -> str:
    """The multi-line repr of a run record: ``name(``, one aligned
    ``label  text`` line per entry, ``)``."""
    lines = list(lines)
    width = max((len(label) for label, _ in lines), default=0)
    body = '\n'.join(f"  {label:<{width}}  {text}" for label, text in lines)
    return f"{name}(\n{body}\n)"


#: How near (in steps) a position must be to a whole multiple of the step
#: of a ``_DerivativeLimits.resampled`` axis to be on it, the one tolerance
#: of both sides: an engine putting its output on its receivers' lattice
#: (RAM's Collins stride, ``collins_receiver_lattice``) and the
#: derivation reading a position as the engine's own sample. A millionth
#: of a step leaves an interpolation error a millionth of the field's
#: change over a step.
_ON_SAMPLE = 1e-6


@dataclass(frozen=True, eq=False)
class _DerivativeLimits(FrozenRecord):
    """What limits a finite-difference derivative of the pressure field one
    engine run produced, beyond the stencil's own error: what
    :meth:`EngineSettings._derivative_limits` returns. Built on demand from
    a run record and never saved with it.

    Attributes
    ----------
    interpolation : tuple of (str, float, float, tuple of float, str)
        ``(axis, lower, upper, cell_sizes, knob)``: along ``axis``
        (``'depth'`` or ``'range'``), over ``[lower, upper]`` (m), the
        engine interpolated the field between samples ``cell_sizes[i]``
        (m) apart at the ``i``-th of the frequencies
        :meth:`EngineSettings._derivative_limits` was given (one entry per
        frequency, equal entries where the cell does not depend on it);
        ``knob`` names what sets the cell, as a remedy names it. The
        interpolation is linear in the complex field. Inside one such cell
        a centred difference reads the chord slope, a first-order error of
        up to ``k·cell_size/2`` of the local velocity scale, and a
        one-sided one up to ``k·cell_size``, whatever their spacing.
        Intervals may overlap (one per medium of every profile of a
        multi-profile deck): a position several cover is limited by the
        largest cell among them at that frequency. A cell of 0 is an
        interval the deck of that frequency does not hold (a profile of
        another bin's segmentation); an infinite one, a medium the binary
        meshed on no point.
    resampled : mapping of str to (tuple of float, str)
        ``axis -> (steps, how)``: along ``axis`` the engine computed the
        field at the whole multiples of ``steps[i]`` (m) at the ``i``-th of
        the frequencies (one entry per frequency) and resampled it between
        them in a way no bound of the derivation covers; ``how`` says how,
        as a warning states it. A stencil whose points all lie on those
        positions reads the engine's own samples, with no error from the
        resampling; any other stencil along ``axis`` is flagged, with no
        figure. A position within :data:`_ON_SAMPLE` of a step from one is
        on it. An axis listed here has no ``interpolation`` interval.
    position_error : mapping of str to (float, str)
        ``axis -> (δ_max, cause)``: the field at a labelled position was
        computed up to ``δ_max`` (m) short of it along ``axis``, never past
        it; ``cause`` names what sets it. ``δ_max`` 0 states that the grid
        has none.
    delay_precision : float or None
        The relative precision (unit roundoff) of the stored travel times
        the field was synthesised from, whose rounding is a phase error
        growing with range; ``None`` when the field was not synthesised from
        stored delays.
    unreliable : mapping of str to str
        ``axis -> why``: along ``axis`` the engine's field holds a structure
        of its own construction rather than the wave's, so the velocity
        component along it is unreliable whatever the stencil, by an amount
        no bound of the derivation states; ``why`` says why, what was
        measured and what to use instead, as the warning states it. Warned
        once per derivation.
    """

    interpolation: Tuple[
        Tuple[str, float, float, Tuple[float, ...], str], ...] = ()
    resampled: Mapping[str, Tuple[Tuple[float, ...], str]] = (
        dataclasses.field(default_factory=FrozenMapping))
    position_error: Mapping[str, Tuple[float, str]] = dataclasses.field(
        default_factory=FrozenMapping)
    delay_precision: Optional[float] = None
    unreliable: Mapping[str, str] = dataclasses.field(
        default_factory=FrozenMapping)

    def __post_init__(self):
        # Plain numbers in tuples, whatever sequence or numpy scalar the
        # engine built them from, so the record compares and prints as the
        # engines' facts.
        object.__setattr__(self, 'interpolation', tuple(
            (str(axis), float(lower), float(upper),
             tuple(float(cell) for cell in cells), str(knob))
            for axis, lower, upper, cells, knob in self.interpolation))
        object.__setattr__(self, 'resampled', FrozenMapping(
            {str(axis): (tuple(float(step) for step in steps), str(how))
             for axis, (steps, how) in self.resampled.items()}))
        object.__setattr__(self, 'position_error', FrozenMapping(
            {str(axis): (float(delta), str(cause))
             for axis, (delta, cause) in self.position_error.items()}))
        if self.delay_precision is not None:
            object.__setattr__(self, 'delay_precision',
                               float(self.delay_precision))
        object.__setattr__(self, 'unreliable', FrozenMapping(
            {str(axis): str(why) for axis, why in self.unreliable.items()}))

    def __repr__(self) -> str:
        bits = [f"{axis} {lower:g}-{upper:g} m: cell "
                f"{extent(cells, 'm') if cells else 'none'} ({knob})"
                for axis, lower, upper, cells, knob in self.interpolation]
        bits += [f"{axis} resampled off multiples of "
                 f"{extent(steps, 'm') if steps else 'none'}"
                 for axis, (steps, _how) in self.resampled.items()]
        bits += [f"{axis} position error {delta:g} m ({cause})"
                 for axis, (delta, cause) in self.position_error.items()]
        if self.delay_precision is not None:
            bits.append(f"delay precision {self.delay_precision:.3g}")
        bits += [f"{axis} derivative unreliable" for axis in self.unreliable]
        return build('_DerivativeLimits', bits)


def _mesh_count_meeting(thickness: float, cell: float, frequency: float,
                        lines, points) -> int:
    """The least mesh count an engine is given (its ``n_mesh``) whose cells
    over a ``thickness`` m medium meet the derivation's target at every
    bin, for the ``'interpolation'`` remedy of
    :meth:`EngineSettings._derivative_remedy`: ``cell`` (m) meets it at
    ``frequency`` (Hz), so at bin ``f`` a cell of ``cell·frequency/f``
    does, a mesh of ``thickness·f/(cell·frequency)`` points or more.

    ``lines`` holds one ``(f, f0)`` pair per bin, ``f0`` the frequency line
    the deck of that bin scales its mesh from, and ``points(count, f,
    f0)`` is the number of points the engine meshes the medium on at ``f``
    from ``count``, its own rounding included; it must not fall as
    ``count`` grows."""
    least = 1
    for f, f0 in lines:
        need = max(1, int(np.ceil(thickness * f / (cell * frequency) - 1e-9)))
        low, high = 1, max(1, int(np.ceil(need * f0 / f))) + 1
        while points(high, f, f0) < need:
            high *= 2
        while low < high:
            middle = (low + high) // 2
            if points(middle, f, f0) >= need:
                high = middle
            else:
                low = middle + 1
        least = max(least, low)
    return least


@dataclass(frozen=True, eq=False)
class EngineSettings(FrozenRecord):
    """Base of the per-engine part of :class:`RunSettings`.

    An engine that resolves its own settings (grids, phase-speed windows,
    beams, the binary it launches) subclasses this as a frozen dataclass
    and returns it from :meth:`PropagationModel._resolve_engine_settings`.
    Array fields are listed in ``_ARRAY_FIELDS`` so they are stored as
    read-only copies.

    Attributes
    ----------
    notices : tuple of Notice
        Each condition of these settings the run will warn about, decided
        while the settings are resolved: its short ``note`` (or ``None``),
        and its ``message``, announced once as a ``category`` warning by
        ``run`` and ``run_settings`` (``validate_inputs`` announces
        nothing). Keyword-only.
    knobs : mapping of str to value
        Every knob of the model that ran, by its constructor name, as given
        — ``None`` where the run derived it, the derived value being the
        field of the same name — in plain types (read-only). Host knobs that
        cannot change a result (scratch location, logging, timeout, binary
        path) are not recorded. Keyword-only.
    """

    notices: Tuple[Notice, ...] = dataclasses.field(default=(), kw_only=True)
    knobs: Mapping[str, Any] = dataclasses.field(
        default_factory=FrozenMapping, kw_only=True)

    #: The field holding one record per binary launch, which
    #: :meth:`to_dataframe` tabulates; ``None`` for an engine that resolves
    #: no per-launch records.
    _TABLE_FIELD = None

    def __post_init__(self):
        object.__setattr__(self, 'notices',
                           tuple(_saved_notice(n) for n in self.notices))
        object.__setattr__(self, 'knobs', FrozenMapping(self.knobs))
        self._freeze_arrays()

    def to_dataframe(self):
        """One row per binary launch as a ``pandas.DataFrame`` (optional
        extra ``uacpy[xarray]``): one column per field of the launch record,
        in field order; an array or a tuple (a band, a per-profile ``c_high``)
        is one cell.

        Raises
        ------
        ConfigurationError
            The engine resolves no per-launch records.
        """
        who = f"{type(self).__name__}.to_dataframe"
        if self._TABLE_FIELD is None:
            raise ConfigurationError(
                f"{who}: a {type(self).__name__} holds no per-launch "
                f"records.",
                remediation="Use to_dict() for the settings as plain types.")
        pandas = require_extra('pandas', who)
        records = getattr(self, self._TABLE_FIELD)
        names = [f.name for f in dataclasses.fields(records[0])]
        return pandas.DataFrame(
            [[getattr(r, name) for name in names] for r in records],
            columns=names)

    def to_dict(self) -> Dict[str, Any]:
        """The record as plain types: each notice as ``{note, message,
        category}``, the category by class name."""
        d = super().to_dict()
        d['notices'] = [{'note': n.note, 'message': n.message,
                         'category': n.category.__name__}
                        for n in self.notices]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'EngineSettings':
        """Rebuild the record from :meth:`to_dict` output."""
        return cls(**dict(d))

    def _derivative_limits(self, env, depths, ranges, frequencies
                           ) -> Optional[_DerivativeLimits]:
        """What limits a finite-difference derivative of the pressure field
        the run of this record produced on the grid ``depths`` × ``ranges``
        at ``frequencies``, beyond the stencil's own error: the cells the
        engine interpolated the field across at each frequency, the error
        of the positions it labels its samples with, the precision of the
        stored delays it synthesised the field from, and the axes along
        which its field's structure is its own construction, whose velocity
        component is unreliable.

        The base returns ``None``: the field is the engine's own value at
        every position it is labelled with. An engine whose field is not
        overrides it; the particle-velocity derivation reads it through
        ``field.run_settings.engine``, so ``core.results`` imports nothing
        from ``models``.

        Parameters
        ----------
        env : Environment
            The environment the engine ran on
            (:meth:`~uacpy.models.base.PropagationModel.projected_environment`),
            whose media bound an engine's mesh.
        depths : array_like
            Depths (m) of the field the derivative is taken from.
        ranges : array_like
            The range axis (m) of the field the derivative is taken from:
            the run's receiver ranges, or a part of them for a field cut in
            range, whose limits a record that holds the run's whole axis
            reads off that axis.
        frequencies : array_like
            The field's frequencies (Hz), 1-D; every interpolation interval
            gives one cell per entry, in this order.

        Returns
        -------
        _DerivativeLimits or None
            The limits, or ``None`` when nothing but the stencil limits the
            derivative.
        """
        return None

    def _derivative_remedy(self, limit, axis, knob, need, *, frequency,
                           cell=None, unmeshed=None,
                           frequencies=None) -> str:
        """How to reach, in this engine's own knobs, what the
        particle-velocity derivation found its field needs to meet its
        target: a clause the derivation appends to its own statement of the
        need, so the derivation names no engine and no knob. The base adds
        nothing (``''``); an engine whose :meth:`_derivative_limits` names a
        knob overrides it.

        Parameters
        ----------
        limit : {'interpolation', 'resampled', 'position', 'precision'}
            Which limit of :meth:`_derivative_limits` is over the target,
            or, for ``'resampled'``, which stencils read off the positions
            the engine computed the field at.
        axis : {'depth', 'range'}
            The axis it was found along.
        knob : str
            What the limit is named for in the record: an interpolation
            interval's knob, a position error's cause; ``''`` for the
            precision of stored delays and for a resampled axis.
        need : tuple or float
            For ``'interpolation'``, one ``(lower, upper, cell, speed)`` per
            interval that warned: the largest cell (m) meeting the target
            over ``[lower, upper]`` (m) and the slowest speed (m/s) of its
            cells; for ``'position'`` and ``'precision'``, the least spacing
            (m) meeting it; for ``'resampled'``, ``(step, spacing)``: the
            step (m) whose whole multiples the engine computed the field at,
            and the largest stencil spacing (m) along ``axis`` read off
            them.
        frequency : float
            The field's highest frequency (Hz), at which ``need`` holds.
        cell : float, optional
            For ``'interpolation'``, the cell the derivation states (m):
            the least of ``need``'s, rounded down.
        unmeshed : float, optional
            The lowest frequency (Hz) at which an interval had no point.
        frequencies : array_like, optional
            For ``'interpolation'``, the field's frequencies (Hz), every
            one of which the derivation checks. A cell meeting the target
            at bin ``f`` is ``need``'s cell times ``frequency / f``, so an
            engine whose mesh scales with frequency names the count that
            meets it at every bin, the value the user passes.

        Returns
        -------
        str
            The clause, without a closing stop, or ``''``.
        """
        return ''

    def summary_lines(self):
        """One ``(name, text)`` pair per field, for the multi-line repr,
        the engine's own fields first and ``notices`` last."""
        out = []
        for f in sorted(dataclasses.fields(self),
                        key=lambda f: f.name in ('knobs', 'notices')):
            value = getattr(self, f.name)
            if f.name == 'notices':
                text = repr(tuple(n.message for n in value))
            elif isinstance(value, Mapping):
                text = repr(dict(value))
            elif isinstance(value, np.ndarray):
                text = array_summary(value, '')
            elif dataclasses.is_dataclass(value) and hasattr(value, 'summary'):
                text = value.summary()
            else:
                text = repr(value)
            out.append((f.name, text))
        out.extend(('note', n.note) for n in self.notices
                   if n.note is not None)
        return out

    def __repr__(self) -> str:
        return _block(type(self).__name__, self.summary_lines())


@dataclass(frozen=True, eq=False, repr=False)
class RunSettings(FrozenRecord):
    """Every setting one run resolved, decided before the launch.

    :meth:`~uacpy.PropagationModel.run_settings` returns it and every result carries
    it as ``result.run_settings``; ``print`` shows one line per setting.

    Parameters
    ----------
    model : str
        The engine's class name.
    run_mode : RunMode
        The mode, resolved.
    frequencies : ndarray or None
        The frequencies propagated, Hz.
    source_depths : ndarray
        The source depths, m.
    source_type : str, optional
        ``'point'``, ``'line'`` or ``'scaled'``. Default is ``'point'``.
    source_level_dB : float, optional
        Source level the result is referenced to, dB re 1 µPa² m². Default is
        None.
    depth_loop : str, optional
        ``'single'``, ``'per_depth'`` (one run per depth) or ``'engine'`` (one
        deck holds them). Default is ``'single'``.
    source_weights : ndarray, optional
        The source's complex weights. Default is None: unit weights.
    weights_applied : bool, optional
        Whether the mode applies the weights (a field mode). Default is False.
    time : TimeSettings, optional
        The ``TIME_SERIES`` request. Default is None.
    waveguide : WaveguideSpeeds, optional
        Speed bounds of the environment run. Default is None.
    output : OutputSpec, optional
        What the run returns. Default is None.
    engine : EngineSettings, optional
        The engine's own resolved settings. Default is None.
    notes : tuple of str, optional
        Each derivation worth reading back, in order. Default is ``()``.

    See Also
    --------
    uacpy.PropagationModel.from_run_settings : Rebuild the engine from a record.

    Examples
    --------
    >>> import uacpy
    >>> env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[1000.0])
    >>> settings = uacpy.Kraken().run_settings(env, source, receiver)
    >>> uacpy.models.RunSettings.from_dict(settings.to_dict()) == settings
    True
    """

    model: str
    run_mode: Any
    frequencies: Optional[np.ndarray]
    source_depths: np.ndarray
    source_type: str = 'point'
    source_level_dB: Optional[float] = None
    depth_loop: str = 'single'
    source_weights: Optional[np.ndarray] = None
    weights_applied: bool = False
    time: Optional[TimeSettings] = None
    waveguide: Optional[WaveguideSpeeds] = None
    output: Optional[OutputSpec] = None
    engine: Optional[EngineSettings] = None
    notes: Tuple[str, ...] = ()

    _ARRAY_FIELDS = ('frequencies', 'source_depths', 'source_weights')

    def __post_init__(self):
        if self.depth_loop not in DEPTH_LOOPS:
            raise ConfigurationError(f"RunSettings.depth_loop must be one of "
                                     f"{DEPTH_LOOPS}; got {self.depth_loop!r}.")
        object.__setattr__(self, 'notes', tuple(self.notes))
        self._freeze_arrays()

    def _replace(self, **changes) -> 'RunSettings':
        """A copy with ``changes`` applied, for the stages that build a
        record (the record itself is frozen). Not public: a record is
        changed by re-running, through
        :meth:`~uacpy.models.base.PropagationModel.from_run_settings`."""
        return dataclasses.replace(self, **changes)

    # ── text forms ──────────────────────────────────────────────────────

    def _lines(self):
        mode = getattr(self.run_mode, 'name', self.run_mode)
        lines = [('model', self.model), ('run mode', str(mode)),
                 ('frequencies', array_summary(self.frequencies, 'Hz')),
                 ('source', f"{array_summary(self.source_depths, 'm')}, "
                            f"{self.source_type}"
                            + ('' if self.source_level_dB is None else
                               f", {self.source_level_dB:g} dB")),
                 ('depth loop', self.depth_loop)]
        if self.source_weights is not None:
            lines.append(('weights',
                          f"{[complex(w) for w in self.source_weights]} "
                          f"({'applied' if self.weights_applied else 'not applied'})"))
        if self.time is not None:
            lines.append(('time', self.time.summary()))
        if self.waveguide is not None:
            lines.append(('waveguide', self.waveguide.summary()))
        if self.output is not None:
            lines.append(('output', self.output.summary()))
        if self.engine is not None:
            lines.append(('engine', type(self.engine).__name__))
            lines.extend((f"  {name}", text)
                         for name, text in self.engine.summary_lines())
        for note in self.notes:
            lines.append(('note', note))
        return lines

    def __repr__(self) -> str:
        return _block('RunSettings', self._lines())

    def summary(self) -> str:
        """The settings on one line, as a NetCDF attribute holds them.

        Returns
        -------
        str
            One line.
        """
        mode = getattr(self.run_mode, 'value', self.run_mode)
        bits = [self.model, str(mode),
                f"f {array_summary(self.frequencies, 'Hz')}",
                f"source {array_summary(self.source_depths, 'm')} "
                f"{self.source_type}",
                f"depth loop {self.depth_loop}"]
        if self.source_weights is not None:
            bits.append('weighted' if self.weights_applied
                        else 'weights not applied')
        if self.time is not None:
            bits.append(self.time.summary())
        if self.waveguide is not None:
            bits.append(self.waveguide.summary())
        if self.output is not None:
            bits.append(self.output.summary())
        if self.engine is not None:
            bits.append(type(self.engine).__name__)
        return '; '.join(bits)

    # ── plain-type round trip ──────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """The settings as plain Python types, which :meth:`from_dict` reads back.

        Returns
        -------
        dict
            Lists, floats, strings and nested dicts.
        """
        d = super().to_dict()
        d['notes'] = list(self.notes)
        if self.engine is not None:
            d['engine'] = dict(self.engine.to_dict(),
                               __class__=saved_class_path(
                                   type(self.engine)))
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'RunSettings':
        """Rebuild a record from :meth:`to_dict` output.

        Parameters
        ----------
        d : dict
            The output of :meth:`to_dict`.

        Returns
        -------
        RunSettings
            A record equal to the one written.
        """
        d = dict(d)
        weights = d.get('source_weights')
        if weights is not None:
            d['source_weights'] = np.array(
                [complex(re, im) for re, im in weights])
        d['run_mode'] = RunMode(d['run_mode'])
        for key, klass in (('time', TimeSettings),
                           ('waveguide', WaveguideSpeeds),
                           ('output', OutputSpec)):
            if d.get(key) is not None:
                d[key] = klass.from_dict(d[key])
        engine = d.get('engine')
        if engine is not None:
            engine = dict(engine)
            # A saved file names the class to rebuild: a uacpy
            # EngineSettings, or one from a module the program has already
            # imported; nothing outside uacpy is imported on its say-so.
            klass = _resolve_class(engine.pop('__class__'), EngineSettings,
                                   already_imported=True)
            d['engine'] = klass.from_dict(engine)
        d['notes'] = tuple(d.get('notes', ()))
        return cls(**d)
