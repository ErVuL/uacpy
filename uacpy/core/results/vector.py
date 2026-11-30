"""The :class:`VectorField`: the components of a particle velocity or an
intensity, each an ordinary :class:`~uacpy.core.results.Field` on one grid,
with the pressure beside a velocity."""

from __future__ import annotations

import re
import warnings
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from uacpy.acoustic_signal._synthesis import zero_no_mode_bins
from uacpy.core._export import (_resolve_class, join_complex, require_extra,
                                saved_class_path)
from uacpy.core._repr import build
from uacpy.core._validate import canonical_choice, require_real_scalar
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.acoustics.velocity import (complex_intensity,
                                           instantaneous_intensity)
from uacpy.core.exceptions import ConfigurationError, UACPYError
from uacpy.core.results import quantities as _quantities
from uacpy.core.results._base import Result
from uacpy.core.results._superposition import (_grid_difference, _same_axes,
                                               _same_aux_coords, _same_value)
from uacpy.core.results.field import Field, _narrowed_identity


#: The components each frame holds, in the order a vector keeps them: the
#: radial and vertical ones of uacpy's axisymmetric (r, z) geometry, and the
#: x, y and z of a sensor's axes (x and y horizontal, z down).
_FRAME_PARTS: Mapping[str, tuple] = MappingProxyType({
    'cylindrical': ('radial', 'vertical'),
    'sensor': ('x', 'y', 'z'),
})

#: The part a vector may hold beside its components, ahead of them.
_PRESSURE = 'pressure'

#: Each vector quantity, by the name :attr:`VectorField.quantity` gives it,
#: with the kinds of its components.
_FAMILIES: Mapping[str, tuple] = MappingProxyType({
    'velocity': _quantities.VELOCITY_KINDS,
    'intensity': _quantities.INTENSITY_KINDS,
    'reactive_intensity': _quantities.REACTIVE_INTENSITY_KINDS,
})

#: What every part of one vector shares: the identity of the result they
#: were taken from (its metadata apart, which each part keeps as its own),
#: the speeds a synthesis places its records by, and the derivation record.
_SHARED = (*(key for key in Result._IDENTITY_KEYS if key != 'metadata'),
           'speeds', *Field._DERIVATION)

#: The call a part's refusal opens on: the Field method that raised it
#: (``Field.window:``, ``Field.superpose(coherent=False):``) or ``Field:``.
_PART_CALL = re.compile(r'^Field(?:\.\w+)?\b')

#: What the ``average=`` of :meth:`VectorField.intensity` takes, with the
#: axis each averages over: the record of traces, the bins of a band.
_AVERAGE_AXES: Mapping[str, str] = MappingProxyType({
    'time': 'time',
    'band': 'frequency',
})

#: The unit of every component of an intensity, active or reactive.
_INTENSITY_UNIT = 'W/m²'

#: The most cells over ``time`` that :meth:`VectorField.plot` draws as a
#: vector sensor's traces, one line per cell in every panel: four lines a
#: panel still tells apart. A record of more cells is drawn as level maps.
_TRACE_CELLS = 4


def _as_vector_call(error: UACPYError, call: str) -> None:
    """Reword ``error``, a part's refusal, in place to open on
    ``VectorField.<call>``, the call the user made, where it opens on the
    part's own; its class, code and parameter are kept."""
    message = _PART_CALL.sub(f'VectorField.{call}', error.message, count=1)
    error.message = message
    error.args = (message, *error.args[1:])


def _say_once(notices: Mapping[str, List[tuple]], call: str) -> None:
    """Warn once each notice the parts' syntheses gave (``notices``: per
    part name, in the vector's order, the ``(category, message)`` pairs its
    synthesis collected), in the order first given, under its own class.

    The parts of one vector are synthesised on one band and one record, so
    a notice every part gave is said once, in the vector's name; so is one
    the first part alone gave, whose checks on where the shared record
    sits speak for every part. Any other is one that some parts' own
    values raised (an unsolved bin of one component), and names them:
    ``VectorField.<call>, part 'vertical': ...``."""
    heard: Dict[tuple, List[str]] = {}
    for name, given in notices.items():
        for notice in given:
            names = heard.setdefault(notice, [])
            if name not in names:
                names.append(name)
    parts = list(notices)
    opening = f'VectorField.{call}'
    for (category, message), names in heard.items():
        if set(names) not in (set(parts), {parts[0]}):
            which = (f"part {names[0]!r}" if len(names) == 1 else
                     f"parts {', '.join(map(repr, names[:-1]))} and "
                     f"{names[-1]!r}")
            message = (f"{opening}, {which}{message[len(opening):]}"
                       if message.startswith(f'{opening}:')
                       else f"{opening}, {which}: {message}")
        warnings.warn(message, category, skip_file_prefixes=USER_FRAME_SKIP)


def _mismatch(message: str, remediation: str) -> ConfigurationError:
    """The refusal of parts that are not the components of one vector."""
    return ConfigurationError(message, remediation=remediation,
                              code='vector.mismatched_parts',
                              parameter='parts')


def _family_of(parts: Mapping[str, Field], frame: str, who: str) -> str:
    """The quantity the components of ``parts`` are components of:
    ``'velocity'``, ``'intensity'`` or ``'reactive_intensity'``, each
    component's kind that family's kind for its name in ``frame``
    (``velocity_radial`` under ``'radial'``), and the pressure part, where
    there is one, a pressure."""
    wrong, families = [], set()
    for name, part in parts.items():
        if name == _PRESSURE:
            if part.kind != 'pressure':
                wrong.append(f"{name!r} is kind={part.kind!r}")
            continue
        family = next((family for family, kinds in _FAMILIES.items()
                       if part.kind in kinds
                       and part.kind == f'{family}_{name}'), None)
        if family is None:
            wrong.append(f"{name!r} is kind={part.kind!r}")
        else:
            families.add(family)
    if wrong:
        raise _mismatch(
            f"{who}: {', '.join(wrong)}, which is not that part of a "
            f"{frame}-frame vector; a component holds its own kind "
            f"(velocity_{_FRAME_PARTS[frame][0]}, "
            f"intensity_{_FRAME_PARTS[frame][0]}, ...) and the pressure "
            f"part kind='pressure'.",
            "Name each Field by the component its kind says, in the frame "
            "its kinds are in; to_sensor_axes(bearing_deg) turns radial and "
            "vertical components into x, y and z.")
    if len(families) != 1:
        raise _mismatch(
            f"{who}: the components are of {sorted(families)}; one vector "
            f"holds the components of one quantity.",
            "Build one VectorField per quantity.")
    family = families.pop()
    if _PRESSURE in parts and family != 'velocity':
        raise _mismatch(
            f"{who}: a pressure part is given beside the components of "
            f"{_quantity_words(family)}; an intensity is the product of the "
            f"pressure and the particle velocity and holds no pressure of "
            f"its own.",
            "Build the intensity of its components alone; the pressure "
            "belongs beside the velocity the intensity is taken of.")
    return family


def _quantity_words(family: str) -> str:
    """``family`` (a :attr:`VectorField.quantity`) in words, with its
    article: ``'a velocity'``, ``'an intensity'``, ``'a reactive
    intensity'``; the vector plotters name a vector with it too."""
    words = family.replace('_', ' ')
    return f"{'an' if words[0] in 'aeiou' else 'a'} {words}"


def _checked_average(average, who: str) -> Optional[str]:
    """``average`` as :attr:`VectorField.average` holds it: ``None``, or
    the member of :data:`_AVERAGE_AXES` it names (any case); anything else
    is refused (``choice.unknown``)."""
    if average is None:
        return None
    return canonical_choice(average, tuple(_AVERAGE_AXES), who, 'average')


def _check_average_held(parts: Mapping[str, Field], quantity: str,
                        average: str, who: str) -> None:
    """Refuse ``average`` on ``parts`` that cannot carry it, the combinations
    :meth:`VectorField.intensity` refuses: the components of a velocity, a
    signed amplitude per sample; parts that still hold the axis it averages
    over (:data:`_AVERAGE_AXES`); a band average of traces or of a snapshot
    of them, or a time average of a spectrum or of a snapshot
    (``intensity.average_mismatch``). Then parts the average did not make:
    a band average carries the band it spans (:attr:`Field.band`), pinned
    at its centre (``intensity.not_a_band_average``); a time average pins
    no frequency (``intensity.not_a_time_average``)."""
    axis = _AVERAGE_AXES[average]
    first = next(iter(parts.values()))
    if quantity == 'velocity':
        problem = ("these are the components of a velocity, a signed "
                   "amplitude per sample; an intensity is what is averaged")
    elif axis in first.coords:
        problem = f"the parts still hold the {axis!r} axis it averages over"
    elif 'time' in first.pinned:
        problem = (f"the parts are a snapshot at one instant (time pinned "
                   f"at {first.pinned['time']:g} s)")
    elif average == 'band' and 'time' in first.coords:
        problem = ("the parts are traces on a 'time' axis, and a band "
                   "average is taken over the bins of a spectrum")
    elif average == 'time' and 'frequency' in first.coords:
        problem = ("the parts are a spectrum on a 'frequency' axis, and a "
                   "time average is taken over the record of traces")
    else:
        _check_average_made(first, average, who)
        return
    raise ConfigurationError(
        f"{who}: average={average!r} states the parts were averaged over "
        f"{'the band' if average == 'band' else 'the record'}, but "
        f"{problem}.",
        remediation="Give average= only to an intensity whose parts the "
                    "average has reduced, as intensity(average=...) "
                    "returns them; a vector of values per sample takes "
                    "average=None.",
        code='intensity.average_mismatch', parameter='average')


def _check_average_made(first: Field, average: str, who: str) -> None:
    """Refuse ``average`` on parts (``first`` of them) it did not make: a
    band average holds the band it spans, pinned at its centre
    (:func:`_band_mean`); a time average pins no frequency
    (:func:`_time_mean`, of traces with or without a band of their own,
    built by hand or read from elsewhere), where the values of one
    frequency, or a band's mean, are pinned at it."""
    pinned = first.pinned.get('frequency')
    if average == 'band' and not (first.band is not None
                                  and pinned is not None):
        held = ("they carry no band (Field.band is None)"
                + ("" if pinned is None else
                   f": one frequency, {pinned:g} Hz, is its own band")
                if first.band is None else
                "they are pinned at no frequency, where a band average is "
                "pinned at its band's centre: they are a time average")
        raise ConfigurationError(
            f"{who}: average='band' states the parts are the mean over the "
            f"bins of a band, but {held}.",
            remediation="Give average= only to the parts "
                        "intensity(average=...) returns; a vector of values "
                        "per sample, one frequency among them, takes "
                        "average=None.",
            code='intensity.not_a_band_average', parameter='average')
    if average == 'time' and pinned is not None:
        raise ConfigurationError(
            f"{who}: average='time' states the parts are the mean over a "
            f"record of traces, but they are pinned at {pinned:g} Hz, values "
            f"of one frequency or a band's mean.",
            remediation="Give average= only to the parts "
                        "intensity(average=...) returns; a vector of values "
                        "per sample, one frequency among them, takes "
                        "average=None.",
            code='intensity.not_a_time_average', parameter='average')


def _average_mismatch(vector: 'VectorField', family: str, average: str,
                      time_domain: bool, who: str) -> ConfigurationError:
    """The refusal of an ``average`` whose axis ``vector`` does not have,
    with the way out for the vector it is: a spectrum, one frequency,
    traces or a snapshot of them."""
    first = vector._first
    axes = list(first.coords)
    if average == 'band':
        problem = (f"average='band' takes the mean over a 'frequency' axis, "
                   f"and this vector has none (axes {axes})")
        remedy = ("Average traces over their record with average='time' "
                  "(before cutting them at one instant), or take the band "
                  "average of the spectrum they were synthesised from."
                  if time_domain else
                  "A vector of one frequency is its own band: take its "
                  "intensity with no average. For a band average, derive "
                  "the velocity of a RunMode.BROADBAND field.")
    elif time_domain:
        problem = (f"average='time' takes the mean over a 'time' axis, and "
                   f"this snapshot (time pinned at "
                   f"{first.pinned['time']:g} s) has none left")
        remedy = ("Average the traces before cutting them: "
                  "traces.window(time=(t0, t1)).intensity(average='time').")
    else:
        problem = (f"average='time' takes the mean over a 'time' axis, and "
                   f"this frequency-domain vector has none (axes {axes}); "
                   f"its value per bin is already the mean over a cycle")
        remedy = ("Average over the bins with average='band'; the reactive "
                  "intensity is a frequency-domain quantity, with no time "
                  "average." if family == 'reactive_intensity' else
                  "Average over the bins with average='band', or synthesise "
                  "the traces first (synthesize_time_series) and average "
                  "those.")
    return ConfigurationError(f"{who}: {problem}.", remediation=remedy,
                              code='intensity.average_mismatch',
                              parameter='average')


def _band_mean(parts: Mapping[str, Field], call: str) -> Dict[str, Field]:
    """Each of ``parts`` (intensity components on a ``frequency`` axis)
    averaged over that axis, every bin weighing the same, recorded as a
    band-collapsing reducer of a Field records it
    (:meth:`Field._collapse_band`): the axis pinned at the band's centre,
    the centroid of equal weights that :meth:`Field.broadband_loss` pins
    for a white source; the band ``(f_min, f_max)`` in :attr:`Field.band`;
    the identity narrowed to the centre.

    A bin where a normal-mode model found no mode
    (:attr:`Field.no_mode_bins`, NaN) holds the empty modal sum, so its
    intensity is zero, as every synthesis and :meth:`Field.broadband_loss`
    take it; the warning naming the bins is said once for every
    component (:func:`_say_once`)."""
    who = f'VectorField.{call}'
    first = next(iter(parts.values()))
    freqs = np.asarray(first.coords['frequency'], dtype=float)
    axis = first.axes.index('frequency')
    coords = {name: values for name, values in first.coords.items()
              if name != 'frequency'}
    pinned = {**first.pinned, 'frequency': float(np.mean(freqs))}
    band = (float(np.min(freqs)), float(np.max(freqs)))
    identity = _narrowed_identity({}, ['frequency'], coords=coords,
                                  pinned=pinned)
    notices: Dict[str, List[tuple]] = {name: [] for name in parts}
    averaged = {}
    for name, part in parts.items():
        values = part.data
        if part.no_mode_bins:
            moved = np.moveaxis(values, axis, -1)
            spectra = zero_no_mode_bins(
                moved.reshape(-1, freqs.size), part.no_mode_bins, who=who,
                frequencies=freqs, notices=notices[name])
            values = np.moveaxis(spectra.reshape(moved.shape), -1, axis)
        averaged[name] = part.replace(
            data=np.mean(values, axis=axis), coords=coords, pinned=pinned,
            band=band, **identity)
    _say_once(notices, call)
    return averaged


def _time_mean(parts: Mapping[str, Field]) -> Dict[str, Field]:
    """Each of ``parts`` (instantaneous intensity traces) averaged over its
    ``time`` axis, the mean over the record, the axis dropped as a level
    map of a trace drops it (:meth:`Field.sound_exposure_level`): no
    reduced time is left, and the band the traces were synthesised on is
    stated where they record none."""
    first = next(iter(parts.values()))
    axis = first.axes.index('time')
    coords = {name: values for name, values in first.coords.items()
              if name != 'time'}
    identity = first.frequencies
    band = ({} if first.band is not None or identity is None
            or len(identity) < 2 else
            {'band': (float(np.min(identity)), float(np.max(identity)))})
    return {name: part.replace(data=np.mean(part.data, axis=axis),
                               coords=coords, reduction_speed=None, **band)
            for name, part in parts.items()}


def _check_one_grid(parts: Mapping[str, Field], who: str) -> None:
    """Refuse parts that are not sampled at the same points, cut at the same
    pinned coordinates, with the same auxiliary labels."""
    (first_name, first), *rest = parts.items()
    for name, part in rest:
        if not _same_axes(first, part):
            detail = _grid_difference(first, part)
        elif part.pinned != first.pinned:
            detail = f"pinned at {first.pinned} vs {part.pinned}"
        elif not _same_aux_coords(first, part):
            detail = (f"aux_coords {sorted(first.aux_coords)} vs "
                      f"{sorted(part.aux_coords)}")
        else:
            continue
        raise _mismatch(
            f"{who}: part {name!r} is not on the grid of part "
            f"{first_name!r} ({detail}); every part of a vector is sampled "
            f"at the same points.",
            "Take every part from one pressure Field on one grid, or bring "
            "them onto one first (window(), reindex(), at()).")


def _check_one_storage(parts: Mapping[str, Field], who: str) -> None:
    """Refuse parts held two ways: complex beside real, or a level in dB
    beside linear values."""
    def storage(part):
        return ('complex' if part.is_complex else 'real',
                'dB' if part.unit == 'dB' else 'linear')
    (first_name, first), *rest = parts.items()
    for name, part in rest:
        if storage(part) != storage(first):
            raise _mismatch(
                f"{who}: part {name!r} is {' '.join(storage(part))} and part "
                f"{first_name!r} {' '.join(storage(first))}; the parts of "
                f"one vector are stored one way.",
                "Convert every part to one form first: all complex "
                "spectra, all real traces, or every part to_dB().")


def _check_one_identity(parts: Mapping[str, Field], who: str) -> None:
    """Refuse parts that are not taken from one result: they differ in an
    identity attribute (:data:`_SHARED`)."""
    (first_name, first), *rest = parts.items()
    for attr in _SHARED:
        ref = getattr(first, attr)
        for name, part in rest:
            if not _same_value(ref, getattr(part, attr)):
                raise _mismatch(
                    f"{who}: part {first_name!r} has {attr}={ref!r} but "
                    f"part {name!r} {attr}={getattr(part, attr)!r}; the "
                    f"parts of one vector come from one result.",
                    "Derive every component from the same pressure Field.")


class VectorField(Result):
    """The components of a vector quantity — a particle velocity, an active
    or a reactive intensity — as one ordinary :class:`Field` each, on one
    grid, with the pressure beside a velocity.

    Every part is a Field in its own right, its kind naming its component
    (``velocity_radial``, ``intensity_z``, ...) and its unit (m/s, W/m²).
    The vector passes each extraction a Field takes through to every part
    and returns the vector of the results, rotates its cylindrical
    components to a sensor's axes (:meth:`to_sensor_axes`), takes the
    active and reactive intensity of a velocity beside its pressure
    (:meth:`intensity`, :meth:`reactive_intensity`), saves and loads as
    every result does, and draws itself by what it holds
    (:meth:`_plotter_name`): a velocity section as its arrows, an intensity
    section as its intensity map, a record at a few cells as a vector
    sensor's traces, any other vector as one level map per part.

    Parameters
    ----------
    parts : mapping of str to Field
        The parts by name. A ``frame='cylindrical'`` vector holds
        ``'radial'`` (positive away from the source) and ``'vertical'``
        (positive down, as depth is); a ``frame='sensor'`` vector holds
        ``'x'`` and ``'y'`` (horizontal) and ``'z'`` (down). A velocity may
        add ``'pressure'``; an intensity, the product of the two, holds
        none. Every part is on one grid (the same axes, labels,
        pinned coordinates and auxiliary labels), stored one way (all
        complex or all real, all linear or all in dB) and taken from one
        result (the same identity and derivation record); the components
        are of one quantity, each of the kind its name says in that
        frame, and the pressure part is a pressure.
    frame : {'cylindrical', 'sensor'}
        The axes the components are along.
    average : {None, 'band', 'time'}, keyword-only
        What an intensity's parts were averaged over, as
        :meth:`intensity` states it: ``'band'``, the bins of a frequency
        axis, or ``'time'``, the record of traces; the parts no longer
        hold that axis. ``None`` (default) for values per sample, every
        velocity's.

    Raises
    ------
    ConfigurationError
        ``parts`` that is not a mapping of part name to Field (code
        ``vector.unnamed_parts``), a part name the frame has no place for
        (``vector.unknown_part``), a component the frame needs missing
        (``vector.missing_part``), a part that is not a Field or does not
        match the others, or a pressure beside an intensity
        (``vector.mismatched_parts``), an unknown frame or average
        (``choice.unknown``), an average given to a velocity or to parts
        that still hold the axis it averages over
        (``intensity.average_mismatch``), ``average='band'`` given to
        parts that carry no band pinned at its centre
        (``intensity.not_a_band_average``: one frequency, a time average)
        and ``average='time'`` to parts pinned at a frequency, the values
        of one frequency or a band's mean, where the mean of traces pins
        none (``intensity.not_a_time_average``).

    Notes
    -----
    The identity of the vector (``model``, ``frequencies``,
    ``run_settings``, ...) is the one its parts share; its ``metadata`` is
    its first part's. The name ``components`` keeps its meaning on every
    result (:attr:`Result.components`, the results this one was built
    from): the parts of a vector are :attr:`parts`.
    """

    _plotter = '_plot_vector_field'

    def __init__(self, parts: Mapping[str, Field], *, frame: str,
                 average: Optional[str] = None):
        who = 'VectorField'
        frame = canonical_choice(frame, tuple(_FRAME_PARTS), who, 'frame')
        average = _checked_average(average, who)
        if not isinstance(parts, Mapping):
            raise ConfigurationError(
                f"{who}: parts must name each Field it holds, as a mapping "
                f"of part name to Field; got a {type(parts).__name__}.",
                remediation="Pass {'pressure': p, 'radial': v_r, "
                            "'vertical': v_z} (or 'x', 'y', 'z' with "
                            "frame='sensor').",
                code='vector.unnamed_parts', parameter='parts')
        parts = dict(parts)
        components = _FRAME_PARTS[frame]
        allowed = (_PRESSURE, *components)
        unknown = [name for name in parts if name not in allowed]
        if unknown:
            raise ConfigurationError(
                f"{who}: {unknown} name no part of a {frame}-frame vector; "
                f"its parts are {list(allowed)}.",
                remediation="Name each component by its axis in the frame "
                            "its kind is in (radial and vertical, or x, y "
                            "and z), and the pressure 'pressure'.",
                code='vector.unknown_part', parameter='parts')
        missing = [name for name in components if name not in parts]
        if missing:
            raise ConfigurationError(
                f"{who}: a {frame}-frame vector holds {list(components)}, "
                f"and {missing} are not among the parts given "
                f"({list(parts)}).",
                remediation="Give every component of the frame; a single "
                            "component is a Field of its own.",
                code='vector.missing_part', parameter='parts')
        not_fields = [name for name, part in parts.items()
                      if not isinstance(part, Field)]
        if not_fields:
            raise _mismatch(
                f"{who}: parts {not_fields} are not Fields "
                f"({[type(parts[n]).__name__ for n in not_fields]}).",
                "Give each part as a Field.")
        ordered = {name: parts[name] for name in allowed if name in parts}
        quantity = _family_of(ordered, frame, who)
        _check_one_grid(ordered, who)
        _check_one_storage(ordered, who)
        _check_one_identity(ordered, who)
        if average is not None:
            _check_average_held(ordered, quantity, average, who)
        super().__init__(**next(iter(ordered.values())).id_kwargs())
        self._parts: Dict[str, Field] = ordered
        self._frame: str = frame
        self._quantity: str = quantity
        self._average: Optional[str] = average

    # ── what the vector holds ──────────────────────────────────────────────

    @property
    def parts(self) -> Mapping[str, Field]:
        """The parts by name, the pressure first where there is one, then
        the components in the frame's order, as a read-only mapping; the
        values are the Field objects themselves."""
        return MappingProxyType(self._parts)

    @property
    def frame(self) -> str:
        """The axes the components are along: ``'cylindrical'`` (radial and
        vertical) or ``'sensor'`` (x, y and z)."""
        return self._frame

    @property
    def quantity(self) -> str:
        """What the components are components of: ``'velocity'``,
        ``'intensity'`` or ``'reactive_intensity'``."""
        return self._quantity

    @property
    def average(self) -> Optional[str]:
        """What an intensity was averaged over: ``'time'``, ``'band'``, or
        ``None`` for values per sample (every velocity)."""
        return self._average

    @property
    def pressure(self) -> Optional[Field]:
        """The pressure part, or ``None`` for a vector that holds none."""
        return self._parts.get(_PRESSURE)

    def _component(self, name: str) -> Field:
        """The component ``name``, or an ``AttributeError`` naming the frame
        and the components it holds."""
        try:
            return self._parts[name]
        except KeyError:
            hint = (" (to_sensor_axes(bearing_deg) gives x, y and z)"
                    if self._frame == 'cylindrical' else "")
            raise AttributeError(
                f"VectorField: a {self._frame}-frame vector has no {name!r} "
                f"component; it holds "
                f"{list(_FRAME_PARTS[self._frame])}{hint}.") from None

    @property
    def radial(self) -> Field:
        """The radial component (cylindrical frame), positive away from the
        source."""
        return self._component('radial')

    @property
    def vertical(self) -> Field:
        """The vertical component (cylindrical frame), positive down."""
        return self._component('vertical')

    @property
    def x(self) -> Field:
        """The x component (sensor frame), horizontal."""
        return self._component('x')

    @property
    def y(self) -> Field:
        """The y component (sensor frame), horizontal."""
        return self._component('y')

    @property
    def z(self) -> Field:
        """The z component (sensor frame), positive down."""
        return self._component('z')

    @property
    def _first(self) -> Field:
        return next(iter(self._parts.values()))

    @property
    def coords(self) -> Dict[str, np.ndarray]:
        """The axes every part is on, ``{name: labels}`` in axis order, as
        copies."""
        return {name: values.copy()
                for name, values in self._first.coords.items()}

    @property
    def axes(self) -> List[str]:
        """The names of the axes every part is on, in axis order."""
        return list(self._first.coords)

    # ── extraction, passed through to every part ───────────────────────────

    def _with_parts(self, parts: Mapping[str, Field],
                    **changes) -> 'VectorField':
        """A vector of ``parts`` in this one's frame, averaged as this one
        is, unless ``changes`` names another ``frame`` or ``average`` (the
        constructor's keywords), and holding its metadata, as a Field
        derived from another holds that one's."""
        out = type(self)(parts, **{'frame': self._frame,
                                   'average': self._average, **changes})
        out.metadata = dict(self.metadata)
        return out

    def _each(self, call: str, /, *args, **kwargs) -> 'VectorField':
        """The vector of ``part.<call>(*args, **kwargs)`` for every part.
        ``call`` is positional-only, so every keyword (``eval``'s
        ``method=``) reaches the part. A part's refusal is reworded to name
        ``VectorField.<call>``, the call the user made."""
        try:
            parts = {name: getattr(part, call)(*args, **kwargs)
                     for name, part in self._parts.items()}
        except UACPYError as error:
            _as_vector_call(error, call)
            raise
        return self._with_parts(parts)

    def _each_said_once(self, call: str, kwargs) -> 'VectorField':
        """The vector of :meth:`Field.at` or :meth:`Field.eval` (``call``)
        of every part, by the Field's own implementation
        (``Field._<call>``) with its refusals and warnings naming
        ``VectorField.<call>``. Each part's warnings are collected rather
        than warned, and each is said once (:func:`_say_once`); no
        ``warnings.catch_warnings`` window is opened (see :meth:`_traces`)."""
        who = f'VectorField.{call}'
        notices: Dict[str, List[tuple]] = {name: [] for name in self._parts}
        try:
            parts = {name: getattr(part, f'_{call}')(kwargs, who,
                                                     notices[name])
                     for name, part in self._parts.items()}
        except UACPYError as error:
            _as_vector_call(error, call)
            raise
        finally:
            _say_once(notices, call)
        return self._with_parts(parts)

    def at(self, **kwargs) -> 'VectorField':
        """:meth:`Field.at` on every part: the nearest sample along each
        axis named, the axis dropped and its label pinned.

        Parameters
        ----------
        **kwargs
            ``axis=label`` per axis to slice, each label finite.
        """
        return self._each_said_once('at', kwargs)

    def isel(self, **kwargs) -> 'VectorField':
        """:meth:`Field.isel` on every part: the sample at an integer
        position along each axis named.

        Parameters
        ----------
        **kwargs
            ``axis=index`` per axis to slice, each an integer.
        """
        return self._each('isel', **kwargs)

    def window(self, **bounds) -> 'VectorField':
        """:meth:`Field.window` on every part: each axis named narrowed to
        an inclusive ``(lo, hi)`` and kept.

        Parameters
        ----------
        **bounds
            ``axis=(lo, hi)`` per axis to narrow, inclusive; ``None`` leaves
            that end alone.
        """
        return self._each('window', **bounds)

    def eval(self, **kwargs) -> 'VectorField':
        """:meth:`Field.eval` on every part: each axis named interpolated
        at one value and pinned there.

        Parameters
        ----------
        **kwargs
            ``axis=value`` per axis to interpolate, and ``method=``:
            ``'linear'`` (default), ``'nearest'`` or ``'cubic'``.
        """
        return self._each_said_once('eval', kwargs)

    def reindex(self, fill_value: float = np.nan, **axes) -> 'VectorField':
        """:meth:`Field.reindex` on every part: each axis named widened to
        the labels given, the added ones holding ``fill_value``.

        Parameters
        ----------
        fill_value : float, optional
            Value at the added labels. Default NaN.
        **axes
            ``axis=labels`` per axis to widen, the labels including every
            stored one.
        """
        return self._each('reindex', fill_value, **axes)

    def shift(self, **offsets) -> 'VectorField':
        """:meth:`Field.shift` on every part: each axis named translated by
        a constant.

        Parameters
        ----------
        **offsets
            ``axis=offset`` per axis to translate, in the axis's units.
        """
        return self._each('shift', **offsets)

    def remove_delay(self, delay: Optional[float] = None, *,
                     sound_speed: Optional[float] = None) -> 'VectorField':
        """:meth:`Field.remove_delay` on every part: ``H(f)·exp(+2πi·f·τ)``,
        the same delay taken out of the pressure and of each component.

        Parameters
        ----------
        delay : float, optional
            Delay to remove (s), signed. Mutually exclusive with
            ``sound_speed``.
        sound_speed : float, optional
            Reference speed in m/s; the delay becomes ``r/c`` from the
            parts' own range. Mutually exclusive with ``delay``.
        """
        return self._each('remove_delay', delay, sound_speed=sound_speed)

    def mask_below_seafloor(self, bathymetry) -> 'VectorField':
        """:meth:`Field.mask_below_seafloor` on every part: the cells below
        the seafloor set to NaN.

        Parameters
        ----------
        bathymetry : Bathymetry, Environment or array_like
            The seafloor: a carrier, an environment's, or ``(N, 2)``
            ``(range, depth)`` rows.
        """
        return self._each('mask_below_seafloor', bathymetry)

    def superpose(self, weights=None, *,
                  coherent: bool = True) -> 'VectorField':
        """:meth:`Field.superpose` on every part: the vector of the sources
        on the ``source_depth`` axis driven together, ``Σ wᵢ·vᵢ``.

        Parameters
        ----------
        weights : array-like, optional
            One coefficient per source depth; ``None`` reads the weights
            the ``Source`` carried (the parts' ``source_weights``), else unit
            weights.
        coherent : bool, keyword-only
            ``True`` (the default) adds the sources with a fixed relative
            phase, as the elements of one array are driven. ``False`` is
            refused (code ``vector.incoherent_superpose``): an incoherent
            sum adds powers, and a component of a vector is a signed
            quantity, not a power.

        Raises
        ------
        ConfigurationError
            An intensity, active or reactive, either way
            (``intensity.not_additive``): it is a product of pressure and
            velocity, and the intensity of sources driven together holds
            their cross terms, which no sum of their intensities does.
        """
        if self._quantity != 'velocity':
            raise ConfigurationError(
                f"VectorField.superpose: this vector holds the components "
                f"of {_quantity_words(self._quantity)}, a product of "
                f"pressure and velocity; the intensity of sources driven "
                f"together is not the sum of their intensities, which "
                f"leaves out their cross terms.",
                remediation="Superpose the velocity and take the intensity "
                            "of the sum: vf.superpose(weights).intensity(). "
                            "For mutually incoherent sources the active "
                            "intensities add: take each source's, "
                            "iv.isel(source_depth=i), and add their "
                            "values.",
                code='intensity.not_additive', parameter='quantity')
        if not coherent:
            raise ConfigurationError(
                "VectorField.superpose(coherent=False): an incoherent sum "
                "adds the sources' powers, and the components of a vector "
                "are signed amplitudes, not powers; their incoherent sum is "
                "not a vector.",
                remediation="Sum the sources coherently (the default), as "
                            "the elements of one array are driven. For "
                            "mutually incoherent sources, take each "
                            "source's vector (vf.isel(source_depth=i)) and "
                            "add what is additive between them, their "
                            "active intensities.",
                code='vector.incoherent_superpose', parameter='coherent')
        return self._each('superpose', weights, coherent=True)

    def to_sensor_axes(self, bearing_deg: float) -> 'VectorField':
        """The vector along a sensor's axes: x and y horizontal, z down.

        ``x = radial·cos β``, ``y = radial·sin β``, ``z = vertical``, each
        of the kind of the same quantity for its new axis
        (``velocity_x``, ...), the pressure part unchanged. It works on
        complex spectra and real traces alike, every sample scaled by the
        same factor.

        Parameters
        ----------
        bearing_deg : float
            β, the direction of horizontal propagation (source to sensor)
            measured from the sensor's x axis toward its y axis, in degrees.
            With x north and y east (z down, right-handed), the compass
            bearing from the source to the sensor.

        Returns
        -------
        VectorField
            The ``frame='sensor'`` vector.

        Raises
        ------
        ConfigurationError
            A sensor-frame vector (code ``vector.already_sensor_frame``), a
            bearing that is not one finite number, or components held as
            levels in dB (``vector.level_not_rotated``), whose magnitudes
            carry no sign to project.
        """
        who = 'VectorField.to_sensor_axes'
        if self._frame == 'sensor':
            raise ConfigurationError(
                f"{who}: this vector is along a sensor's axes already "
                f"(x, y, z).",
                remediation="Rotate the cylindrical vector the derivation "
                            "gave, with the bearing of this sensor.",
                code='vector.already_sensor_frame', parameter='frame')
        bearing = require_real_scalar(bearing_deg, f"{who}: bearing_deg",
                                      hint='deg', parameter='bearing_deg')
        if not np.isfinite(bearing):
            raise ConfigurationError(
                f"{who}: bearing_deg={bearing_deg!r} is not finite; it is "
                f"one direction in degrees.",
                remediation="Pass the direction from the source to the "
                            "sensor, in degrees from the sensor's x axis "
                            "toward its y axis (with x north and y east, "
                            "the compass bearing).",
                code='value.not_finite', parameter='bearing_deg')
        radial, vertical = self.radial, self.vertical
        if radial.unit == 'dB':
            raise ConfigurationError(
                f"{who}: the components are levels in dB, which carry no "
                f"sign, so no share of them lies along an axis.",
                remediation="Rotate the linear components, then take the "
                            "level of each with to_dB().",
                code='vector.level_not_rotated', parameter='parts')
        beta = np.deg2rad(bearing)
        family = self._quantity
        parts = {} if self.pressure is None else {_PRESSURE: self.pressure}
        parts['x'] = radial.replace(data=radial.data * np.cos(beta),
                                    kind=f'{family}_x')
        parts['y'] = radial.replace(data=radial.data * np.sin(beta),
                                    kind=f'{family}_y')
        parts['z'] = vertical.replace(kind=f'{family}_z')
        return self._with_parts(parts, frame='sensor')

    # ── time series, every part on one record ──────────────────────────────

    def _traces(self, cells: Mapping[str, Field], call: str, *,
                source_waveform, sample_rate, t_start,
                window) -> 'VectorField':
        """The vector of the traces of ``cells`` (this vector's parts, or
        the cell :meth:`to_time_trace` takes of each), all on one record,
        each notice said once (:func:`_say_once`).

        The lead part, the pressure where there is one (it comes first),
        else the first component, is synthesised as
        :meth:`Field.synthesize_time_series` synthesises it: it places the
        record and makes every check on where it sits. Each other part is
        synthesised on that record without those checks, from ``t_start``
        as given (a number; or ``'reduced'``, each range's record placed
        from its range and the stated speeds alone, the same for every
        part), or for ``None`` from the start the lead's record was placed
        at. Each part's notices are collected rather than warned (the
        ``notices`` of :meth:`Field._synthesized`); no
        ``warnings.catch_warnings`` window is opened, which would edit the
        process-global filter list: while held it would collect every
        thread's warnings, and leaving it resets every module's
        once-per-location record. A refusal is reworded to name
        ``VectorField.<call>``, the call the user made."""
        who = f'VectorField.{call}'
        names = list(cells)
        notices: Dict[str, List[tuple]] = {name: [] for name in names}
        try:
            lead = cells[names[0]]._synthesized(
                source_waveform, sample_rate, t_start=t_start, window=window,
                placement_checks=True, who=who, notices=notices[names[0]])
            start = (float(lead.coords['time'][0]) if t_start is None
                     else t_start)
            traces = {names[0]: lead}
            for name in names[1:]:
                traces[name] = cells[name]._synthesized(
                    source_waveform, sample_rate, t_start=start,
                    window=window, placement_checks=False, who=who,
                    notices=notices[name])
        except UACPYError as error:
            _as_vector_call(error, call)
            raise
        finally:
            # Said whether or not a part refused, as a Field says what it
            # found before its refusal.
            _say_once(notices, call)
        return self._with_parts(traces)

    def synthesize_time_series(
        self,
        *,
        source_waveform: np.ndarray,
        sample_rate: float,
        t_start: Union[float, str, None] = None,
        window: Optional[str] = 'boxcar',
    ) -> 'VectorField':
        """Every part's received signal, all on one time axis: the
        :meth:`Field.synthesize_time_series` of each part, the pressure
        ``p(t)`` in Pa and each velocity component ``v(t)`` in m/s.

        ``source_waveform`` is the source pressure (Pa at 1 m), the
        waveform a pressure synthesis takes; through the velocity's transfer
        function ``H_v(f) = (i/(ωρ))·∇H(f)`` it gives the velocity the
        source drives. One record placement is shared by every part, so the
        channels of a vector sensor stay aligned sample for sample: the
        pressure (else the first part) places it, as
        :meth:`Field.synthesize_time_series` does, and the components are
        synthesised on that record. Each diagnostic is said once: the
        record's placement is checked on the pressure alone, and what the
        components repeat of its band-edge and unsolved-bin warnings is not
        said again; a warning only some parts raise (an unsolved bin of one
        component) names them (``VectorField.synthesize_time_series, part
        'vertical': ...``).

        Parameters
        ----------
        source_waveform : ndarray
            The 1-D source pressure (Pa at 1 m) sampled at
            ``sample_rate``; the waveform generators return a
            ``(time, signal)`` pair, so pass ``lfm_chirp(...)[1]``.
        sample_rate : float
            Rate (Hz) of the waveform and of every trace.
        t_start : float, 'reduced' or None
            Where the record sits, as on
            :meth:`Field.synthesize_time_series`. ``None`` (default): one
            record placed from the cell nearest the source, its start then
            given to every component. A number: that start (s) for every
            part. ``'reduced'``: each range its own record on the reduced
            time ``t − |r|/c``, placed from the range and the stated speeds
            alone, so the same for every part.
        window : str, optional
            Spectral window across the whole band, as on
            :meth:`Field.synthesize_time_series`; ``'boxcar'`` (default;
            ``None`` takes it too) is no window.

        Returns
        -------
        VectorField
            The time-domain vector in this one's frame: every part on this
            vector's axes with ``time`` in place of ``frequency``, real,
            each of its own kind (``pressure`` in Pa, ``velocity_radial``,
            ... in m/s).

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`Field.synthesize_time_series` (no
            ``frequency`` axis, values with no phase, a record shorter than
            the waveform, ...), opening on
            ``VectorField.synthesize_time_series``.
        """
        return self._traces(
            self._parts, 'synthesize_time_series',
            source_waveform=source_waveform, sample_rate=sample_rate,
            t_start=t_start, window=window)

    def to_time_trace(
        self,
        *,
        sample_rate: float,
        source_waveform: np.ndarray,
        depth: Optional[float] = None,
        range: Optional[float] = None,
        window: Optional[str] = 'boxcar',
        t_start: Union[float, str, None] = None,
    ) -> 'VectorField':
        """What one vector sensor receives: the signal of every part at one
        cell, all on one time axis, as :meth:`Field.to_time_trace` gives the
        pressure's.

        The pressure (else the first part) picks the cell, the nearest
        stored sample to ``depth`` and ``range``, and places its record, as
        :meth:`Field.to_time_trace` does; each component is taken at that
        cell and synthesised on that record, as
        :meth:`synthesize_time_series` does on the grid. The traces are over
        ``time`` (behind a ``source_depth`` axis for a multi-depth field),
        the cell's ``depth`` and ``range`` in each part's
        :attr:`~Field.pinned`. ``source_waveform`` is required: without one
        a Field gives the impulse response, a trace of no velocity kind.

        Parameters
        ----------
        sample_rate : float
            Rate (Hz) of the waveform and of every trace.
        source_waveform : ndarray
            The 1-D source pressure (Pa at 1 m) sampled at
            ``sample_rate``, as on :meth:`synthesize_time_series`.
        depth, range : float, optional
            The sensor, matched to the **nearest** stored sample as by
            :meth:`at` (a FallbackWarning when it lies off the axis). Needed
            on an axis holding several values; an axis of one value, or one
            already pinned, takes none.
        window : str, optional
            Spectral window across the whole band, as on
            :meth:`synthesize_time_series`; ``'boxcar'`` (default; ``None``
            takes it too) is no window.
        t_start : float, 'reduced' or None
            Where the record sits, as on :meth:`Field.to_time_trace`:
            ``None`` (default) placed from the cell's distance from the
            source, on absolute time; a number, the time (s) of the first
            sample; ``'reduced'``, the reduced time ``t − |r|/c``.

        Returns
        -------
        VectorField
            The vector of the cell's traces, in this one's frame.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`Field.to_time_trace` (a field holding
            several depths or ranges with no ``depth=`` / ``range=`` to
            pick one, ...), opening on ``VectorField.to_time_trace``.
        """
        who = 'VectorField.to_time_trace'
        (lead_name, lead_part), *others = self._parts.items()
        try:
            # The lead part picks the cell as Field.to_time_trace does, an
            # off-axis label warned there, once.
            lead = lead_part._time_trace_cell(depth, range, who)
        except UACPYError as error:
            _as_vector_call(error, 'to_time_trace')
            raise
        # Every other part is cut at the labels the lead pinned: stored
        # samples of the axes every part shares, so taking them warns
        # nothing.
        labels = {name: lead.pinned[name] for name in ('depth', 'range')
                  if name in lead_part.coords}
        cells = {lead_name: lead}
        for name, part in others:
            cells[name] = part._at(labels, who) if labels else part
        return self._traces(
            cells, 'to_time_trace', source_waveform=source_waveform,
            sample_rate=sample_rate, t_start=t_start, window=window)

    # ── intensity, the product of the pressure and the velocity ────────────

    def intensity(self, *, average: Optional[str] = None) -> 'VectorField':
        """The active intensity (W/m²), the flow of acoustic power, of each
        component of this velocity, as a vector in its frame.

        On a frequency-domain vector (complex amplitudes, per bin on a
        ``frequency`` axis) it is ``Re(½·p·v*)``
        (:func:`uacpy.acoustics.complex_intensity`): the phasors are peak
        amplitudes, so the ½ makes it the mean over a cycle. It is
        ``−|p|²·∇φ/(2ωρ)``, along the gradient of the pressure's phase
        ``φ`` (Fahy, *Sound Intensity*, §4.4); a plane wave carries
        ``|p|²/(2ρc)`` along its propagation (Butler & Sherman,
        *Transducers and Arrays for Underwater Sound*, §6.5.7). On traces (a
        ``time`` axis, or a time pinned) it is the instantaneous
        ``p(t)·v(t)`` (:func:`uacpy.acoustics.instantaneous_intensity`),
        whose mean over whole periods of a unit tone is the
        ``Re(½·p·v*)`` of its phasors (Fahy, §4.7).

        Parameters
        ----------
        average : {None, 'band', 'time'}, keyword-only
            ``None`` (default): the intensity per sample, per bin of a
            spectrum and per instant of traces. ``'band'``: the mean over
            the ``frequency`` axis, every bin weighing the same, the mean
            intensity of a source with equal amplitude in every bin
            (band-limited white noise on an evenly spaced band); in a
            waveguide such a map is far more legible than one
            frequency's (Fahy, Fig. 4.16). The axis is pinned at
            the band's centre and every part records the band
            (:attr:`Field.band`), as :meth:`Field.broadband_loss` records
            it; a bin a normal-mode model found no mode in
            (:attr:`Field.no_mode_bins`) is the empty modal sum, taken as
            zero and named in one warning. Narrow the band first with
            ``window(frequency=(f0, f1))``. ``'time'``: the mean over the
            ``time`` axis of traces, the mean intensity over the record
            (Abraham, *Underwater Acoustic Signal Processing*, §3.2.1.3);
            narrow it first with ``window(time=(t0, t1))``. Traces pinned
            at a frequency (built by hand; no engine or synthesis gives
            them) are refused (``intensity.not_a_time_average``): a pinned
            frequency marks the values of one frequency or a band's mean.

        Returns
        -------
        VectorField
            ``quantity='intensity'``, with no pressure part: real
            components of kind ``intensity_radial``, ``intensity_vertical``
            (``intensity_x``, ... in a sensor frame) in W/m² on this
            vector's axes less the one averaged, and :attr:`average` set to
            ``average``. A delay :meth:`remove_delay` took out of the
            pressure and the velocity cancels in ``p·v*``, so none is
            recorded.

        Raises
        ------
        ConfigurationError
            A vector with no pressure part, an intensity among them
            (``vector.no_pressure``); an ``average`` other than ``None``,
            ``'band'`` and ``'time'`` (``choice.unknown``), or one whose
            axis the vector does not have (``intensity.average_mismatch``);
            parts with no phase, levels in dB or real values off a time
            axis (``intensity.no_phase``), or complex values on a time axis
            (``intensity.complex_trace``).
        """
        return self._intensity('intensity', average)

    def reactive_intensity(self, *,
                           average: Optional[str] = None) -> 'VectorField':
        """The reactive intensity (W/m²) of each component of this
        frequency-domain velocity, as a vector in its frame:
        ``Im(½·p·v*)`` (:func:`uacpy.acoustics.complex_intensity`).

        It is the part of ``½·p·v*`` in quadrature, ``−∇|p|²/(4ωρ)``: it
        points down the gradient of the mean-square pressure and carries no
        power on average (Fahy, *Sound Intensity*, §4.4 and §4.6.1); a
        point source of unit amplitude has ``1/(2ρωR³)``, outward (Butler &
        Sherman, *Transducers and Arrays for Underwater Sound*, §13.3.5). The
        sign is uacpy's ``exp(+iωt)`` convention's: in ``exp(−iωt)`` the
        same field reads ``Im(½·p·v*)`` of the opposite sign.

        Parameters
        ----------
        average : {None, 'band'}, keyword-only
            ``None`` (default): per bin. ``'band'``: the mean over the
            ``frequency`` axis, recorded as :meth:`intensity` records it.

        Returns
        -------
        VectorField
            ``quantity='reactive_intensity'``, with no pressure part: real
            components of kind ``reactive_intensity_radial``, ... in W/m²,
            and :attr:`average` set to ``average``.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`intensity`, and traces
            (``intensity.reactive_time_domain``): on them the reactive part
            is an oscillation at twice the frequency whose mean is zero,
            with no value of its own per instant.
        """
        return self._intensity('reactive_intensity', average)

    def _intensity(self, family: str,
                   average: Optional[str]) -> 'VectorField':
        """The ``family`` (``'intensity'`` or ``'reactive_intensity'``) of
        this vector, averaged over ``average``: the body of
        :meth:`intensity` and :meth:`reactive_intensity`. The products are
        the array-level functions', component by component."""
        who = f'VectorField.{family}'
        average = _checked_average(average, who)
        time_domain = self._intensity_domain(family, who)
        if (average is not None
                and _AVERAGE_AXES[average] not in self._first.coords):
            raise _average_mismatch(self, family, average, time_domain, who)
        pressure = self.pressure.data
        parts = {}
        for name in _FRAME_PARTS[self._frame]:
            velocity = self._parts[name]
            if time_domain:
                values = instantaneous_intensity(pressure, velocity.data)
            else:
                product = complex_intensity(pressure, velocity.data)
                values = (product.real if family == 'intensity'
                          else product.imag)
            # A product of p and v* has no phase, and a delay removed from
            # both cancels in it.
            parts[name] = velocity.replace(
                data=values, kind=f'{family}_{name}', unit=_INTENSITY_UNIT,
                phase_reference=None, removed_delay=None)
        if average == 'band':
            parts = _band_mean(parts, family)
        elif average == 'time':
            parts = _time_mean(parts)
        return self._with_parts(parts, average=average)

    def _intensity_domain(self, family: str, who: str) -> bool:
        """Whether this vector's intensity is taken of traces (``True``) or
        of complex amplitudes (``False``), refusing a vector it cannot be
        taken of: one with no pressure part, parts with no phase, complex
        traces, and traces for the reactive intensity."""
        if self.pressure is None:
            held = ("is an intensity already, and holds no pressure part"
                    if self._quantity != 'velocity' else
                    "holds no pressure part")
            raise ConfigurationError(
                f"{who}: this vector {held}; the intensity is the product "
                f"of the pressure and the particle velocity, ½·p·v* "
                f"(p(t)·v(t) on traces).",
                remediation="Take it of a velocity beside its pressure: the "
                            "vector Field.particle_velocity(env) returns "
                            "holds both, and one built by hand takes a "
                            "'pressure' part beside its components.",
                code='vector.no_pressure', parameter='parts')
        first = self._first
        time_domain = 'time' in first.coords or 'time' in first.pinned
        if first.unit == 'dB' or not (time_domain or first.is_complex):
            held = ("levels in dB" if first.unit == 'dB' else
                    f"real values in {first.unit} off a time axis")
            raise ConfigurationError(
                f"{who}: the parts hold {held}, with no phase; the "
                f"intensity ½·p·v* is formed of the complex amplitudes of "
                f"the pressure and the velocity (p(t)·v(t) of their real "
                f"traces).",
                remediation="Take it of the complex vector "
                            "Field.particle_velocity(env) returns, before "
                            "any to_dB(), or of its traces "
                            "(synthesize_time_series).",
                code='intensity.no_phase', parameter='parts')
        if time_domain and first.is_complex:
            raise ConfigurationError(
                f"{who}: the parts are complex values on a time axis; the "
                f"instantaneous intensity p(t)·v(t) is a product of real "
                f"traces, and that of two analytic or baseband signals is "
                f"no power flow.",
                remediation="Take it of the real traces "
                            "synthesize_time_series gives (.real of an "
                            "analytic signal), or of the complex amplitudes "
                            "of a frequency-domain vector for ½·p·v*.",
                code='intensity.complex_trace', parameter='parts')
        if time_domain and family == 'reactive_intensity':
            held = ("a 'time' axis" if 'time' in first.coords else
                    f"time pinned at {first.pinned['time']:g} s")
            raise ConfigurationError(
                f"{who}: this vector holds traces ({held}); the reactive "
                f"intensity Im(½·p·v*) is a quantity of a harmonic field's "
                f"complex amplitudes. In p(t)·v(t) it is an oscillation at "
                f"twice the frequency whose mean is zero (Fahy, Sound "
                f"Intensity, §4.4), with no value of its own per instant.",
                remediation="Take it of the frequency-domain vector the "
                            "traces were synthesised from: "
                            "reactive_intensity() per bin, or "
                            "reactive_intensity(average='band') over the "
                            "band. Of these traces, intensity() is the "
                            "instantaneous p(t)·v(t) and "
                            "intensity(average='time') its mean, the active "
                            "intensity.",
                code='intensity.reactive_time_domain', parameter='coords')
        return time_domain

    # ── export ─────────────────────────────────────────────────────────────

    def _payload(self):
        """Each part's values by part name, on the parts' axes, in its
        unit."""
        return {name: (part.data, tuple(part.coords), part.unit)
                for name, part in self._parts.items()}

    def _coords(self):
        return {name: (values, _quantities.coordinate_unit(name))
                for name, values in self._first.coords.items()}

    def to_xarray(self):
        """This vector as an ``xarray.Dataset`` (optional extra
        ``uacpy[xarray]``): one data variable per part, named after the
        part, each the :meth:`Field.to_xarray` of that part (its ``kind``,
        ``units`` and record as its attributes) on the axes they share. The
        Dataset's attributes are the ``frame``, the :attr:`average` of an
        averaged intensity (left out for values per sample) and the
        identity the parts share. :meth:`from_xarray` reads it back."""
        xarray = require_extra('xarray', 'VectorField.to_xarray')
        averaged = ({} if self._average is None
                    else {'average': self._average})
        return xarray.Dataset(
            {name: part.to_xarray().rename(name)
             for name, part in self._parts.items()},
            attrs={'frame': self._frame, **averaged,
                   **self._identity_attrs()})

    @classmethod
    def from_xarray(cls, obj) -> 'VectorField':
        """The vector :meth:`to_xarray` wrote, or ``xarray.open_dataset``
        reads back from the root of the file :meth:`to_netcdf` wrote (its
        complex values joined back): each data variable a part, read by
        :meth:`Field.from_xarray`.

        Parameters
        ----------
        obj : xarray.Dataset
            A Dataset as :meth:`to_xarray` writes it.

        Raises
        ------
        ConfigurationError
            An object that is not a Dataset with a ``frame`` attribute
            (code ``vector.not_a_vector``); an ``average`` attribute the
            constructor refuses (``choice.unknown``,
            ``intensity.average_mismatch``).
        """
        who = 'VectorField.from_xarray'
        if not hasattr(obj, 'data_vars') or 'frame' not in obj.attrs:
            raise ConfigurationError(
                f"{who}: a {type(obj).__name__} with no 'frame' attribute "
                f"is not a vector as VectorField.to_xarray writes it.",
                remediation="Pass the Dataset VectorField.to_xarray() "
                            "returned, or read its file with "
                            "VectorField.from_netcdf(path).",
                code='vector.not_a_vector', parameter='obj')
        obj = join_complex(obj)
        return cls({str(name): Field.from_xarray(obj[name])
                    for name in obj.data_vars}, frame=str(obj.attrs['frame']),
                   average=obj.attrs.get('average'))

    #: The attribute of a part's variable that names the part's own
    #: components, each in the group ``parts/<part>/components/<name>``.
    _PART_COMPONENTS = 'uacpy_components'

    def _netcdf_parts(self, group, parts) -> None:
        """The vector at ``group`` as :meth:`to_xarray` writes it, each
        variable naming its part's components, and each of those
        components (with its own) in the group
        ``parts/<part>/components/<name>`` below it."""
        obj = self.to_xarray()
        obj.attrs['uacpy_class'] = saved_class_path(type(self))
        obj.attrs['uacpy_components'] = ''
        for name, part in self._parts.items():
            obj[name].attrs[self._PART_COMPONENTS] = ','.join(part.components)
        parts.append((group, obj))
        for name, part in self._parts.items():
            for label, component in part.components.items():
                below = f'parts/{name}/components/{label}'
                component._netcdf_parts(
                    below if group is None else f'{group}/{below}', parts)

    @classmethod
    def _from_netcdf_part(cls, xarray, path, group, obj, kwargs,
                          who) -> 'VectorField':
        """The vector :meth:`_netcdf_parts` wrote: its parts from ``obj``,
        each part's components read back from their groups."""
        held = {str(name): [label for label in str(
                    obj[name].attrs.get(cls._PART_COMPONENTS, '') or '')
                    .split(',') if label]
                for name in obj.data_vars}
        out = cls.from_xarray(obj)
        for name, labels in held.items():
            if not labels:
                continue
            below = f'parts/{name}/components'
            out._parts[name]._components = {
                label: Result._from_netcdf_group(
                    xarray, path,
                    f'{below}/{label}' if group is None
                    else f'{group}/{below}/{label}', Result, kwargs, who)
                for label in labels}
        return out

    def to_dict(self) -> Dict[str, Any]:
        """This vector as plain data: ``frame``, ``average`` (the
        :attr:`average`, ``None`` for values per sample), ``parts`` (each
        part its own :meth:`Field.to_dict` under ``'__class__'``, its public
        class path) and the identity block every result writes.
        ``np.savez(path, **vf.to_dict())`` stores it and :meth:`from_dict` of
        ``dict(np.load(path, allow_pickle=True))`` reads it back; that load
        unpickles, so use it only on files you wrote (:meth:`Result.save` /
        :func:`uacpy.load` read and write without a pickle).

        Returns
        -------
        dict
            ``'frame'``, ``'average'``, ``'parts'`` and the identity keys.
        """
        return {
            'frame': self._frame,
            'average': self._average,
            'parts': {name: {'__class__': saved_class_path(type(part)),
                             **part.to_dict()}
                      for name, part in self._parts.items()},
            **self._identity_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> 'VectorField':
        """The vector :meth:`to_dict` wrote, each part rebuilt by its own
        class's ``from_dict``, its :attr:`average`, and the vector's own
        ``metadata`` as saved.

        Parameters
        ----------
        d : mapping
            What :meth:`to_dict` returned, or the mapping ``np.load(path,
            allow_pickle=True)`` returns for a file it was saved to (load
            such a file only if you wrote it: that load unpickles).

        Returns
        -------
        VectorField

        Raises
        ------
        ConfigurationError
            A mapping without what :meth:`to_dict` writes, a part class
            path that names no :class:`Field` of uacpy, or an ``average``
            the constructor refuses (``choice.unknown``,
            ``intensity.average_mismatch``).
        """
        d = cls._unwrap_saved(dict(d), required=('frame', 'average',
                                                 'parts'))
        parts = {}
        for name, saved in dict(d['parts']).items():
            saved = dict(saved)
            klass = _resolve_class(saved.pop('__class__'), Field)
            parts[str(name)] = klass.from_dict(saved)
        out = cls(parts, frame=str(d['frame']), average=d['average'])
        out.metadata = dict(d.get('metadata') or {})
        return out

    # ── repr and view ──────────────────────────────────────────────────────

    def __repr__(self) -> str:
        # In the order and the words of a Field's repr (Field._repr_bits),
        # from the record the parts share (the derivation record is one of
        # the checks): what each part holds, the pressure's in its own
        # words and the components together, then how they were made.
        held = []
        if self.pressure is not None:
            held.append(self.pressure._repr_bits()[0])
        components = _FRAME_PARTS[self._frame]
        held.append(f"{self._quantity.replace('_', ' ')} "
                    f"{'/'.join(components)} "
                    f"{self._parts[components[0]].unit}")
        bits = [self.model or None, ' + '.join(held),
                *self._first._repr_bits()[1:]]
        if self._average is not None:
            bits.append(f"{self._average} average")
        return build('VectorField', bits)

    def _vector_section(self) -> Tuple[Optional['VectorField'],
                                       Optional[str]]:
        """``(section, None)`` when this vector is drawn as its vectors in
        the plane of range and depth, else ``(None, why)``.

        The section is the vector with its length-1 axes other than depth
        and range pinned (:meth:`isel`), and it qualifies when what is left
        is a cylindrical vector of linear components over several depths and
        several ranges: a velocity at one frequency or one time sample, or
        an intensity. ``why`` names the first rule broken:
        ``'sensor_frame'`` (the vectors are drawn from radial and vertical
        components), ``'not_a_section'`` (another axis of several values,
        or a single depth or range) or ``'not_linear'`` (components held in
        dB, which keep neither sign nor phase). The one rule
        :meth:`_plotter_name`, the default ``style`` of
        :func:`uacpy.plot.plot_vector_field` and the vector plotters'
        refusals read."""
        if self._frame != 'cylindrical':
            return None, 'sensor_frame'
        coords = self._first.coords
        kept = [name for name, values in coords.items()
                if values.size > 1 or name in ('depth', 'range')]
        if (kept != ['depth', 'range']
                or any(coords[name].size < 2 for name in kept)):
            return None, 'not_a_section'
        section = self
        for name in coords:
            if name not in kept:
                section = section.isel(**{name: 0})
        if section._parts[_FRAME_PARTS['cylindrical'][0]].unit == 'dB':
            return None, 'not_linear'
        return section, None

    def _plotter_name(self) -> str:
        """The plotter that draws this vector, by what it holds (first
        match), each a view of :mod:`uacpy.visualization.plots`:

        - a vector drawn as its vectors (:meth:`_vector_section`): an
          active or a reactive intensity as its vectors over its level
          (``_plot_intensity``, what :func:`uacpy.plot.plot_intensity`
          draws), a velocity as its arrows at phase 0 over its level
          (:attr:`_plotter`, :func:`uacpy.plot.plot_vector_field` at its
          default style);
        - traces over ``time`` (several samples) at no more than
          :data:`_TRACE_CELLS` cells: every part stacked on one time axis
          (``_plot_vector_traces``, :func:`uacpy.plot.plot_vector_traces`);
        - :attr:`_plotter` otherwise, whose default style draws one level
          map per part of such a vector.
        """
        if self._vector_section()[0] is not None:
            return (self._plotter if self._quantity == 'velocity'
                    else '_plot_intensity')
        coords = self._first.coords
        if 'time' in coords and coords['time'].size > 1 and int(np.prod(
                [values.size for name, values in coords.items()
                 if name != 'time'])) <= _TRACE_CELLS:
            return '_plot_vector_traces'
        return self._plotter

    @property
    def _draws_env(self) -> bool:
        """Whether the view :meth:`_plotter_name` picks takes ``env=``:
        every view but the traces, which run over time with no section to
        draw the seabed under."""
        return self._plotter_name() != '_plot_vector_traces'

    def _env_refusal(self, who: str) -> str:
        """The refusal of ``env=`` on the trace view, naming ``who``, the
        call the user made."""
        return (f"{who}: env= has no effect on the trace view of a vector — "
                f"its traces run over time at a few cells, with no (depth, "
                f"range) section to draw the seabed under. Drop env=.")
