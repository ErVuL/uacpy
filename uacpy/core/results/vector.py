"""The :class:`VectorField`: the components of a particle velocity or an
intensity, each an ordinary :class:`~uacpy.core.results.Field` on one grid,
with the pressure beside a velocity."""

from __future__ import annotations

import re
import warnings
from types import MappingProxyType
from typing import (Any, Dict, List, Mapping, NamedTuple, Optional, Tuple,
                    Union)

import numpy as np

from uacpy.acoustic_signal._synthesis import zero_no_mode_bins
from uacpy.core._export import (_resolve_class, join_complex, read_only,
                                require_extra, saved_class_path)
from uacpy.core._repr import build
from uacpy.core._validate import (canonical_choice, require_real_scalar,
                                  steps_are_uniform)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.acoustics.velocity import (_azimuth_deg, _declination_deg,
                                           _instantaneous_energy_density,
                                           _mean_energy_density,
                                           _medium_value, _vector_magnitude,
                                           complex_intensity,
                                           instantaneous_intensity)
from uacpy.core.exceptions import ConfigurationError, UACPYError
from uacpy.core.geo import _transect_bearings_deg
from uacpy.core.results import quantities as _quantities
from uacpy.core.results.quantities import _kind_of
from uacpy.core.results._base import _POSITION_AXES, Result
from uacpy.core.results._attitude import (_NO_ANGLE_DEG, _attitude_matrix,
                                          _canonical_angles,
                                          _composed_attitude, _fold_heading)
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

#: The quantities whose vector holds the pressure beside its components: a
#: velocity and the velocity in pressure units. An intensity is the product
#: of the two and holds none.
_WITH_PRESSURE = ('velocity', 'rho_c_velocity')

#: What a quantity is called in a message, where its name does not read.
_QUANTITY_WORDS: Mapping[str, str] = MappingProxyType({
    'rho_c_velocity': 'a velocity in pressure units (ρc·v)',
})

#: The axes of a position: what a vector's medium is recorded over.
_POSITIONS = _POSITION_AXES

#: What every part of one vector shares: the identity of the result they
#: were taken from (its metadata apart, which each part keeps as its own),
#: the speeds a synthesis places its records by, and the derivation record.
_SHARED = (*(key for key in Result._IDENTITY_KEYS if key != 'metadata'),
           'speeds', *Field._DERIVATION)

#: The call a part's refusal opens on: the Field method that raised it
#: (``Field.window:``, ``Field.superpose(coherent=False):``) or ``Field:``.
_PART_CALL = re.compile(r'^Field(?:\.\w+)?\b')

#: What the ``average=`` of :meth:`VectorField.intensity` and of the energy
#: densities takes, with the axis each averages over: the record of traces,
#: the bins of a band.
_AVERAGE_AXES: Mapping[str, str] = MappingProxyType({
    'time': 'time',
    'band': 'frequency',
})

#: The unit of every component of an intensity, active or reactive.
_INTENSITY_UNIT = 'W/m²'

#: The unit of every energy density, total, potential or kinetic.
_ENERGY_UNIT = 'J/m³'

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
        spec = _quantities.quantity(part.kind)
        if (spec.family in _quantities._VECTOR_FAMILIES
                and spec.component == name):
            families.add(spec.family)
        else:
            wrong.append(f"{name!r} is kind={part.kind!r}")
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
    if _PRESSURE in parts and family not in _WITH_PRESSURE:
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
    if family in _QUANTITY_WORDS:
        return _QUANTITY_WORDS[family]
    words = family.replace('_', ' ')
    return f"{'an' if words[0] in 'aeiou' else 'a'} {words}"


def _checked_average(average, who: str) -> Optional[str]:
    """``average`` as :attr:`VectorField.average` holds it: ``None``, or
    the member of :data:`_AVERAGE_AXES` it names (any case); anything else
    is refused (``choice.unknown``)."""
    if average is None:
        return None
    return canonical_choice(average, tuple(_AVERAGE_AXES), who, 'average')


#: The orientation of a vector on north, east and down axes.
_NORTH_EAST_DOWN = 'north_east_down'

#: The orientation of a vector whose x axis is the horizontal propagation
#: direction of each cell, so that every range has its own.
_PROPAGATION = 'propagation'

#: The references the tuple form of an orientation names.
_REFERENCES = (_NORTH_EAST_DOWN, _PROPAGATION)


def _is_angle(value) -> bool:
    """Whether ``value`` is one finite real number, not a bool."""
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and bool(np.isfinite(value)))


def _is_north_east_down(orientation) -> bool:
    """Whether ``orientation``, as :attr:`VectorField.orientation` holds it,
    puts the vector on north, east, down axes: the one test of that state,
    which :func:`_checked_orientation` records as the shorthand alone."""
    return isinstance(orientation, str) and orientation == _NORTH_EAST_DOWN


def _canonical_attitude(reference: str, yaw: float, pitch: float,
                        roll: float):
    """The one record of the axis state ``(reference, yaw, pitch, roll)``:
    the angles as :func:`_canonical_angles` records them (yaw in [0, 360)
    as a bearing is, pitch in [-90, 90], roll in (-180, 180], the roll put
    into the yaw at a pitch of ±90°), a pitch or a roll below
    :data:`_NO_ANGLE_DEG` 0, and with no pitch and no roll the state is a
    shorthand where it has one, ``'north_east_down'`` for no yaw from those
    axes and the bearing ``-yaw`` from the propagation; otherwise the
    tuple, as :meth:`VectorField.rotate_axes` records the same state."""
    yaw, pitch, roll = _canonical_angles(yaw, pitch, roll)
    pitch, roll = (0.0 if abs(angle) < _NO_ANGLE_DEG else angle
                   for angle in (pitch, roll))
    if pitch or roll:
        return (reference, yaw, pitch, roll)
    if reference == _PROPAGATION:
        return _fold_heading(0.0 - yaw)
    if not yaw:
        return _NORTH_EAST_DOWN
    return (reference, yaw, pitch, roll)


def _checked_orientation(orientation, frame: str, who: str):
    """``orientation`` as :attr:`VectorField.orientation` holds it: ``None``,
    ``'north_east_down'``, the bearing as a ``float`` in [0, 360)
    (:func:`_fold_heading`) or the attitude
    ``(reference, yaw, pitch, roll)`` as a ``tuple`` of a ``str`` and three
    ``float``, an attitude with no pitch and no roll held as its shorthand
    (:func:`_canonical_attitude`), so one state has one record; a
    cylindrical vector has none (``vector.orientation_not_sensor``), and
    anything else is refused (``vector.orientation_malformed``)."""
    if orientation is None:
        return None
    if frame != 'sensor':
        raise ConfigurationError(
            f"{who}: orientation={orientation!r} is given to a "
            f"{frame}-frame vector, whose radial and vertical axes no "
            f"rotation has changed.",
            remediation="Give an orientation only with frame='sensor'; "
                        "to_sensor_axes, to_north_east_down and rotate_axes "
                        "set it.",
            code='vector.orientation_not_sensor', parameter='orientation')
    if _is_north_east_down(orientation):
        return _NORTH_EAST_DOWN
    if _is_angle(orientation):
        return _fold_heading(orientation)
    if (isinstance(orientation, (tuple, list)) and len(orientation) == 4
            and isinstance(orientation[0], str)
            and orientation[0] in _REFERENCES
            and all(_is_angle(angle) for angle in orientation[1:])):
        return _canonical_attitude(
            str(orientation[0]), *(float(angle) for angle in orientation[1:]))
    raise ConfigurationError(
        f"{who}: orientation={orientation!r} is neither None, "
        f"'north_east_down', one finite bearing in degrees nor "
        f"(reference, yaw, pitch, roll) with a reference of "
        f"{list(_REFERENCES)} and three finite angles in degrees.",
        remediation="Pass None (not known), 'north_east_down', the "
                    "bearing from the sensor's x axis in degrees, or "
                    "('north_east_down' or 'propagation', yaw, pitch, "
                    "roll).",
        code='vector.orientation_malformed', parameter='orientation')


def _attitude(orientation) -> Tuple[str, float, float, float]:
    """``orientation`` (not ``None``) as ``(reference, yaw, pitch, roll)``:
    ``'north_east_down'`` is north, east, down with no angle and a bearing
    β is the propagation axes seen from the sensor, a yaw of ``-β``."""
    if isinstance(orientation, tuple):
        return orientation
    if isinstance(orientation, str):
        return (_NORTH_EAST_DOWN, 0.0, 0.0, 0.0)
    return (_PROPAGATION, 0.0 - orientation, 0.0, 0.0)


def _rotate_components(x, y, z, matrix):
    """``matrix @ (x, y, z)`` for three component arrays: each row of
    ``matrix`` is three numbers, or arrays that broadcast against the
    components (a bearing per range); an entry that is exactly 0 is left
    out, so a turn about the vertical alone never touches ``z``."""
    out = []
    for row in matrix:
        total = None
        for entry, component in zip(row, (x, y, z)):
            if np.ndim(entry) == 0 and entry == 0:
                continue
            term = component * entry
            total = term if total is None else total + term
        out.append(np.zeros_like(x) if total is None else total)
    return out


def _degrees(bearing: float) -> str:
    """``bearing`` in plain fixed form without trailing zeros: ``'30'``,
    ``'12.5'``, ``'0'`` for -0 and for a bearing that rounds to none or to
    a full turn (a stored bearing is in [0, 360))."""
    text = f'{bearing:.6f}'.rstrip('0').rstrip('.')
    return '0' if text in ('-0', '', '360') else text


#: The keys a saved vector holds an attitude under, apart from
#: ``orientation``, which a file keeps for the shorthands alone: a reader
#: that knows only ``orientation`` then never takes a tilted vector for one
#: on north, east, down axes.
_ATTITUDE_REFERENCE = 'attitude_reference'
_ATTITUDE_ANGLES = 'attitude_yaw_pitch_roll_deg'
_ATTITUDE_CONVENTION = 'attitude_convention'

#: What a file says the angles of an attitude mean, for a reader of it that
#: is not uacpy.
_ATTITUDE_WORDS = ("intrinsic z-y'-x'' (yaw, then pitch nose up, then roll "
                   "starboard down); axes x forward, y starboard, z down")


def _orientation_record(orientation) -> Dict[str, Any]:
    """What a saved vector holds of its ``orientation``: nothing for
    ``None``, ``orientation`` itself for the string and the bearing, and
    for an attitude the reference, the three angles as an array and the
    convention in words, each under a key of its own."""
    if orientation is None:
        return {}
    if isinstance(orientation, tuple):
        return {_ATTITUDE_REFERENCE: orientation[0],
                _ATTITUDE_ANGLES: np.array(orientation[1:], dtype=float),
                _ATTITUDE_CONVENTION: _ATTITUDE_WORDS}
    return {'orientation': orientation}


def _unwrapped(value):
    """``value``, a one-element array a file stored it as unwrapped to its
    value."""
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.item()
    return value


def _read_orientation(saved):
    """The orientation a saved vector holds (``None`` when it holds none):
    ``orientation`` unwrapped, or the attitude keys joined back into the
    tuple, and the value left to the constructor, which refuses what it
    does not accept. An ``orientation`` beside the attitude keys is refused
    here (``vector.orientation_malformed``): one record holds one form."""
    value = _unwrapped(saved.get('orientation'))
    reference = saved.get(_ATTITUDE_REFERENCE)
    angles = saved.get(_ATTITUDE_ANGLES)
    if reference is None and angles is None:
        return value
    if value is not None:
        raise ConfigurationError(
            f"VectorField: a saved vector holds orientation={value!r} "
            f"beside {_ATTITUDE_REFERENCE!r} / {_ATTITUDE_ANGLES!r}; a "
            f"record holds one orientation, the shorthand or the attitude.",
            remediation="Keep 'orientation' for 'north_east_down' or a "
                        "bearing, and the attitude keys for a tilted "
                        "vector, never both.",
            code='vector.orientation_malformed', parameter='orientation')
    try:
        flat = None if angles is None else np.asarray(angles)
    except ValueError:
        flat = None
    return (_unwrapped(reference),
            *(flat.tolist() if flat is not None and flat.ndim == 1
              else [angles]))


#: The words a north-east-down vector names its components by, for the
#: ``long_name`` of a file.
_NORTH_EAST_DOWN_WORDS = {'x': 'north', 'y': 'east', 'z': 'down'}


def _north_east_down_long_name(kind: str, unit: str) -> Optional[str]:
    """The ``long_name`` of the component ``kind`` on north, east, down
    axes: the Field's own ('x particle velocity', 'z (down) intensity')
    with its axis named by its direction ('north particle velocity',
    'down intensity'); ``None`` for a kind that has none."""
    own = Field._own_long_name(kind, unit)
    if own is None:
        return None
    return re.sub(r'^([xyz])( \(down\))?',
                  lambda m: _NORTH_EAST_DOWN_WORDS[m.group(1)], own)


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
    traces or a snapshot of them. ``family`` names the method refusing it
    (:meth:`VectorField.intensity`, ``reactive_intensity`` or
    ``energy_density``), whose code it carries
    (``energy.average_mismatch`` for the energy density,
    ``intensity.average_mismatch`` for an intensity)."""
    first = vector._first
    axes = list(first.coords)
    if average == 'band':
        problem = (f"average='band' takes the mean over a 'frequency' axis, "
                   f"and this vector has none (axes {axes})")
        remedy = ("Average traces over their record with average='time' "
                  "(before cutting them at one instant), or take the band "
                  "average of the spectrum they were synthesised from."
                  if time_domain else
                  "A vector of one frequency is its own band: take it with "
                  "no average. For a band average, derive the velocity of a "
                  "RunMode.BROADBAND field.")
    elif time_domain:
        problem = (f"average='time' takes the mean over a 'time' axis, and "
                   f"this snapshot (time pinned at "
                   f"{first.pinned['time']:g} s) has none left")
        remedy = (f"Average the traces before cutting them: "
                  f"traces.window(time=(t0, t1)).{family}(average='time').")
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
    if family == 'energy_density':
        return ConfigurationError(f"{who}: {problem}.", remediation=remedy,
                                  code='energy.average_mismatch',
                                  parameter='average')
    return ConfigurationError(f"{who}: {problem}.", remediation=remedy,
                              code='intensity.average_mismatch',
                              parameter='average')


class _Product(NamedTuple):
    """A quantity a vector forms of its pressure and its velocity, as the
    refusals of :meth:`VectorField._product_domain` name it: the quantity,
    what it is formed of, and why complex values over time do not form
    it."""
    noun: str
    formed: str
    not_of_complex_traces: str


#: The quantities formed of a vector's pressure and velocity, by the method
#: that forms each; the reactive intensity is refused in the intensity's
#: words. :func:`_product_refusal` gives each refusal its code.
_PRODUCTS: Dict[str, _Product] = {
    'intensity': _Product(
        'the intensity',
        'the intensity ½·p·v* is formed of the complex amplitudes of the '
        'pressure and the velocity (p(t)·v(t) of their real traces)',
        'the instantaneous intensity p(t)·v(t) is a product of real traces, '
        'and that of two analytic or baseband signals is no power flow'),
    'energy_density': _Product(
        'the energy density',
        'the energy density is formed of |p|² and |v|² of the complex '
        'amplitudes (p(t)² and v(t)² of their real traces)',
        'the instantaneous energy density is formed of p(t)² and v(t)² of '
        'real traces, and the square of an analytic or baseband signal is '
        'no energy'),
    'specific_impedance': _Product(
        'the specific impedance',
        'the ratio p/v is that of the complex amplitudes at one frequency, '
        'per bin of a spectrum or of the spectrum of real traces over time',
        'the ratio p/v of traces is that of the spectra of real ones, and '
        'that of two analytic or baseband signals is not the field\'s'),
}
_PRODUCTS['reactive_intensity'] = _PRODUCTS['intensity']


def _product_refusal(family: str, complex_trace: bool, message: str,
                     remediation: str) -> ConfigurationError:
    """The refusal of parts a ``family`` of :data:`_PRODUCTS` is not formed
    of, under its code: parts with no phase (``intensity.no_phase``,
    ``energy.no_phase``) or, with ``complex_trace``, complex values over
    time (``intensity.complex_trace``, ``energy.complex_trace``). A
    specific impedance, a ratio of spectra, refuses both as
    ``vector.not_a_spectrum``."""
    if family == 'specific_impedance':
        return ConfigurationError(message, remediation=remediation,
                                  code='vector.not_a_spectrum',
                                  parameter='parts')
    if family == 'energy_density':
        if complex_trace:
            return ConfigurationError(message, remediation=remediation,
                                      code='energy.complex_trace',
                                      parameter='parts')
        return ConfigurationError(message, remediation=remediation,
                                  code='energy.no_phase', parameter='parts')
    if complex_trace:
        return ConfigurationError(message, remediation=remediation,
                                  code='intensity.complex_trace',
                                  parameter='parts')
    return ConfigurationError(message, remediation=remediation,
                              code='intensity.no_phase', parameter='parts')


def _band_mean(parts: Mapping[str, Field], call: str) -> Dict[str, Field]:
    """Each of ``parts`` (intensity or energy-density components on a
    ``frequency`` axis)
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
    """Each of ``parts`` (instantaneous intensity or energy-density
    traces) averaged over its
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


def _on_axes(grid, axes):
    """``grid``, one value per (depth, range) cell, shaped to broadcast
    against parts on ``axes``: size 1 on every other axis; a pinned depth or
    range is the grid's one row or column."""
    present = [name for name in axes if name in _POSITIONS]
    sizes = dict(zip(_POSITIONS, grid.shape))
    values = grid.reshape([sizes[name] for name in _POSITIONS
                           if name in present])
    if present == ['range', 'depth']:
        values = values.T
    return values.reshape([sizes[name] if name in present else 1
                           for name in axes])


def _position(first: Field, name: str) -> Optional[np.ndarray]:
    """The ``name`` (``'depth'`` or ``'range'``) the parts sit at: its axis,
    else the value it is pinned at as a one-element array, else ``None``."""
    if name in first.coords:
        return np.asarray(first.coords[name], dtype=float)
    if name in first.pinned:
        return np.atleast_1d(float(first.pinned[name]))
    return None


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


def _medium_on_axes(value, name: str, unit: str, shape: Tuple[int, ...],
                    axes: List[str], who: str) -> np.ndarray:
    """The ``density`` or ``sound_speed`` (``name``, in ``unit``) of a
    vector's medium as a float array of ``shape``, the sizes of its position
    ``axes``: one number or an array that broadcasts to it, its values read
    by the rule of every medium input
    (:func:`uacpy.core.acoustics.velocity._medium_value`: NaN a cell in no
    medium, as a derivation records one; a density above
    :data:`~uacpy.core._validate.DENSITY_UNITS_SUSPECT` refused as
    kg/m³)."""
    array = _medium_value(value, who, name, unit)
    try:
        return np.array(np.broadcast_to(array, shape), dtype=float)
    except ValueError:
        raise ConfigurationError(
            f"{who}: {name} has shape {array.shape}, which does not "
            f"broadcast to the shape {shape} of the vector's position axes "
            f"{axes} (one value per cell, in that order).",
            remediation=f"Pass {name} as one number, or an array shaped "
                        f"{shape}.",
            code='velocity.shape_mismatch', parameter=name) from None


def _checked_medium(density, sound_speed, first: Field,
                    who: str) -> Tuple[Optional[np.ndarray],
                                       Optional[np.ndarray]]:
    """``(density, sound_speed)`` as :func:`_medium_on_axes` reads them over
    the position axes of ``first``, or ``(None, None)`` when neither is
    given; one alone is refused (``vector.medium_incomplete``)."""
    if density is None and sound_speed is None:
        return None, None
    if density is None or sound_speed is None:
        missing = 'density' if density is None else 'sound_speed'
        given = 'sound_speed' if density is None else 'density'
        raise ConfigurationError(
            f"{who}: {given}= is given without {missing}=; the medium at "
            f"the sensor is the pair (ρ, c), and ρc needs both.",
            remediation="Pass both: density in g/cm³ and sound_speed in "
                        "m/s, or neither.",
            code='vector.medium_incomplete', parameter=missing)
    axes = [name for name in first.coords if name in _POSITIONS]
    shape = tuple(first.coords[name].size for name in axes)
    rho = _medium_on_axes(density, 'density', 'g/cm³', shape, axes, who)
    speed = _medium_on_axes(sound_speed, 'sound_speed', 'm/s', shape, axes,
                            who)
    if np.any(np.isnan(rho) != np.isnan(speed)):
        raise ConfigurationError(
            f"{who}: density and sound_speed are NaN at different cells; "
            f"NaN marks a cell in no medium, which has neither.",
            remediation="Give NaN to both at the cells that are in no "
                        "medium, and numbers to both elsewhere.",
            code='vector.medium_nan_mismatch', parameter='sound_speed')
    return rho, speed


def _select_cells(cells: Field, call: str, wanted: Mapping[str, Any]) -> Field:
    """``cells`` (a Field on the position axes) as ``call`` selects it:
    ``Field.<call>(**wanted)``, ``eval`` as ``at``, since a medium is
    never interpolated, and ``reindex`` with NaN at the labels it adds."""
    if call == 'isel':
        return cells.isel(**wanted)
    if call == 'window':
        return cells.window(**wanted)
    if call == 'reindex':
        return cells.reindex(np.nan, **wanted)
    # at takes the nearest sample, as the vector's own at() did; the
    # off-axis notice is the vector's, already said.
    return cells._at(dict(wanted), 'VectorField.at', [])


def _trace_spectra(parts: Mapping[str, Field], who: str
                   ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """The spectra of ``parts`` (real traces on one ``time`` axis) and the
    coordinates they are on: each part's :meth:`Field._trace_spectrum`, the
    transform :meth:`Field.to_transfer_function` returns
    (``rfft·dt·exp(-2πi f t_start)``, on the absolute clock), the 0 Hz bin
    dropped, on a ``frequency`` axis of the bins ``k/(N·dt)`` that takes the
    place of ``time`` after every other axis.

    ``rfft`` is the ``exp(-2πi f t)`` transform, so a signal
    ``Re[A·exp(+iωt)]`` gives ``A/2`` at ``f``: the ratio of two parts is
    that of the amplitudes of uacpy's ``exp(+iωt)`` convention and needs no
    conjugate. The ``dt`` and the start phase are the same for every part
    of one record and cancel in a ratio."""
    first = next(iter(parts.values()))
    times = np.asarray(first.coords['time'], dtype=float)
    step = float(np.mean(np.diff(times))) if times.size > 1 else 0.0
    if times.size < 2 or not steps_are_uniform(np.diff(times), step):
        raise ConfigurationError(
            f"{who}: the traces' time axis holds {times.size} sample(s) "
            f"and is not uniformly spaced; a spectrum needs at least two "
            f"samples at one step.",
            remediation="Resample the traces to a uniform time axis, or "
                        "gate a wider window(time=...).",
            code='vector.not_a_spectrum', parameter='parts')
    coords = {name: values for name, values in first.coords.items()
              if name != 'time'}
    spectra = {}
    for name, part in parts.items():
        bins, spectrum = part._trace_spectrum(who)
        spectra[name] = spectrum[..., 1:]
    coords['frequency'] = bins[1:]
    return coords, spectra


def _impedance_ratios(pressure: np.ndarray,
                      velocities: Mapping[str, np.ndarray]
                      ) -> Dict[str, np.ndarray]:
    """The ratio of the pressure to each velocity component: the specific
    impedance ``p/v`` of complex amplitudes at one frequency, per element.
    A zero velocity gives ``inf`` or ``nan`` with no warning."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        return {name: pressure / velocity
                for name, velocity in velocities.items()}


#: The calls that select cells of the positions they name; every other call
#: (``shift`` relabels an axis and keeps its samples) leaves the record.
_SELECTIONS = ('isel', 'at', 'eval', 'window', 'reindex')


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
    (:meth:`intensity`, :meth:`reactive_intensity`), gives its length
    (:meth:`norm`), its angles (:meth:`declination`, :meth:`azimuth`) and
    the energy density of a velocity (:meth:`energy_density`), saves and
    loads as every result does, and draws itself by what it holds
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
    orientation : {None, 'north_east_down'}, float or tuple, keyword-only
        Which axes a ``frame='sensor'`` vector is on, as the rotations
        record it: ``'north_east_down'`` after :meth:`to_north_east_down`,
        the bearing in degrees (a finite number, kept as a ``float`` in
        [0, 360), a compass bearing's range) after
        :meth:`to_sensor_axes`, the attitude ``(reference, yaw, pitch,
        roll)`` after :meth:`rotate_axes` (``reference`` is
        ``'north_east_down'`` or ``'propagation'``, the angles finite
        numbers in degrees, kept as ``float`` as :meth:`rotate_axes`
        records the same attitude: the yaw in [0, 360) as a bearing is, so
        ``-90`` is kept as ``270.0``, the pitch in [-90, 90] (a pitch
        beyond ±90° as the same rotation ``(yaw + 180, ±180 - pitch,
        roll + 180)``), the roll in (-180, 180], and at a pitch of ±90° the
        roll put into the yaw and kept as 0; a list of that shape is
        accepted), and ``None`` (default) when it is not known, as for
        measured data. The first two are shorthands:
        ``'north_east_down'`` is ``('north_east_down', 0, 0, 0)`` and the
        bearing β is ``('propagation', -β, 0, 0)``, and an attitude with no
        pitch and no roll is recorded as its shorthand where it has one, so
        one state has one record: ``('propagation', -30, 0, 0)`` is held as
        the bearing ``30.0`` and ``('propagation', 90, 0, 0)`` as ``270.0``,
        the bearing given as ``-90`` too. An angle below 1e-9° is recorded
        as 0, what composing a tilt with its inverse leaves. A cylindrical vector has none.
    density, sound_speed : float or array_like, keyword-only
        The medium at the sensor, ρ in g/cm³ and c in m/s, given together
        or not at all: one number, or an array that broadcasts to the
        shape of the position axes (``depth`` and ``range``, those of them
        that are axes of the parts, in the parts' order; a pinned position
        is no axis). A 1-D array runs along the last of those axes
        (``range`` when both are axes), so a profile over depth is shaped
        ``(n_depth, 1)``; a 1-D array of another length is refused
        (``velocity.shape_mismatch``). Every value is finite and positive;
        NaN marks a cell
        in no medium. ``None`` (default) records none. The record is read
        back as :attr:`density` and :attr:`sound_speed`.
        :meth:`Field.particle_velocity` records the medium of every cell it
        derives; every vector derived from this one carries the record of
        its cells, whatever it selects (see "The medium at the sensor").

    Raises
    ------
    ConfigurationError
        ``parts`` that is not a mapping of part name to Field (code
        ``vector.unnamed_parts``), a part name the frame has no place for
        (``vector.unknown_part``), a component the frame needs missing
        (``vector.missing_part``), a part that is not a Field or does not
        match the others, or a pressure beside an intensity
        (``vector.mismatched_parts``), an unknown frame or average
        (``choice.unknown``), an orientation given to a cylindrical
        vector (``vector.orientation_not_sensor``) or that is none of
        ``'north_east_down'``, a finite number and a tuple ``(reference,
        yaw, pitch, roll)`` of ``'north_east_down'`` or ``'propagation'``
        and three finite angles (``vector.orientation_malformed``), a
        ``density`` without a
        ``sound_speed`` or the reverse (``vector.medium_incomplete``), a
        medium that is not positive numbers (``value.not_positive``,
        ``value.not_a_number``), a density in kg/m³
        (``velocity.density_units``) or an array that does not broadcast to
        the position axes (``velocity.shape_mismatch``), an average given to
        a velocity or to parts that still hold the axis it averages over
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
    its first part's.

    **The medium at the sensor.** The record is stored over the position
    axes only, not over frequency or time, and follows the data through
    every selection: :meth:`isel`, :meth:`at`, :meth:`window` and
    :meth:`reindex` select the cells of the medium they select of the
    parts (a label :meth:`reindex` adds has no medium: NaN), and
    :meth:`eval` takes the medium of the nearest cell, as :meth:`at` would:
    a medium is never interpolated, since a blended ρ or c is the value of
    neither medium. The pressure and the normal velocity are continuous at
    a fluid interface, with no condition on the tangential one (Rossing
    (ed.), *Springer Handbook of Acoustics*, §3.3.7, Eq. 3.110,
    p.59-60). Euler's equation ``iωρv = -∇p``, with ``p`` continuous along
    the interface, makes ``ρ·v`` along the interface (``ρ·v_radial`` on a
    horizontal seafloor) continuous, so ``v_radial`` jumps there (water
    over a 1.5-2 g/cm³ sediment: 3.5-6 dB); the normal component ``v·n``
    is continuous. Data that :meth:`eval` interpolates across it belong to
    neither medium. Operations along time
    or frequency, the intensities, the rotations and :meth:`superpose`
    carry it as it is. The name ``components`` keeps its meaning on every
    result (:attr:`Result.components`, the results this one was built
    from): the parts of a vector are :attr:`parts`.
    """

    _plotter = '_plot_vector_field'

    def __init__(self, parts: Mapping[str, Field], *, frame: str,
                 average: Optional[str] = None,
                 orientation: Union[None, str, float, Tuple] = None,
                 density=None, sound_speed=None):
        who = 'VectorField'
        frame = canonical_choice(frame, tuple(_FRAME_PARTS), who, 'frame')
        average = _checked_average(average, who)
        orientation = _checked_orientation(orientation, frame, who)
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
        medium = _checked_medium(density, sound_speed,
                                 next(iter(ordered.values())), who)
        super().__init__(**next(iter(ordered.values())).id_kwargs())
        self._parts: Dict[str, Field] = ordered
        self._density: Optional[np.ndarray] = medium[0]
        self._sound_speed: Optional[np.ndarray] = medium[1]
        self._frame: str = frame
        self._quantity: str = quantity
        self._average: Optional[str] = average
        self._orientation: Union[None, str, float, Tuple] = orientation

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
        ``'intensity'``, ``'reactive_intensity'`` or ``'rho_c_velocity'`` (a
        velocity in pressure units)."""
        return self._quantity

    @property
    def average(self) -> Optional[str]:
        """What an intensity was averaged over: ``'time'``, ``'band'``, or
        ``None`` for values per sample (every velocity)."""
        return self._average

    @property
    def orientation(self) -> Union[None, str, float, Tuple]:
        """Which axes a rotated vector is on: ``'north_east_down'`` (x
        north, y east, z down) after :meth:`to_north_east_down`, the
        bearing in degrees from the sensor's x axis, in [0, 360), after
        :meth:`to_sensor_axes`, the attitude ``(reference, yaw, pitch,
        roll)`` after :meth:`rotate_axes` (the axes tilted by those angles,
        in degrees, from the reference ``'north_east_down'`` or
        ``'propagation'``; see :meth:`rotate_axes`), ``None`` when nothing
        was rotated (or the axes of a measured vector are not known). An
        attitude with no pitch and no roll is held as its shorthand where
        it has one: axes turned back to north, east, down are
        ``'north_east_down'``, and a yaw from the propagation is the bearing
        of the propagation from x. Every vector derived from this one has
        it too."""
        return self._orientation

    @property
    def pressure(self) -> Optional[Field]:
        """The pressure part, or ``None`` for a vector that holds none."""
        return self._parts.get(_PRESSURE)

    @property
    def density(self) -> Optional[np.ndarray]:
        """The density ρ of the medium at the sensor (g/cm³), one value per
        cell of the position axes (``depth`` and ``range``, those of them
        that are axes of the parts, in the parts' order; NaN a cell in no
        medium), as a read-only view; ``None`` when the vector records no
        medium. See "The medium at the sensor"."""
        return None if self._density is None else read_only(self._density)

    @property
    def sound_speed(self) -> Optional[np.ndarray]:
        """The sound speed c of the medium at the sensor (m/s), on the cells
        of :attr:`density`, as a read-only view; ``None`` when the vector
        records no medium."""
        return (None if self._sound_speed is None
                else read_only(self._sound_speed))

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

    def _with_parts(self, parts: Mapping[str, Field], *,
                    selected: Optional[Tuple[str, Mapping[str, Any]]] = None,
                    **changes) -> 'VectorField':
        """A vector of ``parts`` in this one's frame, averaged as this one
        is and on its axes, unless ``changes`` names another ``frame``,
        ``average`` or ``orientation`` (the constructor's keywords), and
        holding its metadata, as a Field derived from another holds
        that one's.

        The one place a derived vector gets its medium: the record of this
        one, as it is, or, when ``selected`` is ``(call, kwargs)``, the
        selection of positions the parts were made by (:meth:`_medium_after`).
        A selection no caller named leaves a record of another shape than
        the parts' position axes, which the constructor refuses
        (``velocity.shape_mismatch``) rather than let a medium describe
        cells the data no longer holds."""
        medium = (self._medium_after(*selected) if selected is not None
                  else {'density': self._density,
                        'sound_speed': self._sound_speed})
        if medium['density'] is not None:
            first = next(iter(parts.values()))
            want = tuple(first.coords[name].size for name in first.coords
                         if name in _POSITIONS)
            for name, value in medium.items():
                if np.shape(value) != want:
                    raise ConfigurationError(
                        f"VectorField: the recorded {name} has shape "
                        f"{np.shape(value)} but the position axes of the "
                        f"derived parts have {want}; a derivation changed "
                        f"the cells without saying which.",
                        remediation="Select positions with isel, at, "
                                    "window, eval or reindex, which carry "
                                    "the medium with them.",
                        code='velocity.shape_mismatch', parameter=name)
        out = type(self)(parts, **{'frame': self._frame,
                                   'average': self._average,
                                   'orientation': self._orientation,
                                   **medium, **changes})
        out.metadata = dict(self.metadata)
        return out

    def _medium_after(self, call: str,
                      kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        """The medium record of the vector the parts' ``call(**kwargs)``
        (``'isel'``, ``'at'``, ``'window'``, ``'eval'`` or ``'reindex'``)
        makes: this one's, as it is, unless ``kwargs`` names a position
        axis, then the cells of the medium that selection keeps, found by
        making the same selection of a Field of cell numbers on the same
        position axes (so the nearest sample, the inclusive window and the
        matched labels are the Field's own). A cell the selection adds
        (``reindex``) is in no medium: NaN."""
        record = {'density': self._density, 'sound_speed': self._sound_speed}
        wanted = {name: value for name, value in kwargs.items()
                  if name in _POSITIONS}
        if (call not in _SELECTIONS or self._density is None
                or not wanted):
            return record
        first = self._first
        cells = Field(
            data=np.arange(self._density.size, dtype=float).reshape(
                self._density.shape),
            coords={name: first.coords[name] for name in first.coords
                    if name in _POSITIONS},
            kind='characteristic_impedance', unit='Pa·s/m')
        index = np.asarray(_select_cells(cells, call, wanted).data)
        held = np.isfinite(index)
        where = np.where(held, index, 0).astype(int)
        return {name: np.where(held, values.reshape(-1)[where], np.nan)
                for name, values in record.items()}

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
        return self._with_parts(parts, selected=(call, kwargs))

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
        return self._with_parts(parts, selected=(call, kwargs))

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
        if self._quantity in _quantities._INTENSITY_FAMILIES:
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

        A cylindrical vector gives ``x = radial·cos β``,
        ``y = radial·sin β``, ``z = vertical``, each of the kind of the same
        quantity for its new axis (``velocity_x``, ...), the pressure part
        unchanged. It works on complex spectra and real traces alike, every
        sample scaled by the same factor.

        A vector already on a sensor's axes is turned when its
        :attr:`orientation` is known. With no pitch and no roll in it, the
        turn is about the vertical: the propagation sits at the angle α
        from its x axis toward y (``'north_east_down'``: the transect's
        bearing at the cell's range; a bearing: that bearing), the new x
        axis sits at ``φ = α - β`` from the old one, and
        ``x' = x·cos φ + y·sin φ``, ``y' = -x·sin φ + y·cos φ``,
        ``z' = z``. A tilted attitude is first taken to its reference
        axes, by its matrix ``C`` (see :meth:`rotate_axes`). The rotations
        compose: any chain of them gives what the last one gives from the
        cylindrical vector.

        Parameters
        ----------
        bearing_deg : float
            β, the direction of horizontal propagation (source to sensor)
            measured from the sensor's x axis toward its y axis, in degrees.
            When x points north (y east), the compass bearing from the
            source to the sensor; for a sensor whose x axis points at
            heading h, bearing - h (no pitch or roll is applied).

        Returns
        -------
        VectorField
            The ``frame='sensor'`` vector, its :attr:`orientation` the
            ``bearing_deg`` given, as a ``float`` in [0, 360) (``-90`` is
            held as ``270.0``).

        Raises
        ------
        ConfigurationError
            A bearing that is not one finite number
            (``value.not_finite``); a sensor-frame vector whose
            ``orientation`` is ``None`` (``vector.orientation_not_known``);
            a vector whose reference is north, east, down and whose run
            recorded no ``transect`` (``vector.no_transect``; the bearing is
            needed only to change the reference); components
            held as levels in dB (``vector.level_not_rotated``), whose
            magnitudes carry no sign to project; such a vector with no
            range, neither an axis nor pinned (``vector.no_range``); a
            transect whose endpoints coincide
            (``transect.coincident_endpoints``) or are antipodal
            (``transect.antipodal_endpoints``).
        """
        who = 'VectorField.to_sensor_axes'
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
        return self._rotated(who, float(bearing))

    def to_north_east_down(self) -> 'VectorField':
        """The whole 2-D vector field as north, east and down.

        Each range is rotated by the compass bearing of the transect at that
        range: ``x = radial·cos B(r)``, ``y = radial·sin B(r)``,
        ``z = vertical``, so ``x`` is north, ``y`` east and ``z`` down, each
        of the kind of the same quantity for its new axis (``velocity_x``,
        ...), the pressure part unchanged. ``B(r)`` is the bearing, in
        degrees from north toward east, of the great circle :attr:`transect`
        (start to end, the transect of the run the vector comes from) at the
        surface distance ``r`` from its start, on a sphere of radius
        :data:`uacpy.core.geo.EARTH_RADIUS`, the geodesic of a fetched range
        axis. The great circle's bearing changes along the path (the
        meridians converge), so the rotation is not one angle for the whole
        field. A range beyond the transect's length continues along the same
        great circle. The result equals ``to_sensor_axes(B(r))`` cell by
        cell, on complex spectra and real traces alike; its :meth:`azimuth`
        is the compass bearing of the horizontal vector (kind ``'bearing'``,
        in [0, 360)) and its :meth:`norm` and :meth:`declination` are those
        of this vector.

        A vector already on a sensor's axes, its :attr:`orientation` known,
        is turned (see :meth:`to_sensor_axes`), so the rotations compose:
        with no pitch and no roll in it, about the vertical by
        ``φ = α - B(r)``, which leaves its :meth:`declination` as it is; a
        tilted attitude is first taken to its reference by its matrix (see
        :meth:`rotate_axes`), and the declination of the result is that of
        the vector in north, east, down axes. Measured data in a sensor's
        body frame is given its heading, pitch and roll as
        ``orientation=('north_east_down', heading, pitch, roll)`` and
        reaches north, east and down with no transect.

        The source is taken at the transect's start (range 0), as in every
        transect model, and only the horizontal rotation of a 2-D field is
        applied. At a pole, where north
        is undefined, the bearing is measured against the longitude-0
        meridian.

        Returns
        -------
        VectorField
            The ``frame='sensor'`` vector, x north, y east, z down, its
            :attr:`orientation` ``'north_east_down'``.

        Raises
        ------
        ConfigurationError
            A sensor-frame vector whose ``orientation`` is ``None``
            (``vector.orientation_not_known``); a cylindrical vector or one
            on the propagation axes whose run recorded no :attr:`transect`
            (``vector.no_transect``), set by
            ``uacpy.data.fetch_environment(A, transect_to=B, ...)`` or
            ``Environment(..., transect=(A, B))``; components held as
            levels in dB (``vector.level_not_rotated``); such a vector with
            no range, neither an axis nor pinned (``vector.no_range``); a
            transect
            whose endpoints coincide (``transect.coincident_endpoints``) or
            are antipodal (``transect.antipodal_endpoints``).
        """
        return self._rotated('VectorField.to_north_east_down',
                             _NORTH_EAST_DOWN)

    def _require_known_axes(self, who: str) -> None:
        """Refuse a sensor-frame vector whose axes are not known
        (``vector.orientation_not_known``): nothing ties them to the
        propagation or to north, so it can be neither turned nor tilted."""
        if self._frame == 'sensor' and self._orientation is None:
            raise ConfigurationError(
                f"{who}: this vector is along a sensor's axes (x, y, z) "
                f"that its orientation does not tie to the propagation or "
                f"to north, so it cannot be turned or tilted.",
                remediation="Rotate the cylindrical vector the derivation "
                            "gave, or build this one with orientation= "
                            "(the bearing of the propagation from its x "
                            "axis, 'north_east_down' or (reference, yaw, "
                            "pitch, roll)).",
                code='vector.orientation_not_known', parameter='orientation')

    def _require_linear(self, who: str) -> None:
        """Refuse components held as levels in dB
        (``vector.level_not_rotated``)."""
        if self._first.unit == 'dB':
            raise ConfigurationError(
                f"{who}: the components are levels in dB, which carry no "
                f"sign, so no share of them lies along an axis.",
                remediation="Rotate the linear components, then take the "
                            "level of each with to_dB().",
                code='vector.level_not_rotated', parameter='parts')

    def _rotated(self, who: str, target: Union[str, float]) -> 'VectorField':
        """This vector on the axes ``target`` (``'north_east_down'`` or a
        bearing in degrees): the shared body of both rotations.

        Every orientation is an attitude ``(reference, yaw, pitch, roll)``
        (:func:`_attitude`): the reference axes are north, east, down, or
        the horizontal propagation of each cell, which sits at the compass
        bearing ``B(r)`` from north. A cylindrical vector is on the
        propagation axes, untilted. The components go to the reference of
        the source (``C``), to the reference of the target (a turn by
        ``B(r)``, needed only when the two differ) and to the axes of the
        target (``C`` transposed). A source and a target with no pitch and
        no roll make one turn about the vertical, by ``φ = α - α'``, α
        being the angle of the propagation from the x axis."""
        source = self._orientation
        self._require_known_axes(who)
        from_ref, *from_angles = (_attitude(source) if source is not None
                                  else (_PROPAGATION, 0.0, 0.0, 0.0))
        to_ref, *to_angles = _attitude(target)
        turns = from_ref != to_ref
        if turns and self.transect is None:
            raise ConfigurationError(
                f"{who}: the run this vector comes from recorded no "
                f"transect, so the bearing of the field's range axis is "
                f"unknown.",
                remediation="Run the model on an environment with a "
                            "transect (uacpy.data.fetch_environment(A, "
                            "transect_to=B, ...) or Environment(..., "
                            "transect=(A, B))), or rotate with "
                            "to_sensor_axes(bearing_deg) and your own "
                            "bearing.",
                code='vector.no_transect', parameter='transect')
        self._require_linear(who)
        first = self._first
        axes = list(first.coords)
        grid = None
        if turns:
            ranges = _position(first, 'range')
            if ranges is None:
                raise ConfigurationError(
                    f"{who}: the parts have no range, neither as an axis "
                    f"nor pinned, so the bearing of their cells is unknown "
                    f"(axes {list(first.coords)}).",
                    remediation="Give the parts the range they were taken "
                                "at: a 'range' axis, or a cell cut with "
                                "at(range=...).",
                    code='vector.no_range', parameter='coords')
            bearing = _transect_bearings_deg(*self.transect, ranges, who=who)
            depths = _position(first, 'depth')
            rows = 1 if depths is None else len(depths)
            grid = _on_axes(np.deg2rad(np.broadcast_to(
                bearing, (rows, len(bearing)))), axes)

        family = self._quantity
        parts = {} if self.pressure is None else {_PRESSURE: self.pressure}
        flat = not (from_angles[1] or from_angles[2]
                    or to_angles[1] or to_angles[2])
        if flat:
            # α of the propagation from the x axis: B(r) where the axes
            # are north, east, down and the reference is turned, minus the
            # yaw.
            def alpha(reference, angles):
                ahead = grid if turns and reference == _NORTH_EAST_DOWN \
                    else 0.0
                return ahead - np.deg2rad(angles[0])

            new = alpha(to_ref, to_angles)
            if self._frame == 'cylindrical':
                radial = self.radial
                x, y = (radial.data * np.cos(new), radial.data * np.sin(new))
            else:
                turn = alpha(from_ref, from_angles) - new
                cos, sin = np.cos(turn), np.sin(turn)
                x = self.x.data * cos + self.y.data * sin
                y = self.y.data * cos - self.x.data * sin
            z = None
        else:
            # Only a sensor-frame vector comes here: a cylindrical one holds
            # no orientation (the constructor refuses one) and neither target
            # has a pitch or a roll, so it always takes the flat turn above.
            x, y, z = self.x.data, self.y.data, self.z.data
            if any(from_angles):
                x, y, z = _rotate_components(
                    x, y, z, _attitude_matrix(*from_angles))
            if turns:
                sign = 1.0 if to_ref == _NORTH_EAST_DOWN else -1.0
                cos, sin = np.cos(grid), sign * np.sin(grid)
                x, y, z = _rotate_components(
                    x, y, z, [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
            if any(to_angles):
                x, y, z = _rotate_components(
                    x, y, z, _attitude_matrix(*to_angles).T)
        if self._frame == 'cylindrical':
            radial = self.radial
            parts['x'] = radial.replace(data=x, kind=_kind_of(family, 'x'))
            parts['y'] = radial.replace(data=y, kind=_kind_of(family, 'y'))
            parts['z'] = self.vertical.replace(kind=_kind_of(family, 'z'))
        else:
            parts['x'] = self.x.replace(data=x)
            parts['y'] = self.y.replace(data=y)
            parts['z'] = self.z if z is None else self.z.replace(data=z)
        return self._with_parts(parts, frame='sensor', orientation=target)

    def rotate_axes(self, *, yaw_deg: float = 0.0, pitch_deg: float = 0.0,
                    roll_deg: float = 0.0) -> 'VectorField':
        """The vector on axes tilted from the ones it is on: a sensor's
        attitude on top of its heading.

        The axes are x forward, y starboard, z down. The angles are
        relative to the axes the vector is on and applied in the order yaw,
        pitch, roll, each about an axis the previous one has already moved
        (the intrinsic z-y'-x'' sequence of an inertial measurement unit;
        Goldstein, Poole & Safko, Classical Mechanics, §4.4 p.173 and
        Appendix A p.622, xyz convention, Eqs. A.10 and A.11, give the
        order and the matrices; Goldstein's matrix ``A`` is the ``Cᵀ`` below,
        his yaw ``φ`` and roll ``ψ`` swapped against ``ψ`` and ``φ`` here).
        The directions follow from the right-hand rule on x forward, y
        starboard, z down, which Goldstein does not fix: yaw turns x toward
        y, pitch is positive nose up (x rises toward -z) and roll is
        positive with the starboard side down. Naval architecture's frame
        (x forward, y port, z up; Principles of Naval Architecture, Vol.
        III, Fig. 37, p.29) has the same roll, but pitch positive bow down
        and yaw positive bow to port, the negatives of these: it differs
        by a half turn about x, so for data in that frame negate pitch and
        yaw. With
        ``Rz(ψ) = [[cψ, -sψ, 0], [sψ, cψ, 0], [0, 0, 1]]``,
        ``Ry(θ) = [[cθ, 0, sθ], [0, 1, 0], [-sθ, 0, cθ]]`` and
        ``Rx(φ) = [[1, 0, 0], [0, cφ, -sφ], [0, sφ, cφ]]``, the matrix
        taking the new axes' components to the current ones is
        ``C = Rz(ψ) Ry(θ) Rx(φ)`` and the new components are
        ``C.T @ (x, y, z)``. A positive pitch and the :meth:`declination`,
        positive down (the depression angle of sonar texts, Jackson &
        Richardson, High-Frequency Seafloor Acoustics, App. G p.505), have
        opposite positive senses: the x axis of a sensor pitched +10° has
        a declination of -10° (its nose is up). A horizontal vector along
        the old x axis is ``(cos θ, sin θ·sin φ, sin θ·cos φ)`` in the new
        axes for pitch θ and roll φ, a declination of +θ at zero roll.

        The attitude is recorded in :attr:`orientation` as ``(reference,
        yaw, pitch, roll)``, the reference ``'north_east_down'`` for a
        vector on north, east, down axes and ``'propagation'`` for one
        on the axes of :meth:`to_sensor_axes` or of a cylindrical
        vector (x radial, y 0, z vertical). A vector whose orientation is
        already an attitude gets the composed one: ``C`` of the vector times
        ``C`` of the angles, read back as angles in [0, 360) for yaw (as a
        bearing), (-180, 180] for roll and [-90, 90] for pitch. At a pitch of ±90° yaw and roll turn
        about one axis, so the roll is recorded as 0 and the rest folded
        into the yaw: equivalent angles, not the ones given. An attitude
        with no pitch and no roll left is recorded as its shorthand where
        it has one: a yaw from the propagation as the bearing ``-yaw``
        (``to_sensor_axes``'s record), and north, east, down turned and
        turned back as ``'north_east_down'``.
        :meth:`to_north_east_down` and :meth:`to_sensor_axes` read the
        attitude back, so measured data given an attitude with
        ``VectorField(..., frame='sensor', orientation=('north_east_down',
        heading, pitch, roll))`` turns to north, east, down without a
        transect.

        Parameters
        ----------
        yaw_deg, pitch_deg, roll_deg : float
            The angles, in degrees. All 0 (default) leaves a sensor-frame
            vector as it is; a cylindrical one becomes the sensor-frame
            vector on its own axes, the bearing ``0.0``.

        Returns
        -------
        VectorField
            The ``frame='sensor'`` vector on the tilted axes, each
            component of the kind of the same quantity for its axis.

        Raises
        ------
        ConfigurationError
            An angle that is not one finite real number
            (``value.not_a_number``, ``value.not_finite``); a sensor-frame
            vector whose ``orientation`` is ``None``
            (``vector.orientation_not_known``); components held as levels
            in dB (``vector.level_not_rotated``).
        """
        who = 'VectorField.rotate_axes'
        angles = []
        for name, value in (('yaw_deg', yaw_deg), ('pitch_deg', pitch_deg),
                            ('roll_deg', roll_deg)):
            angle = require_real_scalar(value, f"{who}: {name}", hint='deg',
                                        parameter=name)
            if not np.isfinite(angle):
                raise ConfigurationError(
                    f"{who}: {name}={value!r} is not finite; it is one "
                    f"angle in degrees.",
                    remediation="Pass the angle, in degrees, the sensor's "
                                "axes are turned by.",
                    code='value.not_finite', parameter=name)
            angles.append(angle)
        source = self._orientation
        self._require_known_axes(who)
        self._require_linear(who)
        if self._frame == 'sensor' and not any(angles):
            return self._with_parts(dict(self._parts))
        reference, *current = (_attitude(source) if source is not None
                               else (_PROPAGATION, 0.0, 0.0, 0.0))
        record = (reference, *_composed_attitude(current, angles))
        if self._frame == 'cylindrical':
            x, y, z = (self.radial.data, np.zeros_like(self.radial.data),
                       self.vertical.data)
        else:
            x, y, z = self.x.data, self.y.data, self.z.data
        x, y, z = _rotate_components(x, y, z, _attitude_matrix(*angles).T)
        family = self._quantity
        parts = {} if self.pressure is None else {_PRESSURE: self.pressure}
        carrier = self.radial if self._frame == 'cylindrical' else self.x
        parts['x'] = carrier.replace(data=x, kind=_kind_of(family, 'x'))
        parts['y'] = carrier.replace(data=y, kind=_kind_of(family, 'y'))
        parts['z'] = carrier.replace(data=z, kind=_kind_of(family, 'z'))
        return self._with_parts(parts, frame='sensor', orientation=record)

    # ── time series, every part on one record ──────────────────────────────

    def _traces(self, cells: Mapping[str, Field], call: str, *,
                source_waveform, sample_rate, t_start, window,
                selected=None) -> 'VectorField':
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
        ``VectorField.<call>``, the call the user made. ``selected`` is the
        selection of positions that made ``cells`` (:meth:`_with_parts`)."""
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
        return self._with_parts(traces, selected=selected)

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
            sample_rate=sample_rate, t_start=t_start, window=window,
            selected=('at', labels))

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
        if self._quantity == 'rho_c_velocity':
            self._require_velocity(who, f'the {family.replace("_", " ")}')
        time_domain = self._product_domain(who, family)
        if time_domain and family == 'reactive_intensity':
            first = self._first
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
                data=values, kind=_kind_of(family, name), unit=_INTENSITY_UNIT,
                phase_reference=None, removed_delay=None)
        if average == 'band':
            parts = _band_mean(parts, family)
        elif average == 'time':
            parts = _time_mean(parts)
        return self._with_parts(parts, average=average)

    def _product_domain(self, who: str, family: str) -> bool:
        """Whether this vector's ``family`` (a key of :data:`_PRODUCTS`:
        an intensity, the energy density, the specific impedance) is taken
        of traces (``True``: a ``time`` axis, or a time pinned) or of
        complex amplitudes (``False``), refusing the vectors none of them is
        formed of: one with no pressure part (``vector.no_pressure``), parts
        with no phase, levels in dB or real values off a time axis, and
        complex values over time, under the codes :func:`_product_refusal`
        gives the product. The one set of preconditions every product of
        the pressure and the velocity shares; each adds its own (a reactive
        intensity takes no traces, a specific impedance no instant of
        them)."""
        product = _PRODUCTS[family]
        if self.pressure is None:
            held = ("is an intensity already, and holds no pressure part"
                    if self._quantity != 'velocity' else
                    "holds no pressure part")
            raise ConfigurationError(
                f"{who}: this vector {held}; {product.noun} is formed of "
                f"the pressure and the particle velocity.",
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
            raise _product_refusal(
                family, False,
                f"{who}: the parts hold {held}, with no phase; "
                f"{product.formed}.",
                "Take it of the complex vector Field.particle_velocity(env) "
                "returns, before any to_dB(), or of its real traces "
                "(synthesize_time_series).")
        if time_domain and first.is_complex:
            raise _product_refusal(
                family, True,
                f"{who}: the parts are complex values over time; "
                f"{product.not_of_complex_traces}.",
                "Take it of the real traces synthesize_time_series gives "
                "(.real of an analytic signal), or of the complex amplitudes "
                "of a frequency-domain vector.")
        return time_domain

    # ── length and direction ───────────────────────────────────────────────

    def _derived(self, data, kind: str) -> Field:
        """A Field of ``data`` on this vector's axes, of ``kind`` in its
        linear unit (the first the registry lists), built from the frame's
        first component as :meth:`_intensity` builds each of its own: the
        axes, pinned values, band and identity are kept, and the phase and
        the removed delay, which a length or an angle has none of, are
        not."""
        first = self._parts[_FRAME_PARTS[self._frame][0]]
        return first.replace(data=data, kind=kind,
                             unit=next(iter(_quantities.quantity(kind).units)),
                             phase_reference=None, removed_delay=None)

    def _components_for_direction(self, who: str) -> List[np.ndarray]:
        """The data of the frame's components, refused where a direction is
        not defined: levels in dB (``vector.level_no_direction``) and
        complex amplitudes (``vector.complex_direction``)."""
        first = self._parts[_FRAME_PARTS[self._frame][0]]
        if first.unit == 'dB':
            raise ConfigurationError(
                f"{who}: the parts are levels in dB, which carry no sign; a "
                f"direction is read off the signed components.",
                remediation="Take it of the linear vector, before to_dB().",
                code='vector.level_no_direction', parameter='parts')
        if first.is_complex:
            raise ConfigurationError(
                f"{who}: the parts are complex amplitudes; over a cycle a "
                f"complex vector traces an ellipse and points no one way.",
                remediation="Take the direction of its intensity "
                            "(intensity() or reactive_intensity(), real per "
                            "bin) or of its traces (synthesize_time_series).",
                code='vector.complex_direction', parameter='parts')
        return [self._parts[name].data for name in _FRAME_PARTS[self._frame]]

    def norm(self) -> Field:
        """The length of the vector, ``√(Σ|cₖ|²)`` of its components, as a
        Field of kind ``'<quantity>_magnitude'`` (``velocity_magnitude``,
        ``intensity_magnitude``, ...) in the components' unit (m/s or W/m²),
        on this vector's axes.

        It takes the vector it is given, so ``intensity(average='band')
        .norm()`` is the length of the band's mean flow, which is not the
        mean of the lengths: average first, then take the length. The
        active and the reactive intensity are two vectors with a length
        each, not the length of their sum (Fahy, *Sound Intensity*, §4.6.1,
        Eq. 4.35, p.62-63). Of a complex velocity it is ``√2`` times the RMS
        particle speed, not, in general, its largest speed (equal only when the
        motion is linear): the tip of the vector traces an ellipse over a
        cycle. On traces it is the instantaneous length.
        The frame does not change it: a cylindrical vector and its
        :meth:`to_sensor_axes` have one length.

        Returns
        -------
        Field
            Real, with the vector's axes, pinned values and identity; no
            phase reference and no removed delay.

        Raises
        ------
        ConfigurationError
            Parts in dB (``vector.level_no_magnitude``): a length is a sum
            of squares of the linear components; the level of the length is
            ``norm().to_dB()``.
        """
        who = 'VectorField.norm'
        first = self._parts[_FRAME_PARTS[self._frame][0]]
        if first.unit == 'dB':
            raise ConfigurationError(
                f"{who}: the parts are levels in dB, which carry no sign; a "
                f"length is a sum of squares of the linear components.",
                remediation="Take it before to_dB(); the level of the "
                            "length is norm().to_dB().",
                code='vector.level_no_magnitude', parameter='parts')
        data = _vector_magnitude(*(self._parts[name].data
                                   for name in _FRAME_PARTS[self._frame]))
        return self._derived(data, _kind_of(self._quantity))

    def declination(self) -> Field:
        """The declination of the vector in degrees: its angle from the
        horizontal, positive down, in [−90, 90], as a Field of kind
        ``'declination'`` and unit ``'deg'``, whatever the vector's
        quantity (ρc·v has the declination of its velocity: ρc is a
        positive scalar).

        It is ``arctan2(vertical, |horizontal|)``: the horizontal part is
        the radial component of a cylindrical vector, of which only the
        modulus counts (a return flow, ``I_r < 0``, still has a declination
        from ``|I_r|``), or the length of ``(x, y)`` of a sensor-frame one.
        The vertical component is positive down, so a vector that points up
        has a negative declination. The source of an active flow lies at
        ``−declination`` (and at ``azimuth + 180°`` mod 360°; Zotter &
        Frank, *Ambisonics*, §A.6.2, p.210). A zero vector (every component
        exactly 0) has no direction: NaN, as for NaN in a component.

        A complex vector traces an ellipse over a cycle and has no one
        direction; take that of its intensity, which is real. The
        declination is the same in the cylindrical and the sensor frame.

        Returns
        -------
        Field
            Real, in degrees, with the vector's axes and identity; no phase
            reference and no removed delay.

        Raises
        ------
        ConfigurationError
            Parts in dB (``vector.level_no_direction``), which carry no
            sign; complex parts (``vector.complex_direction``).
        """
        who = 'VectorField.declination'
        parts = self._components_for_direction(who)
        if self._frame == 'cylindrical':
            angle = _declination_deg(*parts)
        else:
            angle = _declination_deg(_vector_magnitude(*parts[:2]), parts[2])
        return self._derived(angle, 'declination')

    def azimuth(self) -> Field:
        """The azimuth of the vector in degrees: its horizontal direction
        from the sensor's x axis toward its y axis, in (−180, 180], as a
        Field of kind ``'azimuth'`` and unit ``'deg'``, whatever the
        vector's quantity (ρc·v has the azimuth of its velocity). On north,
        east, down axes (``orientation='north_east_down'``) it is the
        compass bearing from north toward east, kind ``'bearing'``, in
        [0, 360) as every bearing uacpy stores is.

        It is ``arctan2(y, x)``, so a vector along −x is +180°, never
        −180° (a bearing of 180° on north, east, down axes). The source of an active flow lies at ``azimuth + 180°`` mod
        360°, a bearing in [0, 360) (Zotter & Frank, *Ambisonics*, §A.6.2,
        p.210). A vector with no horizontal part (``x`` and ``y`` exactly 0)
        has no direction: NaN, as for NaN in either. A complex vector traces
        an ellipse and has no one direction; take that of its intensity
        (Fahy, *Sound Intensity*, §4.6.1, p.64).

        Only a sensor-frame vector has an azimuth: a cylindrical vector has
        no horizontal direction but away from the source or toward it.

        Returns
        -------
        Field
            Real, in degrees, with the vector's axes and identity; no phase
            reference and no removed delay.

        Raises
        ------
        ConfigurationError
            A cylindrical vector (``vector.not_sensor_frame``); then those
            of :meth:`declination`: parts in dB
            (``vector.level_no_direction``) and complex parts
            (``vector.complex_direction``).
        """
        who = 'VectorField.azimuth'
        if self._frame != 'sensor':
            raise ConfigurationError(
                f"{who}: this vector is along the cylindrical frame (radial, "
                f"vertical), which has no horizontal axis but the one that "
                f"points away from the source.",
                remediation="Rotate it with to_sensor_axes(bearing_deg) "
                            "or to_north_east_down() first; in the "
                            "cylindrical frame the sign of the radial "
                            "component says whether the flow goes away "
                            "from (+) or toward (-) the source.",
                code='vector.not_sensor_frame', parameter='frame')
        x, y, _ = self._components_for_direction(who)
        angle = _azimuth_deg(x, y)
        if _is_north_east_down(self._orientation):
            # From north toward east: a compass bearing, stored as every
            # bearing is.
            return self._derived(_fold_heading(angle), 'bearing')
        return self._derived(angle, 'azimuth')

    # ── energy density, from the pressure and the velocity ────────────────

    def energy_density(self, *, part: str = 'total',
                       average: Optional[str] = None) -> Field:
        """The acoustic energy density (J/m³) of this velocity beside its
        pressure: potential ``|p|²/(4ρc²)`` plus kinetic ``ρ·Σ|vₖ|²/4`` of
        complex amplitudes, the mean over a cycle (peak phasors; Fahy,
        *Sound Intensity*, §4.6.2, Eq. 4.48, p.67); ``p²/(2ρc²)`` and
        ``ρ·Σvₖ²/2`` of real traces, instantaneous (Zotter & Frank,
        *Ambisonics*, §A.6.2, p.210; Kim, *Sound Propagation*, Eq. 5.1,
        p.292).

        ``ρ`` and ``c`` are those the vector records for each cell
        (:meth:`Field.particle_velocity` records the water's density and
        the profile's sound speed at the cell's depth and range in the
        water, and each seabed layer's own below the seafloor; a cell in no
        medium, above the sea surface or in a vacuum or rigid basement,
        holds no field: NaN). A vector selected from another carries the
        record of the cells it holds, so no environment is passed and none
        can differ from the one the field was computed in. The formulas
        are a fluid's: in an elastic cell they leave out the shear energy
        and the result there is not the total (the cell is not refused). A
        plane wave splits its energy equally between the two parts, and the
        length of its intensity over its energy density is ``c``:
        ``I.norm().data / energy_density().data`` is the speed of energy
        transport, at most ``c`` (Fahy, *Sound Intensity*, §4.6.2, p.69).
        The level of an energy density, ``to_dB()``, is re 1 pJ/m³.

        Parameters
        ----------
        part : {'total', 'potential', 'kinetic'}, keyword-only
            The share to return: the sum (default), ``|p|²/(4ρc²)``, or
            ``ρ·Σ|vₖ|²/4``.
        average : {None, 'band', 'time'}, keyword-only
            As :meth:`intensity`: ``None`` (default) per sample; ``'band'``
            the mean over the ``frequency`` axis, every bin weighing the
            same, a bin where a normal-mode model found no mode taken as
            zero and named in one warning; ``'time'`` the mean over the
            ``time`` axis of traces. The mean is of the energy per sample,
            as the mean of an intensity is of its samples.

        Returns
        -------
        Field
            Kind ``'energy_density'``, ``'potential_energy_density'`` or
            ``'kinetic_energy_density'``, unit ``'J/m³'``, real, on this
            vector's axes less the one averaged; no phase reference and no
            removed delay.

        Raises
        ------
        ConfigurationError
            An unknown ``part`` or ``average`` (``choice.unknown``); a
            vector that is not a velocity (``vector.not_a_velocity``: ρc·v
            holds the medium's factor already); a vector with no pressure
            part, an
            intensity among them (``vector.no_pressure``); a vector that
            records no medium (``vector.no_medium``: derive it with
            ``Field.particle_velocity(env)`` or build it with ``density=``
            and ``sound_speed=``); parts in dB, or real values off a time
            axis (``energy.no_phase``); complex values on a time axis
            (``energy.complex_trace``); an ``average`` whose axis the parts
            lack (``energy.average_mismatch``).
        """
        who = 'VectorField.energy_density'
        part = canonical_choice(part, ('total', 'potential', 'kinetic'),
                                who, 'part')
        average = _checked_average(average, who)
        if self._quantity == 'rho_c_velocity':
            self._require_velocity(who, 'the energy density')
        time_domain = self._product_domain(who, 'energy_density')
        if (average is not None
                and _AVERAGE_AXES[average] not in self._first.coords):
            raise _average_mismatch(self, 'energy_density', average,
                                    time_domain, who)
        self._require_medium(who)
        function = (_instantaneous_energy_density if time_domain
                    else _mean_energy_density)
        potential, kinetic = function(
            self.pressure.data,
            [self._parts[name].data for name in _FRAME_PARTS[self._frame]],
            density=self._over_axes(self._density),
            sound_speed=self._over_axes(self._sound_speed))
        kind, values = {
            'total': ('energy_density', potential + kinetic),
            'potential': ('potential_energy_density', potential),
            'kinetic': ('kinetic_energy_density', kinetic)}[part]
        component = self._parts[_FRAME_PARTS[self._frame][0]]
        field = component.replace(data=values, kind=kind, unit=_ENERGY_UNIT,
                                  phase_reference=None, removed_delay=None)
        if average == 'band':
            return _band_mean({'energy': field}, 'energy_density')['energy']
        if average == 'time':
            return _time_mean({'energy': field})['energy']
        return field

    # ── the medium at the sensor, and what it turns the velocity into ─────

    def _over_axes(self, values: np.ndarray) -> np.ndarray:
        """``values``, one per position cell (the shape of the record),
        shaped to broadcast against the parts: size 1 on every axis that is
        no position."""
        return values.reshape([size if name in _POSITIONS else 1
                               for name, size in zip(
                                   self._first.coords,
                                   self._first.shape)])

    def _require_medium(self, who: str) -> None:
        """Refuse a vector that records no medium (``vector.no_medium``)."""
        if self._density is None:
            raise ConfigurationError(
                f"{who}: this vector records no medium; ρ and c at its "
                f"sensor are what turn the velocity into pressure units "
                f"and into an energy density.",
                remediation="Derive it with Field.particle_velocity(env), "
                            "which records the medium of every cell, or "
                            "build it with VectorField(..., density=<g/cm³>"
                            ", sound_speed=<m/s>).",
                code='vector.no_medium', parameter='density')

    def _require_velocity(self, who: str, what: str) -> None:
        """Refuse a vector that is not a particle velocity: ``what`` is
        formed of one."""
        if self._quantity != 'velocity':
            already = (', and ρc is already in it'
                       if self._quantity == 'rho_c_velocity' else '')
            raise ConfigurationError(
                f"{who}: this vector is {_quantity_words(self._quantity)}; "
                f"{what} is formed of a particle velocity in m/s{already}.",
                remediation="Take it of the velocity: Field.particle_"
                            "velocity(env) returns it, with its pressure.",
                code='vector.not_a_velocity', parameter='quantity')

    def _impedance_data(self) -> np.ndarray:
        """ρc of the record in Pa·s/m, one per position cell: ``1000·ρ``
        (g/cm³ to kg/m³) times ``c``."""
        return 1000.0 * self._density * self._sound_speed

    def characteristic_impedance(self) -> Field:
        """The characteristic impedance ``ρc`` (Pa·s/m) of the medium at
        every cell, from the recorded density and sound speed, as a Field
        of kind ``'characteristic_impedance'`` over the position axes
        (``depth`` and ``range``, those the parts have as axes).

        It is a property of the medium and no approximation: ``1000·ρ[g/cm³]
        ·c``. It is the field's own ``p/v`` only for a plane progressive
        wave along that component (Cochran, *Introduction to Sonar
        Transducer Design*, §1.3.4, Eq. 1.3-12, p.28); for the field's own
        ratio see :meth:`specific_impedance`.

        Returns
        -------
        Field
            Real, in Pa·s/m, on the vector's position axes; a cell in no
            medium is NaN. No phase reference, removed delay or band.

        Raises
        ------
        ConfigurationError
            A vector that records no medium (``vector.no_medium``).
        """
        who = 'VectorField.characteristic_impedance'
        self._require_medium(who)
        first = self._first
        return first.replace(
            data=self._impedance_data(),
            coords={name: values for name, values in first.coords.items()
                    if name in _POSITIONS},
            pinned={name: value for name, value in first.pinned.items()
                    if name in _POSITIONS},
            kind='characteristic_impedance', unit='Pa·s/m', coherent=None,
            phase_reference=None, removed_delay=None, band=None)

    def in_pressure_units(self) -> 'VectorField':
        """The velocity in pressure units: ``ρc·v`` of every component, in
        Pa, with ρ and c the vector records for each cell, so it compares
        with the hydrophone's pressure anywhere in the field (Jensen et
        al., *Computational Ocean Acoustics*, §10.8, Eq. 10.65, p.770,
        writes the ρc pre-weights that give the velocity the units of
        pressure). For a plane progressive wave ``ρc·v`` along its
        propagation equals the pressure; the check that holds on any axes
        is ``abs(vf.pressure.data) / vf.in_pressure_units().norm().data``,
        ``√(e_p/e_k)``, equal to 1 for one plane wave in any direction
        (Fahy, *Sound Intensity*, §4.4, p.55: ``e_k = e_p`` in a
        progressive plane wave). It is necessary, not sufficient: in a
        spherical wave's near field it is below 1,
        ``kr/√(1 + (kr)²)``.

        Each component is a Field of kind ``'rho_c_velocity_<part>'``
        (``rho_c_velocity_radial``, ..., ``rho_c_velocity_z``), unit
        ``'Pa'``; the pressure part, the frame, the orientation, the
        average and the medium are carried, so the rotations
        (:meth:`to_sensor_axes`, :meth:`to_north_east_down`,
        :meth:`rotate_axes`), :meth:`norm`, :meth:`declination`,
        :meth:`azimuth`, :meth:`at` and the plots work on it, and scaling
        before or after a rotation gives the same numbers (ρc is a
        scalar), as do the angles, which are the velocity's (ρc is
        positive). It works on complex spectra and real traces alike.

        Returns
        -------
        VectorField
            ``quantity='rho_c_velocity'``.

        Raises
        ------
        ConfigurationError
            A vector that is not a velocity (``vector.not_a_velocity``: an
            intensity, or a velocity already in pressure units); no
            medium recorded (``vector.no_medium``); components in dB
            (``vector.level_not_scaled``).
        """
        who = 'VectorField.in_pressure_units'
        self._require_velocity(who, 'ρc·v')
        self._require_medium(who)
        first = self._first
        if first.unit == 'dB':
            raise ConfigurationError(
                f"{who}: the components are levels in dB, which carry no "
                f"sign or phase to scale by ρc.",
                remediation="Call vf.in_pressure_units() on the linear "
                            "velocity, before any part's to_dB(); ρc·v "
                            "has no level, so keep it linear.",
                code='vector.level_not_scaled', parameter='parts')
        factor = self._over_axes(self._impedance_data())
        parts = {name: (part if name == _PRESSURE else part.replace(
                     data=factor * part.data,
                     kind=_kind_of('rho_c_velocity', name), unit='Pa'))
                 for name, part in self._parts.items()}
        return self._with_parts(parts)

    def specific_impedance(self) -> Dict[str, Field]:
        """The field's own ratio ``p / v_part`` of the pressure to each
        component, cell by cell, complex, in Pa·s/m: the specific impedance
        along the radial and the vertical direction (Fahy, *Sound
        Intensity*, §3.7.3, p.39, defines the impedance of a single
        direction), one Field per component,
        ``{'radial': Field, 'vertical': Field}``. A ratio per component is
        not a vector, so it is returned as the ratios, not as a
        :class:`VectorField`: each is a Field of kind
        ``specific_impedance_radial`` or ``specific_impedance_vertical``,
        on the velocity's axes, which selects, saves and draws as any
        Field does.

        The vector is complex spectra, or real traces over ``time``: the
        ratio of the traces is taken of their spectra, ``numpy.fft.rfft`` of
        the pressure and of each component along ``time``, per bin
        ``k/(N·dt)`` of the record, the 0 Hz bin dropped, on a ``frequency``
        axis in place of ``time`` (every other axis kept). The source
        waveform, ``dt`` and the record's start are common to the parts and
        cancel, so gating one arrival, ``traces.window(time=(t0, t1))
        .specific_impedance()``, gives that arrival's own impedance per
        frequency, and ``.window(frequency=(f0, f1))`` keeps the band the
        pulse carries. A gate holding several arrivals gives the ratio of
        their sum, not any one's.

        The plot of a ratio is ``|p/v|`` in Pa·s/m on a log colour scale,
        and ``plot(value='phase')`` draws ``arg(p/v)`` in rad, with no
        check of the grid against the carrier, which cancels in the ratio.
        The phase says how the energy moves: 0 is resistive (``p`` and ``v`` in phase, energy
        carried), ±π/2 is reactive (a near field or standing waves). In
        uacpy's ``exp(+iωt)`` convention an outgoing spherical wave has
        ``arg(p/v_R) = π/2 − atan(kr)``, positive and tending to 0 in the
        far field (Jacobsen & Juhl, *Fundamentals of General Linear
        Acoustics*, §3.3, Eq. 3.40; Garrett, *Understanding Acoustics*,
        §12.2.1, Eq. 12.13).

        It equals :meth:`characteristic_impedance` only for a plane
        progressive wave along that component (Cochran, *Introduction to
        Sonar Transducer Design*, §1.3.4, Eq. 1.3-12, p.28). A spherical
        wave gives ``ρc·jkr/(1 + jkr)`` radially (Garrett, *Understanding
        Acoustics*, §12.2.1, Eq. 12.13, p.581). In a waveguide it is complex
        and varies from cell to cell: for one mode ``p/v_r`` tends to
        ``ρ·ω/k_rn`` (ρ at the receiver and ``k_rn`` the mode's horizontal
        wavenumber), which differs from ρc: above ``c(z)`` near the channel
        axis, below it in the mode's evanescent depths, and exactly so for a
        duct mode (Fahy, §3.7.3, p.41); for the ocean this is derived from
        the mode functions of Jensen et al., *Computational Ocean
        Acoustics*, Eqs. 5.13-5.14, p.359, with Euler's equation. With
        several modes it follows their interference along range. Where a
        component is exactly 0 the ratio is inf or NaN, with no NumPy
        warning.

        Only a cylindrical vector is accepted, traces included. On the axes
        of a sensor the ratio would depend on the turn of the axes: along an
        axis at θ to a plane wave it is ``ρc/cos θ`` (not ρc; singular
        across the wave, negative past 90°), so the ratios would describe
        the sensor's orientation, not the field. Turn a recording's x to the
        direction of the source first (:meth:`rotate_axes`), then take the
        ratios of the ``rfft`` of its traces. The check that holds on any
        axes is ``abs(vf.pressure.data) / vf.in_pressure_units().norm().data``
        (:meth:`in_pressure_units`), 1 for one plane wave in any direction.

        Returns
        -------
        dict of str to Field
            ``{'radial': ..., 'vertical': ...}``: Fields of kind
            ``specific_impedance_radial`` and ``specific_impedance_vertical``
            in Pa·s/m (for traces, on the ``frequency`` axis).

        Raises
        ------
        ConfigurationError
            A vector that is not a velocity (``vector.not_a_velocity``); a
            vector with no pressure part (``vector.no_pressure``); a
            sensor-frame vector (``vector.not_cylindrical``); components
            that are levels in dB, real with no ``time`` axis, at one
            instant or traces on fewer than two samples or a non-uniform
            time axis (``vector.not_a_spectrum``).
        """
        who = 'VectorField.specific_impedance'
        self._require_velocity(who, 'the ratio p/v')
        traces = self._product_domain(who, 'specific_impedance')
        if self._frame != 'cylindrical':
            raise ConfigurationError(
                f"{who}: this vector is on a sensor's axes (x, y, z), where "
                f"the ratio p/v along an axis at θ to a plane wave is "
                f"ρc/cos θ, not ρc (singular across the wave, negative past "
                f"90°): the ratios would describe the turn of the axes, not "
                f"the field.",
                remediation="Take it before the rotation: "
                            "vf.specific_impedance() of the cylindrical "
                            "vector. A check that holds on any axes is "
                            "abs(vf.pressure.data) / vf.in_pressure_units()"
                            ".norm().data, 1 for one plane wave.",
                code='vector.not_cylindrical', parameter='frame')
        first = self._first
        if traces and 'time' not in first.coords:
            # The ratio of traces is that of their spectra, which one
            # instant of them has none of.
            raise ConfigurationError(
                f"{who}: the parts are values at one instant (time pinned "
                f"at {first.pinned['time']:g} s); the ratio p/v of traces "
                f"is that of their spectra over time.",
                remediation="Take it of the traces before cutting them at "
                            "one instant, or of the complex vector "
                            "Field.particle_velocity(env) returns.",
                code='vector.not_a_spectrum', parameter='parts')
        if traces:
            # Each part's spectrum on a frequency axis; the ratio of two
            # is that of the field at each bin.
            coords, spectra = _trace_spectra(self._parts, who)

            def on_bins(name, data, **changes):
                part = self._parts[name]
                return part.replace(
                    data=data, coords=coords, coherent=None,
                    reduction_speed=None, band=None, **changes,
                    **_narrowed_identity({}, ['frequency'], coords=coords,
                                         pinned=part.pinned))
            ratios = _impedance_ratios(
                spectra[_PRESSURE],
                {name: spectra[name] for name in _FRAME_PARTS[self._frame]})
        else:
            ratios = _impedance_ratios(
                self.pressure.data,
                {name: self._parts[name].data
                 for name in _FRAME_PARTS[self._frame]})
        impedances: Dict[str, Field] = {}
        for name, ratio in ratios.items():
            kind = _kind_of('specific_impedance', name)
            impedances[name] = (on_bins(name, ratio, kind=kind,
                                        unit='Pa·s/m') if traces else
                                self._parts[name].replace(
                                    data=ratio, kind=kind, unit='Pa·s/m'))
        return impedances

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
        Dataset's attributes are the ``frame``; the :attr:`average` of an
        averaged intensity; the :attr:`orientation` of a rotated vector, as
        ``orientation`` for ``'north_east_down'`` and a bearing, and as
        ``attitude_reference``, ``attitude_yaw_pitch_roll_deg`` and
        ``attitude_convention`` for a tilt; ``axes``, in words, for a sensor
        frame that is not north, east, down; and the identity the parts
        share (each left out when it does not apply). A recorded medium is
        written as the ``density`` and ``sound_speed`` coordinates over the
        position axes. :meth:`from_xarray` reads it back."""
        xarray = require_extra('xarray', 'VectorField.to_xarray')
        averaged = ({} if self._average is None
                    else {'average': self._average})
        oriented = _orientation_record(self._orientation)
        arrays = {name: part.to_xarray().rename(name)
                  for name, part in self._parts.items()}
        if _is_north_east_down(self._orientation):
            for name in _NORTH_EAST_DOWN_WORDS:
                part = self._parts[name]
                array = arrays[name]
                if array.attrs.get('long_name') == Field._own_long_name(
                        part.kind, part.unit):
                    array.attrs['long_name'] = _north_east_down_long_name(
                        part.kind, part.unit)
        return xarray.Dataset(
            arrays, coords=self._medium_coords(),
            attrs={'frame': self._frame, **averaged, **oriented,
                   **self._axes_words(), **self._identity_attrs()})

    def _medium_coords(self) -> Dict[str, tuple]:
        """The medium as the two non-dimension coordinates a file holds it
        in, ``density`` and ``sound_speed`` over the position axes, each
        with its ``units`` and a ``long_name`` that says what it is to a
        reader without uacpy; empty when no medium is recorded."""
        if self._density is None:
            return {}
        dims = tuple(name for name in self._first.coords
                     if name in _POSITIONS)
        return {name: (dims, values, {'units': unit, 'long_name': words})
                for name, values, unit, words in (
                    ('density', self._density, 'g/cm3',
                     'density of the medium at the sensor'),
                    ('sound_speed', self._sound_speed, 'm/s',
                     'sound speed of the medium at the sensor'))}

    def _axes_words(self) -> Dict[str, str]:
        """The attribute ``axes``, saying in words what x, y and z are of a
        sensor-frame vector that is not on north, east, down (whose
        components are named by their direction instead)."""
        orientation = self._orientation
        if self._frame != 'sensor' or _is_north_east_down(orientation):
            return {}
        if orientation is None:
            words = 'x, y, z down of the sensor; orientation unknown'
        elif isinstance(orientation, tuple):
            words = ('x forward, y starboard, z down of a sensor at the '
                     f'recorded attitude ({_ATTITUDE_REFERENCE}, '
                     f'{_ATTITUDE_ANGLES})')
        else:
            words = ('x forward, y to its right, z down; the horizontal '
                     f'propagation is at {_degrees(orientation)}° from x '
                     'toward y')
        return {'axes': words}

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
            ``intensity.average_mismatch``); an ``orientation`` attribute it
            refuses (``vector.orientation_not_sensor``,
            ``vector.orientation_malformed``).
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
        orientation = _read_orientation(obj.attrs)
        # The state the constructor records, whatever spelling the file
        # holds (attitude keys of no angle are north, east, down); one it
        # refuses is refused there, after the parts are read.
        try:
            recorded = _checked_orientation(orientation, 'sensor', who)
        except ConfigurationError:
            recorded = None
        ned = _is_north_east_down(recorded)

        def part(name):
            array = obj[name]
            if ned and array.attrs.get('long_name') == (
                    _north_east_down_long_name(array.attrs.get('kind'),
                                               array.attrs.get('units'))):
                array = array.copy(deep=False)
                array.attrs = {key: value for key, value in
                               array.attrs.items() if key != 'long_name'}
            array = array.drop_vars(
                [name for name in ('density', 'sound_speed')
                 if name in array.coords])
            return Field.from_xarray(array)

        medium = {name: obj.coords[name].values
                  for name in ('density', 'sound_speed') if name in obj.coords}
        return cls({str(name): part(name) for name in obj.data_vars},
                   frame=str(obj.attrs['frame']),
                   average=obj.attrs.get('average'),
                   orientation=orientation, **medium)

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
        :attr:`average`, ``None`` for values per sample), ``orientation``
        (the :attr:`orientation`, left out when ``None``), ``parts`` (each
        part its own :meth:`Field.to_dict` under ``'__class__'``, its public
        class path) and the identity block every result writes.
        ``np.savez(path, **vf.to_dict())`` stores it and :meth:`from_dict` of
        ``dict(np.load(path, allow_pickle=True))`` reads it back; that load
        unpickles, so use it only on files you wrote (:meth:`Result.save` /
        :func:`uacpy.load` read and write without a pickle).

        Returns
        -------
        dict
            ``'frame'``, ``'average'``, ``'orientation'`` (a rotated vector's
            only), ``'parts'`` and the identity keys.
        """
        return {
            'frame': self._frame,
            'average': self._average,
            **_orientation_record(self._orientation),
            **({} if self._density is None else
               {'density': self._density.copy(),
                'sound_speed': self._sound_speed.copy()}),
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
            or ``orientation`` the constructor refuses
            (``choice.unknown``, ``intensity.average_mismatch``,
            ``vector.orientation_not_sensor``,
            ``vector.orientation_malformed``).
        """
        d = cls._unwrap_saved(dict(d), required=('frame', 'average',
                                                 'parts'))
        parts = {}
        for name, saved in dict(d['parts']).items():
            saved = dict(saved)
            klass = _resolve_class(saved.pop('__class__'), Field)
            parts[str(name)] = klass.from_dict(saved)
        medium = {name: d[name] for name in ('density', 'sound_speed')
                  if name in d}
        out = cls(parts, frame=str(d['frame']), average=d['average'],
                  orientation=_read_orientation(d), **medium)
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
        axes = ''
        if isinstance(self._orientation, tuple):
            reference, *angles = self._orientation
            ahead = ('north, east, down' if reference == _NORTH_EAST_DOWN
                     else 'the propagation')
            axes = (" (" + ", ".join(
                f"{name} {_degrees(angle)}°"
                for name, angle in zip(('yaw', 'pitch', 'roll'), angles))
                + f" from {ahead})")
        elif _is_north_east_down(self._orientation):
            axes = ' (north, east, down)'
        elif self._orientation is not None:
            axes = f' (propagation at {_degrees(self._orientation)}° from x)'
        words = ('ρc·v' if self._quantity == 'rho_c_velocity'
                 else self._quantity.replace('_', ' '))
        held.append(f"{words} {'/'.join(components)} "
                    f"{self._parts[components[0]].unit}{axes}")
        bits = [self.model or None, ' + '.join(held),
                *self._first._repr_bits()[1:]]
        if self._average is not None:
            bits.append(f"{self._average} average")
        if self._density is not None:
            rho_c = self._impedance_data()
            rho_c = rho_c[np.isfinite(rho_c)]
            low, high = ((rho_c.min(), rho_c.max()) if rho_c.size
                         else (np.nan, np.nan))
            # One value when both ends print alike: a medium that is uniform
            # to rounding would otherwise read ``1.53e+06–1.53e+06``.
            ends = (f'{low:.3g}', f'{high:.3g}')
            one = ends[0] == ends[1] or np.isnan(low)
            bits.append(f"ρc {ends[0]}{'' if one else '–' + ends[1]}"
                        " Pa·s/m")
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
            return ('_plot_intensity' if self._quantity
                    in _quantities._INTENSITY_FAMILIES else self._plotter)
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
