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
    """The components of a vector quantity, one :class:`~uacpy.Field` each on one grid, with the pressure beside a velocity.

    A particle velocity, an active or reactive intensity, or a velocity in
    pressure units. Every Field selection runs on each part; ``plot()`` draws a
    velocity section as arrows, an intensity section as its map, a few cells'
    traces as a vector sensor's, anything else as one level map per part.

    Parameters
    ----------
    parts : mapping of str to Field
        The parts by name: ``'radial'`` (away from the source) and
        ``'vertical'`` (down) in the cylindrical frame, ``'x'``, ``'y'`` and
        ``'z'`` (down) in the sensor frame, and beside a velocity
        ``'pressure'``. One grid, one storage, one result, one quantity.
    frame : {'cylindrical', 'sensor'}
        The axes the components are along.
    average : {'band', 'time'}, optional
        What an intensity's parts were averaged over, as :meth:`intensity`
        records it, the parts no longer holding that axis. Default is None:
        values per sample, every velocity's.
    orientation : str, float or tuple, optional
        The axes of a sensor-frame vector: ``'north_east_down'``, a bearing
        (deg), or an attitude ``(reference, yaw, pitch, roll)``, kept as
        :attr:`orientation` says. Default is None: not known, as for measured
        data.
    density : float or array_like, optional
        Density ρ (g/cm³) of the medium at the sensor: one number or an array
        broadcasting to the position axes, NaN a cell in no medium. Default is
        None: no medium recorded.
    sound_speed : float or array_like, optional
        Sound speed c (m/s), on the cells of ``density`` and given with it.
        Default is None.

    Raises
    ------
    ConfigurationError
        ``vector.unnamed_parts`` (``parts`` not a mapping),
        ``vector.unknown_part``, ``vector.missing_part``,
        ``vector.mismatched_parts`` (a part not a Field or not matching the
        others, a pressure beside an intensity), ``choice.unknown`` (``frame``,
        ``average``), ``vector.orientation_not_sensor`` (an orientation on a
        cylindrical vector), ``vector.orientation_malformed``,
        ``vector.medium_incomplete`` (``density`` or ``sound_speed`` alone),
        ``vector.medium_nan_mismatch`` (NaN at different cells),
        ``value.not_positive``, ``value.not_a_number``,
        ``velocity.density_units`` (a density in kg/m³),
        ``velocity.shape_mismatch`` (not broadcasting to the position axes),
        ``intensity.average_mismatch`` (an average on a velocity, or on parts
        holding its axis), ``intensity.not_a_band_average`` (``'band'`` on
        parts with no band pinned at its centre), ``intensity.not_a_time_average``
        (``'time'`` on parts pinned at a frequency).

    See Also
    --------
    uacpy.Field.particle_velocity : Derives a velocity vector from pressure.
    uacpy.Field : The type of every part.
    uacpy.acoustics.complex_intensity : The intensity of plain arrays.

    Notes
    -----
    The parts are all complex or all real, all linear or all in dB, on the same
    axes, labels, pinned and auxiliary coordinates, from one result: the
    vector's identity is theirs, its ``metadata`` its first part's;
    ``components`` keeps its :class:`~uacpy.Result` meaning.

    The medium is held over the position axes ``depth`` and ``range``, those
    that are axes, in the parts' order (a 1-D array runs along the last, so a
    depth profile is ``(n_depth, 1)``). It follows every selection: a label
    :meth:`reindex` adds has none, :meth:`eval` takes the nearest cell's, never
    an interpolated one; every other operation carries it.

    An orientation has one record per state: yaw in [0, 360), pitch in
    [-90, 90] (beyond, the same turn ``(yaw + 180, ±180 - pitch, roll + 180)``),
    roll in (-180, 180], at a pitch of ±90° the roll folded into the yaw, an
    angle under 1e-9° 0; an attitude with no pitch or roll is held as its
    shorthand, ``'north_east_down'`` for ``('north_east_down', 0, 0, 0)`` and
    the bearing β for ``('propagation', -β, 0, 0)`` (so ``-90`` is ``270.0``).
    A list is accepted for the tuple.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> grid = {'depth': [50.0], 'range': [100.0, 200.0]}
    >>> p = uacpy.Field(data=np.array([[1.0, 0.5j]]), coords=grid)
    >>> vr = uacpy.Field(data=np.array([[1e-3, 5e-4j]]), coords=grid,
    ...                  kind='velocity_radial', unit='m/s')
    >>> vz = uacpy.Field(data=np.zeros((1, 2), dtype=complex), coords=grid,
    ...                  kind='velocity_vertical', unit='m/s')
    >>> vf = uacpy.VectorField({'pressure': p, 'radial': vr, 'vertical': vz},
    ...                        frame='cylindrical')
    >>> vf.quantity, vf.axes
    ('velocity', ['depth', 'range'])
    >>> I = vf.intensity()
    >>> I.quantity, I.radial.unit
    ('intensity', 'W/m²')
    >>> np.round(I.radial.data * 1e3, 3)
    array([[0.5  , 0.125]])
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
        """The parts by name, a read-only mapping: the pressure first where there is one, then the components.

        The components in the frame's order; the values are the Field objects
        themselves.
        """
        return MappingProxyType(self._parts)

    @property
    def frame(self) -> str:
        """The axes the components are along: ``'cylindrical'`` (radial, vertical) or ``'sensor'`` (x, y, z).
        """
        return self._frame

    @property
    def quantity(self) -> str:
        """What the components are of: ``'velocity'``, ``'intensity'``, ``'reactive_intensity'`` or ``'rho_c_velocity'``.

        ``'rho_c_velocity'`` is a velocity in pressure units
        (:meth:`in_pressure_units`).
        """
        return self._quantity

    @property
    def average(self) -> Optional[str]:
        """What an intensity was averaged over: ``'time'``, ``'band'``, or None for values per sample (every velocity).
        """
        return self._average

    @property
    def orientation(self) -> Union[None, str, float, Tuple]:
        """The axes of a rotated vector: ``'north_east_down'``, a bearing, an attitude tuple, or None.

        ``'north_east_down'`` (x north, y east, z down) after
        :meth:`to_north_east_down`; the bearing (deg) of the propagation from x, in
        [0, 360), after :meth:`to_sensor_axes`; the attitude ``(reference, yaw,
        pitch, roll)`` (deg, reference ``'north_east_down'`` or ``'propagation'``)
        after :meth:`rotate_axes`; None when nothing was rotated or the axes of a
        measured vector are not known. Derived vectors inherit it; the class Notes
        give the record of each state.
        """
        return self._orientation

    @property
    def pressure(self) -> Optional[Field]:
        """The pressure part, or None for a vector that holds none.
        """
        return self._parts.get(_PRESSURE)

    @property
    def density(self) -> Optional[np.ndarray]:
        """Density ρ (g/cm³) of the medium at each cell of the position axes, a read-only view, or None.

        Over ``depth`` and ``range``, those that are axes of the parts, in their
        order; NaN a cell in no medium; None when no medium is recorded.
        """
        return None if self._density is None else read_only(self._density)

    @property
    def sound_speed(self) -> Optional[np.ndarray]:
        """Sound speed c (m/s) of the medium on the cells of :attr:`density`, a read-only view, or None.
        """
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
        """The radial component (cylindrical frame), positive away from the source.

        ``AttributeError`` in the sensor frame.
        """
        return self._component('radial')

    @property
    def vertical(self) -> Field:
        """The vertical component (cylindrical frame), positive down.

        ``AttributeError`` in the sensor frame.
        """
        return self._component('vertical')

    @property
    def x(self) -> Field:
        """The x component (sensor frame), horizontal.

        ``AttributeError`` in the cylindrical frame.
        """
        return self._component('x')

    @property
    def y(self) -> Field:
        """The y component (sensor frame), horizontal.

        ``AttributeError`` in the cylindrical frame.
        """
        return self._component('y')

    @property
    def z(self) -> Field:
        """The z component (sensor frame), positive down.

        ``AttributeError`` in the cylindrical frame.
        """
        return self._component('z')

    @property
    def _first(self) -> Field:
        return next(iter(self._parts.values()))

    @property
    def coords(self) -> Dict[str, np.ndarray]:
        """The axes every part is on, ``{name: labels}`` in axis order, as copies.
        """
        return {name: values.copy()
                for name, values in self._first.coords.items()}

    @property
    def axes(self) -> List[str]:
        """The names of the axes every part is on, in axis order.
        """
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
        """:meth:`~uacpy.Field.at` on every part: the nearest sample on each axis named, the axis dropped and its label pinned.

        Parameters
        ----------
        **kwargs
            ``axis=label`` per axis to slice, each label finite.

        Returns
        -------
        VectorField
            With the medium of the cells selected.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.at`, opening on
            ``VectorField.at``.

        Warns
        -----
        FallbackWarning
            A label off its axis, said once for all the parts.
        """
        return self._each_said_once('at', kwargs)

    def isel(self, **kwargs) -> 'VectorField':
        """:meth:`~uacpy.Field.isel` on every part: the sample at an integer position on each axis named.

        Parameters
        ----------
        **kwargs
            ``axis=index`` per axis to slice, each an integer.

        Returns
        -------
        VectorField
            With the medium of the cells selected.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.isel`, opening on
            ``VectorField.isel``.
        """
        return self._each('isel', **kwargs)

    def window(self, **bounds) -> 'VectorField':
        """:meth:`~uacpy.Field.window` on every part: each axis named narrowed to an inclusive ``(lo, hi)``.

        Parameters
        ----------
        **bounds
            ``axis=(lo, hi)`` per axis to narrow, inclusive; ``None`` leaves that
            end alone.

        Returns
        -------
        VectorField
            With the medium of the cells kept.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.window`, opening on
            ``VectorField.window``.
        """
        return self._each('window', **bounds)

    def eval(self, **kwargs) -> 'VectorField':
        """:meth:`~uacpy.Field.eval` on every part: each axis named interpolated at one value and pinned there.

        Parameters
        ----------
        **kwargs
            ``axis=value`` per axis, and ``method=``: ``'linear'`` (the default),
            ``'nearest'`` or ``'cubic'``.

        Returns
        -------
        VectorField
            With the medium of the nearest cell, never an interpolated one.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.eval`, opening on
            ``VectorField.eval``.

        Warns
        -----
        FallbackWarning
            Those of :meth:`~uacpy.Field.eval`, each said once for all the parts.
        NumericsWarning
            Those of :meth:`~uacpy.Field.eval`, each said once for all the parts.
        """
        return self._each_said_once('eval', kwargs)

    def reindex(self, fill_value: float = np.nan, **axes) -> 'VectorField':
        """:meth:`~uacpy.Field.reindex` on every part: each axis named widened to the labels given.

        Parameters
        ----------
        fill_value : float, optional
            The value at the added labels, whose medium is NaN. Default is NaN.
        **axes
            ``axis=labels`` per axis to widen, the labels including every stored
            one.

        Returns
        -------
        VectorField
            On the widened axes.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.reindex`, opening on
            ``VectorField.reindex``.
        """
        return self._each('reindex', fill_value, **axes)

    def shift(self, **offsets) -> 'VectorField':
        """:meth:`~uacpy.Field.shift` on every part: each axis named translated by a constant.

        Parameters
        ----------
        **offsets
            ``axis=offset`` per axis to translate, in the axis's units.

        Returns
        -------
        VectorField
            On the translated axes.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.shift`, opening on
            ``VectorField.shift``.
        """
        return self._each('shift', **offsets)

    def remove_delay(self, delay: Optional[float] = None, *,
                     sound_speed: Optional[float] = None) -> 'VectorField':
        """:meth:`~uacpy.Field.remove_delay` on every part: ``H(f)·exp(+2πi·f·τ)``, one delay out of the pressure and each component.

        Parameters
        ----------
        delay : float, optional
            Delay (s) to remove, signed; exclusive with ``sound_speed``. Default is
            None.
        sound_speed : float, optional
            Speed (m/s) making the delay ``r/c`` from the parts' own range;
            exclusive with ``delay``. Default is None.

        Returns
        -------
        VectorField
            The parts with the delay removed.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.remove_delay`, opening on
            ``VectorField.remove_delay``.
        """
        return self._each('remove_delay', delay, sound_speed=sound_speed)

    def mask_below_seafloor(self, bathymetry) -> 'VectorField':
        """:meth:`~uacpy.Field.mask_below_seafloor` on every part: the cells below the seafloor set to NaN.

        Parameters
        ----------
        bathymetry : Bathymetry, Environment or array_like
            The seafloor: a carrier, an environment's, or ``(N, 2)``
            ``(range, depth)`` rows.

        Returns
        -------
        VectorField
            The parts masked.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.mask_below_seafloor`, opening on
            ``VectorField.mask_below_seafloor``.
        """
        return self._each('mask_below_seafloor', bathymetry)

    def superpose(self, weights=None, *,
                  coherent: bool = True) -> 'VectorField':
        """:meth:`~uacpy.Field.superpose` on every part: the vector of the sources on ``source_depth`` driven together, ``Σ wᵢ·vᵢ``.

        Parameters
        ----------
        weights : array_like, optional
            One coefficient per source depth. Default is None: the weights the
            ``Source`` carried (the parts' ``source_weights``), else unit weights.
        coherent : bool, optional
            Must be True: the sources at a fixed relative phase, as one array's
            elements; an incoherent sum adds powers, and a component is signed.
            Default is True.

        Returns
        -------
        VectorField
            Without the ``source_depth`` axis.

        Raises
        ------
        ConfigurationError
            ``intensity.not_additive`` (an intensity, active or reactive, whose sum
            over sources leaves out their cross terms), ``vector.incoherent_superpose``
            (``coherent=False``), and the refusals of :meth:`~uacpy.Field.superpose`.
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
        """The vector on a sensor's axes, x and y horizontal and z down, given the bearing of the propagation from x.

        A cylindrical vector gives ``x = radial·cos β``, ``y = radial·sin β``,
        ``z = vertical``; a sensor-frame vector of known :attr:`orientation` is
        turned, so a chain of rotations gives what the last gives alone.

        Parameters
        ----------
        bearing_deg : float
            The angle β (deg) of the horizontal propagation, source to sensor, from
            the x axis toward y: with x north, the compass bearing; with x at
            heading h, bearing - h (no pitch or roll applied).

        Returns
        -------
        VectorField
            ``frame='sensor'``, each component of the same quantity for its axis
            (``velocity_x``, ...), the pressure unchanged, :attr:`orientation` the
            bearing as a float in [0, 360); spectra and traces alike.

        Raises
        ------
        ConfigurationError
            ``value.not_a_number`` and ``value.not_finite`` (``bearing_deg``),
            ``vector.orientation_not_known`` (a sensor-frame vector of no
            orientation), ``vector.no_transect`` (a north-east-down vector whose run
            recorded no ``transect``), ``vector.level_not_rotated`` (components in
            dB, which carry no sign), ``vector.no_range`` (such a vector with no
            range, axis or pinned), ``transect.coincident_endpoints``,
            ``transect.antipodal_endpoints``.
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
        """The whole 2-D vector field on north, east and down axes, each range rotated by the transect's bearing there.

        ``x = radial·cos B(r)``, ``y = radial·sin B(r)``, ``z = vertical``, ``B(r)``
        the bearing of the run's great-circle ``transect`` at range ``r`` (continued
        past its end), the source at its start; ``to_sensor_axes(B(r))`` per cell.

        Returns
        -------
        VectorField
            ``frame='sensor'``, x north, y east, z down, :attr:`orientation`
            ``'north_east_down'``, the pressure unchanged; its :meth:`azimuth` a
            compass bearing. A sensor-frame vector of known orientation is turned;
            measured data given ``orientation=('north_east_down', heading, pitch,
            roll)`` needs no transect.

        Raises
        ------
        ConfigurationError
            ``vector.orientation_not_known`` (a sensor-frame vector of no
            orientation), ``vector.no_transect`` (a cylindrical or propagation-axes
            vector whose run recorded no ``transect``, set by
            ``uacpy.data.fetch_environment(A, transect_to=B, ...)`` or
            ``Environment(..., transect=(A, B))``), ``vector.level_not_rotated``,
            ``vector.no_range``, ``transect.coincident_endpoints``,
            ``transect.antipodal_endpoints``.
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
        """The vector on axes tilted from its own by yaw, pitch and roll: a sensor's attitude on its heading.

        Axes x forward, y starboard, z down; intrinsic z-y'-x'' turns, new
        components ``C.T @ (x, y, z)``, ``C = Rz(yaw)·Ry(pitch)·Rx(roll)``.

        Parameters
        ----------
        yaw_deg : float, optional
            Yaw (deg), turning x toward y. Default is 0.0.
        pitch_deg : float, optional
            Pitch (deg), positive nose up: x pitched +10° has a :meth:`declination`
            of -10°. Default is 0.0.
        roll_deg : float, optional
            Roll (deg), positive starboard side down. Default is 0.0.

        Returns
        -------
        VectorField
            ``frame='sensor'``, each component of the same quantity for its axis,
            :attr:`orientation` the composed attitude; all angles 0 leave a
            sensor-frame vector as it is and give a cylindrical one its own axes,
            the bearing 0.0.

        Raises
        ------
        ConfigurationError
            ``value.not_a_number`` and ``value.not_finite`` (an angle),
            ``vector.orientation_not_known``, ``vector.level_not_rotated``.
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
        """Every part's received signal on one time axis: the pressure ``p(t)`` (Pa) and each velocity component ``v(t)`` (m/s).

        The pressure's record placement (else the first part's) is shared, so a
        vector sensor's channels stay aligned; each warning is said once, naming the
        parts when only some raise it.

        Parameters
        ----------
        source_waveform : ndarray
            The 1-D source pressure (Pa at 1 m) at ``sample_rate``.
        sample_rate : float
            Rate (Hz) of the waveform and of every trace.
        t_start : float, 'reduced' or None, optional
            As on :meth:`~uacpy.Field.synthesize_time_series`: a number (s) for
            every part, ``'reduced'`` each range on ``t - |r|/c``. Default is None:
            placed from the cell nearest the source, its start given to every part.
        window : str, optional
            Spectral window across the band; ``'boxcar'``, or None, is no window.
            Default is ``'boxcar'``.

        Returns
        -------
        VectorField
            In this frame, ``time`` in place of ``frequency``, real, each part of
            its own kind.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.synthesize_time_series`, opening on
            ``VectorField.synthesize_time_series``.

        Warns
        -----
        NumericsWarning
            Those of :meth:`~uacpy.Field.synthesize_time_series`, each said once.
        FallbackWarning
            Those of :meth:`~uacpy.Field.synthesize_time_series`, each said once.
        ValidityWarning
            Unsolved normal-mode bins, said once.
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
        """What one vector sensor receives: every part's signal at one cell, on one time axis.

        The pressure (else the first part) picks the nearest stored cell and places
        the record, as :meth:`~uacpy.Field.to_time_trace` does; the components are
        taken at that cell on that record.

        Parameters
        ----------
        sample_rate : float
            Rate (Hz) of the waveform and of every trace.
        source_waveform : ndarray
            The 1-D source pressure (Pa at 1 m) at ``sample_rate``; required,
            since without one a Field gives an impulse response, of no velocity
            kind.
        depth : float, optional
            Sensor depth (m), the nearest sample taken; needed on an axis of
            several values. Default is None.
        range : float, optional
            Sensor range (m), as ``depth``. Default is None.
        window : str, optional
            Spectral window across the band; ``'boxcar'``, or None, is no window.
            Default is ``'boxcar'``.
        t_start : float, 'reduced' or None, optional
            As on :meth:`~uacpy.Field.to_time_trace`: the time (s) of the first
            sample, or ``'reduced'``, ``t - |r|/c``. Default is None: placed from
            the cell's distance from the source, on absolute time.

        Returns
        -------
        VectorField
            The cell's traces over ``time`` (behind ``source_depth`` for several
            source depths), its ``depth`` and ``range`` pinned, in this frame.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`~uacpy.Field.to_time_trace`, opening on
            ``VectorField.to_time_trace``.

        Warns
        -----
        FallbackWarning
            A sensor off its axis; and those of :meth:`synthesize_time_series`.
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
        """The active intensity (W/m²), the flow of acoustic power, of each component of this velocity.

        ``Re(½·p·v*)`` of complex amplitudes, the mean over a cycle; ``p(t)·v(t)``
        of traces, instantaneous. On plain arrays,
        :func:`~uacpy.acoustics.complex_intensity` and
        :func:`~uacpy.acoustics.instantaneous_intensity`.

        Parameters
        ----------
        average : {'band', 'time'}, optional
            ``'band'``: the mean over the ``frequency`` axis, every bin weighing the
            same, pinned at its centre, :attr:`~uacpy.Field.band` recorded;
            ``'time'``: the mean over the ``time`` axis of traces. Default is None:
            per sample.

        Returns
        -------
        VectorField
            ``quantity='intensity'``, no pressure part: real components
            ``intensity_radial``, ``intensity_vertical`` (``intensity_x``, ...) in
            W/m² on this vector's axes less the averaged one, :attr:`average` set;
            no removed delay, which cancels in ``p·v*``.

        Raises
        ------
        ConfigurationError
            ``vector.no_pressure`` (no pressure part, an intensity among them),
            ``vector.not_a_velocity`` (a velocity in pressure units),
            ``choice.unknown`` (``average``), ``intensity.average_mismatch`` (an
            axis the vector lacks), ``intensity.no_phase`` (levels in dB, or real
            values off a time axis), ``intensity.complex_trace`` (complex values on
            a time axis), ``intensity.not_a_time_average`` (``'time'`` on traces
            pinned at a frequency).

        Warns
        -----
        ValidityWarning
            Under ``'band'``, the bins where a normal-mode model found no mode,
            taken as zero.
        """
        return self._intensity('intensity', average)

    def reactive_intensity(self, *,
                           average: Optional[str] = None) -> 'VectorField':
        """The reactive intensity (W/m²) of each component of this frequency-domain velocity: ``Im(½·p·v*)``.

        It points down the gradient of the mean-square pressure and carries no
        power on average; its sign is that of uacpy's ``exp(+iωt)`` convention.

        Parameters
        ----------
        average : {'band'}, optional
            ``'band'``: the mean over the ``frequency`` axis, recorded as
            :meth:`intensity` records it. Default is None: per bin.

        Returns
        -------
        VectorField
            ``quantity='reactive_intensity'``, no pressure part: real components
            ``reactive_intensity_radial``, ... in W/m², :attr:`average` set.

        Raises
        ------
        ConfigurationError
            The refusals of :meth:`intensity`, and
            ``intensity.reactive_time_domain`` (traces, whose reactive part has no
            value per instant).

        Warns
        -----
        ValidityWarning
            Under ``'band'``, the bins where a normal-mode model found no mode,
            taken as zero.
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
        """The length of the vector, ``√(Σ|cₖ|²)`` of its components, as a Field of kind ``'<quantity>_magnitude'``.

        Of the vector given: of a band-averaged intensity, the length of the mean
        flow; of a complex velocity, √2 times the rms speed; of traces, the
        instantaneous length. The frame does not change it.

        Returns
        -------
        Field
            Real, in the components' unit (m/s, W/m²), with the vector's axes,
            pinned values and identity; no phase reference, no removed delay.

        Raises
        ------
        ConfigurationError
            ``vector.level_no_magnitude`` (parts in dB; the level of the length is
            ``norm().to_dB()``).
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
        """The angle of the vector from the horizontal, in degrees, positive down, in [-90, 90].

        ``arctan2(vertical, |horizontal|)``, the horizontal the radial modulus or the
        length of ``(x, y)``; the same in either frame and for ρc·v. An active flow's
        source lies at ``-declination``.

        Returns
        -------
        Field
            Kind ``'declination'``, unit ``'deg'``, real, on the vector's axes,
            with its identity; NaN for a zero vector or a NaN component.

        Raises
        ------
        ConfigurationError
            ``vector.level_no_direction`` (parts in dB), ``vector.complex_direction``
            (complex parts, which trace an ellipse: take the intensity's).
        """
        who = 'VectorField.declination'
        parts = self._components_for_direction(who)
        if self._frame == 'cylindrical':
            angle = _declination_deg(*parts)
        else:
            angle = _declination_deg(_vector_magnitude(*parts[:2]), parts[2])
        return self._derived(angle, 'declination')

    def azimuth(self) -> Field:
        """The horizontal direction of a sensor-frame vector, in degrees from x toward y, in (-180, 180].

        ``arctan2(y, x)``, so -x is +180°; on north, east, down axes the compass
        bearing, kind ``'bearing'``, in [0, 360). An active flow's source lies at
        ``azimuth + 180°`` mod 360°.

        Returns
        -------
        Field
            Kind ``'azimuth'`` or ``'bearing'``, unit ``'deg'``, real, on the
            vector's axes, with its identity; NaN where ``x`` and ``y`` are 0 or NaN.

        Raises
        ------
        ConfigurationError
            ``vector.not_sensor_frame`` (a cylindrical vector, whose only
            horizontal direction is to or from the source), then
            ``vector.level_no_direction`` and ``vector.complex_direction``.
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
        """The acoustic energy density (J/m³) of this velocity beside its pressure, potential plus kinetic.

        ``|p|²/(4ρc²) + ρ·Σ|vₖ|²/4`` of complex amplitudes, the mean over a cycle;
        ``p²/(2ρc²) + ρ·Σvₖ²/2`` of traces; ρ and c the vector's record per cell,
        a fluid's formulas (no shear energy in an elastic cell, not refused).

        Parameters
        ----------
        part : {'total', 'potential', 'kinetic'}, optional
            The share to return. Default is ``'total'``.
        average : {'band', 'time'}, optional
            As on :meth:`intensity`: the mean of the energy over the ``frequency``
            or the ``time`` axis. Default is None: per sample.

        Returns
        -------
        Field
            Kind ``'energy_density'``, ``'potential_energy_density'`` or
            ``'kinetic_energy_density'``, unit ``'J/m³'`` (``to_dB()`` re
            1 pJ/m³), real, on this vector's axes less the averaged one; NaN in a
            cell in no medium. No phase reference, no removed delay.

        Raises
        ------
        ConfigurationError
            ``choice.unknown`` (``part``, ``average``), ``vector.not_a_velocity``
            (ρc·v), ``vector.no_pressure``, ``vector.no_medium`` (derive with
            ``Field.particle_velocity(env)`` or pass ``density=`` and
            ``sound_speed=``), ``energy.no_phase`` (parts in dB, or real values off
            a time axis), ``energy.complex_trace``, ``energy.average_mismatch``.

        Warns
        -----
        ValidityWarning
            Under ``'band'``, the bins where a normal-mode model found no mode,
            taken as zero.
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
        """The characteristic impedance ``ρc`` (Pa·s/m) of the medium at every cell: ``1000·ρ[g/cm³]·c``.

        A property of the medium; the field's own ``p/v`` equals it only for a
        plane progressive wave along that component (:meth:`specific_impedance`).

        Returns
        -------
        Field
            Kind ``'characteristic_impedance'``, real, over the position axes; NaN
            a cell in no medium. No phase reference, removed delay or band.

        Raises
        ------
        ConfigurationError
            ``vector.no_medium``.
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
        """The velocity in pressure units: ``ρc·v`` (Pa) of every component, ρ and c the vector's own per cell.

        Comparable with the pressure anywhere: ``abs(vf.pressure.data) /
        vf.in_pressure_units().norm().data`` is 1 for one plane wave in any
        direction, below 1 in a near field. Spectra and traces alike.

        Returns
        -------
        VectorField
            ``quantity='rho_c_velocity'``, components ``'rho_c_velocity_<part>'``
            in Pa; pressure, frame, orientation, average and medium carried, so the
            rotations, angles and plots work on it.

        Raises
        ------
        ConfigurationError
            ``vector.not_a_velocity`` (an intensity, or already in pressure units),
            ``vector.no_medium``, ``vector.level_not_scaled`` (components in dB).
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
        """The field's own ratio ``p / v`` (Pa·s/m) of the pressure to each component, cell by cell, complex.

        Of traces, the ratio of their ``rfft`` spectra on a ``frequency`` axis
        without the 0 Hz bin: gating one arrival with :meth:`window` gives its own.
        A component exactly 0 gives inf or NaN, with no NumPy warning.

        Returns
        -------
        dict of str to Field
            ``{'radial': ..., 'vertical': ...}``, kinds ``specific_impedance_radial``
            and ``specific_impedance_vertical``, on the velocity's axes; their
            ``plot(value='phase')`` draws ``arg(p/v)`` in rad.

        Raises
        ------
        ConfigurationError
            ``vector.not_a_velocity``, ``vector.no_pressure``,
            ``vector.not_cylindrical`` (a sensor frame, whose ratio describes the
            axes' turn, not the field), ``vector.not_a_spectrum`` (levels in dB,
            real values off a time axis, one instant, under two samples, a
            non-uniform time axis).

        Notes
        -----
        For a recording on a sensor's axes, turn its x to the source with
        :meth:`rotate_axes`, then take the ratio of the ``rfft`` of its traces.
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
        """Write the vector as an ``xarray.Dataset``; needs the ``uacpy[xarray]`` extra.

        One data variable per part, named after it, each its
        :meth:`~uacpy.Field.to_xarray`; a recorded medium as ``density`` and
        ``sound_speed`` coordinates over the position axes. :meth:`from_xarray`
        reads it back.

        Returns
        -------
        xarray.Dataset
            ``attrs``: ``frame``; an averaged intensity's ``average``;
            ``orientation`` (``'north_east_down'`` or a bearing) or, for a tilt,
            ``attitude_reference``, ``attitude_yaw_pitch_roll_deg`` and
            ``attitude_convention``; ``axes`` in words for a sensor frame not on
            north, east, down; the identity the parts share.

        Raises
        ------
        ConfigurationError
            xarray not installed.
        """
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
        """Build the vector from an ``xarray.Dataset``, as :meth:`to_xarray` writes it.

        Or as ``xarray.open_dataset`` reads the root of a ``to_netcdf`` file, its
        complex values joined back; each data variable a part, read by
        :meth:`~uacpy.Field.from_xarray`.

        Parameters
        ----------
        obj : xarray.Dataset
            A Dataset as :meth:`to_xarray` writes it.

        Returns
        -------
        VectorField
            The vector as it was written.

        Raises
        ------
        ConfigurationError
            ``vector.not_a_vector`` (not a Dataset with a ``frame`` attribute), and
            the constructor's refusals of the attributes: ``choice.unknown``, ``intensity.average_mismatch``,
            ``vector.orientation_not_sensor`` and ``vector.orientation_malformed``.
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
        """Write the vector to plain data, for caching and a round trip.

        ``frame``, ``average``, ``orientation`` (a rotated vector's only),
        ``density`` and ``sound_speed`` when recorded, ``parts`` (each its
        :meth:`~uacpy.Field.to_dict` with its public class path under
        ``'__class__'``) and the identity.

        Returns
        -------
        dict
            ``np.savez(path, **d)`` stores it and :meth:`from_dict` of
            ``dict(np.load(path, allow_pickle=True))`` reads it back, which
            unpickles: load only files you wrote; ``save`` and :func:`~uacpy.load`
            need no pickle.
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
        """Rebuild the vector from :meth:`to_dict` output, each part by its own class.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(path, allow_pickle=True)`` of the
            file it was saved to, which unpickles: load only files you wrote.

        Returns
        -------
        VectorField
            With its :attr:`average` and its own ``metadata`` as saved.

        Raises
        ------
        ConfigurationError
            A mapping without what :meth:`to_dict` writes, a part class path naming
            no uacpy :class:`~uacpy.Field`, and the constructor's refusals:
            ``choice.unknown``, ``intensity.average_mismatch``,
            ``vector.orientation_not_sensor`` and ``vector.orientation_malformed``.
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
