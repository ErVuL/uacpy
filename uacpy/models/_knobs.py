"""Shared validators for engine knobs. Each engine's
``_check_knobs`` hook runs at construction and again in stage 2 of every run
(:meth:`~uacpy.models.base.PropagationModel._check_carriers`), since the
attributes can be reassigned in between; a validator raises the
:class:`~uacpy.core.exceptions.ConfigurationError` that names the knob and
the value it got."""
import difflib
import functools
import inspect
import numbers
import typing
from typing import Optional

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.core._validate import (
    knob_in_label, real_scalar_or_none, require_real_scalar, whole_count,
    whole_number_or_none,
)


def is_real_number(value) -> bool:
    """Whether ``value`` is one real number by the package's one rule
    (:func:`~uacpy.core._validate.real_scalar_or_none`: a bool, a complex
    value or text is not) that is not NaN."""
    number = real_scalar_or_none(value)
    return number is not None and not np.isnan(number)


@functools.lru_cache(maxsize=None)
def numeric_knob_names(cls) -> frozenset:
    """The constructor parameters of engine ``cls`` that take one number:
    those whose default is a number (not a bool) or whose annotation is
    ``int`` or ``float``, optional or not."""
    try:
        hints = typing.get_type_hints(cls.__init__)
    except (NameError, TypeError):
        hints = {}
    names = set()
    for name, p in inspect.signature(cls.__init__).parameters.items():
        if isinstance(p.default, numbers.Real) and not isinstance(
                p.default, bool):
            names.add(name)
            continue
        hint = hints.get(name)
        kinds = (set(typing.get_args(hint))
                 if typing.get_origin(hint) is typing.Union else {hint})
        kinds.discard(type(None))
        if kinds and kinds <= {int, float}:
            names.add(name)
    return frozenset(names)


def read_numeric_knob(model_name: str, name: str, value):
    """The numeric knob ``name`` of engine ``model_name`` as the Python
    number it reads as by the package's one rule — an ``int`` for an
    integer (Python, NumPy or a 0-d array of one), a ``float`` otherwise —
    or ``None`` left as ``None``; a bool, a complex value or text is
    refused, naming the engine and the knob, before any engine casts it."""
    if value is None:
        return None
    number = require_real_scalar(
        value, f"{model_name}: {name}",
        why=f" Pass {name} as a number.", parameter=name)
    integral = (isinstance(value, numbers.Integral)
                or np.asarray(value).dtype.kind in 'iu')
    return int(value) if integral else number


def is_positive_finite(value) -> bool:
    """Whether ``value`` is one positive finite real number (by
    :func:`is_real_number`: a bool or text is not)."""
    return bool(is_real_number(value) and np.isfinite(value) and value > 0)


def positive_finite(name: str, value, *, optional: bool = False) -> None:
    """Refuse ``value`` unless it is a positive finite real number
    (:func:`is_positive_finite`); ``None`` passes when ``optional`` (the
    knob is unset)."""
    if optional and value is None:
        return
    when = ' if set' if optional else ''
    # One sentence for the three refusals; the code says which it is.
    refusal = f"{name} must be positive and finite{when}; got {value!r}."
    number = real_scalar_or_none(value)
    if number is None:
        raise ConfigurationError(refusal, code='knob.not_a_number',
                                 parameter=knob_in_label(name))
    if not np.isfinite(number):
        raise ConfigurationError(refusal, code='knob.not_finite',
                                 parameter=knob_in_label(name))
    if number <= 0:
        raise ConfigurationError(refusal, code='knob.not_positive',
                                 parameter=knob_in_label(name))


def non_negative_finite(name: str, value, *, optional: bool = False) -> None:
    """Refuse ``value`` unless it is a finite real number of at least 0;
    ``None`` passes when ``optional`` (the knob is unset). The sibling of
    :func:`positive_finite` for a knob whose zero is a value (a band's low
    edge)."""
    if optional and value is None:
        return
    when = ' if set' if optional else ''
    # One sentence for the three refusals; the code says which it is.
    refusal = f"{name} must be non-negative and finite{when}; got {value!r}."
    number = real_scalar_or_none(value)
    if number is None:
        raise ConfigurationError(refusal, code='knob.not_a_number',
                                 parameter=knob_in_label(name))
    if not np.isfinite(number):
        raise ConfigurationError(refusal, code='knob.not_finite',
                                 parameter=knob_in_label(name))
    if number < 0:
        raise ConfigurationError(refusal, code='knob.negative',
                                 parameter=knob_in_label(name))


def band_edges(model_name: str, freq_min, freq_max, *, why: str,
               unset_freq_min: Optional[float] = None) -> None:
    """Refuse the pinned edges (Hz) of a band engine ``model_name`` writes
    into its deck: a ``freq_min`` that is not a finite frequency of at least
    0 (:func:`non_negative_finite`; 0 is a band's low edge), a ``freq_max``
    that is not positive and finite (:func:`positive_finite`), and a
    ``freq_min`` that is not below ``freq_max``. ``None`` passes: the edge
    is unset. ``unset_freq_min`` is the low edge the deck carries when
    ``freq_min`` is unset, held to a pinned ``freq_max`` too; ``why`` is the
    engine's sentence on where its deck carries the pair, given without its
    final stop."""
    non_negative_finite(f'{model_name}: freq_min (Hz)', freq_min,
                        optional=True)
    positive_finite(f'{model_name}: freq_max (Hz)', freq_max, optional=True)
    low = unset_freq_min if freq_min is None else freq_min
    if low is not None and freq_max is not None and low >= freq_max:
        raise ConfigurationError(
            f"{model_name}: freq_min={low:g} Hz is not below "
            f"freq_max={freq_max:g} Hz. {why}.",
            remediation="Pass the low edge as freq_min and the high edge "
                        "as freq_max.",
            code='freq_min.not_below_freq_max', parameter='freq_min')


def read_numeric_knobs(cls, args, kwargs):
    """``(args, kwargs)`` of a constructor call of engine ``cls`` with each
    numeric knob it passes (:func:`numeric_knob_names`) read by
    :func:`read_numeric_knob`: refused before the engine's constructor
    runs, so before any cast of its own. A call that does not bind is left
    to raise its own ``TypeError``."""
    names = numeric_knob_names(cls)
    if not names:
        return args, kwargs
    try:
        bound = inspect.signature(cls.__init__).bind(None, *args, **kwargs)
    except TypeError:
        return args, kwargs
    for name in names & set(bound.arguments):
        bound.arguments[name] = read_numeric_knob(
            cls.__name__, name, bound.arguments[name])
    return bound.args[1:], bound.kwargs


@functools.lru_cache(maxsize=None)
def count_knob_names(cls) -> frozenset:
    """The constructor knobs of engine ``cls``, along its MRO, that take a
    count: annotated ``int``, optional or not, or one per medium
    (``Union[int, Sequence[int]]``), and not ``float``."""
    names = set()
    for klass in cls.__mro__:
        init = vars(klass).get('__init__')
        try:
            hints = typing.get_type_hints(init) if init else {}
        except (NameError, TypeError):
            hints = {}
        for name, hint in hints.items():
            kinds = (set(typing.get_args(hint))
                     if typing.get_origin(hint) is typing.Union else {hint})
            if int in kinds and float not in kinds:
                names.add(name)
    return frozenset(names)


def stored_count(value):
    """A count knob's ``value`` as an engine stores it: the ``int`` a whole
    number is (:func:`~uacpy.core._validate.whole_number_or_none`: ``4.0``
    is 4), a tuple of them for a sequence of whole numbers (one per
    medium), anything else as given for the knob's check to refuse
    (:func:`whole_counts`). Every assignment of a count knob passes it
    (``PropagationModel.__setattr__``), so the attribute and the run record
    read one value however and whenever the count was written."""
    if isinstance(value, (list, tuple, np.ndarray)):
        counts = [whole_number_or_none(v) for v in value]
        return tuple(counts) if counts and None not in counts else value
    whole = whole_number_or_none(value)
    return value if whole is None else whole


def whole_counts(model_name: str, knob: str, value, minimum: int):
    """Refuse the count knob ``knob`` of engine ``model_name`` unless it is
    unset (``None``, returned as it is) or a whole number of at least
    ``minimum``, or one per medium for a sequence (``n_mesh``): each is read
    as a number by the rule of every numeric knob first
    (:func:`read_numeric_knob`, ``value.not_a_number`` for a bool or text),
    then held to the shared count check
    (:func:`~uacpy.core._validate.whole_count`, ``knob.not_a_whole_count``;
    ``4.0`` is 4). Returns the ``int`` (a tuple of them). A refusal names
    ``knob`` as its ``parameter``, for one count of a sequence too: the
    argument the caller fixes."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(whole_count(f'{model_name}: {knob} (each count)',
                                 read_numeric_knob(model_name, knob, count),
                                 minimum) for count in value)
    return whole_count(f'{model_name}: {knob}',
                       read_numeric_knob(model_name, knob, value), minimum)


def boolean_knob(name: str, value, *, optional: bool = False):
    """``value`` as a Python ``bool`` when it is one (a ``bool`` or a NumPy
    bool), ``None`` left as ``None`` when ``optional`` (the knob is unset);
    anything else is refused, naming the knob. A switch read by truthiness
    would take a number or a text read from a file (``'no'``, ``'False'``)
    as ``True``."""
    if optional and value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    allowed = 'True, False or None' if optional else 'True or False'
    try:
        read = f", which a switch read by truthiness would take as {bool(value)}"
    except (TypeError, ValueError):
        read = ""
    raise ConfigurationError(
        f"{name} must be {allowed}; got {value!r}{read}.",
        code='knob.not_boolean', parameter=knob_in_label(name))


def refuse_unknown_knob(model, name: str) -> None:
    """Refuse assigning the public attribute ``name`` on a constructed
    engine ``model`` unless the engine already carries it (a constructor
    knob, a resolved attribute, a method or property of its class).

    A name it does not carry is read by no run, so a misspelt knob
    (``kraken.c_hig = 5``) would leave the run on the default; the refusal
    names the closest attribute it does carry. A name starting with ``_``
    passes, so private state stays the engine's own business."""
    if (name.startswith('_') or name in vars(model)
            or hasattr(type(model), name)):
        return
    carried = sorted(n for n in vars(model) if not n.startswith('_'))
    close = difflib.get_close_matches(name, carried, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise ConfigurationError(
        f"{type(model).__name__} has no knob {name!r}: assigning it "
        f"would change nothing a run reads.{hint}",
        remediation=(f"Set one of the knobs help({type(model).__name__}) "
                     f"lists, or pass it to the constructor."),
        code='knob.unknown', parameter=name)
