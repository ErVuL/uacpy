"""What a plotter is handed: a result carrier or its arrays, never both;
non-empty input; a dynamic range in dB; a marker lattice's decimation."""

from __future__ import annotations

from typing import Optional

import numpy as np

from uacpy.core._validate import require_whole_count
from uacpy.core.exceptions import ConfigurationError


def _carrier_or_arrays(first, others, *, count, who, fields,
                       carrier=None, slots=None):
    """The carrier's leading field values when one was passed for the arrays.

    Every result uacpy returns is a named carrier that knows how to draw
    itself, and every such plotter also takes the bare arrays, so the two
    calls below have to mean the same thing::

        plot_spectrogram(result)
        plot_spectrogram(result.frequencies, result.times, result.power)

    Returns ``None`` when the call passed arrays, leaving the caller's own
    parameters alone. A carrier is recognised only when every *other*
    positional argument is ``None`` — that is what separates the two forms,
    and it means an explicit array call is never reinterpreted.

    ``carrier`` is ``(accepted class names, expected leading fields)``
    for the result this plotter draws; both are checked, because two
    carriers here share a field tuple.

    ``count`` is how many leading fields the plotter draws, which is not
    always the carrier's width: :class:`~uacpy.acoustic_signal.ComplexCepstrum`
    carries its ``delay`` as a second field that the plot does not use.

    A carrier followed by a matplotlib Axes in an array slot —
    ``plot_spectrogram(result, ax)`` — is refused, naming ``ax=``: the
    carrier fills every array, so the Axes can only be meant for ``ax``,
    and read as an array it would fail on its shape. ``slots`` names the
    positional parameters ``others`` fill, ``fields[1:]`` when omitted.
    """
    if isinstance(first, tuple) and hasattr(first, '_fields'):
        _refuse_axes_after_carrier(
            who, first, zip(fields[1:] if slots is None else slots, others))
    if others and any(other is not None for other in others):
        return None
    # A *named* tuple, not any tuple. Every carrier here is one, and the
    # distinction is load-bearing: ``plot_cepstrum(tuple_of_64_floats)`` is a
    # legitimate array call with nothing else to disambiguate it, and read as
    # a carrier it would draw its first element as a 1-point line instead of
    # refusing or drawing 64.
    if not (isinstance(first, tuple) and hasattr(first, '_fields')):
        return None
    if len(first) < count:
        raise ConfigurationError(
            f"{who}: this is a {type(first).__name__} of {len(first)} "
            f"field(s); {who} needs {count} ({', '.join(fields)}). Pass "
            f"this result's own arrays, or the plotter its docstring "
            f"names.")
    # The carrier must be the one this plotter draws, not merely one of the
    # right width: the arrays have defaults, so without this check
    # plot_spectrogram(FKResult) draws wavenumbers on an axis labelled
    # "Time (s)". Field names carry the identity, and comparing them keeps
    # this module from importing the carrier classes — which live in a
    # sibling package.
    if carrier is not None:
        names, fields_wanted = carrier
        # The class NAME as well as the fields. Two carriers in this package
        # share a field tuple exactly — SpectrogramResult and
        # CQSpectrogramResult are both (frequencies, times, power) — and
        # drawing one with the other's plotter is a unit error in both
        # directions: a density comes out labelled Pa², geometric bins get a
        # linear axis, and linear bins get a log axis whose first bin is
        # 0 Hz. Fields alone cannot see that.
        # Searched along the MRO, not on the exact class: a user's subclass
        # of a carrier is still that carrier, which an exact-name test would
        # refuse from its own plotter. The two carriers this has to separate —
        # SpectrogramResult and CQSpectrogramResult — appear in neither of
        # each other's MROs, so widening costs nothing it was buying.
        lineage = {klass.__name__ for klass in type(first).__mro__}
        if (lineage.isdisjoint(names)
                or tuple(first._fields[:count]) != tuple(fields_wanted)):
            raise ConfigurationError(
                f"{who}: this is a {type(first).__name__}"
                f"{tuple(first._fields)}, not the "
                f"{' or '.join(names)} that {who} draws. Every result that "
                f"has a .plot() draws itself with it; otherwise pass this "
                f"one's own arrays, or the plotter its docstring names.")
    return tuple(first[:count])


def _refuse_axes_after_carrier(who, carrier, slots) -> None:
    """Refuse a matplotlib Axes passed positionally after ``carrier``, a
    result that fills every array argument of plotter ``who``:
    ``plot_spectrogram(result, ax)`` puts the Axes in an array slot, where
    it can only fail on its shape. ``slots`` are the ``(name, value)``
    pairs of the array arguments after the carrier; the refusal names the
    one the Axes landed in and ``ax=``."""
    from matplotlib.axes import Axes
    landed = [name for name, value in slots if isinstance(value, Axes)]
    if landed:
        raise ConfigurationError(
            f"{who}: a {type(carrier).__name__} carries its own arrays, so "
            f"the matplotlib Axes passed after it landed in the "
            f"'{landed[0]}' argument.",
            remediation=f"Pass the Axes by keyword: {who}(result, ax=ax).")


def _refuse_spread_carrier(ax, who, field, also=None):
    """Reject a non-axis in ``ax=``, naming every call that produces one.

    A carrier wider than the plotter's positional arrays spills its extra
    field into ``ax=``, which fails deep inside matplotlib about a type it
    never names.

    The two calls that land here are indistinguishable from inside:
    ``plot_cepstrum(*result)`` and ``plot_cepstrum(cepstrum, 1000.0)`` both arrive
    as an array and a float, and only the caller knows which they wrote. So
    ``also`` carries the other remedy and the message offers both rather
    than asserting the one that fits a spread.
    """
    def _is_axes(obj):
        # Duck-typed rather than imported: matplotlib's Axes is the only
        # thing here with a .plot, and importing it would pull pyplot into
        # a module every plotter imports.
        return hasattr(obj, 'plot')

    if ax is None or _is_axes(ax) or (
            isinstance(ax, (tuple, list, np.ndarray))
            and len(ax) and all(_is_axes(a) for a in np.ravel(ax))):
        return
    remedy = (f"spreading a result into {who}(...) puts its {field} into "
              f"ax= — pass the result itself, {who}(result)")
    if also:
        remedy += f"; or you meant {also}"
    raise ConfigurationError(
        f"{who}: ax= received {type(ax).__name__}, which is not an axis. "
        f"{remedy}.")


def _checked_dynamic_range_dB(who: str, value) -> float:
    """``dynamic_range_dB`` as a float, refused unless finite and positive.

    Every plotter that floors a dB view spells the floor this one way: a
    positive number of dB below the view's 0 dB reference (its peak, or the
    reference the caller named). At or below zero the floor sits on the
    reference and there is nothing left to draw."""
    try:
        span = float(value)
    except (TypeError, ValueError):
        span = float('nan')
    if not (np.isfinite(span) and span > 0.0):
        raise ConfigurationError(
            f"{who}: dynamic_range_dB={value!r} must be a finite positive "
            f"number of dB — how far below the 0 dB reference the axis "
            f"reaches.")
    return span


def _checked_decimation(who: str, name: str, value) -> Optional[int]:
    """A marker lattice's decimation (receiver dots, vector arrows):
    ``None``, the automatic lattice, or a whole number of samples, at
    least 1, one marker on every that many."""
    if value is None:
        return None
    return require_whole_count(value, who, name, 'samples')


def _refuse_receiver_decimation(who: str, why: str, *,
                                remediation: str = "Pass the receivers with "
                                                   "it, or leave it unset.",
                                **given) -> None:
    """Refuse each receiver decimation of ``given`` (``name=value``) that is
    set: no receiver marker is drawn, for the reason ``why`` states, so it
    would look as if it had an effect it cannot have. ``remediation`` says
    how this caller draws its receivers."""
    unused = [name for name, value in given.items() if value is not None]
    if unused:
        raise ConfigurationError(
            f"{who}: {' and '.join(f'{name}=' for name in unused)} "
            f"{'thins' if len(unused) == 1 else 'thin'} the receiver "
            f"markers, and {why}.",
            remediation=remediation,
            code='plot.keyword_unused', parameter=unused[0])


def _require_nonempty(who: str, **arrays) -> None:
    """Refuse an empty input array by name: an empty panel with axes and a
    title reads as a result, and the guide promises degenerate input raises."""
    for name, value in arrays.items():
        if np.size(value) == 0:
            raise ConfigurationError(
                f"{who}: {name} is empty; there is nothing to draw.")
