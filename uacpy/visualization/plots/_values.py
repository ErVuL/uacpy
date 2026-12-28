"""The value a view of a Field draws, and its labels: the views (dB, level,
magnitude, phase, envelope), their floors and limits, the axis and colorbar
labels, the captions of pinned coordinates and the title of a loss map."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.exceptions import ConfigurationError, UnavailableViewError
from uacpy.core.results import Field
from uacpy.core.results.quantities import (
    is_loss, label as quantity_label, quantity)
from uacpy.core.results.vector import _is_north_east_down
from uacpy.core.units import m_to_km
from uacpy.visualization.plots._inputs import _checked_dynamic_range_dB


# ─────────────────────────────────────────────────────────────────────────────
# Result dispatcher (used by Result.plot)
# ─────────────────────────────────────────────────────────────────────────────


# Range is drawn in km on every axis (see :func:`_coord_axis`) and read in km
# by the pinned-cut subtitle, so its unit here is the drawn one.
_AXIS_LABELS = {
    'depth':        ('Depth', 'm'),
    'range':        ('Range', 'km'),
    'frequency':    ('Frequency', 'Hz'),
    'time':         ('Time', 's'),
    'source_depth': ('Source depth', 'm'),
    'latitude_deg': ('Latitude', '°N'),
    'longitude_deg': ('Longitude', '°E'),
}


#: The views of an unsigned amplitude drawn on its own (the arrivals' stems,
#: an ambiguity surface): linear, or its level in dB.
_MAGNITUDE_VIEWS = ('magnitude', 'dB')


def _frame_wrapped_phase(ax) -> None:
    """The phase panel of a transfer-function pair (``plot_frf``,
    ``plot_transfer_function``): radians on the whole (-π, π] a wrapped phase
    occupies, the same window for every H(f) drawn."""
    ax.set_ylabel(_VALUE_LABELS['phase'])
    ax.set_ylim((-np.pi, np.pi))


#: The label of each linear view of a complex value, a template of the
#: symbol of what the field holds (:func:`_value_symbol`): ``|p|`` for a
#: pressure, ``Re(v_z)`` for the real part of a vertical particle velocity.
_LINEAR_VIEW_LABELS = {'magnitude': '|{}|', 'real': 'Re({})', 'imag': 'Im({})'}


# Axis / colorbar label per ``value`` view, for the views whose label is fixed,
# the linear views and the level a pressure's (:func:`_value_label` names the
# symbol, and the level, of any other quantity). ``'dB'`` is missing on
# purpose: its label comes from the field (see :func:`_value_label`), because
# the dB view of a signal-excess grid is not TL.
_VALUE_LABELS = {
    'level': '|H| (dB)',
    'phase': 'Phase (rad)',
    **{view: label.format('p') for view, label in _LINEAR_VIEW_LABELS.items()},
}


#: The axes of a north-east-down vector (:attr:`VectorField.orientation`),
#: each sensor axis by the subscript and the word that name it there.
_NED_SUBSCRIPTS = {'x': 'N', 'y': 'E', 'z': 'D'}


def _value_symbol(field, orientation=None, *,
                  subscript: bool = True) -> str:
    """The symbol a label names what ``field`` holds by: ``'p'`` for a
    pressure and every kind that is no vector component, and for a
    component the registry's symbol of its kind
    (:attr:`~uacpy.core.results.quantities.Quantity.symbol`) subscripted by
    the component's axis, as mathtext: ``'$v_r$'`` (radial particle
    velocity), ``'$v_z$'`` (vertical, positive down, or a sensor's z),
    ``'$I_x$'`` (active intensity), ``'$J_y$'`` (reactive intensity),
    ``'ρc·$v_x$'`` (a velocity in pressure units). A component of a vector
    with ``orientation='north_east_down'`` is subscripted by its axis's
    initial instead: ``'$v_N$'``, ``'$v_E$'``, ``'$v_D$'``.
    ``subscript=False`` gives the symbol of the vector itself, its
    components' without the axis: ``'$v$'``, ``'$I$'``, ``'ρc·$v$'``."""
    spec = quantity(getattr(field, 'kind', 'pressure'))
    if spec.component is None or spec.symbol is None:
        return 'p'
    if not subscript:
        # The template's one subscript, ``_{}``, left out.
        return spec.symbol.replace('_{}', '')
    axis = 'z' if spec.component == 'vertical' else spec.component[0]
    if _is_north_east_down(orientation):
        axis = _NED_SUBSCRIPTS.get(axis, axis)
    return spec.symbol.format(axis)


def _has_level(field) -> bool:
    """Whether ``field``'s dB view is a level its kind's registry entry
    declares (a particle velocity re 1 nm/s, an intensity re 1 pW/m²) and
    that its data, not yet in dB, are converted to, real or complex alike
    (:attr:`~uacpy.core.results.Field.dB`)."""
    return field.unit != 'dB' and quantity(field.kind).level is not None


#: The envelope views of a time trace: ``plot_waveform``'s ``value=`` and a
#: time ``Field``'s.
_ENVELOPE_VALUES = ('envelope', 'envelope_dB')


#: Default reach (dB) of an envelope dB axis below its reference (uacpy
#: guidance).
_ENVELOPE_DYNAMIC_RANGE_DB = 60.0


def _envelope_view(x, value, *, who, reference='peak',
                   dynamic_range_dB=None):
    """``(y, label, floor_dB)``: the ``value`` envelope view of the real 1-D
    trace ``x``.

    ``'envelope'`` is ``|analytic signal|``, the public transform
    :func:`uacpy.acoustic_signal.envelope` a caller calls for the numbers;
    ``'envelope_dB'`` is the same in dB re ``reference``: the envelope's
    peak for ``'peak'``, 1 µPa² (the absolute level of a trace in Pa) for
    ``None``, that amplitude squared for a positive number. It is floored
    ``dynamic_range_dB`` (default :data:`_ENVELOPE_DYNAMIC_RANGE_DB`) below
    the trace's peak level, because ``20·log10`` of a silence is minus
    infinity. ``label`` names the dB reference; ``floor_dB`` is ``None`` for
    the linear view."""
    # Deferred like every compute-side import here: at file scope it pulls
    # scipy.signal into every ``import uacpy.visualization``.
    from uacpy.acoustic_signal._results import squared_reference_text
    from uacpy.acoustic_signal.timefreq import envelope
    y = np.asarray(envelope(x), dtype=float)
    if value == 'envelope':
        return y, "|envelope|", None
    peak = y.max()
    if isinstance(reference, str) and reference == 'peak':
        ref, label = peak, "Envelope (dB re peak)"
    elif reference is None:
        ref, label = REFERENCE_PRESSURE_WATER, "Envelope (dB re 1 µPa²)"
    else:
        try:
            ref = float(reference)
        except (TypeError, ValueError):
            ref = np.nan
        if not np.isfinite(ref) or ref <= 0.0:
            raise ConfigurationError(
                f"{who}: reference must be 'peak' (dB re the trace's peak), "
                f"None (dB re 1 µPa²) or a positive, finite amplitude; got "
                f"{reference!r}.")
        label = f"Envelope (dB re {squared_reference_text(ref)})"
    reach_dB = (_ENVELOPE_DYNAMIC_RANGE_DB if dynamic_range_dB is None
                else _checked_dynamic_range_dB(who, dynamic_range_dB))
    if peak <= 0.0:
        # An all-zero trace has no peak level to floor under, and a floor-flat
        # line would look like silence measured rather than silence handed
        # in.
        raise ConfigurationError(
            f"{who}: the signal is everywhere zero, so its envelope has no "
            f"level to draw in dB.",
            remediation="Draw it with value='real' or value='envelope'.")
    floor_dB = 20.0 * np.log10(peak / ref) - reach_dB
    return (20.0 * np.log10(np.maximum(y / ref, 10.0 ** (floor_dB / 20.0))),
            label, floor_dB)


#: How far (dB) below its peak a dB curve of a magnitude that can reach zero
#: is drawn before it sits on its floor, unless the plotter's
#: ``dynamic_range_dB=`` says otherwise.
NULL_FLOOR_DB = 120.0


def _floored_dB(x, *, power=False, dynamic_range_dB=None, who='plot'):
    """``20·log10|x|`` (``10·log10|x|`` with ``power=True``), floored
    ``dynamic_range_dB`` (default :data:`NULL_FLOOR_DB`) below the largest
    ``|x|``.

    The null policy of the magnitude-in-dB line plotters
    (``plot_channel_response``, ``plot_subcarriers``, ``plot_convergence``,
    ``plot_frf``, ``plot_beam_power``, and the magnitude panel of
    ``plot_transfer_function``, whose no-energy samples stay gaps):
    ``20·log10`` of a null is ``-inf``,
    which no axis can show, so a null (and anything deeper than the floor)
    is drawn ON the floor — not dropped from the line with numpy's divide
    warning, and not lifted by an added epsilon that biases every small
    value. The floor is relative to the peak, so it follows the data's own
    scale. A NaN (a value the data does not define) stays NaN and takes no
    part in the peak. Three dB views keep a rule of their own:
    ``Arrivals.plot(value='dB')`` leaves out and counts the arrivals below its
    window; ``plot_greens_function`` draws dB re its panel's peak on a
    ``dynamic_range_dB`` window its colour scale and y axis clip; and
    ``plot_mode_excitation`` leaves out a mode of zero excitation and
    stems the others from its ``dynamic_range_dB`` floor."""
    span = (NULL_FLOOR_DB if dynamic_range_dB is None
            else _checked_dynamic_range_dB(who, dynamic_range_dB))
    factor = 10.0 if power else 20.0
    magnitude = np.abs(np.asarray(x))
    finite = magnitude[np.isfinite(magnitude)]
    peak = float(np.max(finite)) if finite.size else 0.0
    with np.errstate(divide='ignore'):
        return factor * np.log10(
            np.maximum(magnitude, peak * 10.0 ** (-span / factor)))


def _default_value(field: Field) -> str:
    """The ``value`` view rendered when the caller names none.

    Which fields have a dB view is the Field's one rule
    (:meth:`~uacpy.core.results.Field._require_dB_form`). A field that has none
    defaults to its values: a time trace to its samples, real data in a
    linear unit (a pressure snapshot in Pa, a detection probability in '1')
    to its values, and complex data of a kind with no level (a specific
    impedance) to its magnitude. A field that has one defaults to it,
    complex data and a real dB grid alike, except real data whose kind
    declares a level (an active intensity in W/m²): its signed values are
    drawn, and its level is a view asked for. Shared so a panel drawn
    inside a composite figure labels itself with the same view
    ``plot_field`` would have picked on its own."""
    try:
        field._require_dB_form('plot')
    except UnavailableViewError as refusal:
        return ('magnitude' if field.is_complex and refusal.parameter == 'kind'
                else 'real')
    return 'dB' if field.is_complex or field.unit == 'dB' else 'real'


def _is_dB_form(field: Field, value: str) -> bool:
    """Whether the ``value`` view of ``field`` is its dB form as it stands:
    ``'dB'``, and ``'level'`` of a field whose dB form is already a level (a
    velocity, an intensity, a signal excess, a received spectrum), which is
    that form under its other name and is drawn as it. The ``'level'`` view
    of a loss is the loss turned over (:meth:`Field.view`), a view of its
    own."""
    return value == 'dB' or (value == 'level' and not is_loss(field.kind))


def _is_multi_source_total(field) -> bool:
    """Whether ``field`` is the sum of more than one source.

    ``Field.superpose`` records the depths it added as the Field's
    ``superposed_sources``; a one-source record (the ``n = 1`` weight
    ``PropagationModel.run`` applies) is still one source and is left alone.
    """
    record = getattr(field, 'superposed_sources', None)
    return record is not None and len(record['depths']) > 1


def _time_trace_label(field: Field) -> str:
    """Axis / colorbar label for a time-domain trace: ``p(t)`` in the unit
    the field carries, or the registry's own label for a trace that is not
    a pressure (the band-limited impulse response, ``h(t) (1/s)``)."""
    if getattr(field, 'kind', 'pressure') != 'pressure':
        return quantity_label(field.kind, field.unit)
    unit = getattr(field, 'unit', None)
    return f'p(t) ({unit})' if unit else 'p(t)'


def _value_label(field: Field, value: str, *, who: str = 'plot_field',
                 weightings=None) -> str:
    """Axis / colorbar label for the ``value`` view of ``field``.

    Split from :func:`_value_array` for callers that label a panel someone else
    drew (a composite figure's shared colorbar) and so must not build the array
    a second time to read its label. ``weightings`` is the list of distinct
    frequency weightings of several exposure fields sharing that axis; when
    they differ, the label names each of them rather than ``field``'s."""
    if _is_dB_form(field, value):
        # ``value`` is the caller's choice of VIEW; ``field.kind`` is what the
        # data IS. They are independent — one complex field renders every
        # view — but the label has to come from the field, or the dB view of
        # a signal-excess grid announces itself as transmission loss.
        #
        # A superposed multi-source field is still a loss, -20·log10|p|, but
        # not the TL of one source: TL is defined against a single unit
        # source at 1 m (JKPS §1.3.4), and superposing keeps that reference,
        # so the array's gain lands inside the number (in-phase sources lower
        # it, and can drive it negative — a propagation loss "is generally,
        # but not always, a positive quantity", Abraham §2.3.4). The caption
        # names the loss and its single-source reference.
        if (_is_multi_source_total(field)
                and quantity_label(field.kind, 'dB') == 'TL (dB)'):
            return 'Total propagation loss (dB re 1 source @ 1 m)'
        # The reference names a non-default one on the levels that carry it
        # (an SEL or peak map at ref=20 µPa); every other kind ignores it.
        label = quantity_label(field.kind,
                               'dB' if field.is_complex or _has_level(field)
                               else field.unit,
                               reference=getattr(field, 'reference', None))
        if field.kind == 'sound_exposure':
            # A track sum adds every event's exposure, and a weighting
            # changes which criterion the level is read against: both name
            # the map, as plot_track_exposure's colorbar names them.
            name, sep, unit = label.partition(' (')
            events = getattr(field, 'track_events', None)
            if events:
                name = f"cumulative {name}, {events} events"
            if weightings is not None and len(weightings) > 1:
                # One axis over several weightings: name every one, never
                # the first field's alone.
                name = f"{name} — " + ', '.join(
                    f"{w}-weighted" if w else 'unweighted' for w in weightings)
            elif getattr(field, 'weighting', None):
                name = f"{field.weighting}-weighted {name}"
            label = f"{name[0].upper()}{name[1:]}{sep}{unit}"
        return label
    if value == 'real':
        # A time trace is p(t); a real field that is not pressure (a
        # probability, a signal excess) is named by what it is — 'Re(p)'
        # belongs to the real part of a complex pressure only.
        if 'time' in field.coords:
            return _time_trace_label(field)
        # A real pressure field that is not a level is the pressure itself,
        # named with the unit it carries ('Pressure (Pa)'), not 'Re(p)'.
        if not field.is_complex and (field.kind != 'pressure'
                                     or field.unit != 'dB'):
            # From the registry, the same source the dB branch above reads, not
            # from the tag spelling: a label built from ``kind`` would read
            # 'probability of detection' where the dedicated plotter's
            # colorbar and the registry say 'Probability of detection'.
            return quantity_label(field.kind, field.unit,
                                  reference=getattr(field, 'reference', None))
    if value == 'level' and field.kind != 'pressure':
        # A loss turned over (:func:`_is_dB_form` took every level): minus
        # its own caption. A pressure's is |H| in dB, from the table below.
        return f"−{quantity_label(field.kind, 'dB')}"
    if value == 'magnitude' and field.kind == 'received_spectrum':
        # Its modulus is the received spectrum's, not a pressure's |p|: the
        # registry's caption.
        return quantity_label(field.kind, field.unit)
    if value in _LINEAR_VIEW_LABELS and field.unit and field.unit != 'dB':
        # A linear view is in the field's own unit, as a time trace's p(t)
        # (Pa) is, and names what the field holds (|p|, Re(v_z)).
        return (f"{_LINEAR_VIEW_LABELS[value].format(_value_symbol(field))} "
                f"({field.unit})")
    if value not in _VALUE_LABELS:
        # Every view has its label above or in the table, so ``value`` names
        # no view: Field.view's refusal of it. A view with no label would be
        # a gap in the table, left as the KeyError below.
        field._require_view(value, who)
    return _VALUE_LABELS[value]


def _value_array(field: Field, value: str, *,
                 who: str = 'plot_field') -> Tuple[np.ndarray, str]:
    """Return ``(array, axis_label)`` for ``value`` ∈ ``{'dB', 'level',
    'magnitude', 'phase', 'real', 'imag'}``."""
    # Field.view's own rule, asked here first so the refusal names ``who``,
    # the call the user made, where Field.view names itself; and before the
    # label, which has no dB label for a kind with no dB unit.
    field._require_view(value, who)
    label = _value_label(field, value, who=who)
    # The arrays are the Field's own views (``value`` is the view's name);
    # this layer adds the label.
    return field.view(value), label


def _coord_label(name: str, field=None) -> str:
    """The label of axis ``name``; a ``time`` axis of a ``field`` whose
    :attr:`~uacpy.core.results.Field.reduction_speed` is set is the reduced
    time ``t − r/c`` and says so, with its ``c``."""
    label, unit = _AXIS_LABELS.get(name, (name, ''))
    speed = getattr(field, 'reduction_speed', None)
    if name == 'time' and speed is not None:
        label = f"Reduced time t − r/{speed:g} m/s"
    # A track sum's range axis is the closest-approach distance
    # (Field.track_exposure), not the range from one source.
    if name == 'range' and getattr(field, 'track_events', None):
        label = "Distance from track"
    return f"{label} ({unit})" if unit else label


def _coord_axis(coord: np.ndarray, name: str,
                field=None) -> Tuple[np.ndarray, str]:
    """``(plot_values, axis_label)`` for a coordinate axis of ``field``,
    converting a ``range`` axis from metres to km so 1-D cuts, 2-D heatmaps
    and ``compare`` all share one x-scale (:func:`_coord_label` names a
    reduced time axis)."""
    if name == 'range':
        return m_to_km(coord), _coord_label(name, field)
    return np.asarray(coord), _coord_label(name, field)


def _no_energy_as_gap(levels_dB) -> np.ndarray:
    """``levels_dB`` as floats with its no-energy samples (``±inf``, a
    sample no energy reached) set to NaN, for a line or bar plotter.

    Such a sample is not a level, so a line breaks there and the sample
    takes no part in the fitted axis, and a bar is not drawn to an infinite
    height — the line plots' counterpart of the grey no-energy cells of a
    dB heatmap. Display only: the result keeps its value."""
    levels = np.array(np.ma.filled(np.ma.asarray(levels_dB, dtype=float),
                                   np.nan), dtype=float)
    levels[np.isinf(levels)] = np.nan
    return levels


def _silent_on_floor(levels_dB, floor_dB) -> np.ndarray:
    """``levels_dB`` as floats with each no-energy sample (``-inf``) drawn
    at ``floor_dB``, the bottom of the window, for a level image or a line
    whose window has a floor: matplotlib leaves an infinite value blank,
    which reads as no data, where a silent sample lies below every level.
    A NaN (no data) stays NaN."""
    levels = np.asarray(levels_dB, dtype=float)
    return np.where(np.isneginf(levels), float(floor_dB), levels)


#: The percentiles of the levels a loss map draws that its colour limits are
#: fitted to (uacpy guidance). One cell in a hundred at each end is left to
#: the end colour: a nearest-range column of a 250-range grid is 0.4 % of
#: the map and a deep interference null a few cells, so neither sets the
#: limits, while the loud 2 % a (2, 98) pair cuts is the whole near field of
#: such a grid. On Bellhop's map of a 100 m Pekeris channel at 200 Hz
#: (levels 29-103 dB) the pair gives 37-77 dB, on its 5000 m Munk section at
#: 50 Hz (57-136 dB) 66-109 dB.
_LOSS_LIMIT_PERCENTILES: Tuple[float, float] = (1.0, 99.0)

#: The multiple (dB) the fitted limits of a loss map are rounded outward to,
#: so a bar reads 30-80 dB and two maps of like fields land on one window.
_LOSS_LIMIT_STEP_DB = 10.0


def _loss_limits(datasets) -> Tuple[Optional[float], Optional[float]]:
    """``(lo, hi)``: the colour limits of the loss maps drawing
    ``datasets``, ``(None, None)`` when none of them holds a level.

    Each map's levels — its finite cells, a no-energy cell (``±inf``)
    left out as on every dB view — are spanned by
    their :data:`_LOSS_LIMIT_PERCENTILES`; the limits are the lowest lower
    end and the highest upper end of those spans, rounded outward to a
    multiple of :data:`_LOSS_LIMIT_STEP_DB`. Several maps drawn to be
    compared therefore share the window that holds each one's own, whatever
    their grids' sizes. A level past the limits takes the end colour and
    the colorbar an arrow at that end; a no-energy cell takes
    ``style.NO_ENERGY_COLOR``; a NaN cell (outside the modelled domain)
    renders as the axes background."""
    spans = []
    for data in datasets:
        levels = np.asarray(np.ma.filled(np.ma.asarray(data, dtype=float),
                                         np.nan), dtype=float)
        levels = levels[np.isfinite(levels)]
        if levels.size:
            spans.append(np.percentile(levels, _LOSS_LIMIT_PERCENTILES))
    if not spans:
        return None, None
    step = _LOSS_LIMIT_STEP_DB
    lo = float(np.floor(min(span[0] for span in spans) / step) * step)
    hi = float(np.ceil(max(span[1] for span in spans) / step) * step)
    if hi <= lo:                    # one level, on a multiple of the step
        hi = lo + step
    return lo, hi


def _loss_limits_beside(vmin, vmax, datasets):
    """``(vmin, vmax)`` of loss maps drawing ``datasets``: the caller's
    limit at each end given, the fitted one (:func:`_loss_limits`) at each
    end left ``None``.

    The caller's limit is the end of the scale it was given as, and the
    free end lies one step of :data:`_LOSS_LIMIT_STEP_DB` beyond it at
    least. Where the levels would fit the free end closer, or on the wrong
    side — ``vmin=90`` on a map of 33-77 dB fits an upper limit of 80, and
    ``vmin=79.5`` would leave half a decibel of scale — it is put on the
    first multiple of the step that far out instead (90-100 dB, 79.5-90
    dB), so the scale is never drawn reversed, nor as a sliver. A free end
    with nothing to fit and no limit beside it stays ``None``."""
    lo, hi = _loss_limits(datasets)
    step = _LOSS_LIMIT_STEP_DB
    if vmin is None and vmax is not None and (lo is None
                                              or lo > vmax - step):
        lo = float(np.floor((vmax - step) / step) * step)
    if vmax is None and vmin is not None and (hi is None
                                              or hi < vmin + step):
        hi = float(np.ceil((vmin + step) / step) * step)
    return (lo if vmin is None else vmin, hi if vmax is None else vmax)


# Which kinds are losses is asked of ``quantities.is_loss``, never restated
# here, so ``Field.max`` and a 1-D cut always agree on which end is loud.


def _is_loss_view(field: Field, value: str) -> bool:
    """Whether the ``value`` view of ``field`` is a loss rather than a level.

    A loss runs backwards — the least of it is the loudest — which is why a
    1-D loss cut is drawn with its value axis increasing DOWNWARD, putting the
    loud end at the top. Two quantities read that way: transmission loss (the
    dB view of a ``pressure`` field) and OASS reverberation, whose stored
    numbers are a loss for the reason the registry gives
    (:attr:`~uacpy.core.results.quantities.Quantity.loss`). Every other dB
    view is a **level** (signal excess, ``level``) and more of a level is
    more, so it reads upward like any other quantity.

    Identifying a loss takes both the field and the view, exactly as
    :meth:`Field.max` documents: the dB view of a loss kind, whether stored as
    a real dB grid or derived from complex pressure. Every entry point that
    draws a value axis asks here, so one field cuts the same way through
    :func:`plot_field` and :func:`compare` alike."""
    return (value == 'dB' and is_loss(field.kind)
            and (field.is_complex or field.unit == 'dB'))


def _three_figures(value: float) -> str:
    """``value`` to three significant figures as a plain number: 47.37 is
    ``'47.4'``, and a value that ``%.3g`` would print with an exponent
    (999.6, a source at 1000 m: ``1e+03``) reads to the unit instead."""
    text = f"{value:.3g}"
    return f"{value:.0f}" if 'e+' in text else text


def _coordinate_value(name: str, value) -> str:
    """``'20 m'``: one value of the coordinate ``name`` in the unit its axis
    is drawn in — a range in km, a frequency of 1 kHz or more in kHz."""
    unit = _AXIS_LABELS.get(name, (name, ''))[1]
    value = float(value)
    if name == 'range':
        # Range axes are drawn in km everywhere (see _coord_axis), so a
        # range value reads in km too.
        return f"{_three_figures(m_to_km(value))} km"
    if unit == 'Hz' and abs(value) >= 1000:
        return f"{value / 1000.0:.2f} kHz"
    return f"{_three_figures(value)} {unit}".strip()


def _coordinate_caption(name: str, value) -> str:
    """``'Source depth = 20 m'``: one coordinate value named
    (:func:`_coordinate_value`)."""
    label = _AXIS_LABELS.get(name, (name, ''))[0]
    return f"{label} = {_coordinate_value(name, value)}"


#: Kinds of band-collapsed map that span their band rather than average it.
_BAND_SPANNING_KINDS = ('sound_exposure', 'peak_pressure')


def _band_span(band) -> str:
    """``'150-250 Hz'``: the two edges of a frequency band, in kHz from
    1 kHz."""
    lo, hi = float(band[0]), float(band[1])
    scale, tag = ((1000.0, 'kHz') if max(abs(lo), abs(hi)) >= 1000.0
                  else (1.0, 'Hz'))
    return f"{lo / scale:.3g}-{hi / scale:.3g} {tag}"


def _loss_map_title(field: Field) -> str:
    """The title a loss map takes when the caller gives none: what it is a
    map of, from what the field carries, ``'200 Hz · source 25 m'``.

    The frequency is the one drawn: the field's own when it has one, the
    band a band-collapsed map averages (``'150-250 Hz average'``), none
    when frequency is an axis of the map. The source is its depth, the
    count of a superposed total (``'3 sources'``), none when source depth
    is an axis. Every other pinned coordinate follows as
    :func:`_pinned_subtitle` captions it (``'Depth = 50 m'``). A part the
    field does not carry is left out; ``''`` when it carries none."""
    parts = []
    band = field.band
    if 'frequency' not in field.coords:
        frequencies = np.atleast_1d(
            field.frequencies if field.frequencies is not None else [])
        if band is not None and len(band) == 2:
            parts.append(f"{_band_span(band)} average")
        elif len(frequencies) == 1:
            parts.append(_coordinate_value('frequency', frequencies[0]))
    if 'source_depth' not in field.coords:
        depths = np.atleast_1d(field.source_depths)
        superposed = field.superposed_sources
        if superposed is not None and len(superposed['depths']) > 1:
            # A superposed total (:func:`_is_multi_source_total`).
            parts.append(f"{len(superposed['depths'])} sources")
        elif len(depths) == 1:
            parts.append(
                f"source {_coordinate_value('source_depth', depths[0])}")
    parts += [_coordinate_caption(name, v)
              for name, v in field.pinned.items()
              if name not in ('frequency', 'source_depth')]
    return " · ".join(parts)


def _pinned_subtitle(field: Field) -> str:
    if not field.pinned:
        return ''
    # A reduced map pins one frequency but AVERAGED a band, and the pinned
    # value is a centroid — so a 50 Hz and a 400 Hz average about the same
    # centre would caption identically, naming the one frequency the map is
    # not. ``band`` is what the reducers record for exactly this, so
    # the band wins over the pin when it is there.
    # An exposure or a peak integrates the band's energy, or reads its
    # loudest excursion, and is not an average over it: those maps are
    # captioned by the band they span, with the weighting an exposure was
    # taken under.
    band = field.band
    parts = []
    for name, v in field.pinned.items():
        if name == 'frequency' and band is not None and len(band) == 2:
            label, _unit = _AXIS_LABELS.get(name, (name, ''))
            span = _band_span(band)
            if field.kind in _BAND_SPANNING_KINDS:
                parts.append(f"{label} band {span}")
                if getattr(field, 'weighting', None):
                    parts.append(f"{field.weighting}-weighted")
            else:
                parts.append(f"{label} = {span} average")
        else:
            parts.append(_coordinate_caption(name, v))
    return ", ".join(parts)
