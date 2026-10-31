"""The value a view of a Field draws, and its labels: the views (dB, level,
magnitude, phase, envelope), their floors and fixed limits, the axis and
colorbar labels, and the captions of pinned coordinates."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from uacpy.core.acoustics.levels import no_energy_mask
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Field
from uacpy.core.results.quantities import is_loss, label as quantity_label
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


# Axis / colorbar label per ``value`` view, for the views whose label is fixed.
# ``'dB'`` is missing on purpose: its label comes from the field (see
# :func:`_value_label`), because the dB view of a signal-excess grid is not TL.
_VALUE_LABELS = {
    'level': '|H| (dB)',
    'magnitude': '|p|',
    'phase': 'Phase (rad)',
    'real': 'Re(p)',
    'imag': 'Im(p)',
}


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

    A time trace is linear pressure, not a level, so it defaults to the raw
    samples; so does every other real-valued field whose stored ``unit`` is
    not dB (a pressure snapshot in Pa, a detection probability in '1'), since
    real data has a dB view only when it already is one. Complex data and a
    real dB grid default to the dB view. The unit is read from the field,
    never inferred here. Shared so a panel drawn inside a composite figure
    labels itself with the same view ``plot_field`` would have picked on its
    own."""
    if 'time' in field.coords:
        return 'real'
    if not field.is_complex and field.unit != 'dB':
        return 'real'
    return 'dB'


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


#: The unit of the spectrum ``Field.to_transfer_function`` returns for a
#: received pressure trace: the received spectrum, source spectrum ×
#: channel transfer function (``quantities.py`` registers it as
#: 'Received spectrum (Pa·s)').
_SPECTRUM_PRODUCT_UNIT = 'Pa·s'


def _is_source_spectrum_product(field: Field) -> bool:
    """Whether ``field`` is the received spectrum of a received pressure
    trace (complex pressure in Pa·s), not a transfer function H."""
    return (field.kind == 'pressure' and field.is_complex
            and field.unit == _SPECTRUM_PRODUCT_UNIT)


def _value_label(field: Field, value: str, *, who: str = 'plot_field',
                 weightings=None) -> str:
    """Axis / colorbar label for the ``value`` view of ``field``.

    Split from :func:`_value_array` for callers that label a panel someone else
    drew (a composite figure's shared colorbar) and so must not build the array
    a second time to read its label. ``weightings`` is the list of distinct
    frequency weightings of several exposure fields sharing that axis; when
    they differ, the label names each of them rather than ``field``'s."""
    if value == 'dB':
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
        if _is_source_spectrum_product(field):
            # The transform of a received trace is the received spectrum,
            # source spectrum × channel transfer function, not H: its dB
            # view is its level (Field.dB), not a transmission loss.
            return ('Received spectrum level '
                    f'(dB re 1 {_SPECTRUM_PRODUCT_UNIT})')
        # The reference names a non-default one on the levels that carry it
        # (an SEL or peak map at ref=20 µPa); every other kind ignores it.
        label = quantity_label(field.kind,
                               'dB' if field.is_complex else field.unit,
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
    if value == 'level' and _is_source_spectrum_product(field):
        return f'Received spectrum level (dB re 1 {_SPECTRUM_PRODUCT_UNIT})'
    if value == 'magnitude' and _is_source_spectrum_product(field):
        # Its modulus is the received spectrum's, not a pressure's |p|: the
        # registry's caption.
        return quantity_label('pressure', _SPECTRUM_PRODUCT_UNIT)
    if value in ('magnitude', 'real', 'imag') and field.unit \
            and field.unit != 'dB':
        # A linear view is in the field's own unit, as a time trace's p(t)
        # (Pa) is.
        return f"{_VALUE_LABELS[value]} ({field.unit})"
    try:
        return _VALUE_LABELS[value]
    except KeyError:
        raise ConfigurationError(
            f"{who}: unknown value={value!r}; "
            "valid: 'dB', 'level', 'magnitude', 'phase', 'real', 'imag'"
        ) from None


def _value_array(field: Field, value: str, *,
                 who: str = 'plot_field') -> Tuple[np.ndarray, str]:
    """Return ``(array, axis_label)`` for ``value`` ∈ ``{'dB', 'level',
    'magnitude', 'phase', 'real', 'imag'}``."""
    label = _value_label(field, value, who=who)
    # Each refusal below is one ``Field.view`` also makes; it is made here
    # first so it names ``who``, the call the user made, where Field.view
    # names itself, and so it carries the plot-side remedy.
    if value in ('dB', 'level') and 'time' in field.coords:
        raise ConfigurationError(
            f"{who}: value={value!r} has no meaning on a time-domain "
            f"field — a trace is linear pressure, not a level. Use "
            f"value='real' (the samples), or .extract_tone(f) for a complex "
            f"narrowband field with a dB view.")
    if value == 'dB' and not field.is_complex and field.unit != 'dB':
        # Real data is a level only when its stored unit says so.
        raise ConfigurationError(
            f"{who}: value='dB' has no meaning on this field — its data "
            f"are real and in {field.unit!r}, not a level. Use value='real' "
            f"to draw the values themselves.")
    if value == 'level' and not field.is_complex:
        # Modulus in dB: 20·log10|H| = −TL (shares the floored dB conversion).
        # Complex only, for the same reason 'magnitude' is: ``.dB`` negates the
        # modulus of COMPLEX data, but hands back real data untouched
        # because it is already a level — so negating that flips a level
        # rather than converting one. On signal excess, where the sign is
        # the meaning, -20 dB (undetectable) plotted as +20.
        raise ConfigurationError(
            f"{who}: value={value!r} requires complex data; this "
            f"field is real and already a level, so its dB view is "
            f"value='dB'.")
    if value in ('magnitude', 'phase', 'imag') and not field.is_complex:
        raise ConfigurationError(
            f"{who}: value={value!r} requires complex data.")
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
    """``levels_dB`` as floats with its no-energy marker samples
    (:func:`~uacpy.core.acoustics.levels.no_energy_mask`, the ±600 dB of a
    sample no energy reached) set to NaN, for a line or bar plotter.

    The marker is not a level, so a line breaks there instead of plunging to
    ±600 dB, and the sample takes no part in the fitted axis — the line
    plots' counterpart of the grey no-energy cells of a dB heatmap. Display
    only: the result keeps its value."""
    levels = np.array(np.ma.filled(np.ma.asarray(levels_dB, dtype=float),
                                   np.nan), dtype=float)
    levels[no_energy_mask(levels)] = np.nan
    return levels


# Fixed TL colour scale used everywhere TL is drawn: ``vmin = 20 dB`` →
# ``vmax = 120 dB``. A fixed scale keeps TL panels directly comparable across
# models / frequencies / runs. A real loss past it takes the end colour and
# the colorbar an arrow at that end; a no-energy cell (the 600 dB marker, e.g.
# a Bellhop cell no beam reached) takes ``style.NO_ENERGY_COLOR``; a NaN cell
# (outside the modelled domain) renders as the axes background.
_TL_LIMITS: Tuple[float, float] = (20.0, 120.0)


# Which kinds are losses is asked of ``quantities.is_loss``, never restated
# here, so ``Field.max`` and a 1-D cut always agree on which end is loud.


def _is_loss_view(field: Field, value: str) -> bool:
    """Whether the ``value`` view of ``field`` is a loss rather than a level.

    A loss runs backwards — the least of it is the loudest — which is why a
    1-D loss cut is drawn with its value axis increasing DOWNWARD, putting the
    loud end at the top. Two quantities read that way: transmission loss (the
    dB view of a ``pressure`` field) and OASS reverberation, whose stored
    numbers are a loss for the reason ``quantities.LOSS_KINDS`` gives. Every other dB
    view is a **level** (signal excess, ``level``) and more of a level is
    more, so it reads upward like any other quantity.

    Identifying a loss takes both the field and the view, exactly as
    :meth:`Field.max` documents: the dB view of a loss kind, whether stored as
    a real dB grid or derived from complex pressure. Every entry point that
    draws a value axis asks here, so one field cuts the same way through
    :func:`plot_field` and :func:`compare` alike. A received spectrum
    (Pa·s) is a level: its dB view is ``+20·log10|data|``."""
    return (value == 'dB' and is_loss(field.kind)
            and (field.is_complex or field.unit == 'dB')
            and not _is_source_spectrum_product(field))


def _coordinate_caption(name: str, value) -> str:
    """``'Source depth = 20 m'``: one coordinate value named and in the unit
    its axis is drawn in — a range in km, a frequency of 1 kHz or more in
    kHz."""
    label, unit = _AXIS_LABELS.get(name, (name, ''))
    value = float(value)
    if name == 'range':
        # Range axes are drawn in km everywhere (see _coord_axis), so a
        # range value reads in km too.
        return f"{label} = {m_to_km(value):.3g} km"
    if unit == 'Hz' and abs(value) >= 1000:
        return f"{label} = {value / 1000.0:.2f} kHz"
    return f"{label} = {value:.3g} {unit}".strip()


#: Kinds of band-collapsed map that span their band rather than average it.
_BAND_SPANNING_KINDS = ('sound_exposure', 'peak_pressure')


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
            lo, hi = float(band[0]), float(band[1])
            scale, tag = ((1000.0, 'kHz') if max(abs(lo), abs(hi)) >= 1000.0
                          else (1.0, 'Hz'))
            span = f"{lo / scale:.3g}-{hi / scale:.3g} {tag}"
            if field.kind in _BAND_SPANNING_KINDS:
                parts.append(f"{label} band {span}")
                if getattr(field, 'weighting', None):
                    parts.append(f"{field.weighting}-weighted")
            else:
                parts.append(f"{label} = {span} average")
        else:
            parts.append(_coordinate_caption(name, v))
    return ", ".join(parts)
