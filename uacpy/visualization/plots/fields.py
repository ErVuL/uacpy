"""Field plotters: auto-shape heatmaps/line cuts, signal excess, detection probability, and the compare/compare_models overlays."""

from __future__ import annotations

import inspect

import numpy as np
import matplotlib.collections as _mcoll
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from typing import Optional, Sequence, Tuple

from uacpy.core.bathymetry import mask_below_seafloor
from uacpy.core.environment import Environment
from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning,
)
from uacpy.core.results.metrics import same_grid
from uacpy.core.results import Field, Result
from uacpy.core.results._superposition import split_source_depths
from uacpy.core.results.quantities import (
    is_loss, label as quantity_label, quantity)
from uacpy.core.units import m_to_km
from uacpy.visualization.style import (cmap_for_field, reversed_cmap,
                                      LINEAR_VIEW_COLORMAP,
                                      NO_ENERGY_COLOR, PHASE_COLORMAP,
                                      PROBABILITY_COLORMAP,
                                      FIELD_SPREAD_COLORMAP,
                                      FIELD_SPREAD_EMPTY_COLOR,
                                      DETECTED_COLOR)
from uacpy.visualization.plots.signal import _draw_frf_pair
from uacpy.visualization.plots._credits import _draw_result_credit
from uacpy.visualization.plots._figure import (_axes_colorbar, _axes_pair,
                                               _colorbar_extend,
                                               fig_ax, _grid_colorbar,
                                               _grid_figure, invert_yaxis_once,
                                               _label_shared_x_outer,
                                               _mark_keywords_not_taken,
                                               _plot_warn, _title_or,
                                               typed_plot_error)
from uacpy.visualization.plots._grids import (_cell_edges, _geographic_axes,
                                              _unwrap_lon_axis)
from uacpy.visualization.plots._inputs import (
    _checked_decimation, _checked_dynamic_range_dB,
    _refuse_receiver_decimation)
from uacpy.visualization.plots._overlays import (_draw_geometry,
                                                 _overlay_seafloor)
from uacpy.visualization.plots._values import (_coord_axis, _coord_label,
                                               _coordinate_caption,
                                               _default_value,
                                               _ENVELOPE_DYNAMIC_RANGE_DB,
                                               _ENVELOPE_VALUES,
                                               _envelope_view, _is_dB_form,
                                               _is_loss_view,
                                               _loss_limits_beside,
                                               _loss_map_title,
                                               _no_energy_as_gap,
                                               NULL_FLOOR_DB, _pinned_subtitle,
                                               _time_trace_label,
                                               _value_array, _value_label)


# Which of ``plot_field``'s knobs each of its three render branches reads.
# Anything a branch does not read is rejected instead of silently dropped.
_HEATMAP_ONLY = ('vmin', 'vmax', 'cmap', 'show_colorbar', 'contours')
# The environment and the run geometry can only be drawn over a physical
# (depth, range) cross-section, so they key on the axes, not just the branch.
_CROSS_SECTION_ONLY = ('env', 'source', 'receiver', 'seabed',
                       'receiver_depth_decimation',
                       'receiver_range_decimation')

#: How the ``env=`` seafloor is drawn over a (depth, range) map: the
#: sediment filled over the values below it (the default, as the Acoustics
#: Toolbox ``plotbty.m`` fills it), or the boundary line alone, so a field
#: computed into the sediment stays visible.
_SEABED_STYLES = ('fill', 'line')
_STACKED_ONLY = ('stack_offset', 'normalize')
_BRANCH_UNUSED = {
    'heatmap': ('label',) + _STACKED_ONLY,
    'line': _HEATMAP_ONLY + _CROSS_SECTION_ONLY + _STACKED_ONLY,
    'stacked': _HEATMAP_ONLY + _CROSS_SECTION_ONLY + ('label',),
}

#: How the stacked-traces view scales each trace: to its own peak (the
#: record-section reading, which keeps moveout visible on a spreading
#: field) or by one global factor (true relative amplitudes).
_STACK_NORMALIZATIONS = ('trace', 'global')
_BRANCH_DESCRIPTION = {
    'heatmap': 'a 2-D heatmap',
    'line': 'a 1-D line cut',
    'stacked': 'the stacked-traces view',
    'other_heatmap': 'a heatmap that is not a (depth, range) cross-section',
}

# Contour-label unit, keyed by ``value``. Linear pressure ('magnitude', 'real',
# 'imag') carries no unit, so its labels are bare numbers.
_CONTOUR_FMT = {'dB': '%g dB', 'level': '%g dB', 'phase': '%g rad'}
_CONTOUR_UNIT = {'dB': ' dB', 'level': ' dB', 'phase': ' rad'}

# ``value`` modes that render a dB view of the quantity, and so take its dB
# colormap (``cmap_for_field(kind, dB=True)``). Every other mode is a linear
# view: 'real' takes ``cmap_for_field(kind, dB=False)``, one signed colormap
# (``style.LINEAR_VIEW_COLORMAP``) but for a kind the registry gives a scale
# class (an angle, a vector length, an energy density:
# ``style.LINEAR_VIEW_COLORMAPS``), 'imag', signed whatever the quantity, the
# signed one, and 'magnitude' the ordered map 'level' takes.
# ``plot_field`` and ``compare_models`` both key on this, so one field renders
# the same through either entry point.
_DB_VALUES = ('dB', 'level')

#: Largest receiver-marker size on a (depth, range) heatmap: the TL map and
#: the sonar maps draw the same lattice at the same size.
_HEATMAP_MAX_MARKERSIZE = 6

#: Views that draw the carrier itself rather than its envelope, so a grid
#: coarser than half a wavelength draws structure the field does not have.
#: ``Field.check_sampling('phase')`` is the check; it is keyed here so
#: ``plot_field`` and ``compare`` cannot drift on which views need it.
_PHASE_VALUES = ('phase', 'real', 'imag')

# Fraction of its reference span that a length-1 axis's heatmap band occupies.
_SINGLETON_BAND_FRACTION = 0.02

#: ``gid`` of the mesh that paints a heatmap's no-energy cells
#: (:func:`_draw_no_energy_cells`), so a colorbar or a scale check reading a
#: panel's value mesh passes over it.
_NO_ENERGY_GID = 'uacpy-no-energy'

#: ``gid`` of the value mesh of a loss map whose colour limits were fitted
#: to its own levels (the caller gave neither), so :func:`shared_colorbar`
#: knows the panels it may put on one scale from the ones a caller pinned.
_FITTED_LIMITS_GID = 'uacpy-fitted-limits'


@typed_plot_error
def plot_field(
    field: Field,
    ax=None,
    *,
    env: Optional[Environment] = None,
    source=None,
    receiver=None,
    receiver_depth_decimation: Optional[int] = None,
    receiver_range_decimation: Optional[int] = None,
    seabed: Optional[str] = None,
    value: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: Optional[str] = None,
    title: Optional[str] = None,
    label: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
    stacked: bool = False,
    stack_offset: Optional[float] = None,
    normalize: Optional[str] = None,
    show_colorbar: Optional[bool] = None,
    contours: Optional[Sequence[float]] = None,
    **mpl_kw,
):
    """Plot a Field by its shape: one axis of several values a line, two a heatmap.

    Parameters
    ----------
    field : Field
        One or two axes of several values; slice first (``.at``, ``.isel``).
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    env : Environment, optional
        Draws the seafloor over the map. Default is None.
    source : Source, optional
        Sources to mark. Default is None.
    receiver : Receiver, optional
        Receivers to mark. Default is None.
    receiver_depth_decimation : int, optional
        Mark every n-th receiver depth. Default is None: thinned to fit.
    receiver_range_decimation : int, optional
        Mark every n-th receiver range. Default is None: thinned to fit.
    seabed : {'fill', 'line'}, optional
        How the ``env`` seafloor is drawn. Default is None: ``'fill'``.
    value : str, optional
        ``'dB'``, ``'level'``, ``'magnitude'``, ``'phase'``, ``'real'``,
        ``'imag'``, ``'envelope'``, ``'envelope_dB'``. Default is None:
        ``'real'`` for a time series or real non-dB field, else ``'dB'``.
    vmin : float, optional
        Lower colour limit; ``clim=(lo, hi)`` sets both. Default is None: fitted.
    vmax : float, optional
        Upper colour limit. Default is None: fitted.
    cmap : str, optional
        Colormap. Default is None: the quantity's.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    label : str, optional
        Legend label, adding a legend. Default is None.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 5).
    stacked : bool, optional
        A 2-D field with a ``'time'`` axis as offset traces. Default is False.
    stack_offset : float, optional
        Offset between stacked traces. Default is None: twice the largest amplitude.
    normalize : {'trace', 'global'}, optional
        Stacked traces scaled each to its peak, or all alike. Default is None:
        ``'trace'``.
    show_colorbar : bool, optional
        Draw the colorbar. Default is None: drawn.
    contours : sequence of float, optional
        Levels contoured over a heatmap, in the view's unit. Default is None.
    **mpl_kw
        Matplotlib keywords for the line or ``pcolormesh``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        ``plot.keyword_unused`` (a keyword the view cannot use),
        ``plot.too_many_axes`` (over two axes), ``count.not_whole`` (a
        decimation below 1 or not whole); without a code: ``seabed`` without
        ``env``, ``clim`` beside ``vmin`` or ``vmax``, a bool or non-finite
        ``contours``, an envelope of anything but one real trace, and input
        or a keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    NumericsWarning
        A contour level outside the map's range, or a one-sample axis: not drawn.

    See Also
    --------
    uacpy.plot.compare : 1-D cuts overlaid.
    uacpy.plot.compare_models : Heatmaps on one colour scale.
    uacpy.plot.draw_contours : Another Field's contours over the map.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> field = uacpy.analytic.lloyd_mirror(source, receiver)
    >>> fig, ax = uacpy.plot.plot_field(field)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Range (km)', 'Depth (m)')
    >>> plt.show()
    """
    return _draw_field(
        field, ax, who='plot_field', env=env, source=source,
        receiver=receiver,
        receiver_depth_decimation=receiver_depth_decimation,
        receiver_range_decimation=receiver_range_decimation, seabed=seabed, value=value, vmin=vmin, vmax=vmax,
        cmap=cmap,
        title=title, label=label, figsize=figsize, stacked=stacked,
        stack_offset=stack_offset, normalize=normalize,
        show_colorbar=show_colorbar, contours=contours, **mpl_kw)


@typed_plot_error(who=lambda *args, who, **kwargs: who,
                  keywords_of=(plot_field,))
def _plot_field_as(field, env: Optional[Environment] = None, *, who: str,
                   **kwargs):
    """:func:`plot_field` as :func:`plot_result` draws a Field, each
    refusal naming ``who``, the call the user made (``Field.plot``)."""
    return _draw_field(field, kwargs.pop('ax', None), who=who, env=env,
                       **kwargs)


def _drop_singleton_axes(field, *, keep_cross_section=False):
    """``field`` with its length-1 axes moved onto ``.pinned``.

    A length-1 axis has no neighbours for ``shading='nearest'`` to build cell
    edges from, so every heatmap quad collapses to zero extent and the panel
    renders empty — indistinguishable from an all-NaN field. Models pass the
    receiver axes through verbatim and ``Receiver`` keeps a scalar as a
    length-1 array, so a single-receiver-depth run reaches this. Dropping the
    singleton axes makes a ``(1, n)`` field the 1-D cut it is. At least one
    axis is always kept.

    ``keep_cross_section`` keeps a ``(depth, range)`` plane whole: an
    ``env`` / ``source`` / ``receiver`` overlay draws over that plane, and a
    line cut would leave it nowhere to go. ``_plot_field_2d`` gives the
    surviving length-1 axis an explicit cell band so the row still renders.

    Shared by :func:`plot_field`, :func:`compare` and :func:`compare_models`,
    so one field reduces to the same shape through each of them."""
    for axis in ('source_depth', 'frequency', 'depth', 'range', 'time'):
        if len(field.coords) <= 1:
            break
        if keep_cross_section and list(field.coords) == ['depth', 'range']:
            break
        if axis in field.coords and field.coords[axis].size == 1:
            field = field.isel(**{axis: 0})
    return field


def _draw_field(field, ax=None, *, who, env=None, source=None, receiver=None,
                receiver_depth_decimation=None,
                receiver_range_decimation=None, seabed=None, value=None, vmin=None, vmax=None, cmap=None, title=None,
                label=None, figsize=(10, 5), stacked=False, stack_offset=None,
                normalize=None, show_colorbar=None, contours=None,
                level_floor_dB=None, **mpl_kw):
    """The body of :func:`plot_field`, with ``who`` naming the public call a
    refusal is reported against: ``compare_models`` and
    ``plot_field_difference`` draw their panels here, and a refusal from one
    of their panels names them, not a ``plot_field`` the user never called.
    ``level_floor_dB`` floors a line cut's ``'level'`` view that far below
    its peak (:func:`plot_transfer_function`'s magnitude panel). Each panel
    adds its field's model, and the data sources of ``env``, to the figure's
    credit footnote."""
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"{who}: expected Field, got {type(field).__name__}."
        )

    if not stacked:
        field = _drop_singleton_axes(
            field, keep_cross_section=(env is not None or source is not None
                                       or receiver is not None))
    else:
        # A run's length-1 axes (one receiver depth) leave the (offset,
        # time) panel the stacked view draws; a 2-D field keeps both axes,
        # so one trace still draws.
        for axis in [a for a in field.coords
                     if a != 'time' and field.coords[a].size == 1]:
            if len(field.coords) > 2:
                field = field.isel(**{axis: 0})

    if value is None:
        value = _default_value(field)
    if value in _PHASE_VALUES:
        field._check_sampling('phase', f"{who}(value={value!r})")
    if value in _ENVELOPE_VALUES:
        arr, value_label = _trace_envelope(field, value, who=who)
    else:
        arr, value_label = _value_array(field, value, who=who)
    axes_present = list(field.coords)
    n_axes = len(axes_present)

    if stacked:
        if n_axes != 2 or 'time' not in axes_present:
            raise ConfigurationError(
                f"{who}(stacked=True): requires a 2-D field with a "
                f"'time' axis; got coords {axes_present}.",
                remediation="Take one value of the other axes first, e.g. "
                            "field.at(depth=...), so (offset, time) "
                            "remains.")
        branch = 'stacked'
    elif n_axes == 1:
        branch = 'line'
    elif n_axes == 2:
        branch = 'heatmap'
    else:
        raise ConfigurationError(
            f"{who}: cannot plot a {n_axes}-axis field (coords "
            f"{axes_present}); slice it first with .at(...) / .isel(...) "
            "so 1 or 2 axes remain.",
            code='plot.too_many_axes', parameter='field')

    supplied = {'vmin': vmin, 'vmax': vmax, 'cmap': cmap, 'label': label,
                'show_colorbar': show_colorbar, 'contours': contours,
                'stack_offset': stack_offset, 'normalize': normalize,
                'env': env, 'source': source, 'receiver': receiver,
                'seabed': seabed,
                'receiver_depth_decimation': receiver_depth_decimation,
                'receiver_range_decimation': receiver_range_decimation}
    reject_branch = branch
    unused = list(_BRANCH_UNUSED[branch])
    if branch == 'heatmap' and axes_present != ['depth', 'range']:
        reject_branch = 'other_heatmap'
        unused += list(_CROSS_SECTION_ONLY)
    not_taken = tuple(unused)
    unused = [k for k in unused if supplied[k] is not None]
    if unused:
        raise ConfigurationError(
            f"{who}: {', '.join(f'{k}=' for k in unused)} has no effect on "
            f"{_BRANCH_DESCRIPTION[reject_branch]} (coords {axes_present}). "
            f"{', '.join(f'{k}=' for k in _HEATMAP_ONLY)} apply to the 2-D "
            f"heatmap, {', '.join(f'{k}=' for k in _CROSS_SECTION_ONLY)} to a "
            "(depth, range) cross-section, label= to the 1-D line "
            "cut, stack_offset= and normalize= to stacked=True.",
            code='plot.keyword_unused', parameter=unused[0])
    if seabed is not None:
        if seabed not in _SEABED_STYLES:
            raise ConfigurationError(
                f"{who}: seabed={seabed!r} is not one of "
                f"{list(_SEABED_STYLES)}.",
                remediation="seabed='fill' covers the values below the "
                            "seafloor (the default); seabed='line' draws "
                            "the seafloor as a line over them.")
        if env is None:
            raise ConfigurationError(
                f"{who}: seabed= says how the env= seafloor is drawn, and "
                f"no env= was given.",
                remediation="Pass env= with it, or leave seabed unset.")
    depth_every = _checked_decimation(who, 'receiver_depth_decimation',
                                      receiver_depth_decimation)
    range_every = _checked_decimation(who, 'receiver_range_decimation',
                                      receiver_range_decimation)
    if receiver is None:
        _refuse_receiver_decimation(
            who, "no receiver= was given",
            receiver_depth_decimation=depth_every,
            receiver_range_decimation=range_every)
    if branch == 'stacked':
        normalize = 'trace' if normalize is None else normalize
        if normalize not in _STACK_NORMALIZATIONS:
            raise ConfigurationError(
                f"{who}: normalize={normalize!r} is not one of "
                f"{list(_STACK_NORMALIZATIONS)}.",
                remediation="normalize='trace' scales each trace to its own "
                            "peak; normalize='global' keeps true amplitudes.")
    try:
        if branch == 'stacked':
            fig, ax_out = _plot_field_stacked(
                field, arr, axes_present, ax=ax, title=title,
                figsize=figsize, offset=stack_offset, normalize=normalize,
                **mpl_kw,
            )
        elif branch == 'line':
            fig, ax_out = _plot_field_1d(
                field, arr, value_label, axes_present[0], value,
                ax=ax, title=title, label=label, figsize=figsize,
                level_floor_dB=level_floor_dB, **mpl_kw,
            )
        else:
            vmin, vmax = _limits_with_clim(who, vmin, vmax, mpl_kw)
            fig, ax_out = _plot_field_2d(
                field, arr, value_label, axes_present,
                ax=ax, env=env, source=source, receiver=receiver,
                receiver_depth_every=depth_every,
                receiver_range_every=range_every, seabed=seabed,
                vmin=vmin, vmax=vmax, cmap=cmap, value=value, title=title,
                figsize=figsize,
                show_colorbar=True if show_colorbar is None else show_colorbar,
                contours=contours, who=who, **mpl_kw,
            )
    except AttributeError as exc:
        # A keyword matplotlib refused is worded by the plotter the user
        # called; it is told the ones this view refuses itself.
        _mark_keywords_not_taken(exc, not_taken)
        raise
    _label_shared_x_outer(ax_out)
    _draw_result_credit(fig, field, env=env)
    return fig, ax_out


def _trace_envelope(field, value, *, who):
    """``(array, axis_label)``: the ``value`` envelope view of a time trace,
    the view :func:`plot_waveform` draws of the same samples
    (:func:`_envelope_view`; the dB view re the trace's peak, floored
    :data:`_ENVELOPE_DYNAMIC_RANGE_DB` below it)."""
    axes = list(field.coords)
    if axes != ['time'] or field.is_complex:
        raise ConfigurationError(
            f"{who}: value={value!r} is the envelope of one real time "
            f"trace, a Field over 'time' alone; got "
            f"{'complex data on ' if field.is_complex else ''}coords {axes}.",
            remediation=("Draw this field's own views (value='dB', "
                         "'real' …): the envelope views are a time trace's."
                         if 'time' not in axes else
                         "Pass the real trace (Field.to_time_trace returns "
                         "one)." if field.is_complex else
                         "Cut one trace first, e.g. "
                         "record.at(range=r).plot(value='envelope')."))
    y, label, _ = _envelope_view(np.asarray(field.data, dtype=float).ravel(),
                                 value, who=who)
    if value == 'envelope' and field.unit:
        label = f"{label} ({field.unit})"
    return y, label


def _plot_field_stacked(
    field, arr, axes_present, *, ax, title, figsize, offset, normalize,
    **mpl_kw,
):
    """Render a 2-D ``(X, time)`` Field as stacked offset traces, each
    scaled to its own peak (``normalize='trace'``) or all by one factor
    (``'global'``)."""
    time_pos = axes_present.index('time')
    other_axis = axes_present[1 - time_pos]
    if time_pos == 0:
        traces = arr.T  # (n_other, n_t)
    else:
        traces = arr  # already (n_other, n_t)
    if normalize == 'trace':
        # A silent trace stays a flat line rather than dividing by zero.
        peaks = np.max(np.abs(traces), axis=-1, keepdims=True)
        traces = traces / np.where(peaks > 0, peaks, 1.0)
    # Through _coord_axis so a range axis reads in km here too — every other
    # view of the same axis is labelled that way.
    other_coord, other_label = _coord_axis(field.coords[other_axis], other_axis)
    time = field.coords['time']

    if offset is None:
        peak = float(np.max(np.abs(traces))) if traces.size else 1.0
        offset = 2.0 * peak if peak > 0 else 1.0

    # A depth stack runs downward, as every other depth axis does; a range
    # stack keeps offset increasing upward, the record-section convention.
    # The stack direction is the sign of the baselines, not an inverted
    # axis, so a positive pressure points up in both.
    step_offset = -offset if other_axis.endswith('depth') else offset

    fig, ax = fig_ax(ax, figsize)
    # setdefault, not a positional style: passing linewidth= through **mpl_kw
    # would otherwise collide with the hardcoded one and raise a raw TypeError.
    # One colour: the position in the stack already says which trace is
    # which, and a cycling colour would encode nothing.
    mpl_kw.setdefault('linewidth', 0.8)
    mpl_kw.setdefault('color', 'k')
    for i, c in enumerate(other_coord):
        ax.plot(time, traces[i] + i * step_offset, **mpl_kw)
    ax.set_xlabel(_coord_label('time', field))
    ax.set_ylabel(other_label + (' (stacked, each trace to its peak)'
                                 if normalize == 'trace' else ' (stacked)'))
    # One tick per trace is unreadable the moment a stack is more than a
    # couple of dozen deep: at 60 ranges the labels overprint into a solid
    # black smear down the axis, and a documented receiver grid runs to
    # hundreds. Label every ``step``-th trace instead, the same ~12-label
    # stride ``plot_band_levels`` uses on its band axis. Every trace is
    # still drawn; only the labelling is thinned.
    step = max(1, len(other_coord) // 12)
    shown = range(0, len(other_coord), step)
    ax.set_yticks([i * step_offset for i in shown])
    ax.set_yticklabels(_stack_tick_labels([float(other_coord[i])
                                           for i in shown]))
    ax.grid(True, alpha=0.3)
    # The caption the line and map views draw: the pinned axes.
    caption = _title_or(title, _pinned_subtitle(field))
    if caption:
        ax.set_title(caption)
    return fig, ax


#: Most decimals a stacked-trace label is written with to read its value
#: back exactly (uacpy guidance); values that need more are no short
#: decimal, and take the spacing rule of :func:`_stack_tick_labels`.
_STACK_LABEL_MAX_DECIMALS = 4

#: Most decimals the spacing rule of :func:`_stack_tick_labels` writes to
#: tell neighbouring labels apart (uacpy guidance). It separates labels
#: rather than reading a value back exactly, so it may go past
#: :data:`_STACK_LABEL_MAX_DECIMALS`. Traces closer than a millionth of the
#: axis unit share a label.
_STACK_LABEL_MAX_SPACING_DECIMALS = 6


def _stack_tick_labels(values):
    """Tick labels of a stacked-trace axis, all with one number of decimals:
    the fewest at which every labelled value reads back to itself (traces at
    0.5, 1.625, 2.75 km read 0.500, 1.625, 2.750). Values that are no short
    decimal (a 0.409 km step) take as many decimals as the spacing of the
    labelled traces needs, one more until no two labels read alike."""
    values = np.asarray(values, dtype=float)
    tolerance = (1e-9 * max(1.0, float(np.max(np.abs(values))))
                 if values.size else 0.0)
    for decimals in range(_STACK_LABEL_MAX_DECIMALS + 1):
        if np.all(np.abs(np.round(values, decimals) - values) <= tolerance):
            return [f"{v:.{decimals}f}" for v in values]
    gaps = np.abs(np.diff(values))
    gaps = gaps[gaps > 0]
    decimals = (max(0, int(np.ceil(-np.log10(gaps.min()))))
                if gaps.size else 0)
    labels = [f"{v:.{decimals}f}" for v in values]
    while (len(set(labels)) < len(labels)
           and decimals < _STACK_LABEL_MAX_SPACING_DECIMALS):
        decimals += 1
        labels = [f"{v:.{decimals}f}" for v in values]
    return labels


def _plot_field_1d(
    field, arr, value_label, axis_name, value,
    *, ax, title, label, figsize, level_floor_dB=None, shade_detected=True,
    **mpl_kw,
):
    fig, ax = fig_ax(ax, figsize)
    coord = field.coords[axis_name]
    vals = np.asarray(arr).ravel()
    if value in _DB_VALUES:
        vals = _no_energy_as_gap(vals)
    if (value == 'level' and level_floor_dB is not None
            and np.isfinite(vals).any()):
        # A null drawn on a floor this far below the peak: the null policy
        # of the |H| dB line plotters (``_floored_dB``). The no-energy gap
        # stays a gap (NaN passes through np.maximum).
        vals = np.maximum(vals, np.nanmax(vals) - level_floor_dB)
    # A line through one sample has nothing to join, so it draws nothing at all.
    # Give a single-sample cut a marker so the value is visible.
    if vals.size == 1:
        mpl_kw.setdefault('marker', 'o')
    if axis_name == 'depth':
        # Depth cut: depth on the Y axis increasing downward (oceanographic
        # convention, consistent with the 2-D views), value on X.
        line, = ax.plot(vals, coord, label=label, **mpl_kw)
        ax.set_xlabel(value_label)
        ax.set_ylabel(_coord_label('depth'))
        invert_yaxis_once(ax)
    else:
        # Range / frequency cut: coordinate on X, value on Y. For a loss
        # (TL, reverberation), put the louder (smaller-dB) end at the top.
        x_plot, x_label = _coord_axis(coord, axis_name, field)
        line, = ax.plot(x_plot, vals, label=label, **mpl_kw)
        ax.set_xlabel(x_label)
        ax.set_ylabel(value_label)
        if _is_loss_view(field, value):
            invert_yaxis_once(ax)
        if value == 'envelope_dB':
            ax.set_ylim(-_ENVELOPE_DYNAMIC_RANGE_DB, None)
    marked = (field.kind == 'signal_excess' and _is_dB_form(field, value)
              and axis_name == 'range')
    if marked:
        _mark_detection(ax, np.asarray(coord, dtype=float), vals,
                        shade=shade_detected)
    elif (field.kind == 'probability_of_detection' and axis_name == 'range'
          and not any(line.get_label() == _P_D_HALF_LABEL
                      for line in ax.lines)):
        # The same boundary on a P_D cut: Urick's transition curve gives
        # P_D = 0.5 on SE = 0 (sonar.transition_probability).
        ax.axhline(0.5, color='black', linewidth=1.0, linestyle='--',
                   label=_P_D_HALF_LABEL)
        marked = True
    ax.grid(True, alpha=0.3)
    if title is not None:
        ax.set_title(title)
    else:
        pin_text = _pinned_subtitle(field)
        if pin_text:
            ax.set_title(pin_text)
    if label or marked:
        ax.legend()
    return fig, ax


#: The legend entry of the P_D = 0.5 line on a detection-probability cut.
_P_D_HALF_LABEL = 'P_D = 0.5 (SE = 0 dB)'


def _mark_detection(ax, ranges, signal_excess_dB, *, shade=True):
    """The detection threshold and the detection ranges on a signal-excess
    curve against range: the SE = 0 dB line, and the ranges where the
    signal excess is non-negative shaded, as Etter, *Underwater Acoustic
    Modeling and Simulation*, Fig. 11.10 marks them ("detection ranges are
    indicated by regions of positive signal excess"). The regions are
    :func:`uacpy.sonar.detection_annuli` of the curve drawn, so a convergence
    zone beyond a shadow is a second region. The line is drawn once per
    axes; ``shade=False`` leaves the regions out (several curves on one
    axes would shade over one another with nothing to tell them apart)."""
    from uacpy.sonar import detection_annuli
    if not any(line.get_label() == 'SE = 0 dB' for line in ax.lines):
        ax.axhline(0.0, color='black', linewidth=1.0, linestyle='--',
                   label='SE = 0 dB')
    if not shade:
        return
    annuli = detection_annuli(ranges, signal_excess_dB=signal_excess_dB)
    for index, (start, end) in enumerate(annuli):
        ax.axvspan(m_to_km(start), m_to_km(end), color=DETECTED_COLOR,
                   alpha=0.15, linewidth=0,
                   label='detected (SE ≥ 0)' if index == 0 else None)


def _seafloor_depth_km(env, r_km):
    """Seafloor depth (m) under ranges ``r_km`` (km), the polyline the overlay
    draws: linear between bathymetry samples, constant beyond them."""
    if env.bathymetry.varies_with_range:
        return np.interp(r_km, m_to_km(env.bathymetry.ranges),
                         env.bathymetry.depths)
    return np.full(np.shape(r_km), float(env.depth))


def _extend_water_cells_to_seafloor(ax, mesh, x_km, depths, Z, env,
                                    marked=None):
    """Carry each range column's deepest water cell down to the seabed line.

    A model masks a receiver whose centre lies below the seafloor, and each
    drawn cell reaches only half a depth step past its centre, so where the
    seabed falls between the last water centre and the masked one the strip
    down to the drawn seabed line is painted blank. Per column, the deepest
    finite cell above a masked one is extended as a polygon from its lower
    edge down to the seabed line, never past the masked cell's centre, in the
    cell's own value and on the mesh's colormap and norm — only for a column
    whose seabed, at its own range, lies above that centre, so a NaN cell in
    mid-water keeps its whole footprint blank. A no-energy cell
    (``marked``, NaN in ``Z``) is a water cell too, and its strip takes
    the cell's own colour (:func:`_past_scale_colormap`). Nothing is drawn
    for a column with no masked cell under its water (a receiver grid that
    stops above the seabed stays where it stops), and no masked value is
    drawn."""
    x_km = np.asarray(x_km, dtype=float)
    depths = np.asarray(depths, dtype=float)
    Z = np.ma.filled(np.ma.masked_invalid(np.asarray(Z, dtype=float)),
                     np.nan)
    if x_km.size < 2 or depths.size < 2 or np.any(np.diff(depths) <= 0):
        return None
    marked = np.zeros(Z.shape) if marked is None else marked
    x_edges = _cell_edges(x_km, 0.0)
    z_edges = _cell_edges(depths, 0.0)
    bathy_km = (m_to_km(np.asarray(env.bathymetry.ranges, dtype=float))
                if env.bathymetry.varies_with_range else np.array([]))
    polygons, values, no_energy, colours = [], [], [], []
    past_scale = _past_scale_colormap(mesh)
    for j in range(x_km.size):
        water = np.flatnonzero(np.isfinite(Z[:, j]) | (marked[:, j] != 0))
        if water.size == 0 or water[-1] + 1 >= depths.size:
            continue
        i = water[-1]
        top, floor = z_edges[i + 1], depths[i + 1]
        xl, xr = x_edges[j], x_edges[j + 1]
        xs = np.concatenate(([xl], bathy_km[(bathy_km > xl) & (bathy_km < xr)],
                             [xr]))
        # Only a cell masked because its centre is under the seabed at the
        # column's own range (where the model decided it): a seabed below
        # that centre makes it a water sample the model gave no value (a
        # mid-water NaN), whose footprint stays blank.
        if not float(_seafloor_depth_km(env, x_km[j])) < floor:
            continue
        bottom = np.clip(_seafloor_depth_km(env, xs), top, floor)
        if not np.any(bottom > top):
            continue
        strip = np.column_stack((
            np.concatenate(([xl, xr], xs[::-1])),
            np.concatenate(([top, top], bottom[::-1]))))
        if marked[i, j]:
            no_energy.append(strip)
            colours.append(past_scale(int(marked[i, j] > 0)))
        else:
            polygons.append(strip)
            values.append(Z[i, j])
    style = dict(linewidths=0.0, antialiaseds=False, zorder=mesh.get_zorder())
    patch = None
    if polygons:
        patch = _mcoll.PolyCollection(polygons, array=np.asarray(values),
                                      cmap=mesh.get_cmap(), norm=mesh.norm,
                                      **style)
        ax.add_collection(patch, autolim=False)
    if no_energy:
        ax.add_collection(_mcoll.PolyCollection(
            no_energy, facecolors=colours, **style), autolim=False)
    return patch


def _band_half(name, coord, env):
    """Half-thickness of the band a length-1 ``name`` axis is drawn as.

    The panel autoscales to whatever is drawn, so the thickness is purely
    presentational — except on ``depth``, where the seafloor overlay stretches
    the axis down to the seabed and a band sized against the sample's own depth
    would vanish in a deep water column. Size that one against the water column
    instead."""
    c = abs(float(np.ravel(coord)[0])) or 1.0
    if name == 'depth' and env is not None:
        if env.bathymetry.varies_with_range:
            c = max(c, float(np.max(env.bathymetry.depths)))
        else:
            c = max(c, float(env.depth))
    return _SINGLETON_BAND_FRACTION * c


def _mesh_with_singleton_bands(ax, x_plot, x_name, y_plot, y_name, Z, env,
                               **kw):
    """``pcolormesh`` that also renders an axis held at a single sample.

    ``shading='nearest'`` builds each cell's edges from the neighbouring
    samples, so a length-1 axis collapses every quad to zero extent and the
    panel comes out empty — indistinguishable from an all-NaN field. Hand such
    an axis explicit edges instead and draw its samples as a band centred on
    their own coordinate.

    ``'nearest'`` (not ``'auto'``) on the ordinary path: it centres each cell on
    its coordinate and errors loudly if the coords are ever the wrong length,
    where ``'auto'`` would silently switch to edge (``'flat'``) mode and
    half-cell-shift the field."""
    if np.size(x_plot) == 1 or np.size(y_plot) == 1:
        return ax.pcolormesh(
            _cell_edges(x_plot, _band_half(x_name, x_plot, env)),
            _cell_edges(y_plot, _band_half(y_name, y_plot, env)),
            Z, shading='flat', **kw,
        )
    return ax.pcolormesh(x_plot, y_plot, Z, shading='nearest', **kw)


def _split_no_energy(Z):
    """``(levels, marked)``: the dB array ``Z`` as floats with its no-energy
    cells (``±inf``) set to NaN, and an array holding the sign of each of
    those cells and 0 elsewhere, ``None`` when there are none.

    Such a cell is not a level, so it takes no part in the colour limits and
    none in a contour line; :func:`_draw_no_energy_cells` paints those cells
    the colour of the scale's quiet end."""
    levels = np.array(np.ma.filled(Z, np.nan), dtype=float)
    silent = np.isinf(levels)
    if not silent.any():
        return levels, None
    marked = np.where(silent, np.sign(levels), 0.0)
    levels[silent] = np.nan
    return levels, marked


def _drawn_levels(field, value, *, who):
    """The numbers the ``value`` heatmap of ``field`` colours, as floats: the
    view :func:`_value_array` returns, with the no-energy cells out of a dB
    view (:func:`_split_no_energy`)."""
    arr = _value_array(field, value, who=who)[0]
    if value in _DB_VALUES:
        return _split_no_energy(arr)[0]
    return np.asarray(arr, dtype=float)


def _bar_levels(field, value, env, seabed, *, who):
    """What the ``value`` map of ``field`` shows, for the arrows of its
    colorbar: :func:`_drawn_levels` with the no-energy cells of a dB view
    kept (``±inf``), less the cells the seabed fill covers."""
    arr = _value_array(field, value, who=who)[0]
    return _levels_in_view(
        np.asarray(np.ma.filled(arr, np.nan), dtype=float), field, env, seabed)


def _past_scale_colormap(mesh):
    """The two colours ``mesh`` gives a value past its window, below then
    above, on a scale of -1 to 1."""
    cmap = mesh.get_cmap()
    return ListedColormap([cmap.get_under(), cmap.get_over()])


def _draw_no_energy_cells(ax, mesh, x_plot, x_name, y_plot, y_name, marked,
                          env, **kw):
    """Paint the no-energy cells, whose sign ``marked`` holds
    (:func:`_split_no_energy`), on the cell grid of the value ``mesh``, which
    left them blank.

    A cell the model reported no energy for is quieter than any level, so it
    is drawn as a level past that end of the window is: the top one on a loss
    (``+inf``), the bottom one on a level (``-inf``). It is not blank, which
    is a cell with no data (NaN, outside the modelled domain). ``kw`` are the value
    mesh's matplotlib keywords (``rasterized``, ``alpha`` …), so both meshes
    render alike."""
    overlay = _mesh_with_singleton_bands(
        ax, x_plot, x_name, y_plot, y_name,
        np.ma.masked_equal(marked, 0.0), env,
        cmap=_past_scale_colormap(mesh), vmin=-1.0, vmax=1.0, **kw)
    overlay.set_gid(_NO_ENERGY_GID)
    return overlay


def _value_mesh(ax):
    """The value mesh of a heatmap panel, ``None`` when it drew none.

    Picked by type, not by position: the panel also carries contour sets (a
    Collection since matplotlib 3.8), seafloor fills and the no-energy mesh
    (:data:`_NO_ENERGY_GID`), which describes no value."""
    return next((c for c in ax.collections
                 if isinstance(c, _mcoll.QuadMesh)
                 and c.get_gid() != _NO_ENERGY_GID), None)


def _signal_excess_title(field) -> str:
    """The auto-title a signal-excess field carries through either plotter:
    the quantity, the budget mode when the field records one, the pinned
    coordinates when it has any."""
    budget = field.sonar_budget or {}
    mode = budget.get('mode')
    pin = _pinned_subtitle(field)
    auto = 'Signal excess' + (f' ({mode})' if mode else '')
    return f"{auto} — {pin}" if pin else auto


def _symmetric_span(datasets):
    """``(-max|x|, +max|x|)`` pooled over every array in ``datasets``, or
    ``(None, None)`` when none of them holds a finite non-zero sample. A
    no-energy cell (``±inf``) is not a level and takes no part in the
    window.

    ``np.abs()`` rather than a float cast: a signal-excess field is normally
    real dB, but the cast warns and discards the imaginary part on the complex
    case, and the magnitude is what the symmetric window needs either way."""
    span = 0.0
    for data in datasets:
        mag = np.abs(np.asarray(data))
        levels = mag[np.isfinite(mag)]
        if levels.size:
            span = max(span, float(levels.max()))
    return (-span, span) if span > 0.0 else (None, None)


def _is_time_domain(field) -> bool:
    """Whether ``field`` holds real time-domain pressure — a wavefield to be
    read as a moveout, not a level."""
    return 'time' in field.coords and not field.is_complex


def _is_loss_map(field, value) -> bool:
    """Whether the 2-D ``value`` view of ``field`` is a transmission-loss
    map — the dB view of a pressure field — whose colour limits are fitted
    to the levels drawn (:func:`_loss_limits`) and whose title names its
    frequency and source (:func:`_loss_map_title`)."""
    return (_is_loss_view(field, value) and field.kind == 'pressure'
            and not _is_time_domain(field))


def _levels_in_view(levels, field, env, seabed):
    """``levels`` — the dB array a panel of ``field`` draws — with the cells
    its seabed fill covers set to NaN: on a (depth, range) cross-section
    drawn over ``env`` the sediment is filled over every value below the
    seafloor (``seabed='line'`` leaves them in view), so the field an engine
    computed in the seabed takes no part in the limits of a map that does
    not show it."""
    if (env is None or seabed == 'line'
            or list(field.coords) != ['depth', 'range']):
        return levels
    return mask_below_seafloor(levels, field.coords['depth'],
                               field.coords['range'], env.bathymetry)


def _limits_with_clim(who, vmin, vmax, mpl_kw):
    """``(vmin, vmax)`` with matplotlib's ``clim=(lo, hi)`` taken out of
    ``mpl_kw`` as the pair it is. Left among the keywords forwarded to
    ``pcolormesh`` it is applied and then replaced by the limits the plotter
    passes, so the caller's window never shows; beside ``vmin=`` or
    ``vmax=`` it says the same thing twice, and is refused."""
    if 'clim' not in mpl_kw:
        return vmin, vmax
    clim = mpl_kw.pop('clim')
    if vmin is not None or vmax is not None:
        raise ConfigurationError(
            f"{who}: clim= and vmin=/vmax= both set the colour limits.",
            remediation="Pass one of them: clim=(lo, hi), or vmin=lo, "
                        "vmax=hi.")
    try:
        lo, hi = clim
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"{who}: clim= takes the pair (lo, hi); got {clim!r}.") from exc
    return lo, hi


def _ordered_colormap(field, *, loss: bool) -> str:
    """The ordered colour map of a view of ``field`` that is a loss
    (``loss``, less is louder) or a level or modulus (more is louder): the
    map registered for the kind's dB view, turned over when the view runs
    the other way than that dB view does, so the loud end of one field is
    one colour in every view."""
    cmap = cmap_for_field(field.kind, dB=True)
    return cmap if loss == is_loss(field.kind) else reversed_cmap(cmap)


def _value_style(field, value):
    """``(cmap, vmin, vmax)`` — the colormap and any **fixed** colour limits the
    2-D view of ``value`` carries, ``None`` where the mode leaves the choice to
    the data.

    ``plot_field`` and ``compare_models`` both read this, so one field renders
    in the same colours through either entry point. Choosing a figure-level
    colormap independently is a real error and a quiet one: ``'phase'`` is
    cyclic and takes ``twilight``, and on a non-cyclic map -π and +π — the same
    phase — land at opposite ends of the scale, so the wrap where the phase
    rolls over reads as a discontinuity in the field."""
    spec = quantity(field.kind)
    if value == 'real' and spec.scale is not None:
        # An angle or an unsigned length or energy keeps the map of its
        # scale class and the window of its domain; the top of an unsigned
        # one comes from the data (None).
        return (cmap_for_field(field.kind, dB=False),
                *(spec.limits or (None, None)))
    if _is_time_domain(field):
        # Real time-domain pressure → diverging map centred at 0. Its limits
        # come from the record's own RMS, so they are not fixed here.
        return LINEAR_VIEW_COLORMAP, None, None
    if _is_dB_form(field, value):
        # A loss map (:func:`_is_loss_map`) and every dB quantity with no
        # window of its own leave the limits to the levels drawn.
        if field.kind in ('signal_excess', 'difference'):
            # A diverging colormap carries its meaning in the NEUTRAL colour,
            # and for signal excess that colour is the SE = 0 dB detection
            # boundary (style.py says so where 'RdBu_r' is chosen).
            # matplotlib's asymmetric autoscale puts the neutral wherever the
            # data centre: on a field spanning -20..+40 dB white lands at
            # SE = +10 dB, painting a 10 dB band of detectable water the colour
            # the map reserves for "not detectable". Symmetric limits put
            # 0 dB on the neutral, as the dedicated plot_signal_excess does.
            # ``compare_models`` pools the same window over its panels.
            lo, hi = _symmetric_span([field.data])
        else:
            lo, hi = (None, None)
        # A received spectrum's dB view is its level, not a loss.
        return (_ordered_colormap(field, loss=_is_loss_view(field, 'dB')),
                lo, hi)
    if value == 'phase':
        return PHASE_COLORMAP, -np.pi, np.pi
    if value in ('level', 'magnitude'):
        # A loss turned over (the level view of a pressure, 20·log10|H|) or
        # a modulus, so larger is LOUDER — the opposite of the loss
        # a pressure's dB colormap is built for. Under the unreversed map
        # the loudest water is dark blue at -20 dB while the same cell reads
        # dark red through ``dB``, against style.py's convention that low TL
        # (loud, near) is red. A kind whose dB view is itself a level (a
        # velocity) keeps that view's map.
        # The linear modulus is the same unsigned quantity on a linear scale,
        # so it takes the same ordered map. A signed diverging map would put
        # its neutral white at half the peak, a level that marks nothing, and
        # spend its blue half on the quietest water.
        return _ordered_colormap(field, loss=False), None, None
    if not field.is_complex and field.unit == '1':
        # A real, dimensionless quantity is a probability: bounded [0, 1] and
        # unsigned. The signed linear map below would put the whole field in
        # shades of red on an autoscaled (-1, 1) — the blue half unreachable,
        # its neutral white sitting at P_D = 0 — where the dedicated
        # plot_detection_probability draws it green-to-red on a fixed
        # [0, 1]; this map and window give one picture through both doors.
        return PROBABILITY_COLORMAP, *spec.limits
    # 'real' of a signed quantity and every 'imag', an imaginary part being
    # signed whatever the quantity: one diverging colormap.
    return LINEAR_VIEW_COLORMAP, None, None


def _impedance_norm(Z, vmin, vmax):
    """The logarithmic colour norm of a specific-impedance magnitude: the
    2nd and 98th percentiles of its finite, positive cells, each replaced by
    the caller's ``vmin`` / ``vmax`` where given. ``None`` where there is no
    positive cell or no window to span, and the linear view stands."""
    cells = np.asarray(np.ma.filled(Z, np.nan), dtype=float)
    cells = cells[np.isfinite(cells) & (cells > 0)]
    if cells.size == 0:
        return None
    low, high = np.percentile(cells, (2, 98))
    lo = low if vmin is None else vmin
    hi = high if vmax is None else vmax
    if not 0 < lo < hi:
        return None
    return LogNorm(vmin=lo, vmax=hi)


def _plot_field_2d(
    field, arr, value_label, axes_present,
    *, ax, env, vmin, vmax, cmap, value, title, figsize, source=None,
    receiver=None, receiver_depth_every=None, receiver_range_every=None,
    seabed=None,
    show_colorbar=True, contours=None, who='plot_field', **mpl_kw,
):
    # First coord axis on Y, second on X — which for the canonical
    # ['depth', 'range'] field is the usual depth-vs-range cross-section.
    y_name, x_name = axes_present
    Z = arr
    no_energy = None
    if value in _DB_VALUES:
        # A no-energy cell leaves the value mesh (NaN) and is painted the
        # scale's quiet end below; it is not a level of either dB view.
        Z, no_energy = _split_no_energy(Z)

    x_coord = field.coords[x_name]
    y_coord = field.coords[y_name]

    # Auto-defaults for value-specific styling.
    is_time_domain = _is_time_domain(field)
    fitted = False
    style_cmap, style_vmin, style_vmax = _value_style(field, value)
    if cmap is None:
        cmap = style_cmap
    if vmin is None:
        vmin = style_vmin
    if vmax is None:
        vmax = style_vmax
    given = (vmin, vmax)
    if is_time_domain:
        # Clip to ±RMS so silence between arrivals doesn't wash out the
        # wavefront — peaks saturate, which is the intent for a moveout
        # reading.
        if vmin is None or vmax is None:
            finite = np.abs(Z[np.isfinite(Z)])
            if finite.size:
                rms = float(np.sqrt(np.mean(finite ** 2)))
                peak = rms if rms > 0 else float(finite.max())
            else:
                peak = 1.0
            vmin = -peak if vmin is None else vmin
            vmax = peak if vmax is None else vmax
        value_label = _time_trace_label(field)
    elif _is_loss_map(field, value) and (vmin is None or vmax is None):
        # A loss map is fitted to the levels it shows, a few nulls and the
        # cells beside the source aside (:func:`_loss_limits_beside`); the
        # mesh is tagged below when both limits were fitted, which a map
        # with no level has none of.
        free = vmin is None and vmax is None
        vmin, vmax = _loss_limits_beside(
            vmin, vmax, [_levels_in_view(Z, field, env, seabed)])
        fitted = free and vmin is not None
    elif value in _DB_VALUES and (vmin is None or vmax is None):
        # The limits span the finite levels the model computed: a no-energy
        # cell (+inf on a loss view, -inf on a level view) is no level to
        # span. Leaving it out by its value rather than by a percentile
        # keeps a genuine deep null, which is the feature the view exists to
        # show: on a 1/r field with one silent cell and a real -70 dB null,
        # the bar spans 70 dB, where the 1st percentile cuts the null off at
        # -80 dB.
        levels = Z[np.isfinite(Z)]
        if levels.size:
            vmin = float(levels.min()) if vmin is None else vmin
            vmax = float(levels.max()) if vmax is None else vmax
    elif value in ('magnitude', 'real', 'imag') and (vmin is None or vmax is None):
        # Zero has to land at a fixed place on the map, so the signed views
        # take symmetric limits (zero on the diverging map's white) and the
        # non-negative modulus starts at 0 (zero at the ordered map's quiet
        # end). An autoscale puts zero at an arbitrary colour instead.
        # The top is the maximum, deliberately. A linear view compresses
        # everything under its loudest cell — that is what a linear scale
        # is — and no robust statistic helps: on a 1/r field the 99th
        # percentile IS the maximum (measured), and a lower one clips the
        # near field the view exists to show. A cell no energy reached is a
        # zero here, which never sets ``span``. For dynamic range, read the
        # dB views.
        finite = np.abs(Z[np.isfinite(Z)])
        span = float(finite.max()) if finite.size else 1.0
        if span <= 0:
            span = 1.0
        lo = 0.0 if value == 'magnitude' else -span
        vmin = lo if vmin is None else vmin
        vmax = span if vmax is None else vmax
    log_norm = None
    if (value == 'magnitude' and 'norm' not in mpl_kw
            and quantity(field.kind).log_scale):
        # A kind the registry draws on a log scale (p/v) runs over decades:
        # a logarithmic scale on the bulk of the cells shows the structure a
        # linear one, set by its largest cells, flattens.
        log_norm = _impedance_norm(Z, *given)
        if log_norm is not None:
            vmin = vmax = None
            mpl_kw['norm'] = log_norm

    fig, ax = fig_ax(ax, figsize)

    # Both axes go through _coord_axis, so a range axis reads in km whether it
    # lands on x or on y — same scale as every other view of that axis.
    if x_name == 'longitude_deg':
        x_coord, _ = _unwrap_lon_axis(x_coord)
    x_plot, x_label = _coord_axis(x_coord, x_name, field)
    y_plot, y_label = _coord_axis(y_coord, y_name, field)

    # ``plot_field`` keeps a length-1 axis only for a cross-section overlay;
    # the helper draws it as a band so the row still renders.
    im = _mesh_with_singleton_bands(
        ax, x_plot, x_name, y_plot, y_name, Z, env,
        vmin=vmin, vmax=vmax, cmap=cmap, **mpl_kw,
    )
    if fitted:
        im.set_gid(_FITTED_LIMITS_GID)
    if no_energy is not None:
        _draw_no_energy_cells(ax, im, x_plot, x_name, y_plot, y_name,
                              no_energy, env, **mpl_kw)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    # Any depth-denoting y axis (depth, source_depth) is positive-down
    # (core/results/field.py documents both in metres below the surface).
    if y_name.endswith('depth'):
        invert_yaxis_once(ax)
    seen_from_above = (y_name, x_name) == ('latitude_deg', 'longitude_deg')
    if seen_from_above:
        # A km north drawn as long as a km east at the middle of the map.
        ax.set_aspect(1.0 / np.cos(np.radians(np.mean(y_coord))))
    _draw_contours(ax, x_plot, y_plot, Z, contours, who=who,
                   fmt=_CONTOUR_FMT.get(value, '%g'), linewidth=1.5,
                   unit=_CONTOUR_UNIT.get(value, ''), alpha=0.8)
    if show_colorbar:
        _axes_colorbar(fig, im, ax=ax, label=value_label,
                            extend=_colorbar_extend(
                                _levels_in_view(arr, field, env, seabed),
                                im.get_clim()))
    if seen_from_above:
        _geographic_axes(ax)
    else:
        ax.grid(True, alpha=0.3, zorder=0)
    if title is not None:
        ax.set_title(title)
    elif field.kind == 'signal_excess':
        ax.set_title(_signal_excess_title(field))      # as plot_signal_excess does
    else:
        # A title already on the axes handed in is the caller's, unless it
        # is the caption drawn here for an earlier view: that text is kept
        # on the title artist, so a title the caller set over it since no
        # longer matches. The caller's is left alone by a loss map; an
        # earlier caption gives way to this view's, or to none.
        earlier = getattr(ax.title, '_uacpy_caption', None)
        free = not ax.get_title() or ax.get_title() == earlier
        if _is_loss_map(field, value):
            caption = _loss_map_title(field) if free else ''
        else:
            caption = _pinned_subtitle(field)
        if caption or (free and ax.get_title()):
            ax.set_title(caption)
            ax.title._uacpy_caption = caption
    # env / source / receiver are rejected before the figure exists (see
    # _CROSS_SECTION_ONLY), so reaching here with them set means this really
    # is a (depth, range) cross-section.
    if axes_present == ['depth', 'range']:
        if env is not None:
            _overlay_seafloor(ax, env, x_coord, painted=im,
                              fill=seabed != 'line')
            _extend_water_cells_to_seafloor(ax, im, x_plot, y_plot, Z, env,
                                            marked=no_energy)
        if source is not None or receiver is not None:
            # Range is measured from the source, so the source sits at r = 0
            # even when the field's own grid starts further out.
            _draw_geometry(ax, source, receiver,
                           max_markersize=_HEATMAP_MAX_MARKERSIZE,
                           source_range=0.0, env=env,
                           receiver_depth_every=receiver_depth_every,
                           receiver_range_every=receiver_range_every)
    return fig, ax


#: The arguments of :func:`_plot_field_2d` a caller's ``**mpl_kw`` could
#: collide with: all of them but the forwarded matplotlib keywords.
_HEATMAP_RENDERER_KEYWORDS = frozenset(
    name for name, param
    in inspect.signature(_plot_field_2d).parameters.items()
    if param.kind is not inspect.Parameter.VAR_KEYWORD)


def _refuse_colour_limits(who, mpl_kw, names, why):
    """Refuse a colour limit a symmetric map (a sonar map, the difference
    map) fixes itself, naming the keyword and the door that takes it, instead of letting it reach
    ``_plot_field_2d`` a second time as a bare ``TypeError``."""
    given = [name for name in names if name in mpl_kw]
    if given:
        raise ConfigurationError(
            f"{who}: {', '.join(f'{n}=' for n in given)} is not a keyword of "
            f"this plotter — {why}.",
            remediation="Call plot_field(field, vmin=..., vmax=...) for "
                        "a free colour window.")


def _refuse_heatmap_keywords(who, mpl_kw):
    """Refuse a keyword of the shared heatmap renderer (``value=`` …) that a
    sonar map sets itself, naming it, instead of letting it collide with that
    renderer's own argument as a bare ``TypeError``."""
    given = [name for name in mpl_kw if name in _HEATMAP_RENDERER_KEYWORDS]
    if given:
        raise ConfigurationError(
            f"{who}: a keyword was passed that neither this plotter nor the "
            f"matplotlib call it forwards to takes "
            f"({', '.join(f'{n}=' for n in given)}).",
            remediation="plot_field(field, ...) draws the other views of a "
                        "field.")


def _contour_levels(contours, who):
    """``contours`` as sorted unique float levels, ``None`` when there are
    none to draw (``None`` or empty); any sequence or array of numbers,
    refused when it holds something else, a non-finite level or a bool (on
    the bathymetry maps ``contours=True`` asks for default isobaths, which a
    level map has no counterpart of; here it would be the level 1)."""
    if contours is None:
        return None
    if np.asarray(contours).dtype == bool:
        raise ConfigurationError(
            f"{who}: contours= takes the levels to draw, in the map's unit; "
            f"got {contours!r}, a bool, which would draw the level 1.",
            remediation="Pass the levels, e.g. contours=[140.0, 160.0], or "
                        "None to draw none.")
    try:
        levels = np.atleast_1d(np.asarray(contours, dtype=float)).ravel()
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"{who}: contours= takes the levels to draw, a sequence or array "
            f"of numbers; got {contours!r}.") from exc
    if levels.size == 0:
        return None
    if not np.all(np.isfinite(levels)):
        raise ConfigurationError(
            f"{who}: contours= levels must be finite; got "
            f"{levels.tolist()}.")
    return np.unique(levels)


#: Gap (display pixels) left between a contour label moved off the axes
#: frame and the frame (:func:`_label_contours_apart`).
_LABEL_FRAME_GAP_PX = 2.0


def _label_contours_apart(cs, fmt):
    """Label the contour set ``cs`` once per line, leaving out a label that
    would overlap one already placed, and keeping every label inside the
    axes frame.

    matplotlib labels every connected segment long enough to hold a label, so
    two segments of one level running side by side (a boundary that folds
    back on itself) get labels printed over each other. A first pass places
    the labels without breaking the lines; the ones whose boxes clear every
    label kept before them are placed again, in line, at the same points. A
    label running past the frame is cut by it (``SE = 0 dB`` reads
    ``SE = 0``), so it is placed again moved inward by its overhang, which
    matplotlib snaps to the nearest point of the line."""
    candidates = cs.clabel(inline=False, fontsize='small', fmt=fmt)
    frame = cs.axes.get_window_extent()
    to_display = cs.axes.transData
    kept, boxes = [], []
    for text in candidates:
        box = text.get_window_extent()
        gap = _LABEL_FRAME_GAP_PX
        dx = (max(frame.x0 + gap - box.x0, 0.0)
              - max(box.x1 + gap - frame.x1, 0.0))
        dy = (max(frame.y0 + gap - box.y0, 0.0)
              - max(box.y1 + gap - frame.y1, 0.0))
        box = box.translated(dx, dy)
        if not any(box.overlaps(other) for other in boxes):
            boxes.append(box)
            x, y = to_display.transform(text.get_position())
            kept.append(tuple(to_display.inverted().transform((x + dx,
                                                               y + dy))))
    while cs.labelTexts:
        cs.pop_label()
    if kept:
        cs.clabel(inline=True, fontsize='small', fmt=fmt, manual=kept)


def _draw_contours(ax, x, y, Z, contours, *, who, fmt, linewidth,
                   unit='', color='black', alpha=None, zorder=None,
                   linestyle='solid', labelled=True):
    """Labelled contour lines of ``Z`` at the ``contours`` levels: the one
    rule of every map plotter. Levels come as any sequence or array of
    numbers (:func:`_contour_levels`). A map held at one sample on an axis
    has nothing to interpolate a level along, so it draws none and warns;
    the heatmap still renders. A level outside the map's finite range has
    no line: it is reported in one warning and the others are drawn.
    ``zorder`` places the lines among the map's layers (matplotlib's own
    when ``None``); ``labelled=False`` leaves the lines without their
    in-place level labels (:func:`draw_contours` with a legend entry)."""
    levels = _contour_levels(contours, who)
    if levels is None:
        return
    Z = np.asarray(Z, dtype=float)
    if min(Z.shape) < 2:
        _plot_warn(
            f"{who}: contours= needs at least 2 samples on both axes; got "
            f"{Z.shape[0]}×{Z.shape[1]}, so no contours are drawn.",
            NumericsWarning)
        return
    finite = Z[np.isfinite(Z)]
    inside = ((levels > finite.min()) & (levels < finite.max())
              if finite.size else np.zeros(levels.size, dtype=bool))
    if not inside.all():
        span = (f"{finite.min():.1f}-{finite.max():.1f}{unit}"
                if finite.size else "no finite value")
        _plot_warn(
            f"{who}: contours={levels[~inside].tolist()}{unit} lie outside "
            f"the map's {span}, so they are not drawn.", NumericsWarning)
    if inside.any():
        style = {key: value for key, value in (('alpha', alpha),
                                               ('zorder', zorder))
                 if value is not None}
        cs = ax.contour(x, y, Z, levels=levels[inside], colors=color,
                        linewidths=linewidth, linestyles=linestyle, **style)
        if labelled:
            _label_contours_apart(cs, fmt)


@typed_plot_error
def draw_contours(ax, field, levels, *, value=None, label=None,
                  color='black', ls='solid', lw=1.3):
    """Draw the contour lines of a second Field over a map already drawn.

    The overlay form of ``contours=``: the field is read as
    :func:`~uacpy.plot.plot_field` reads it (length-1 axes dropped, range in
    km, no-energy cells left out); its model joins the credit footnote.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The map drawn on.
    field : Field
        The field contoured, two axes once its length-1 axes drop.
    levels : sequence of float
        The levels, in the unit of the ``value`` view.
    value : str, optional
        The view contoured, as ``value`` of :func:`~uacpy.plot.plot_field`.
        Default is None: that plotter's default view.
    label : str, optional
        One legend entry for these lines, the legend drawn with it. Default is
        None: each line labelled in place with its level.
    color : color, optional
        Line colour. Default is ``'black'``.
    ls : str, optional
        Line style. Default is ``'solid'``.
    lw : float, optional
        Line width (points). Default is 1.3.

    Raises
    ------
    ConfigurationError
        Without a code: not a Field, a field not on two axes, a bool or
        non-finite ``contours``, and input or a keyword matplotlib cannot
        take, leaving no figure.

    Warns
    -----
    NumericsWarning
        A contour level outside the map's range, or a one-sample axis: not drawn.

    See Also
    --------
    uacpy.plot.plot_field : ``contours=`` on the field drawn.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> field = uacpy.analytic.lloyd_mirror(source, receiver)
    >>> fig, ax = uacpy.plot.plot_field(field)
    >>> before = len(ax.collections)
    >>> uacpy.plot.draw_contours(ax, field, [60.0])
    >>> len(ax.collections) - before
    1
    >>> plt.show()
    """
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"draw_contours: expected a Field, got {type(field).__name__}.")
    field = _drop_singleton_axes(field)
    axes_present = list(field.coords)
    if len(axes_present) != 2:
        raise ConfigurationError(
            f"draw_contours: a contour needs a field over two axes; got "
            f"coords {axes_present}.",
            remediation=("Slice it first with .at(...) / .isel(...) so two "
                         "axes remain." if len(axes_present) > 2 else
                         "Draw a 1-D field as a line: field.plot(ax=ax)."))
    if value is None:
        value = _default_value(field)
    Z = _drawn_levels(field, value, who='draw_contours')
    y_name, x_name = axes_present
    x_plot, _ = _coord_axis(field.coords[x_name], x_name, field)
    y_plot, _ = _coord_axis(field.coords[y_name], y_name, field)
    _draw_contours(ax, x_plot, y_plot, Z, levels, who='draw_contours',
                   fmt=_CONTOUR_FMT.get(value, '%g'), linewidth=lw,
                   unit=_CONTOUR_UNIT.get(value, ''), color=color,
                   linestyle=ls, labelled=label is None)
    if label is not None:
        # A contour set has no line handle of its own for the legend; an
        # empty line in the same style is its entry.
        ax.plot([], [], color=color, ls=ls, lw=lw, label=label)
        ax.legend()
    _draw_result_credit(ax.figure, field)


@typed_plot_error
def plot_signal_excess(
    field: Field,
    ax=None,
    *,
    env: Optional[Environment] = None,
    source=None,
    receiver=None,
    receiver_depth_decimation: Optional[int] = None,
    receiver_range_decimation: Optional[int] = None,
    vmax: Optional[float] = None,
    cmap: Optional[str] = None,
    contours: Optional[Sequence[float]] = (0.0,),
    show_colorbar: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
    **mpl_kw,
):
    """Draw a signal-excess map over ``(depth, range)``, centred on SE = 0 dB.

    From :func:`uacpy.sonar.passive_signal_excess_field` or
    :func:`uacpy.sonar.active_signal_excess_field`.

    Parameters
    ----------
    field : Field
        Real signal excess (dB) on ``('depth', 'range')``.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    env : Environment, optional
        Draws the seafloor over the map. Default is None.
    source : Source, optional
        Sources to mark. Default is None.
    receiver : Receiver, optional
        Receivers to mark. Default is None.
    receiver_depth_decimation : int, optional
        Mark every n-th receiver depth. Default is None: thinned to fit.
    receiver_range_decimation : int, optional
        Mark every n-th receiver range. Default is None: thinned to fit.
    vmax : float, optional
        Half-width (dB) of the window ``[-vmax, +vmax]``. Default is None:
        ``max|SE|``.
    cmap : str, optional
        Colormap. Default is None: ``'RdBu_r'``.
    contours : sequence of float, optional
        SE levels (dB) contoured; ``()`` or None for none. Default is (0.0,).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 5).
    **mpl_kw
        Matplotlib keywords for ``pcolormesh``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        ``plot.keyword_unused`` (a decimation without ``receiver``),
        ``count.not_whole`` (a decimation below 1 or not whole); without a
        code: not a real dB signal-excess Field on ``('depth', 'range')``, a
        bool or non-finite ``contours``, and input or a keyword matplotlib
        cannot take, leaving no figure.

    Warns
    -----
    NumericsWarning
        A contour level outside the map's range, or a one-sample axis: not drawn.

    See Also
    --------
    uacpy.plot.plot_detection_probability : The budget as a probability.
    uacpy.plot.draw_contours : Another field's contours over the map.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=np.arange(200.0, 301.0, 5.0),
    ...                       source_level_dB=130.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> field = uacpy.analytic.lloyd_mirror(source, receiver).broadband_loss()
    >>> se = uacpy.sonar.passive_signal_excess_field(
    ...     field, noise_level_dB=60.0, detection_threshold_dB=10.0)
    >>> fig, ax = uacpy.plot.plot_signal_excess(se)
    >>> ax.get_title()
    'Signal excess (passive) — Frequency = 200-300 Hz average'
    >>> plt.show()
    """
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"plot_signal_excess: expected Field, got {type(field).__name__}."
        )
    if field.is_complex:
        raise ConfigurationError(
            "plot_signal_excess: field must carry real signal excess in "
            "dB — build it with passive_signal_excess_field / "
            "active_signal_excess_field."
        )
    if field.kind != 'signal_excess':
        raise ConfigurationError(
            f"plot_signal_excess: this is a {field.kind!r} field, not signal "
            f"excess — it would be drawn and captioned as one.",
            remediation="Build it with passive_signal_excess_field / "
                        "active_signal_excess_field (they tag "
                        "kind='signal_excess'), or draw this field with "
                        "plot_field.")
    if list(field.coords) != ['depth', 'range']:
        raise ConfigurationError(
            "plot_signal_excess: requires canonical ['depth', 'range'] "
            f"coords; got {list(field.coords)} — slice with .at(...) first."
        )

    # The levels the budget computed: a no-energy cell (-inf) takes no part
    # in the window or the contours.
    levels, _ = _split_no_energy(field.data)
    if vmax is None:
        # The same symmetric window ``field.plot()`` takes for this kind
        # (``_value_style``), so the two doors paint one field alike and 0 dB
        # sits on the diverging map's neutral colour.
        _lo, vmax = _symmetric_span([levels])
        if not vmax or vmax <= 0:
            vmax = 1.0
    _refuse_colour_limits(
        'plot_signal_excess', mpl_kw, ('vmin',),
        "the map is symmetric about SE = 0 dB and takes vmax= only")
    _refuse_heatmap_keywords('plot_signal_excess', mpl_kw)

    depth_every = _checked_decimation('plot_signal_excess', 'receiver_depth_decimation',
                                      receiver_depth_decimation)
    range_every = _checked_decimation('plot_signal_excess', 'receiver_range_decimation',
                                      receiver_range_decimation)
    if receiver is None:
        _refuse_receiver_decimation(
            'plot_signal_excess', "no receiver= was given",
            receiver_depth_decimation=depth_every,
            receiver_range_decimation=range_every)
    # plot_field's (depth, range) heatmap, so the two doors draw one field
    # with the same mesh, colours, no-energy cells, overlays and colorbar.
    fig, ax = _plot_field_2d(
        field, np.asarray(field.data, dtype=float), 'Signal excess (dB)',
        ['depth', 'range'], ax=ax, env=env, source=source, receiver=receiver,
        receiver_depth_every=depth_every, receiver_range_every=range_every,
        vmin=-vmax, vmax=vmax,
        cmap=cmap,
        value='dB', title=title,
        figsize=figsize, show_colorbar=show_colorbar,
        who='plot_signal_excess', **mpl_kw)
    _draw_contours(ax, m_to_km(field.coords['range']), field.coords['depth'],
                   levels, contours, who='plot_signal_excess',
                   fmt=lambda level: f'SE = {level:g} dB', linewidth=1.5,
                   unit=' dB')
    _draw_result_credit(fig, field, env=env)
    return fig, ax


@typed_plot_error
def plot_detection_probability(
    field: Field,
    ax=None,
    *,
    env: Optional[Environment] = None,
    source=None,
    receiver=None,
    receiver_depth_decimation: Optional[int] = None,
    receiver_range_decimation: Optional[int] = None,
    cmap: Optional[str] = None,
    contours: Optional[Sequence[float]] = (0.1, 0.5, 0.9),
    show_colorbar: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
    **mpl_kw,
):
    """Draw a detection-probability map over ``(depth, range)`` on a fixed ``[0, 1]`` scale.

    The field of :func:`uacpy.sonar.transition_probability_field`.

    Parameters
    ----------
    field : Field
        ``P_D`` in ``[0, 1]`` on ``('depth', 'range')``.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    env : Environment, optional
        Draws the seafloor over the map. Default is None.
    source : Source, optional
        Sources to mark. Default is None.
    receiver : Receiver, optional
        Receivers to mark. Default is None.
    receiver_depth_decimation : int, optional
        Mark every n-th receiver depth. Default is None: thinned to fit.
    receiver_range_decimation : int, optional
        Mark every n-th receiver range. Default is None: thinned to fit.
    cmap : str, optional
        Colormap. Default is None: ``'RdYlGn'``.
    contours : sequence of float, optional
        ``P_D`` levels drawn labelled; ``()`` or None draws none. Default is
        (0.1, 0.5, 0.9).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 5).
    **mpl_kw
        Matplotlib keywords for ``pcolormesh``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        ``plot.keyword_unused`` (a decimation without ``receiver``),
        ``count.not_whole`` (a decimation below 1 or not whole); without a
        code: not a Field, not real values in [0, 1], another ``kind``, axes
        other than ``('depth', 'range')``, a bool or non-finite
        ``contours``, and input or a keyword matplotlib cannot take, leaving
        no figure.

    Warns
    -----
    NumericsWarning
        A contour level outside the map's range, or a one-sample axis: not drawn.

    See Also
    --------
    uacpy.plot.plot_signal_excess : The same budget in dB.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=np.arange(200.0, 301.0, 5.0),
    ...                       source_level_dB=130.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> field = uacpy.analytic.lloyd_mirror(source, receiver).broadband_loss()
    >>> se = uacpy.sonar.passive_signal_excess_field(
    ...     field, noise_level_dB=60.0, detection_threshold_dB=10.0)
    >>> pd = uacpy.sonar.transition_probability_field(se, sigma_dB=8.0)
    >>> fig, ax = uacpy.plot.plot_detection_probability(pd)
    >>> ax.get_title()
    'Detection probability (σ = 8 dB) — Frequency = 200-300 Hz average'
    >>> plt.show()
    """
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"plot_detection_probability: expected Field, got "
            f"{type(field).__name__}."
        )
    if field.is_complex:
        raise ConfigurationError(
            "plot_detection_probability: field must carry real P_D in "
            "[0, 1] — build it with transition_probability_field."
        )
    if field.kind != 'probability_of_detection':
        raise ConfigurationError(
            f"plot_detection_probability: this is a {field.kind!r} field, "
            f"not a detection probability — on the fixed [0, 1] scale a dB "
            f"grid saturates to a uniform 'P_D = 1'.",
            remediation="Build it with transition_probability_field (it "
                        "tags kind='probability_of_detection'), or draw this "
                        "field with plot_field.")
    if list(field.coords) != ['depth', 'range']:
        raise ConfigurationError(
            "plot_detection_probability: requires canonical "
            f"['depth', 'range'] coords; got {list(field.coords)} — "
            "slice with .at(...) first."
        )
    _refuse_colour_limits(
        'plot_detection_probability', mpl_kw, ('vmin', 'vmax'),
        "a probability is drawn on the fixed [0, 1] scale")
    _refuse_heatmap_keywords('plot_detection_probability', mpl_kw)

    sigma = field.sigma_dB
    pin = _pinned_subtitle(field)
    auto = 'Detection probability'
    if sigma is not None:
        auto += f' (σ = {sigma:g} dB)'
    depth_every = _checked_decimation('plot_detection_probability', 'receiver_depth_decimation',
                                      receiver_depth_decimation)
    range_every = _checked_decimation('plot_detection_probability', 'receiver_range_decimation',
                                      receiver_range_decimation)
    if receiver is None:
        _refuse_receiver_decimation(
            'plot_detection_probability', "no receiver= was given",
            receiver_depth_decimation=depth_every,
            receiver_range_decimation=range_every)
    # plot_field's (depth, range) heatmap, so the two doors draw one field
    # with the same mesh, colours, overlays and colorbar.
    Z = np.asarray(field.data, dtype=float)
    vmin, vmax = quantity(field.kind).limits or (None, None)
    fig, ax = _plot_field_2d(
        field, Z, 'Probability of detection', ['depth', 'range'], ax=ax,
        env=env, source=source, receiver=receiver,
        receiver_depth_every=depth_every, receiver_range_every=range_every,
        vmin=vmin, vmax=vmax,
        cmap=cmap,
        value='real', title=_title_or(title, f"{auto} — {pin}" if pin else auto),
        figsize=figsize, show_colorbar=show_colorbar,
        who='plot_detection_probability', **mpl_kw)
    _draw_contours(ax, m_to_km(field.coords['range']), field.coords['depth'],
                   Z, contours, who='plot_detection_probability', fmt='%g',
                   linewidth=1.2)
    _draw_result_credit(fig, field, env=env)
    return fig, ax


#: Events :func:`plot_track_exposure` ticks individually; past it the ticks
#: merge into a bar at any figure size, and the track line alone is drawn.
_MAX_EVENT_TICKS = 200


def _across_track(off_km, *maps):
    """The plan view's cross-track axis on both sides of a straight track:
    ``(centres, edges, rows)``, where ``rows`` holds each ``(along, range)``
    array of ``maps`` as ``(across, along)``, the far side the near side's
    mirror image (the sum is the same either side of the track).

    Each cell spans half a spacing either side of its own distance
    (:func:`_cell_edges`). A zero distance is the track itself and appears
    once. A closest distance more than half a spacing off the track leaves
    the strip between the two sides uncomputed: it is one NaN row, drawn
    blank, where contours stop."""
    edges = _cell_edges(off_km, _band_half('range', off_km, None))
    flip = slice(None, None, -1)
    if off_km[0] == 0.0:
        near = off_km > 0.0
        centres = np.concatenate((-off_km[near][flip], off_km))
        edges = np.concatenate((-edges[:0:-1], edges[1:]))
        rows = [np.concatenate((m[:, near][:, flip], m), axis=1).T
                for m in maps]
    elif edges[0] > 0.0:
        centres = np.concatenate((-off_km[flip], [0.0], off_km))
        edges = np.concatenate((-edges[flip], edges))
        rows = [np.concatenate((m[:, flip], np.full((m.shape[0], 1), np.nan),
                                m), axis=1).T for m in maps]
    else:
        # The closest distance lies within half a spacing of the track, so
        # its cell reaches the track.
        centres = np.concatenate((-off_km[flip], off_km))
        edges = np.concatenate((-edges[:0:-1], [0.0], edges[1:]))
        rows = [np.concatenate((m[:, flip], m), axis=1).T for m in maps]
    return centres, edges, rows


def _at_one_depth(field, depth, who):
    """The view from above at one receiver ``depth``: the nearest, or the
    only one when ``depth`` is ``None``."""
    if 'depth' not in field.coords:
        return field
    depths = np.atleast_1d(field.coords['depth'])
    if depth is None and depths.size > 1:
        raise ConfigurationError(
            f"{who}: the map holds {depths.size} receiver depths; pick "
            f"one with depth=.")
    return field.at(depth=depths[0] if depth is None else depth)


@typed_plot_error
def plot_track_exposure(
    field: Field,
    ax=None,
    *,
    positions=None,
    depth: Optional[float] = None,
    contours: Optional[Sequence[float]] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
    **mpl_kw,
):
    """Draw the plan view of a moving source's cumulative exposure around its track.

    The map :meth:`~uacpy.Field.track_exposure` returns with ``along=``.

    Parameters
    ----------
    field : Field
        ``kind='sound_exposure'`` on ``('along', 'range')``, a ``'depth'``
        axis first or not.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    positions : array_like, optional
        The events' along-track positions (m), a tick each up to 200. Default
        is None: the track across the whole map.
    depth : float, optional
        Receiver depth (m) drawn, the nearest; required when the map holds
        several. Default is None.
    contours : sequence of float, optional
        Levels (dB re the map's reference) contoured, an exposure criterion's
        area. Default is None.
    cmap : str, optional
        Colormap. Default is None: the quantity's.
    vmin : float, optional
        Lower colour limit. Default is None: fitted.
    vmax : float, optional
        Upper colour limit. Default is None: fitted.
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 5).
    **mpl_kw
        Matplotlib keywords for ``pcolormesh``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a Field, not a plan-view sound exposure, several
        depths without ``depth``, a bool or non-finite ``contours``, and
        input or a keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    NumericsWarning
        A contour level outside the map's range, or a one-sample axis: not drawn.

    See Also
    --------
    uacpy.plot.plot_cumulative_exposure : The exposure of one receiver in time.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=np.arange(200.0, 301.0, 5.0))
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=np.linspace(10.0, 2500.0, 500))
    >>> level = uacpy.analytic.lloyd_mirror(source, receiver).broadband_loss()
    >>> exposure = level.at_source_level(180.0).track_exposure(
    ...     np.arange(-1000.0, 1001.0, 50.0), event_duration=1.0,
    ...     closest_approach=np.linspace(10.0, 500.0, 50),
    ...     along=np.linspace(-1000.0, 1000.0, 81))
    >>> fig, ax = uacpy.plot.plot_track_exposure(exposure)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Along track (km)', 'Distance from track (km)')
    >>> plt.show()
    """
    who = 'plot_track_exposure'
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"{who}: expected Field, got {type(field).__name__}.")
    if field.kind != 'sound_exposure' or 'along' not in field.coords:
        raise ConfigurationError(
            f"{who}: needs the plan view Field.track_exposure(..., along=) "
            f"returns; got kind={field.kind!r} on axes {list(field.coords)}.",
            remediation="Pass along= (receiver along-track coordinates) to "
                        "track_exposure.")
    field = _at_one_depth(field, depth, who)
    if list(field.coords) != ['along', 'range']:
        raise ConfigurationError(
            f"{who}: expected axes ['along', 'range'] after the depth is "
            f"chosen; got {list(field.coords)}.")
    along_km = m_to_km(np.asarray(field.coords['along'], dtype=float))
    off_km = m_to_km(np.asarray(field.coords['range'], dtype=float))
    # A no-energy cell is not a level: it leaves the colour scale and the
    # contours (NaN) and is painted the lowest colour, as on the field maps.
    values, no_energy = _split_no_energy(field.data)       # (along, range)
    marked = np.zeros(values.shape) if no_energy is None else no_energy
    across, across_edges, (image, marked) = _across_track(off_km, values,
                                                          marked)
    along_edges = _cell_edges(along_km, _band_half('along', along_km, None))

    fig, ax = fig_ax(ax, figsize)
    im = ax.pcolormesh(along_edges, across_edges, image, shading='flat',
                       cmap=cmap or cmap_for_field('sound_exposure', dB=True),
                       vmin=vmin, vmax=vmax, **mpl_kw)
    if no_energy is not None:
        overlay = ax.pcolormesh(
            along_edges, across_edges,
            np.ma.masked_where(~(np.abs(marked) == 1.0), marked),
            shading='flat', cmap=_past_scale_colormap(im),
            vmin=-1.0, vmax=1.0, **mpl_kw)
        overlay.set_gid(_NO_ENERGY_GID)
    if positions is None:
        ax.axhline(0.0, color='black', linewidth=1.0)
    else:
        events_km = m_to_km(np.atleast_1d(np.asarray(positions, dtype=float)))
        ax.plot([events_km.min(), events_km.max()], [0.0, 0.0],
                color='black', linewidth=1.0)
        if events_km.size <= _MAX_EVENT_TICKS:
            ax.plot(events_km, np.zeros(events_km.size), linestyle='none',
                    marker='|', markersize=6, color='black')
    # Black, as on every other map: the criteria contours sit near the
    # track, where viridis is at its yellow end and a white line vanishes.
    _draw_contours(ax, along_km, across, image, contours, who=who,
                   fmt='%g dB', linewidth=1.5, unit=' dB', color='black')
    # The unit part of the registry's SEL label, which names the map's own
    # reference pressure when it is not 1 µPa: '(dB re 1 µPa²·s)'.
    unit = quantity_label('sound_exposure', 'dB',
                          reference=getattr(field, 'reference', None))
    unit = unit[unit.index('('):]
    label = f'Cumulative SEL {unit}'
    if field.weighting:
        label = f'{field.weighting}-weighted cumulative SEL {unit}'
    if show_colorbar:
        _axes_colorbar(fig, im, ax=ax, label=label,
                            extend=_colorbar_extend(
                                np.where(np.abs(marked) == 1.0,
                                         np.copysign(np.inf, marked), image),
                                im.get_clim()))
    ax.set_xlabel('Along track (km)')
    ax.set_ylabel('Distance from track (km)')
    ax.set_aspect('auto')
    auto = 'Cumulative exposure around the track'
    if field.track_events:
        auto += f' ({field.track_events} events)'
    pin = _pinned_subtitle(field)
    ax.set_title(_title_or(title, f"{auto} — {pin}" if pin else auto))
    _draw_result_credit(fig, field)
    return fig, ax


def _distinct_default_labels(fields):
    """Each field's ``model`` as its legend / panel label, with what tells two
    fields of one model apart added where they share it: the backend, the
    run mode, else the pinned coordinates (``'Bellhop — Depth = 50 m'``),
    else the order (``'Bellhop (2)'``). A field with no model is ``#i``."""
    def run_mode(f):
        mode = getattr(f, 'run_mode', None)
        return '' if mode is None else str(getattr(mode, 'value', mode))

    def pinned(f):
        return _pinned_subtitle(f) if isinstance(f, Field) else ''

    labels = [getattr(f, 'model', '') or f"#{i}" for i, f in enumerate(fields)]
    for name in set(labels):
        group = [i for i, label in enumerate(labels) if label == name]
        if len(group) < 2:
            continue
        for describe in (lambda f: getattr(f, 'backend', '') or '', run_mode,
                         pinned):
            parts = [describe(fields[i]) for i in group]
            if all(parts) and len(set(parts)) == len(parts):
                for i, part in zip(group, parts):
                    labels[i] = f"{name} — {part}"
                break
        else:
            for n, i in enumerate(group, start=1):
                labels[i] = f"{name} ({n})"
    return labels


def _labelled_fields(fields, labels, who, *, each=''):
    """``(fields, labels)`` from a list of Fields or a ``{label: Field}``
    dict, the form every multi-field plotter takes.

    A dict supplies the labels from its keys unless ``labels`` is given.
    ``None`` entries are dropped with their labels, as models that did not
    run, so one comparison can be written for a set whose members may be
    missing. Default labels are each field's ``model``, told apart where two
    fields share one (:func:`_distinct_default_labels`). ``each`` is appended
    to the empty-input message to say what every field must already be."""
    if isinstance(fields, dict):
        if labels is None:
            labels = list(fields.keys())
        fields = list(fields.values())
    fields = list(fields)
    if labels is not None and len(labels) != len(fields):
        raise ConfigurationError(
            f"{who}: got {len(labels)} labels for {len(fields)} fields — "
            f"they must match (panels are labelled by zipping the two).")
    if labels is None:
        labels = _distinct_default_labels(fields)
    kept = [(lbl, f) for lbl, f in zip(labels, fields) if f is not None]
    if not kept:
        raise ConfigurationError(
            f"{who}: no fields to plot — pass one Field per model, as a list "
            f"or as a {{label: field}} dict{each}.",
            remediation="Pass at least one Field; entries that are None are "
                        "dropped as models that did not run.")
    return [f for _, f in kept], [lbl for lbl, _ in kept]


@typed_plot_error
def compare(
    fields,
    labels: Optional[Sequence[str]] = None,
    ax=None,
    *,
    value: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
    title: Optional[str] = None,
    **mpl_kw,
):
    """Overlay 1-D Field cuts on one axes.

    Each field must reduce to one axis, the same for all, drawn by the line
    view of :func:`~uacpy.plot.plot_field`: a loss axis increasing downward, a
    level upward, a signal-excess cut with its 0 dB line.

    Parameters
    ----------
    fields : list of Field or dict
        1-D cuts, or ``{label: Field}``; None entries (models that did not
        run) are dropped.
    labels : sequence of str, optional
        Legend label of each field of a list. Default is None: each field's
        ``model``, told apart where two share one.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    value : str, optional
        The view, as on :func:`~uacpy.plot.plot_field`. Default is None: its
        choice for the first field.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: the coordinates every
        field is pinned at, then the frequency and source depth all hold.
    **mpl_kw
        Matplotlib keywords for every line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a Field, fields of two ``kind``, a field of more
        than one axis, fields on different axes, as many labels as fields
        not given, no field, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.plot.compare_models : 2-D fields side by side.
    uacpy.plot.plot_field_difference : Two fields as one difference map.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=np.linspace(20.0, 2000.0, 200))
    >>> mirror = uacpy.analytic.lloyd_mirror(source, receiver)
    >>> free = uacpy.analytic.free_field(source, receiver)
    >>> fig, ax = uacpy.plot.compare([mirror, free],
    ...                              labels=['Lloyd mirror', 'Free field'])
    >>> len(ax.lines), ax.get_title()
    (2, 'Depth = 50 m, Frequency = 250 Hz, Source depth = 40 m')
    >>> plt.show()
    """
    fields, labels = _labelled_fields(
        fields, labels, 'compare',
        each=', each already cut to one surviving axis (field.at(...))')
    # Length-1 axes drop onto .pinned exactly as plot_field drops them, so a
    # single-receiver-depth run compares as the range cut plot_field draws.
    fields = [_drop_singleton_axes(f) if isinstance(f, Field) else f
              for f in fields]
    fig, ax = fig_ax(ax, figsize)
    common_axis = None
    for f, lbl in zip(fields, labels):
        if not isinstance(f, Field):
            kind = type(f).__name__
            raise ConfigurationError(
                f"compare: expected Field, got {kind}.",
                remediation=(f"Overlay two {kind} results on one axes with "
                             f"their own .plot(): fig, ax = a.plot(); "
                             f"b.plot(ax=ax)." if isinstance(f, Result)
                             else None))
        # Compare the QUANTITY, exactly as compare_models does: overlaying a
        # reverberation loss on a TL cut puts two different physical
        # quantities on one value axis, with one shared label — even though
        # both run in the same direction.
        if f.kind != fields[0].kind:
            raise ConfigurationError(
                f"compare: {lbl!r} is a {f.kind!r} field but "
                f"{labels[0]!r} is {fields[0].kind!r} — these are different "
                f"physical quantities and share no value axis.",
                remediation="Compare like with like, or plot them separately "
                            "with plot_field.")
        # Every field shares the first one's kind, so its default view is
        # the shared view.
        view = _default_value(fields[0]) if value is None else value
        if view in _PHASE_VALUES:
            f._check_sampling('phase', f"compare(value={view!r})")
        axes = list(f.coords)
        if len(axes) != 1:
            # A cut passed to compare itself lands in **mpl_kw unread.
            stray = [k for k in mpl_kw if k in axes]
            raise ConfigurationError(
                f"compare: each field must have exactly 1 surviving axis; "
                f"{lbl!r} has {axes}"
                + (f" ({', '.join(f'{k}=' for k in stray)} reached compare "
                   f"as a matplotlib keyword, which cuts nothing)"
                   if stray else "") + ".",
                remediation="Cut each field first, e.g. "
                            "compare([f1.at(depth=20.0), f2.at(depth=20.0)]).")
        if common_axis is None:
            common_axis = axes[0]
        elif axes[0] != common_axis:
            raise ConfigurationError(
                f"compare: axis mismatch — {labels[0]!r} on {common_axis!r}, "
                f"{lbl!r} on {axes[0]!r}."
            )
        if view in _ENVELOPE_VALUES:
            arr, value_label = _trace_envelope(f, view, who='compare')
        else:
            arr, value_label = _value_array(f, view, who='compare')
        # plot_field's own line view, so the two cannot draw one cut two
        # ways; the shared title and value label are set once, below.
        _plot_field_1d(f, arr, value_label, common_axis, view, ax=ax,
                       title='', label=lbl, figsize=figsize,
                       shade_detected=len(fields) == 1, **mpl_kw)
    # The kind check above makes the first field representative of them all,
    # so it settles the shared value-axis label, naming every weighting the
    # fields carry; an envelope view keeps the label its line view set.
    if view not in _ENVELOPE_VALUES:
        vlabel = _value_label(fields[0], view, who='compare',
                              weightings=_distinct_weightings(fields))
        if common_axis == 'depth':
            ax.set_xlabel(vlabel)
        else:
            ax.set_ylabel(vlabel)
    ax.legend()
    if title is not None:
        if title:
            ax.set_title(title)
    else:
        # The sample each cut sits at, which the nearest-sample rule of
        # Field.at may have moved off the label asked for, as plot_field
        # captions one cut alone; fields pinned differently share no caption.
        pins = {_pinned_subtitle(f) for f in fields}
        parts = [pins.pop()] if len(pins) == 1 else []
        # The identity every field shares, one frequency or one source
        # depth that no pin names: without it a 200 Hz comparison is
        # captioned by its cut alone.
        for name, attr in (('frequency', 'frequencies'),
                           ('source_depth', 'source_depths')):
            held = {None if getattr(f, attr, None) is None
                    else tuple(np.atleast_1d(getattr(f, attr)).tolist())
                    for f in fields}
            shared = next(iter(held)) if len(held) == 1 else None
            if (shared is not None and len(shared) == 1
                    and not any(name in f.pinned for f in fields)):
                parts.append(_coordinate_caption(name, shared[0]))
        caption = ', '.join(p for p in parts if p)
        if caption:
            ax.set_title(caption)
    _draw_result_credit(fig, *fields)
    return fig, ax


def _distinct_weightings(fields):
    """The frequency weightings of ``fields``, each once, in order: the kind
    check makes them one quantity, not one weighting, and an SEL axis shared
    by an LF- and an HF-weighted map is labelled by both."""
    return list(dict.fromkeys(getattr(f, 'weighting', None) for f in fields))


@typed_plot_error
def compare_models(
    fields,
    labels: Optional[Sequence[str]] = None,
    *,
    env: Optional[Environment] = None,
    source=None,
    receiver=None,
    receiver_depth_decimation: Optional[int] = None,
    receiver_range_decimation: Optional[int] = None,
    seabed: Optional[str] = None,
    value: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    ncols: Optional[int] = None,
    contours: Optional[Sequence[float]] = None,
    fig=None,
    **mpl_kw,
):
    """Draw several 2-D Fields side by side on one colour scale, one colorbar for all.

    Parameters
    ----------
    fields : list of Field or dict
        2-D fields, or ``{label: Field}``; None entries are dropped.
    labels : sequence of str, optional
        Panel title of each field of a list. Default is None: each field's
        ``model``, told apart where two share one.
    env : Environment, optional
        Draws the seafloor over the map. Default is None.
    source : Source, optional
        Sources to mark. Default is None.
    receiver : Receiver, optional
        Receivers to mark. Default is None.
    receiver_depth_decimation : int, optional
        Mark every n-th receiver depth. Default is None: thinned to fit.
    receiver_range_decimation : int, optional
        Mark every n-th receiver range. Default is None: thinned to fit.
    seabed : {'fill', 'line'}, optional
        How the ``env`` seafloor is drawn. Default is None: ``'fill'``.
    value : str, optional
        The view, as on :func:`~uacpy.plot.plot_field`. Default is None: its
        choice for the first panel.
    vmin : float, optional
        Shared lower colour limit; ``clim=(lo, hi)`` sets both. Default is
        None: fitted to all.
    vmax : float, optional
        Shared upper colour limit. Default is None: fitted to all.
    cmap : str, optional
        Colormap. Default is None: the view's.
    figsize : (float, float), optional
        Size (inches) of a new figure. Default is None: from the grid.
    title : str, optional
        Figure title. Default is None: none.
    ncols : int, optional
        Panels per row. Default is None: one row.
    contours : sequence of float, optional
        Levels (dB) contoured on every panel. Default is None.
    fig : matplotlib.figure.Figure or SubFigure, optional
        Figure the panels are drawn into. Default is None: a new figure.
    **mpl_kw
        Matplotlib keywords for every ``pcolormesh`` (``rasterized=True``).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure drawn in.
    axes : numpy.ndarray of matplotlib.axes.Axes
        The panels, 2-D ``(nrows, ncols)``, unused cells turned off.

    Raises
    ------
    ConfigurationError
        ``plot.keyword_unused`` (a decimation without ``receiver``),
        ``count.not_whole`` (a decimation below 1 or not whole); without a
        code: not a Field, a field that reduces to one axis, fields of two
        ``kind``, as many labels as fields not given, no field, ``figsize``
        beside ``fig``, a ``fig`` that is not a Figure or SubFigure, and
        input or a keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    NumericsWarning
        A field not on the first one's grid (the bar mixes grids), and a
        contour level outside a panel's range.

    See Also
    --------
    uacpy.plot.compare : 1-D cuts overlaid.
    uacpy.plot.shared_colorbar : One bar over panels drawn by hand.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> fields = {'Lloyd mirror': uacpy.analytic.lloyd_mirror(source, receiver),
    ...           'Free field': uacpy.analytic.free_field(source, receiver)}
    >>> fig, axes = uacpy.plot.compare_models(fields)
    >>> axes.shape
    (1, 2)
    >>> plt.show()
    """
    fields, labels = _labelled_fields(fields, labels, 'compare_models')
    keep_cross_section = (env is not None or source is not None
                          or receiver is not None)
    for f, lbl in zip(fields, labels):
        if not isinstance(f, Field):
            raise ConfigurationError(
                f"compare_models: expected Field, got {type(f).__name__} "
                f"for {lbl!r}.")
        surviving = list(_drop_singleton_axes(
            f, keep_cross_section=keep_cross_section).coords)
        if len(surviving) != 2:
            raise ConfigurationError(
                f"compare_models: draws one 2-D heatmap per field, but "
                f"{lbl!r} reduces to {surviving} once its length-1 axes are "
                f"dropped.",
                remediation="Overlay 1-D cuts with uacpy.plot.compare(...); "
                            "slice fields with more than two axes with "
                            ".at(...) first.")
    n = len(fields)
    if ncols is None:
        ncols = n
    nrows = int(np.ceil(n / ncols))

    ref = fields[0]
    for f, lbl in zip(fields[1:], labels[1:]):
        # Compare the QUANTITY, not the kind: a complex pressure field and a
        # real TL field are the same quantity written two ways, and comparing
        # them is the ordinary case. A reverberation loss shares TL's
        # representation exactly but is a different quantity, and putting the
        # two on one colour scale asserts an equivalence that does not hold.
        if f.kind != ref.kind:
            raise ConfigurationError(
                f"compare_models: {lbl!r} is a {f.kind!r} field but "
                f"{labels[0]!r} is {ref.kind!r} — these are different "
                f"physical quantities and share no colour scale.",
                remediation="Compare like with like, or plot them separately "
                            "with plot_field.")
        # The package's one "same grid" rule, the one the metrics refuse by.
        if not same_grid(ref, f):
            _plot_warn(
                f"compare_models: {lbl!r} is not on {labels[0]!r}'s grid "
                f"(uacpy.metrics.same_grid); the shared colourbar mixes "
                "different sample grids.", NumericsWarning,
            )

    # Every panel here shares one kind already, so ``ref`` settles the view
    # and the styling for the whole figure — both read from the same tables
    # plot_field reads, so a panel is drawn as if it had been plotted on its
    # own.
    if value is None:
        value = _default_value(ref)
    style_cmap, style_vmin, style_vmax = _value_style(ref, value)
    if (_is_dB_form(ref, value)
            and ref.kind in ('signal_excess', 'difference')
            and not _is_time_domain(ref)):
        # _value_style sizes the symmetric window of a signed dB kind (signal
        # excess, a difference) from the one field it is handed, which here is
        # panel 1: sized from it alone, a second panel spanning four times as
        # wide saturates 70% of its samples, and the shared limits depend on
        # the order of the list. The magnitude is pooled over every panel
        # instead — still SYMMETRIC, so 0 dB keeps the diverging map's neutral
        # colour. The generic pooled branch below cannot do this job: its
        # asymmetric min/max would put the neutral wherever the data happen
        # to centre.
        style_vmin, style_vmax = _symmetric_span([f.data for f in fields])
    vmin, vmax = _limits_with_clim('compare_models', vmin, vmax, mpl_kw)
    if cmap is None:
        cmap = style_cmap
    if vmin is None:
        vmin = style_vmin
    if vmax is None:
        vmax = style_vmax
    if _is_loss_map(ref, value) and (vmin is None or vmax is None):
        # Loss maps share the window that holds each panel's own fitted
        # one (:func:`_loss_limits_beside`), read from the cells each panel
        # shows.
        panels = [_drop_singleton_axes(f, keep_cross_section=keep_cross_section)
                  for f in fields]
        vmin, vmax = _loss_limits_beside(vmin, vmax, [
            _levels_in_view(_drawn_levels(f, value, who='compare_models'),
                            f, env, seabed) for f in panels])
    if vmin is None or vmax is None:
        # A view with no fixed scale pools the panels: left to autoscale, each
        # ``plot_field`` would map its own panel's range and the single
        # figure-level colorbar below would then annotate the figure with only
        # the last panel's limits — two fields differing by 100x would render
        # identically. Signed quantities get a symmetric range so zero stays the
        # neutral colour; a *level* (a dB view — signal excess, |H|) is not
        # signed however negative it reads, and forcing -80..-20 dB out to ±80
        # would leave it occupying half the colormap.
        pooled = [_drawn_levels(f, value, who='compare_models').ravel()
                  for f in fields]
        finite = np.concatenate([p[np.isfinite(p)] for p in pooled]) \
            if any(np.isfinite(p).any() for p in pooled) else np.array([0.0])
        if _is_time_domain(ref):
            # As in plot_field: a wavefield is clipped to ±RMS so silence
            # between arrivals does not wash out the wavefront. Taken over the
            # pooled samples, so every panel saturates at one shared level.
            mag = np.abs(finite)
            rms = float(np.sqrt(np.mean(mag ** 2)))
            span = rms if rms > 0 else float(mag.max())
            lo, hi = -span, span
        elif value in ('real', 'imag'):
            span = float(np.max(np.abs(finite))) or 1.0
            lo, hi = -span, span
        elif value == 'magnitude':
            # As in plot_field: the modulus is non-negative and starts at 0,
            # the quiet end of its ordered colormap.
            lo, hi = 0.0, float(np.max(finite)) or 1.0
        else:
            # A dB view: the no-energy cells are out of ``pooled``
            # (``_drawn_levels``), exactly as in plot_field — left in, one
            # zero cell would make the shared bar infinite.
            levels = finite
            lo, hi = float(np.min(levels)), float(np.max(levels))
            if hi <= lo:                       # a constant field has no range
                lo, hi = lo - 0.5, hi + 0.5
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax

    fig, axes, _ = _grid_figure(
        fig, nrows, ncols, figsize, (6.0 * ncols + 1.6, 5.0 * nrows + 1.2),
        who='compare_models')
    axes_flat = axes.ravel()
    im_last = None
    for f, label, ax in zip(fields, labels, axes_flat):
        _draw_field(
            f, ax=ax, who='compare_models', env=env, source=source,
            receiver=receiver,
            receiver_depth_decimation=receiver_depth_decimation,
            receiver_range_decimation=receiver_range_decimation,
            seabed=seabed, value=value, vmin=vmin,
            vmax=vmax, cmap=cmap,
            title=label, contours=contours, show_colorbar=False, **mpl_kw,
        )
        # Every panel was drawn with the same vmin/vmax/cmap, so any one mesh
        # maps the shared scale — keep the last panel's value mesh for the
        # single figure-level colorbar. A panel that drew no mesh contributes
        # nothing, so a figure where none did keeps its colorbar suppressed
        # below rather than captioning the shared scale with whatever else the
        # axes holds.
        mesh = _value_mesh(ax)
        if mesh is not None:
            im_last = mesh
    # One arrow per end of the shared window that any panel's levels run past.
    drawn = np.concatenate([
        _bar_levels(f, value, env, seabed, who='compare_models').ravel()
        for f in fields])
    extend = (_colorbar_extend(drawn, im_last.get_clim())
              if im_last is not None else 'neither')
    for ax in axes_flat[n:]:
        ax.axis('off')

    # Only the lowest live panel in each column keeps its x label. ``plot_field``
    # labels every axes it is given, and the layout below uses a fixed
    # ``hspace``, so in a stacked comparison of short wide panels -- a shallow
    # water TL field is exactly that -- row i's x label prints straight over
    # row i+1's title. Walk each column upward from the bottom so that a short
    # final row leaves the panel above it labelled rather than bare.
    for col in range(ncols):
        live = [r for r in range(nrows) if r * ncols + col < n]
        for r in live[:-1]:
            axes[r][col].set_xlabel('')

    # The raw ``value`` string is the knob's name, not the quantity's: the bar
    # carries the label the panels would carry had each drawn its own.
    cbar_label = (_time_trace_label(ref) if _is_time_domain(ref)
                  else _value_label(ref, value, who='compare_models',
                                    weightings=_distinct_weightings(fields)))
    # The figure's layout engine places the panels (constrained layout on a
    # figure this plotter opened, the caller's own on a Figure or SubFigure
    # handed in), so the one bar steals its space from them and the figure
    # title and credit footnote take theirs.
    if title:
        fig.suptitle(title, fontsize='x-large', fontweight='bold')
    if im_last is not None:
        _grid_colorbar(fig, im_last, axes_flat[:n], nrows, ncols,
                       label=cbar_label, extend=extend)
    # One shape for every grid-of-panels return on this surface: the 2-D
    # axes array, matching _plot_source_depth_panels (documented in the Returns
    # section above).
    return fig, axes


@typed_plot_error
def shared_colorbar(fig, axes, *, label=None, **colorbar_kw):
    """Draw one colorbar for a row or grid of panels, from the panels' own mappable.

    Every panel must be on one colour scale. Loss maps each fitted to its own
    levels are put on the window holding all; limits a caller set are never
    moved. Draw the panels with ``show_colorbar=False``, then call this once.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure holding the panels.
    axes : matplotlib.axes.Axes or sequence of Axes
        The panels the bar describes; its room is taken from all of them.
    label : str, optional
        Colorbar label, the quantity's name. Default is None.
    **colorbar_kw
        Keywords of ``Figure.colorbar``; ``fraction`` and ``pad`` default to
        0.02, a thin bar.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        The bar.

    Raises
    ------
    ConfigurationError
        Without a code: no axes, no panel with a heatmap, panels on two
        colormaps or on two windows a caller set.

    See Also
    --------
    uacpy.plot.compare_models : Panels and their one bar in one call.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))
    >>> for ax, depth in zip(axes, [20.0, 40.0]):
    ...     field = uacpy.analytic.lloyd_mirror(
    ...         uacpy.Source(depths=depth, frequencies=250.0), receiver)
    ...     _ = uacpy.plot.plot_field(field, ax=ax, show_colorbar=False)
    >>> bar = uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')
    >>> type(bar).__name__
    'Colorbar'
    >>> plt.show()
    """
    panels = [ax for ax in np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
              if ax is not None]
    if not panels:
        raise ConfigurationError(
            "shared_colorbar: no axes given.",
            remediation="Pass the panel (or the array of panels) the bar "
                        "should describe.")

    found, past_the_scale = [], []
    for ax in panels:
        # Contour overlays are Collections too, so the heatmap is identified by
        # type rather than by position in ax.collections; the no-energy mesh
        # describes no value and is left out.
        meshes = [arr for arr in ax.collections
                  if isinstance(arr, _mcoll.QuadMesh)
                  and arr.get_gid() != _NO_ENERGY_GID]
        found.extend(meshes + list(ax.images))
        # Its cells still put an arrow at their end of the bar.
        past_the_scale.extend(
            np.inf * np.ma.compressed(arr.get_array())
            for arr in ax.collections if arr.get_gid() == _NO_ENERGY_GID)
    if not found:
        raise ConfigurationError(
            "shared_colorbar: none of these axes carries a heatmap.",
            remediation="Draw the panels with a heatmap plotter (plot_field on "
                        "a 2-D Field, plot_field_difference, …) before asking "
                        "for a bar over them; a 1-D line cut has no colour "
                        "scale to describe.")

    # Loss maps drawn one by one are each fitted to their own levels; asked
    # for one bar, they take the window that holds every one of them, as
    # the panels of compare_models do. A panel whose limits the caller set
    # keeps them, and is held to the others below.
    fitted = [mesh for mesh in found if mesh.get_gid() == _FITTED_LIMITS_GID]
    if fitted:
        shared = (min(mesh.get_clim()[0] for mesh in fitted),
                  max(mesh.get_clim()[1] for mesh in fitted))
        for mesh in fitted:
            mesh.set_clim(*shared)

    # A panel that draws no level (all NaN, or all no-energy) has no scale
    # a bar could mislabel, so it is held to nothing.
    drawn = [mesh for mesh in found
             if np.isfinite(np.ma.filled(np.ma.asarray(mesh.get_array(),
                                                       dtype=float),
                                         np.nan)).any()] or found
    reference = drawn[0]
    ref_clim, ref_cmap = reference.get_clim(), reference.get_cmap().name
    for other in drawn[1:]:
        clim, cmap = other.get_clim(), other.get_cmap().name
        if not np.allclose(clim, ref_clim, equal_nan=True) or cmap != ref_cmap:
            raise ConfigurationError(
                f"shared_colorbar: the panels are not on one colour scale — "
                f"{ref_cmap} over {ref_clim} against {cmap} over {clim}.",
                remediation="Pass the same vmin/vmax (and cmap) to every "
                            "panel, or give each its own colorbar. One bar "
                            "over two scales describes one panel and "
                            "mislabels the other.")
    colorbar_kw.setdefault('extend', _colorbar_extend(
        np.concatenate([np.ma.filled(np.ma.asarray(mesh.get_array(),
                                                   dtype=float),
                                     np.nan).ravel() for mesh in drawn]
                       + past_the_scale),
        ref_clim))
    colorbar_kw.setdefault('fraction', 0.02)
    colorbar_kw.setdefault('pad', 0.02)
    return fig.colorbar(reference, ax=panels, label=label, **colorbar_kw)


@typed_plot_error
def plot_field_difference(
    difference: Field,
    ax=None,
    *,
    env: Optional[Environment] = None,
    vmax: Optional[float] = None,
    cmap: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
    **mpl_kw,
):
    """Draw a difference map, ``field - reference`` in dB, symmetric about zero.

    The Field :func:`uacpy.metrics.tl_difference` returns, positive where
    ``field`` reads higher; a NaN cell is drawn grey, not the neutral
    colour. A 1-D difference is drawn as a line.

    Parameters
    ----------
    difference : Field
        A Field of kind ``'difference'``.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    env : Environment, optional
        Draws the seafloor over the map. Default is None.
    vmax : float, optional
        Half-width (dB) of ``[-vmax, +vmax]``; ``vmin`` is refused. Default is
        None: ``max|difference|``.
    cmap : str, optional
        Colormap. Default is None: ``'RdBu_r'``, the neutral colour at zero.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 5).
    **mpl_kw
        Keywords of :func:`~uacpy.plot.plot_field`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a ``'difference'`` Field, colour keywords on a
        1-D difference, a ``vmax`` not positive, ``vmin``, and input or a
        keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.metrics.tl_difference : The difference map this draws.
    uacpy.plot.compare : Two fields as 1-D cuts, overlaid.
    uacpy.plot.plot_field_statistics : The residuals as one number per pair.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> mirror = uacpy.analytic.lloyd_mirror(source, receiver)
    >>> free = uacpy.analytic.free_field(source, receiver)
    >>> fig, ax = uacpy.plot.plot_field_difference(
    ...     uacpy.metrics.tl_difference(mirror, free))
    >>> ax.get_xlabel(), len(fig.axes)
    ('Range (km)', 2)
    >>> plt.show()
    """
    who = 'plot_field_difference'
    if not isinstance(difference, Field) or difference.kind != 'difference':
        raise ConfigurationError(
            f"{who}: expected a difference Field (kind='difference'); got "
            + (f"a {difference.kind!r} Field." if isinstance(difference, Field)
               else f"a {type(difference).__name__}."),
            remediation="Compute it first: d = uacpy.metrics.tl_difference("
                        "field, reference); then d.plot() or "
                        "plot_field_difference(d).")
    _refuse_colour_limits(
        who, mpl_kw, ('vmin',),
        "the map is symmetric about zero and takes vmax= only")
    is_line = len(_drop_singleton_axes(
        difference, keep_cross_section=env is not None).coords) == 1
    if is_line:
        given = [name for name, v in (('vmax', vmax), ('cmap', cmap))
                 if v is not None]
        if given:
            raise ConfigurationError(
                f"{who}: {', '.join(f'{k}=' for k in given)} sets a colour "
                f"window, but this difference reduces to one axis "
                f"({list(_drop_singleton_axes(difference).coords)}), so it "
                f"is drawn as a line with no colour axis.",
                remediation="Drop the colour knobs, or difference 2-D fields "
                            "for the heatmap.")
        colour = {}
    else:
        # ``None`` leaves the window to the 'difference' style: the data's
        # symmetric span (``_value_style``), as through plot_field.
        if vmax is not None and not (np.isfinite(vmax) and vmax > 0):
            raise ConfigurationError(
                f"{who}: vmax={vmax!r} is the half-width of the symmetric "
                f"window [-vmax, +vmax]; give a positive number of dB.")
        limit = None if vmax is None else float(vmax)
        colour = dict(vmin=None if limit is None else -limit, vmax=limit,
                      cmap=cmap)
    fig, ax = fig_ax(ax, figsize)
    drawn_before = set(map(id, ax.collections))
    _draw_field(difference, ax, who=who, env=env, title=title, **colour,
                **mpl_kw)
    if not is_line:
        # A NaN cell has no difference — no energy, or no number, in either
        # field — and blank it would read as the neutral colour, 0 dB of
        # agreement: it takes a grey instead. Only the mesh this
        # call drew: one a caller drew earlier on the same ``ax=`` is theirs.
        for mesh in ax.collections:
            if (isinstance(mesh, _mcoll.QuadMesh)
                    and id(mesh) not in drawn_before):
                mesh.set_cmap(mesh.get_cmap().with_extremes(
                    bad=NO_ENERGY_COLOR))
    # The registry names the quantity ('Difference (dB)'); the panel also
    # says which way its sign runs, the way tl_difference gives it.
    label = 'Difference (dB), field − reference'
    if is_line:
        # plot_field puts a depth cut's value on x and every other cut's on y.
        (ax.set_xlabel if 'depth' in _drop_singleton_axes(difference).coords
         else ax.set_ylabel)(label)
    for artist in ax.collections + ax.images:
        cbar = getattr(artist, 'colorbar', None)
        if cbar is not None:
            cbar.set_label(label)
    return fig, ax


#: The RMS-difference colour scale of :func:`plot_field_statistics` reaches
#: at least this (dB), so a few-dB agreement is not drawn at full scale; past
#: it, the 95th percentile of the pairs. uacpy guidance.
_RMS_COLOUR_FLOOR_DB = 10.0
#: Its top when no pair has a positive RMS to scale by. uacpy guidance.
_RMS_COLOUR_EMPTY_DB = 15.0


@typed_plot_error
def plot_field_statistics(
    statistics,
    *,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    fig=None,
):
    """Draw a FieldStatistics: each field's mean and spread, and the pairwise RMS difference.

    Left, two bars per field (mean and standard deviation of its dB view along
    the cut, not error bars); right, a tile per pair, ``n/a`` where no RMS
    exists. ``statistics.plot()`` draws the same.

    Parameters
    ----------
    statistics : FieldStatistics
        What :func:`uacpy.metrics.field_statistics` returns.
    figsize : (float, float), optional
        Size (inches) of a new figure. Default is None: (12, 5).
    title : str, optional
        Figure title. Default is None: none.
    fig : matplotlib.figure.Figure or SubFigure, optional
        Figure the panels are drawn into. Default is None: a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure drawn in.
    axes : numpy.ndarray of matplotlib.axes.Axes
        The two panels, the bar chart first.

    Raises
    ------
    ConfigurationError
        Without a code: not a FieldStatistics, ``figsize`` beside ``fig``, a
        ``fig`` that is not a Figure or SubFigure, and input or a keyword
        matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.metrics.field_statistics : The statistics drawn.
    uacpy.plot.plot_field_difference : The residual as a map.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> mirror = uacpy.analytic.lloyd_mirror(source, receiver)
    >>> free = uacpy.analytic.free_field(source, receiver)
    >>> stats = uacpy.metrics.field_statistics(
    ...     [mirror, free], ['Lloyd mirror', 'Free field'], depth=50.0)
    >>> fig, axes = uacpy.plot.plot_field_statistics(stats)
    >>> axes.shape
    (2,)
    >>> plt.show()
    """
    who = 'plot_field_statistics'
    if type(statistics).__name__ != 'FieldStatistics':
        raise ConfigurationError(
            f"{who}: expected a FieldStatistics; got "
            f"{type(statistics).__name__}.",
            remediation="Compute it first: s = uacpy.metrics."
                        "field_statistics(fields, depth=...); then s.plot().")
    names = list(statistics.labels)
    fig, axes, _owns_fig = _grid_figure(fig, 1, 2, figsize, (12, 5), who=who)
    axes = axes[0]

    x = np.arange(len(names))
    width = 0.35
    axes[0].bar(x - width / 2, statistics.mean_dB, width, label='Mean',
                alpha=0.8)
    axes[0].bar(x + width / 2, statistics.std_dB, width, label='Std',
                alpha=0.8)
    axes[0].set_xlabel('Field', fontweight='bold')
    axes[0].set_ylabel(quantity_label(statistics.kinds[0], 'dB'),
                       fontweight='bold')
    axes[0].set_title(f'Level at {statistics.depth:g} m', fontweight='bold',
                      fontsize='large')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    n = len(names)
    if n < 2:
        axes[1].text(0.5, 0.5, 'Need at least 2 fields\nfor an RMS comparison',
                     ha='center', va='center', transform=axes[1].transAxes,
                     fontsize='large')
        axes[1].axis('off')
    else:
        rms = np.asarray(statistics.rms_dB, dtype=float)
        comparable = rms[np.isfinite(rms)]
        limit = (max(_RMS_COLOUR_FLOOR_DB,
                     float(np.percentile(rms[rms > 0], 95)))
                 if comparable.size and comparable.max() > 0
                 else _RMS_COLOUR_EMPTY_DB)
        # Masked: a pair with no shared range, and a pair of different
        # kinds — both are "no answer", not agreement. The diagonal stays a
        # real 0.0 and lands on the colormap's own deep green.
        cmap = plt.get_cmap(FIELD_SPREAD_COLORMAP).with_extremes(
            bad=FIELD_SPREAD_EMPTY_COLOR)
        image = axes[1].imshow(np.ma.masked_invalid(rms), cmap=cmap,
                               vmin=0, vmax=limit, interpolation='none')
        _axes_colorbar(fig, image, ax=axes[1], label='RMS difference (dB)')
        axes[1].set_xticks(range(n))
        axes[1].set_yticks(range(n))
        axes[1].set_xticklabels(names, rotation=45, ha='right')
        axes[1].set_yticklabels(names)
        axes[1].set_title('Pairwise agreement', fontweight='bold', fontsize='large')
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                value = rms[i, j]
                if not np.isfinite(value):
                    axes[1].text(j, i, 'n/a', ha='center', va='center',
                                 color='0.3', fontweight='bold')
                    continue
                axes[1].text(j, i, f'{value:.1f}', ha='center', va='center',
                             color='white' if value > limit / 2 else 'black',
                             fontweight='bold')
    # Each field's engine joins the footnote (FieldStatistics.model_source).
    _draw_result_credit(fig, statistics)
    if title:
        fig.suptitle(title, fontweight='bold')
    return fig, axes


@typed_plot_error(keywords_of=(plot_field,))
def plot_source_depth_panels(field, *,
                             env: Optional[Environment] = None,
                             ncols: Optional[int] = None,
                             title: Optional[str] = None,
                             figsize: Optional[Tuple[float, float]] = None,
                             fig=None,
                             **kwargs):
    """Draw one panel per source depth of a Field with a ``source_depth`` axis.

    What ``field.plot()`` draws for such a field: each panel is a
    :func:`~uacpy.plot.plot_field` view titled by its depth, the source marked
    on a ``(depth, range)`` panel.

    Parameters
    ----------
    field : Field
        A field over ``source_depth``, at most two other axes of several values.
    env : Environment, optional
        Draws the seabed in every ``(depth, range)`` panel. Default is None.
    ncols : int, optional
        Panels per row. Default is None: up to 3.
    title : str, optional
        Figure title. Default is None: none.
    figsize : (float, float), optional
        Size (inches) of a new figure. Default is None: 5.5 by 4 per panel.
    fig : matplotlib.figure.Figure or SubFigure, optional
        Figure the panels are drawn into. Default is None: a new figure.
    **kwargs
        Keywords of :func:`~uacpy.plot.plot_field`, for every panel.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure drawn in.
    axes : numpy.ndarray of matplotlib.axes.Axes
        The panels, 2-D ``(nrows, ncols)``, unused cells turned off.

    Raises
    ------
    ConfigurationError
        ``plot.too_many_axes`` (more than two other axes of several values);
        without a code: not a Field, an ``env`` that is not an Environment,
        ``figsize`` beside ``fig``, a ``fig`` that is not a Figure or
        SubFigure, and the refusals of :func:`~uacpy.plot.plot_field`, and
        input or a keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    FallbackWarning
        Source weights not all one: not applied (``Field.superpose`` applies
        them).

    See Also
    --------
    uacpy.plot.plot_field : One panel.
    uacpy.stack_fields : Fields of several sources on one ``source_depth`` axis.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=[20.0, 40.0], frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(1.0, 200.0, 100),
    ...                           ranges=np.linspace(20.0, 2000.0, 200))
    >>> field = uacpy.analytic.lloyd_mirror(source, receiver)
    >>> fig, axes = uacpy.plot.plot_source_depth_panels(field)
    >>> axes.shape, axes[0, 1].get_title()
    ((1, 2), 'Source depth = 40 m')
    >>> plt.show()
    """
    return _plot_source_depth_panels(
        field, who='plot_source_depth_panels', env=env, ncols=ncols,
        title=title, figsize=figsize, fig=fig, **kwargs)


@typed_plot_error(who=lambda *args, who, **kwargs: who,
                  keywords_of=(plot_field,))
def _plot_source_depth_panels(field, *, who: str,
                              env: Optional[Environment] = None,
                              ncols: Optional[int] = None,
                              title: Optional[str] = None,
                              figsize: Optional[Tuple[float, float]] = None,
                              fig=None,
                              **kwargs):
    """:func:`plot_source_depth_panels`, its refusals naming ``who`` (the
    call the user made: ``Field.plot``, ``plot_result``).

    Each panel is a :func:`plot_field` view of one source's field titled
    by its depth (``Source depth = 20 m``), the source marked on a
    (depth, range) panel; ``title`` titles the whole figure. Extra kwargs
    forward to :func:`plot_field`, whose refusals name ``who``. A panel shows two
    axes, so a field with more than two others of several values (a
    frequency or a time beside depth and range) is refused, naming ``who``
    (the call the user made), the field's own axes and the selection that
    removes the extra one.
    """
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"{who}: expected Field, got {type(field).__name__}.")
    if env is not None and not isinstance(env, Environment):
        raise ConfigurationError(
            f"{who}: env must be an Environment; got {type(env).__name__}.",
            remediation="Pass the environment as env=; a figure to draw "
                        "into goes in fig=.")
    spread = [axis for axis, values in field.coords.items()
              if axis != 'source_depth' and values.size > 1]
    if len(spread) > 2:
        beyond = [axis for axis in spread if axis not in ('depth', 'range')]
        raise ConfigurationError(
            f"{who}: a field over {list(field.coords)} is drawn as one "
            f"two-axis panel per source depth, and {spread} are "
            f"{len(spread)} axes of several values.",
            remediation="Select one value of "
                        + ', '.join(beyond) + " first, e.g. field.at("
                        + ', '.join(f'{a}=...' for a in beyond)
                        + ").plot().",
            code='plot.too_many_axes', parameter='field')
    field._warn_if_weights_unapplied('plot')
    planes = split_source_depths(field)
    n = len(planes)
    ncols = ncols or min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes, _ = _grid_figure(
        fig, nrows, ncols, figsize, (5.5 * ncols, 4.0 * nrows), who=who)
    flat = axes.ravel()
    # A source-depth grid is "one source at a time", so each panel marks the
    # source it belongs to. The whole array on every panel would say the
    # opposite, and nothing at all leaves the reader drawing the marker by
    # hand. ``source=`` from the caller wins. Only a (depth, range) panel has
    # a place to mark it: a (range, frequency) plane of one receiver depth
    # has none.
    per_panel_source = 'source' not in kwargs
    extras = [{'source': np.atleast_1d(plane.source_depths)}
              if per_panel_source and set(plane.coords) == {'depth', 'range'}
              else {} for plane in planes]
    # Heatmaps on one colour scale (loss maps, which are fitted together; a
    # probability, a phase, or the caller's limits) share one bar beside the
    # grid; autoscaled panels keep a bar each, since each has its own scale.
    value = kwargs.get('value') or _default_value(planes[0])
    _style_cmap, style_lo, style_hi = _value_style(planes[0], value)
    overlay = (env is not None or kwargs.get('source') is not None
               or kwargs.get('receiver') is not None)
    drawn_planes = [
        _drop_singleton_axes(plane, keep_cross_section=overlay or bool(extra))
        for plane, extra in zip(planes, extras)]
    heatmaps = (not kwargs.get('stacked')
                and all(len(plane.coords) == 2 for plane in drawn_planes))
    if heatmaps:
        vmin, vmax = _limits_with_clim(who, kwargs.pop('vmin', None),
                                       kwargs.pop('vmax', None), kwargs)
        if _is_loss_map(planes[0], value) and (vmin is None or vmax is None):
            # One window for the grid: the one that holds each panel's own
            # fitted one (:func:`_loss_limits_beside`).
            vmin, vmax = _loss_limits_beside(vmin, vmax, [
                _levels_in_view(_drawn_levels(plane, value, who=who), plane,
                                env, kwargs.get('seabed'))
                for plane in drawn_planes])
        kwargs.update({name: limit for name, limit
                       in (('vmin', vmin), ('vmax', vmax))
                       if limit is not None})
    one_bar = (n > 1 and kwargs.get('show_colorbar') is None and heatmaps
               and kwargs.get('vmin', style_lo) is not None
               and kwargs.get('vmax', style_hi) is not None)
    for i, (depth, plane, extra) in enumerate(
            zip(field.coords['source_depth'], planes, extras)):
        _draw_field(plane, flat[i], who=who, env=env, **extra,
                    **({'show_colorbar': False} if one_bar else {}), **kwargs)
        flat[i].set_title(_coordinate_caption('source_depth', depth))
    for j in range(n, len(flat)):
        flat[j].axis('off')
    if title:
        fig.suptitle(title, fontweight='bold')
    label = (_time_trace_label(planes[0]) if _is_time_domain(planes[0])
             else _value_label(planes[0], value, who=who))
    drawn = (np.concatenate([
        _bar_levels(plane, value, env, kwargs.get('seabed'), who=who).ravel()
        for plane in planes]) if one_bar else None)
    # The figure's layout engine places the panels (constrained layout on a
    # figure this plotter opened, the caller's own otherwise), so the shared
    # bar steals its space from them, as in compare_models.
    if one_bar:
        mesh = _value_mesh(flat[0])
        _grid_colorbar(fig, mesh, flat[:n], nrows, ncols, label=label,
                       extend=_colorbar_extend(drawn, mesh.get_clim()))
    return fig, axes


def _squeeze_receiver_axes(field):
    """``field`` with each length-1 ``source_depth`` / ``depth`` / ``range``
    axis moved onto ``.pinned``, so one receiver's spectrum or trace needs no
    ``.at()``; the frequency or time axis it is drawn along stays."""
    for axis in ('source_depth', 'depth', 'range'):
        if axis in field.coords and field.coords[axis].size == 1:
            field = field.isel(**{axis: 0})
    return field


def _reduce_to_spectrum(field, *, who) -> Field:
    """Reduce a broadband Field to a single ``['frequency']`` spectrum.

    Singleton receiver axes are squeezed (:func:`_squeeze_receiver_axes`);
    any remaining non-frequency axis means the caller must pick a cell
    first. A refusal names ``who``."""
    if 'frequency' not in field.coords:
        raise ConfigurationError(
            f"{who}: needs a broadband field with a 'frequency' "
            f"axis; got coords {list(field.coords)}."
        )
    f = _squeeze_receiver_axes(field)
    if list(f.coords) != ['frequency']:
        raise ConfigurationError(
            f"{who}: reduce to one (depth, range) cell first, "
            f"e.g. H.at(depth=…, range=…) — after squeezing singleton axes "
            f"the remaining coords are {list(f.coords)}."
        )
    return f


@typed_plot_error
def plot_transfer_function(field, ax=None, *, title=None, label=None,
                           figsize=(8, 6), dynamic_range_dB=None, **mpl_kw):
    """Plot a transfer function ``H(f)`` at one receiver cell: modulus in dB over phase.

    Two panels share a log frequency axis, as :func:`~uacpy.plot.plot_frf`
    draws a measured FRF; the modulus is the field's ``'level'`` view, a
    no-energy sample a gap. Reduce the field first, ``H.at(depth=..., range=...)``.

    Parameters
    ----------
    field : Field
        A complex ``H(f)`` reduced to one receiver cell.
    ax : (Axes, Axes), optional
        The ``(ax_mag, ax_phase)`` pair, anything that unpacks into two Axes.
        Default is None: a new figure.
    title : str, optional
        Title of the modulus panel, ``''`` for none. Default is None:
        ``'Frequency response'`` (``'Received spectrum'``) and the cell.
    label : str, optional
        Legend label, adding a legend. Default is None.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 6).
    dynamic_range_dB : float, optional
        Floor (dB) below the peak ``|H|``, where a null is drawn. Default is
        None: 120 dB.
    **mpl_kw
        Matplotlib keywords for both lines.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure drawn in.
    axes : numpy.ndarray of matplotlib.axes.Axes
        The ``(ax_mag, ax_phase)`` pair.

    Raises
    ------
    ConfigurationError
        ``field.no_level`` (a kind with no dB form, a specific impedance);
        without a code: not a Field, a real spectrum (no phase), no
        ``frequency`` axis, more than one cell, an ``ax`` that is not a
        pair, and input or a keyword matplotlib cannot take, leaving no
        figure.

    Warns
    -----
    FallbackWarning
        Every sample outside the plotted y range.

    See Also
    --------
    uacpy.plot.plot_frf : A measured frequency response on the same axes.
    uacpy.plot.plot_impulse_response : The response in time.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=40.0, frequencies=np.arange(50.0, 451.0, 5.0))
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[1000.0])
    >>> fig, axes = uacpy.plot.plot_transfer_function(
    ...     uacpy.analytic.lloyd_mirror(source, receiver))
    >>> axes.shape
    (2,)
    >>> plt.show()
    """
    who = 'plot_transfer_function'
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"plot_transfer_function: expected Field, got "
            f"{type(field).__name__}.")
    axes = (None if ax is None
            else _axes_pair('plot_transfer_function', ax,
                            '(ax_mag, ax_phase)',
                            'plt.subplots(2, 1, sharex=True)'))
    spec = _reduce_to_spectrum(field, who='plot_transfer_function')
    if not spec.is_complex:
        raise ConfigurationError(
            "plot_transfer_function: needs a complex H(f) (a real "
            "dB spectrum has no phase panel) — plot it with "
            ".plot(value='dB') instead."
        )
    owns_fig = axes is None
    if owns_fig:
        fig, (ax_mag, ax_phase) = plt.subplots(
            2, 1, sharex=True, figsize=figsize)
    else:
        ax_mag, ax_phase = axes
        fig = ax_mag.figure
    span = (NULL_FLOOR_DB if dynamic_range_dB is None else
            _checked_dynamic_range_dB(who, dynamic_range_dB))
    # A received spectrum is captioned by its registry name; any other
    # spectrum the plot takes is a transfer function.
    caption = ('Frequency response' if spec.kind != 'received_spectrum'
               else quantity(spec.kind).long_names[spec.unit].capitalize())
    pin = _pinned_subtitle(spec)
    # The field's own level view (its unit and reference in the label), the
    # no-energy sample a gap, a null on the floor ``span`` under the peak;
    # then plot_frf's picture.
    level, level_label = _value_array(spec, 'level', who=who)
    level = _no_energy_as_gap(np.asarray(level).ravel())
    if np.isfinite(level).any():
        level = np.maximum(level, np.nanmax(level) - span)
    phase, _ = _value_array(spec, 'phase', who=who)
    _draw_frf_pair(
        ax_mag, ax_phase, np.asarray(spec.coords['frequency'], dtype=float),
        level, np.asarray(phase).ravel(), value_label=level_label,
        title=_title_or(title, f"{caption} — {pin}" if pin else caption),
        label=label, who=who, **mpl_kw)
    _draw_result_credit(fig, spec)
    return fig, np.array([ax_mag, ax_phase], dtype=object)


@typed_plot_error
def plot_impulse_response(field, ax=None, *, title=None, figsize=(8, 4),
                          **kwargs):
    """Plot an impulse response ``h(t)`` (1/s) at one receiver cell.

    Hand it ``H.to_time_trace(...)`` or one cell of
    :meth:`~uacpy.Field.impulse_response`; a transfer function ``H(f)`` is
    refused, naming those calls.

    Parameters
    ----------
    field : Field
        An impulse response on a ``time`` axis, reduced to one receiver cell.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    title : str, optional
        Axes title. Default is None: the default caption.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 4).
    **kwargs
        Keywords of the trace's ``Field.plot``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a Field, a kind other than
        ``'impulse_response'`` on ``time``, more than one cell, and input or
        a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_transfer_function : The response in frequency.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import free_field
    >>> source = uacpy.Source(depths=50.0, frequencies=np.arange(100.0, 401.0, 10.0))
    >>> receiver = uacpy.Receiver(depths=[50.0], ranges=[1000.0])
    >>> ir = free_field(source, receiver).impulse_response(sample_rate=4000.0)
    >>> fig, ax = uacpy.plot.plot_impulse_response(ir)
    >>> len(ax.lines)
    1
    >>> plt.show()
    """
    who = 'plot_impulse_response'
    if not isinstance(field, Field):
        raise ConfigurationError(
            f"{who}: expected Field, got {type(field).__name__}.")
    if field.kind != 'impulse_response' or 'time' not in field.coords:
        raise ConfigurationError(
            f"{who}: draws an impulse response h(t) (kind="
            f"'impulse_response' on a 'time' axis); got kind={field.kind!r} "
            f"on axes {list(field.coords)}. Compute it first: "
            f"H.to_time_trace(depth=…, range=…, sample_rate=fs), or "
            f"H.impulse_response(sample_rate=fs).at(depth=…, range=…).")
    trace = _squeeze_receiver_axes(field)
    if list(trace.coords) != ['time']:
        raise ConfigurationError(
            f"{who}: draws one receiver's h(t); after squeezing singleton "
            f"axes the remaining axes are {list(trace.coords)}. Select one "
            f"cell first, e.g. ir.at(depth=…, range=…).")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    # The trace is tagged kind='impulse_response', unit='1/s', so its own
    # plot reads 'h(t) (1/s)' from the quantity registry; that plot credits
    # its model in the figure's footnote.
    trace.plot(ax=ax, title=title, **kwargs)
    return fig, ax
