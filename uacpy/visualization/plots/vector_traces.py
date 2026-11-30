"""The vector-sensor trace plotter: a :class:`~uacpy.core.results.VectorField`
over ``time``, its pressure and components stacked on one time axis beside
their hodographs, the particle motion in the planes of the frame (Akal &
Berkson, *Ocean Seismo-Acoustics*, p.630, Fig. 2). The views of a vector in
range and depth are :mod:`.vectors`'."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from matplotlib.ticker import EngFormatter, MaxNLocator

from uacpy.core._validate import require_positive_finite_scalar
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results.vector import _quantity_words
from uacpy.visualization.plots._credits import _draw_result_credit
from uacpy.visualization.plots._figure import (_ConstrainedFigure,
                                               _grid_figure, _title_or,
                                               invert_yaxis_once,
                                               typed_plot_error)
from uacpy.visualization.plots._values import (_coord_label,
                                               _coordinate_value,
                                               _pinned_subtitle,
                                               _value_symbol)
from uacpy.visualization.plots.vectors import _check_vector, _panel_axes


#: The hodograph planes of each frame: the component across, the component
#: down (positive down: a sensor's y, z and the vertical are drawn down the
#: panel, x and the radial across it, the right-handed view of Akal &
#: Berkson's Fig. 2 with z down), and the panel's title.
_PLANES = {
    'sensor': (('x', 'y', 'Top (x–y)'),
               ('x', 'z', 'Side (x–z)'),
               ('y', 'z', 'Front (y–z)')),
    'cylindrical': (('radial', 'vertical', 'Side (r–z)'),),
}


@typed_plot_error
def plot_vector_traces(vf, ax=None, *, show_hodograph: bool = False,
                       impedance: Optional[float] = None,
                       title: Optional[str] = None,
                       figsize: Tuple[float, float] = (10, 6)):
    """What a vector sensor records: every part of a
    :class:`~uacpy.core.results.VectorField` over ``time`` stacked on one
    time axis, the pressure first, then the components in the frame's
    order (Akal & Berkson, *Ocean Seismo-Acoustics*, p.630, Fig. 2: a
    hydrophone and three geophones). One line per cell: black for one
    sensor, a colour each, named in a legend, for a few. What ``vf.plot()``
    draws of a record of at most four cells.

    ``show_hodograph=True`` adds the particle motion beside the traces,
    over the whole record (window it first with ``vf.window(time=…)``): in
    the sensor frame three views, the layout of that figure — the top
    (x across, y down), the side (x across, z down) and the front (y
    across, z down), the right-handed views of axes with z down — and in
    the cylindrical frame the side view (radial across, vertical down)
    alone, an axisymmetric field having no transverse motion. The views
    share one scale and an equal aspect, so a motion's shape is its true
    one, and an arrow at its largest excursion marks its sense.

    Parameters
    ----------
    vf : VectorField
        A vector over ``time`` (``vf.to_time_trace(...)`` for one sensor,
        ``vf.synthesize_time_series(...)`` sliced to a few cells).
    ax : sequence of matplotlib.axes.Axes, optional
        One Axes per part, then, with ``show_hodograph=True``, one per view
        (three in the sensor frame, one in the cylindrical frame); a new
        figure when omitted.
    show_hodograph : bool, optional
        Draw the particle-motion views beside the traces. Default
        ``False``.
    impedance : float, optional
        A characteristic impedance ``ρc`` (Pa·s/m) the velocity channels
        are multiplied by, so they read in Pa on the pressure's scale, and
        a new figure's traces share it (Jensen et al., *Computational Ocean
        Acoustics*, eq. 10.65 pre-weights them by ``ρ0·c``). A velocity
        only.
    title : str, optional
        Titles the whole figure. ``None`` titles a figure this plotter
        opens with the coordinates the record is pinned at (``Depth = 50
        m, Range = 1 km``); ``''`` draws no title.
    figsize : tuple, optional
        Size (inches) of a new figure. Default ``(10, 6)``.

    Returns
    -------
    fig, axes : Figure, ndarray of Axes
        The figure and its panels: the traces, in the order of
        ``vf.parts``, then the views.
    """
    return _plot_vector_traces(vf, ax, who='plot_vector_traces',
                               show_hodograph=show_hodograph,
                               impedance=impedance, title=title,
                               figsize=figsize)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_vector_traces(vf, ax=None, *, who: str,
                        show_hodograph: bool = False,
                        impedance: Optional[float] = None,
                        title: Optional[str] = None,
                        figsize: Tuple[float, float] = (10, 6)):
    """:func:`plot_vector_traces`, its refusals naming ``who``, the call
    the user made (``VectorField.plot``, ``plot_result``)."""
    _check_vector(vf, who)
    if 'time' not in vf.axes:
        raise ConfigurationError(
            f"{who}: draws traces over time, and this vector is over "
            f"{vf.axes}.",
            remediation="Synthesise them first: vf.to_time_trace(...) for "
                        "one sensor, or vf.synthesize_time_series(...).",
            code='plot.not_traces', parameter='vf')
    scale = 1.0
    if impedance is not None:
        if vf.quantity != 'velocity':
            raise ConfigurationError(
                f"{who}: impedance= turns a particle velocity into Pa; "
                f"this vector is {_quantity_words(vf.quantity)}.",
                remediation="Drop impedance=.",
                code='plot.not_velocity', parameter='impedance')
        scale = require_positive_finite_scalar(impedance, who, 'impedance',
                                               ' Pa·s/m')
    for name, values in vf.coords.items():
        if values.size == 1 and name != 'time':
            vf = vf.isel(**{name: 0})
    parts = list(vf.parts.items())
    planes = _PLANES[vf.frame] if show_hodograph else ()
    owns = ax is None
    if owns:
        fig, trace_axes, plane_axes = _trace_figure(
            len(parts), vf.frame if planes else None, figsize, who=who,
            shared=impedance is not None)
    else:
        axes = _panel_axes(ax, len(parts) + len(planes), who,
                           'part' + (' and one per view' if planes else ''),
                           f"plt.subplots({len(parts) + len(planes)}, 1)[1]")
        trace_axes, plane_axes = list(axes[:len(parts)]), list(
            axes[len(parts):])
        fig = trace_axes[0].figure

    first = parts[0][1]
    others = [name for name in first.coords if name != 'time']
    cells = list(np.ndindex(*(first.coords[n].size for n in others)))
    colours = (['k'] if len(cells) == 1
               else [f'C{k % 10}' for k in range(len(cells))])

    def series(part):
        """The part's samples, one row per cell, scaled to Pa by the
        impedance for a velocity component."""
        rows = np.moveaxis(np.asarray(part.view('real'), dtype=float),
                           list(part.coords).index('time'), -1).reshape(
            len(cells), -1)
        return rows * (scale if part.kind != 'pressure' else 1.0)

    def name_of(part):
        symbol = _value_symbol(part)
        if impedance is not None and part.kind != 'pressure':
            return f"ρc·{symbol}", 'Pa'
        return symbol, part.unit

    time = first.coords['time']
    for panel, (_, part) in zip(trace_axes, parts):
        rows = series(part)
        for cell, colour, row in zip(cells, colours, rows):
            panel.plot(time, row, color=colour, linewidth=0.8,
                       label=', '.join(
                           _coordinate_value(n, first.coords[n][k])
                           for n, k in zip(others, cell)))
        symbol, unit = name_of(part)
        panel.set_ylabel(f"{symbol} ({unit})")
        # The prefix on each tick (500p for 500 pm/s), so no offset text
        # crowds a panel's label.
        panel.yaxis.set_major_formatter(EngFormatter(sep=''))
        panel.grid(True, alpha=0.3)
    trace_axes[-1].set_xlabel(_coord_label('time', first))
    if len(cells) > 1:
        trace_axes[0].legend(loc='upper right', fontsize='small')

    if planes:
        components = {name: series(part) for name, part in parts}
        reach = max(float(np.nanmax(np.abs(components[name])))
                    for plane in planes for name in plane[:2])
        reach = 1.05 * reach if reach > 0 else 1.0
        for panel, (across, down, caption) in zip(plane_axes, planes):
            for colour, h, v in zip(colours, components[across],
                                    components[down]):
                panel.plot(h, v, color=colour, linewidth=0.8)
                _mark_sense(panel, h, v, colour)
            panel.set_xlim(-reach, reach)
            panel.set_ylim(-reach, reach)
            invert_yaxis_once(panel)
            panel.set_aspect('equal', adjustable='box')
            for axis, name in ((panel.xaxis, across), (panel.yaxis, down)):
                symbol, unit = name_of(vf.parts[name])
                axis.set_label_text(f"{symbol} ({unit})")
                axis.set_major_formatter(EngFormatter(sep=''))
                axis.set_major_locator(MaxNLocator(4, symmetric=True))
            panel.set_title(caption)
            panel.grid(True, alpha=0.3)
    _draw_result_credit(fig, first)
    heading = _title_or(title, _pinned_subtitle(first) if owns else '')
    if heading:
        fig.suptitle(heading, fontweight='bold')
    return fig, np.array(list(trace_axes) + list(plane_axes), dtype=object)


def _mark_sense(ax, across, down, colour) -> None:
    """An arrowhead on the particle path at its largest excursion, pointing
    the way the particle moves there."""
    if across.size < 2:
        return
    k = min(int(np.nanargmax(np.hypot(across, down))), across.size - 2)
    ax.annotate('', xy=(across[k + 1], down[k + 1]),
                xytext=(across[k], down[k]),
                arrowprops=dict(arrowstyle='-|>', color=colour, lw=0.8))


def _trace_figure(count: int, frame: Optional[str], figsize, *, who: str,
                  shared: bool):
    """A new figure of ``count`` trace panels on one time axis (one value
    axis too when ``shared``), with, when ``frame`` names one, the
    hodograph views of that frame beside them: ``(fig, traces, views)``.
    The sensor frame's three views are laid out as the drawing of a part
    is, the top view over the side view and the front view beside it."""
    import matplotlib.pyplot as plt
    if frame is None:
        fig, grid, _ = _grid_figure(None, count, 1, figsize, figsize,
                                    who=who, sharex=True, sharey=shared)
        return fig, list(grid.ravel()), []
    fig = plt.figure(figsize=figsize, layout='constrained',
                     FigureClass=_ConstrainedFigure)
    left, right = fig.subfigures(1, 2, width_ratios=(3, 2),
                                 squeeze=False)[0]
    traces = left.subplots(count, 1, sharex=True, sharey=shared,
                           squeeze=False).ravel()
    if frame == 'cylindrical':
        return fig, list(traces), [right.subplots(1, 1)]
    grid = right.subplots(2, 2)
    grid[0, 1].remove()
    return fig, list(traces), [grid[0, 0], grid[1, 0], grid[1, 1]]
