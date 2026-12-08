"""Time-domain field animation and snapshot montages."""

from __future__ import annotations


import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Sequence, Tuple

from uacpy.core.environment import Environment
from uacpy.core._grid import nearest_drawn_index
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import Field
from uacpy.core.results._superposition import split_source_depths
from uacpy.visualization.style import LINEAR_VIEW_COLORMAP
from uacpy.visualization.plots._credits import _draw_result_credit
from uacpy.visualization.plots._figure import (_axes_colorbar, _grid_figure,
                                               typed_plot_error)
from uacpy.visualization.plots._grids import (_depth_range_heatmap,
                                              _painted_x_span)
from uacpy.visualization.plots._overlays import (DEPTH_AXIS_HEADROOM,
                                                 _draw_geometry,
                                                 _overlay_seafloor,
                                                 ZORDER_SOURCE)
from uacpy.visualization.plots._values import (_coordinate_caption,
                                               _time_trace_label)


_TIME_AXES = ('depth', 'range', 'time')


def _time_layout(field, who: str, what: str = 'field'):
    """``(data, depths, ranges, times)`` of a time-series field in the
    canonical (depth, range, time) layout, whatever storage order
    ``field.coords`` declares. Refuses a field missing any of the three axes
    by name, so no caller indexes a coordinate it does not have, and a field
    with any further axis (the ``source_depth`` axis of a multi-depth run),
    which no one (depth, range) frame can show, naming the selection or sum
    that removes it."""
    coords = getattr(field, 'coords', {})
    missing = set(_TIME_AXES) - set(coords)
    if missing:
        raise ConfigurationError(
            f"{who}: {what} is missing coord axes {sorted(missing)}. "
            f"Need depth, range, and time — got {list(coords)}.")
    extra = [a for a in coords if a not in _TIME_AXES]
    if extra:
        raise ConfigurationError(
            f"{who}: {what} has the axes {list(coords)}; a (depth, range) "
            f"frame over time shows only depth, range and time, not "
            f"{extra}.",
            remediation=(
                "Animate one source with field.at(source_depth=...), or the "
                "sources driven together with field.superpose(); "
                "plot_time_snapshots(field, ...) draws one row per source "
                "depth." if 'source_depth' in extra else
                f"Select one value of each with field.at("
                f"{', '.join(f'{a}=...' for a in extra)})."))
    order = list(coords)
    data = np.moveaxis(np.asarray(field.data),
                       [order.index(a) for a in _TIME_AXES], [0, 1, 2])
    return (data, *(np.asarray(coords[a], dtype=float) for a in _TIME_AXES))


#: The snapshot montage's default slot (inches): a panel drawn at its data
#: aspect ('auto'), and the share of the width a 4:1-floored panel is tall,
#: plus the room its title and axis labels take (uacpy guidance).
_SNAPSHOT_PANEL_WIDTH_IN = 3.2
_SNAPSHOT_PANEL_HEIGHT_IN = 2.8
_SNAPSHOT_FLOOR_HEIGHT_RATIO = 0.25
_SNAPSHOT_PANEL_TEXT_IN = 1.0


def _snapshot_aspect(depths, ranges):
    """The default axes aspect of a (depth, range) snapshot panel.

    The panel is km in x and m in y, so ``1/1000`` displays 1 m of depth as
    long as 1 m of range — isotropic, wavefronts stay round. The gate admits
    only long, shallow panels — range span more than ten times depth span —
    so their depth/range ratio is under 0.1 and an isotropic panel would be a
    sliver at most 1:10. Every panel the gate admits is therefore stretched to
    a 4:1 floor: a quarter as tall as it is wide. Isotropic is not offered
    inside the gate for that reason (a ``ratio >= 0.25`` condition would
    contradict the gate and select nothing); a caller who wants it passes
    ``aspect=1/1000``. A single receiver depth has no depth span to scale by
    and takes ``'auto'``, as does every panel outside the gate."""
    range_span = float(ranges[-1] - ranges[0])
    depth_span = float(depths[-1] - depths[0])
    if depth_span > 0 and range_span > 10.0 * depth_span:
        ratio = depth_span / range_span
        return _SNAPSHOT_FLOOR_HEIGHT_RATIO / ratio / 1000.0
    return 'auto'


def _pmax_percentile(data) -> float:
    """Symmetric colour limit for ±pressure: the 99.5th percentile of
    ``|data|`` over the finite samples, so the early-time near-source spike
    does not wash out later frames. Falls back to the maximum when that
    percentile is zero (a field silent almost everywhere) and to 1.0 when
    nothing is finite."""
    finite = np.asarray(data)[np.isfinite(data)]
    if finite.size == 0:
        return 1.0
    p = float(np.percentile(np.abs(finite), 99.5))
    return p if p > 0 else (float(np.max(np.abs(finite))) or 1.0)


#: Most frames an animation takes when ``frame_stride`` is unset (uacpy
#: guidance: 10 s at the default 30 fps).
_DEFAULT_MAX_FRAMES = 300


@typed_plot_error
def animate_field(
    field: 'Field',
    ax=None,
    *,
    env: Optional[Environment] = None,
    fps: int = 30,
    frame_stride: Optional[int] = None,
    p_max: Optional[float] = None,
    cmap: Optional[str] = None,
    show_source: bool = True,
    show_seafloor: bool = True,
    show_time: bool = True,
    title: Optional[str] = None,
    aspect=None,
    show_colorbar: bool = True,
    figsize: Tuple[float, float] = (8, 4.5),
):
    """Animate a time-series :class:`Field` as a (depth, range) heatmap
    that evolves along the time axis.

    Parameters
    ----------
    field : Field
        Must have ``coords={'depth', 'range',
        'time'}``. Data is real-valued p(d, r, t).
    env : Environment, optional
        When supplied, the seafloor overlay is drawn on top of the field —
        same convention as :func:`plot_field`.
    fps : int, optional
        Playback frame rate. Default 30. The animation's elapsed wall-
        time is ``n_frames / fps``.
    frame_stride : int, optional
        Sub-sample the time axis. ``None`` (default) caps the animation
        at 300 frames: the stride is ``ceil(n_t / 300)``. Set to 1 to
        render every sample (large outputs).
    p_max : float, optional
        Symmetric colour-scale range ``[-p_max, +p_max]``. ``None``
        (default) uses the 99.5th percentile of ``|data|`` over the
        whole field — keeps the wave visible without the early-time
        near-source spike washing out later frames.
    cmap : str, optional
        Diverging colormap for ±pressure. ``None`` (default) is the signed
        map every linear pressure view shares,
        :data:`uacpy.visualization.style.LINEAR_VIEW_COLORMAP`.
    ax : matplotlib.axes.Axes, optional
        Target axes. ``None`` creates a fresh figure.
    show_source : bool, optional
        Mark the source at range 0 and ``field.source_depths`` when the
        field carries them, as :func:`plot_field`'s ``source=`` does; the
        x axis widens so the marker stays on screen when the grid starts
        past r = 0.
    show_seafloor : bool, optional
        Overlay env.bathymetry (or env.depth) on every frame.
    show_time : bool, optional
        Draw the current frame time (ms) in a boxed label in the top-right
        corner of the axes.
    title : str, optional
        Custom title prefix. ``None`` uses ``f"{field.model} — p(d, r, t)"``.
    aspect : str or float, optional
        The axes aspect, as on :func:`plot_time_snapshots` (the same
        (depth, range) panel). ``None`` (default) stretches a panel whose
        range axis spans more than ten times its depth axis to a 4:1 floor
        — at least a quarter as tall as it is wide — and gives every other
        panel ``'auto'``. Pass a number to override, e.g. ``aspect=1/1000``
        for an isotropic panel (range in km, depth in m: wavefronts
        round).
    show_colorbar : bool, optional
        Draw the pressure colorbar, labelled from the field's own kind and
        unit as :func:`plot_field` labels it. Default True.
    figsize : tuple, optional
        Size (inches) of the new figure, ``(8, 4.5)`` by default; unused
        when ``ax`` is given.

    Each cell is drawn at its own coordinates: an evenly spaced grid as an
    image, any other grid (a receiver fan dense near the surface) as a mesh
    centred on each sample. The field's model, and the data sources of the
    ``env`` drawn, are credited in the figure's footnote.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Caller decides how to render: ``ani.save('out.mp4',
        writer='ffmpeg')`` (requires ffmpeg), ``ani.save('out.gif',
        writer=PillowWriter(fps=fps))`` (no extra deps), or
        ``HTML(ani.to_jshtml())`` for notebook embedding.
    """
    from matplotlib.animation import FuncAnimation

    if not isinstance(field, Field) or 'time' not in getattr(field, 'coords', {}):
        raise ConfigurationError(
            "animate_field: needs a Field carrying a 'time' axis. "
            f"Got coords={tuple(getattr(field, 'coords', ()))!r}."
        )
    data, depths, ranges, times = _time_layout(field, 'animate_field')
    n_t = times.size

    if frame_stride is None:
        frame_stride = max(1, -(-n_t // _DEFAULT_MAX_FRAMES))
    # A stride of 0 divides by zero inside `np.arange`, and a negative one
    # yields an empty frame index that fails later as an IndexError blaming the
    # caller's arrays. The test is numeric, not `isinstance(int)`, so the
    # numpy integers a `range`/`shape` expression produces keep working.
    if frame_stride < 1:
        raise ConfigurationError(
            f"animate_field: frame_stride must be at least 1, got "
            f"{frame_stride!r}. It sub-samples the time axis — 1 renders every "
            f"sample, and None caps the animation at ~300 frames.")
    frame_idx = np.arange(0, n_t, frame_stride)
    n_frames = frame_idx.size

    if p_max is None:
        p_max = _pmax_percentile(data)

    if cmap is None:
        cmap = LINEAR_VIEW_COLORMAP
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # An image on an even grid (one set_array per frame), a mesh elsewhere;
    # both take set_array in _update below.
    im = _depth_range_heatmap(
        ax, ranges, depths, data[:, :, frame_idx[0]],
        aspect=_snapshot_aspect(depths, ranges) if aspect is None else aspect,
        cmap=cmap,
        vmin=-p_max, vmax=p_max,
        zorder=1,
    )
    if show_colorbar:
        cbar = _axes_colorbar(fig, im, ax=ax)
        cbar.set_label(_time_trace_label(field))

    ax.set_xlabel('Range (km)')
    ax.set_ylabel('Depth (m)')
    base_title = title if title is not None else (
        f"{field.model} — p(d, r, t)" if field.model else "p(d, r, t)"
    )

    if show_seafloor and env is not None:
        _overlay_seafloor(ax, env, ranges, painted=im)

    # Credited before the source star, which is sized in the panel's pixels.
    _draw_result_credit(fig, field, env=env if show_seafloor else None)
    if show_source:
        _draw_geometry(ax, field.source_depths)

    time_label = ax.text(
        0.98, 0.96, '', transform=ax.transAxes,
        ha='right', va='top', fontsize='small',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85),
        zorder=ZORDER_SOURCE + 1,
    )

    def _update(k: int):
        i = frame_idx[k]
        im.set_array(data[:, :, i])
        if show_time:
            time_label.set_text(f"t = {times[i] * 1000:.1f} ms")
        ax.set_title(base_title)
        return im, time_label

    ani = FuncAnimation(
        fig, _update, frames=n_frames,
        interval=1000.0 / max(fps, 1), blit=False, repeat=True,
    )
    return ani


@typed_plot_error
def save_animation(
    field: 'Field',
    path,
    *,
    fps: int = 30,
    figsize: Tuple[float, float] = (8, 4.5),
    writer=None,
    **animate_kwargs,
):
    """Render a time-series :class:`Field` to a GIF or MP4 file.

    Wraps :func:`animate_field` with a fresh figure, the right
    matplotlib writer (inferred from ``path`` suffix when ``writer`` is
    ``None``), and closes the figure on the way out. All
    ``animate_field`` knobs are forwarded — e.g. ``aspect``, ``cmap``,
    ``frame_stride``, ``p_max``, ``title``, ``env``.

    Parameters
    ----------
    field : Field
        Time-domain field (carrying a ``'time'`` axis).
    path : str or Path
        Output file. ``.gif`` → :class:`PillowWriter`; ``.mp4`` →
        ``'ffmpeg'`` (requires ffmpeg installed).
    fps : int, optional
        Playback frame rate. Default 30, as :func:`animate_field`'s.
    figsize : tuple, optional
        Figure size (inches). Default ``(8, 4.5)``, as
        :func:`animate_field`'s.
    writer : matplotlib animation writer, optional
        Override the suffix-inferred writer.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    from pathlib import Path as _Path
    out = _Path(path)
    if writer is None:
        suffix = out.suffix.lower()
        if suffix == '.gif':
            from matplotlib.animation import PillowWriter
            writer = PillowWriter(fps=fps)
        elif suffix in ('.mp4', '.mov', '.mkv'):
            writer = 'ffmpeg'
        else:
            raise ConfigurationError(
                f"save_animation: cannot infer writer for suffix "
                f"{suffix!r} — pass `writer=` explicitly. Known "
                "suffixes: .gif, .mp4, .mov, .mkv."
            )
    fig, ax = plt.subplots(figsize=figsize)
    try:
        ani = animate_field(field, fps=fps, ax=ax, **animate_kwargs)
        ani.save(str(out), writer=writer)
    finally:
        plt.close(fig)
    return out


@typed_plot_error
def plot_time_snapshots(
    fields,
    times: Sequence[float],
    *,
    env: Optional[Environment] = None,
    cmap: Optional[str] = None,
    aspect=None,
    p_max=None,
    figsize_per_panel: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    fig=None,
    show_colorbar: bool = True,
):
    """Snapshot grid: per-model rows × per-time columns of ``p(d, r, t)``.

    Time-series analogue of :func:`compare_models`. Each row is one
    field, each column is the time slice nearest ``times[j]``. Useful
    for multi-solver comparison panels where the same propagation event
    is captured at matched wall-clock times across rows.

    Parameters
    ----------
    fields : Field, Mapping[str, Field], Sequence[(str, Field)] or Sequence[Field]
        Time-series fields, one row each, in the order given. A Field with a
        ``source_depth`` axis (a multi-depth run) gives one row per source
        depth, named by the depth in the unit its axis is drawn in
        (``'Source depth = 20 m'``); a mapping or a sequence of
        ``(name, field)`` pairs names them explicitly; any other bare
        :class:`Field` or a sequence of fields is named by each field's
        ``model``.
    times : sequence of float
        Wall-clock times to sample (s). Each model's nearest time bin
        is picked independently, and each cell is titled with its own.
    env : Environment, optional
        When supplied, the seafloor overlay is drawn on every panel.
    cmap : str, optional
        Diverging colormap for ±pressure. ``None`` (default) is
        :data:`uacpy.visualization.style.LINEAR_VIEW_COLORMAP`, as on
        :func:`animate_field` and :func:`plot_field`.
    aspect : str or float, optional
        The panels' axes aspect. ``None`` (default) stretches a panel whose
        range axis spans more than ten times its depth axis to a 4:1 floor —
        at least a quarter as tall as it is wide — since drawn isotropically
        (``1/1000.0``, 1 m of depth as long as 1 m of range, wavefronts round
        with range in km and depth in m) such a panel is an unreadable sliver.
        Every other panel gets ``'auto'``. Pass a number to override, e.g.
        ``aspect=1/1000`` for a genuinely isotropic panel.
    p_max : float or sequence, optional
        Symmetric colour-scale ``[-p_max, +p_max]``. ``None`` (default)
        picks a per-row 99.5th-percentile of ``|data|`` so each model's
        absolute amplitude normalisation doesn't wash out the others.
        Pass a scalar for a global scale, or a sequence of length
        ``n_models`` for explicit per-row scales. Each row carries its own
        colour bar, labelled from the field's kind and unit as
        :func:`plot_field` labels a view of a time-series field
        (``'p(t) (Pa)'``), with ``', row scale'`` appended unless a scalar
        ``p_max`` puts every row on one scale.
    figsize_per_panel : tuple, optional
        ``(width, height)`` inches per snapshot panel of a new figure.
        ``None`` (default) is ``(3.2, 2.8)``, or ``(3.2, 1.8)`` when every
        panel is drawn at the 4:1 floor (a quarter of the width tall, plus
        its title and labels).
    title : str, optional
        ``fig.suptitle`` text.
    fig : Figure or SubFigure, optional
        Draw the grid into this (a panel of a larger figure) instead of a new
        figure. Its size and layout are then the caller's — give the parent
        ``layout='constrained'`` — so each row's colorbar takes its space
        from that row's panels, and ``figsize_per_panel=`` is refused.
    show_colorbar : bool, optional
        Draw each row's colour bar. Default True; ``False`` leaves the
        rows for a :func:`shared_colorbar` (pass a scalar ``p_max`` so the
        rows share one scale).

    Each cell is drawn at its own coordinates: an evenly spaced grid as an
    image, any other grid (a receiver fan dense near the surface) as a mesh
    centred on each sample. Every row's model, and the data sources of
    ``env``, are credited in the figure's footnote, as on
    :func:`compare_models`.

    Returns
    -------
    matplotlib.figure.Figure, numpy.ndarray[matplotlib.axes.Axes]
        Figure and 2-D axes array (shape ``(n_models, n_times)``).
    """
    # Accept a multi-depth Field (one row per source depth), a single
    # Field, a sequence of Fields (auto-named by model), a {name: field}
    # dict, or a sequence of (name, field) pairs.
    if isinstance(fields, Field) and 'source_depth' in fields.coords:
        rows = [(_coordinate_caption('source_depth', z), plane)
                for z, plane in zip(fields.coords['source_depth'],
                                    split_source_depths(fields))]
    elif hasattr(fields, 'items'):
        rows = list(fields.items())
    elif isinstance(fields, Field):
        rows = [(fields.model or '', fields)]
    else:
        rows = [
            (item.model or '', item) if isinstance(item, Field) else tuple(item)
            for item in fields
        ]
    n_models = len(rows)
    n_times = len(times)
    if n_models == 0 or n_times == 0:
        raise ConfigurationError(
            f"plot_time_snapshots: empty fields or times. Got "
            f"{n_models} field(s) and {n_times} snapshot time(s); both must "
            f"be non-empty — the grid is one row per field, one column per "
            f"time.")

    if cmap is None:
        cmap = LINEAR_VIEW_COLORMAP
    layouts = [_time_layout(field, 'plot_time_snapshots',
                            f"field {(name or type(field).__name__)!r}")
               for name, field in rows]

    row_aspects = [_snapshot_aspect(depths, ranges) if aspect is None
                   else aspect for _, depths, ranges, _ in layouts]
    if figsize_per_panel is not None:
        per_panel = figsize_per_panel
    elif all(row != 'auto' for row in row_aspects) and aspect is None:
        # Every panel is drawn at the 4:1 floor, so the slot is sized to it:
        # a quarter of its width for the panel, plus its title and labels.
        width = _SNAPSHOT_PANEL_WIDTH_IN
        per_panel = (width, width * _SNAPSHOT_FLOOR_HEIGHT_RATIO
                     + _SNAPSHOT_PANEL_TEXT_IN)
    else:
        per_panel = (_SNAPSHOT_PANEL_WIDTH_IN, _SNAPSHOT_PANEL_HEIGHT_IN)
    fig, axes, owns_fig = _grid_figure(
        fig, n_models, n_times,
        None if figsize_per_panel is None else (
            per_panel[0] * n_times, per_panel[1] * n_models),
        (per_panel[0] * n_times, per_panel[1] * n_models),
        who='plot_time_snapshots')

    # Per-row pmax derivation (default).
    row_mappables = [None] * n_models
    if p_max is None:
        p_max_per_row = [_pmax_percentile(data) for data, *_ in layouts]
    elif np.isscalar(p_max):
        p_max_per_row = [float(np.asarray(p_max).item())] * n_models
    else:
        p_max_per_row = [float(v) for v in p_max]
        if len(p_max_per_row) != n_models:
            raise ConfigurationError(
                f"plot_time_snapshots: p_max sequence length "
                f"{len(p_max_per_row)} != n_models {n_models}."
            )

    for i, ((name, field), (data3, depths, ranges, field_times)) in enumerate(
            zip(rows, layouts)):
        row_aspect = row_aspects[i]
        pm = p_max_per_row[i]
        for j, t_target in enumerate(times):
            k = nearest_drawn_index(field_times, t_target, 'time',
                                    who='plot_time_snapshots')
            slab = data3[:, :, k]
            ax = axes[i, j]
            im = _depth_range_heatmap(
                ax, ranges, depths, slab,
                aspect=row_aspect, cmap=cmap,
                vmin=-pm, vmax=pm,
            )
            row_mappables[i] = im
            if env is not None:
                # The seafloor overlay extends the depth axis to the seabed;
                # rows computed below it (into the sediment) stay on it.
                _overlay_seafloor(ax, env, ranges, painted=im)
                ax.set_ylim(max(max(ax.get_ylim()),
                                float(env.depth) * DEPTH_AXIS_HEADROOM), 0)
            else:
                ax.set_ylim(depths[-1], depths[0])
            # From the source out to the far edge of the last painted cell.
            ax.set_xlim(0, _painted_x_span(im)[1])
            # Each row picks its own nearest time bin, so each cell is
            # titled with the time it draws.
            ax.set_title(f"t = {field_times[k] * 1000:.0f} ms", fontsize='medium')
            if j == 0:
                ax.set_ylabel(f"{name}\nDepth (m)", fontsize='medium')
            if i == n_models - 1:
                ax.set_xlabel('Range (km)', fontsize='small')
            else:
                ax.set_xticklabels([])

    if title is not None:
        fig.suptitle(title, fontsize='large', fontweight='bold')
    # Rows on their own scales are labelled so, since equal colours in two
    # rows are then not equal pressures.
    shared = p_max is not None and np.isscalar(p_max)
    # On a figure this plotter opened, one bar per row is inset beside the
    # row's last panel so it takes that panel's drawn height (the aspect
    # shrinks a panel inside its slot); constrained layout keeps its labels
    # on the canvas.
    for (_, field), row, mappable in zip(rows if show_colorbar else (),
                                         axes, row_mappables):
        # A caller's figure is laid out by its own engine, which places a
        # bar that takes its space from the row rather than an inset that
        # would print over whatever the caller put to the right.
        bar = (fig.colorbar(mappable,
                            cax=row[-1].inset_axes([1.04, 0.0, 0.05, 1.0]))
               if owns_fig else fig.colorbar(mappable, ax=list(row)))
        label = _time_trace_label(field)
        bar.set_label(label if shared else f"{label}, row scale",
                      fontsize='small')
        bar.ax.tick_params(labelsize='small')
    _draw_result_credit(fig, *(field for _, field in rows), env=env)
    # The source star sits on the left limit and widens it by its own half
    # width, measured in the panel's pixels — so it is drawn once the layout
    # has fixed the panel size.
    for (_, field), row in zip(rows, axes):
        for ax in row:
            _draw_geometry(ax, field.source_depths)
    return fig, axes
