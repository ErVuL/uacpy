"""Ray fans, arrival stems, mode functions/wavenumbers/heatmaps, reflection coefficients, source beam patterns and OASN covariance/replica plots."""

from __future__ import annotations



import matplotlib as mpl
import numpy as np
from matplotlib.ticker import MaxNLocator
from typing import Optional, Sequence, Tuple

from uacpy.core.environment import Environment
from uacpy.core._grid import nearest_drawn_index
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ValidityWarning,
)
from uacpy.core.acoustics.wavenumber import WavenumberSampling
from uacpy.core.results import Arrivals, Rays, Modes, Covariance, Replicas, ReflectionCoefficient, GreensFunction
from uacpy.core.units import m_to_km
from uacpy.visualization.style import (BOTTOM_LINE_STYLE_FLAT,
                                      MAGNITUDE_COLORMAP,
                                      MODE_SHAPE_COLORMAP,
                                      RAY_CLASS_COLOURS,
                                      REPLICA_COLORMAP, SURFACE_LINE_COLOR)
from uacpy.visualization.plots._credits import _draw_result_credit
from uacpy.visualization.plots._figure import (_axes_colorbar, fig_ax,
                                               invert_yaxis_once,
                                               _plot_warn, _stem, _title_or,
                                               typed_plot_error)
from uacpy.visualization.plots._inputs import (_checked_decimation,
                                               _checked_dynamic_range_dB,
                                               _refuse_axes_after_carrier,
                                               _refuse_receiver_decimation)
from uacpy.visualization.plots._overlays import (DEPTH_AXIS_HEADROOM,
                                                 _draw_geometry,
                                                 _draw_receiver_grid,
                                                 _overlay_seafloor,
                                                 _sink_line_into_sediment,
                                                 ZORDER_LEGEND, ZORDER_RAYS,
                                                 ZORDER_SEDIMENT,
                                                 ZORDER_SURFACE)
from uacpy.visualization.plots._values import (_floored_dB, _MAGNITUDE_VIEWS,
                                               _silent_on_floor)


#: The views of :func:`plot_beam_power`: the power in dB, or linear.
_BEAM_POWER_VIEWS = ('dB', 'power')

#: Colour of a ray or arrival that carries no multipath class (no bounce
#: counts: another tracer's table, a measurement, a hand-built set): grey,
#: keyed 'unclassified', so it reads as none of the four classes.
_UNCLASSIFIED_COLOUR = '0.5'

#: The legend key of a ray or arrival with no class.
_UNCLASSIFIED_LABEL = 'unclassified'

#: Depth (dB) under the panel maximum the Green's-function and the
#: mode-excitation panels reach when ``dynamic_range_dB`` is unset (uacpy
#: guidance).
_GREENS_FUNCTION_DYNAMIC_RANGE_DB = 60.0
_MODE_EXCITATION_DYNAMIC_RANGE_DB = 40.0

#: Right-hand margin on the receiver extent, so a receiver at the maximum
#: range is not clipped to the spine. The seafloor overlay and the x-limit
#: both use it — anchored differently, they leave a bare strip between them.
_RECEIVER_EDGE_MARGIN = 1.03

#: Span of the arrival stem plot's dB axis when the caller names none, in dB
#: below the loudest arrival. 60 dB is a 1000:1 amplitude ratio — a path a
#: millionth of the peak power, which moves neither the delay spread nor an
#: equaliser's tap set, while a straggler hundreds of dB down would set the
#: scale for every arrival that does.
_ARRIVALS_DYNAMIC_RANGE_DB = 60.0

#: ``gid`` prefix of an arrival stem's head marker; the unit its delay is
#: drawn in follows (``'uacpy-arrival-delay-ms'``). The stems on an axes are
#: what says which unit its delay axis is in, so a later result drawn there
#: is put in the same one, and cleared axes carry none.
_ARRIVAL_HEAD_GID = 'uacpy-arrival-delay-'

#: Where the end of an arrival plot's delay axis lies (s) from which the axis
#: reads in seconds; under it, in milliseconds, the unit multipath spreads
#: of a short link are quoted in (uacpy guidance).
_DELAY_AXIS_SECONDS_FROM = 2.0


@typed_plot_error
def plot_rays(
    rays: Rays,
    ax=None,
    *,
    env: Optional[Environment] = None,
    figsize: Tuple[float, float] = (12, 6),
    color_by: Optional[str] = 'bounces',
    color=None,
    show_receivers: bool = True,
    receiver_depth_decimation: Optional[int] = None,
    receiver_range_decimation: Optional[int] = None,
    show_source: bool = True,
    show_legend: bool = True,
    title: Optional[str] = None,
    linewidth: float = 1.0,
    alpha: float = 0.55,
    **mpl_kw,
):
    """Plot a ray fan or an eigenray set, coloured by multipath class.

    Parameters
    ----------
    rays : Rays
        The ray fan or eigenray set.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    env : Environment, optional
        Draws the surface and seafloor. Default is None.
    figsize : (float, float), optional
        New figure size (inches). Default is (12, 6).
    color_by : {'bounces', None}, optional
        Colour by multipath class, or None for one. Default is ``'bounces'``.
    color : color, optional
        One colour for the fan; sets ``color_by=None``. Default is None: blue under ``color_by=None``.
    show_receivers : bool, optional
        Mark the receivers. Default is True.
    receiver_depth_decimation : int, optional
        Mark every n-th receiver depth. Default is None: thinned to fit.
    receiver_range_decimation : int, optional
        Mark every n-th receiver range. Default is None: thinned to fit.
    show_source : bool, optional
        Mark the source. Default is True.
    show_legend : bool, optional
        Draw the legend. Default is True.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    linewidth : float, optional
        Ray line width (points). Default is 1.0.
    alpha : float, optional
        Ray opacity. Default is 0.55.
    **mpl_kw
        Matplotlib keywords for the ray lines.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        ``plot.keyword_unused`` (a decimation with no receiver marked),
        ``count.not_whole`` (a decimation below 1 or not whole); without a
        code: not Rays, an unknown ``color_by``, ``source`` or ``receiver``
        keywords, and input or a keyword matplotlib cannot take, leaving no
        figure.

    See Also
    --------
    uacpy.Rays : The carrier; ``rays.plot()`` is this call.
    uacpy.plot.plot_arrivals : The arrivals of an eigenray run.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fan = [{'r': np.array([0.0, 500.0, 1000.0]), 'z': np.array([50.0, 100.0, 50.0]),
    ...         'launch_angle_deg': 5.7, 'n_top_bounces': 0, 'n_bot_bounces': 1},
    ...        {'r': np.array([0.0, 1000.0]), 'z': np.array([50.0, 50.0]),
    ...         'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}]
    >>> rays = uacpy.Rays(rays=fan, receiver_depths=[50.0], receiver_ranges=[1000.0])
    >>> fig, ax = uacpy.plot.plot_rays(rays)
    >>> [text.get_text() for text in ax.get_legend().get_texts()]
    ['direct (1)', 'bottom (1)']
    >>> plt.close(fig)
    """
    return _plot_rays(rays, ax, who='plot_rays', env=env, figsize=figsize,
                      color_by=color_by, color=color,
                      show_receivers=show_receivers,
                      receiver_depth_decimation=receiver_depth_decimation,
                      receiver_range_decimation=receiver_range_decimation,
                      show_source=show_source,
                      show_legend=show_legend, title=title,
                      linewidth=linewidth, alpha=alpha, **mpl_kw)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_rays(
    rays: Rays,
    ax=None,
    *,
    who: str,
    env: Optional[Environment] = None,
    figsize: Tuple[float, float] = (12, 6),
    color_by: Optional[str] = 'bounces',
    color=None,
    show_receivers: bool = True,
    receiver_depth_decimation: Optional[int] = None,
    receiver_range_decimation: Optional[int] = None,
    show_source: bool = True,
    show_legend: bool = True,
    title: Optional[str] = None,
    linewidth: float = 1.0,
    alpha: float = 0.55,
    **mpl_kw,
):
    """:func:`plot_rays`, its refusals naming ``who``, the call the user
    made (``Rays.plot``, ``plot_result``)."""
    if not isinstance(rays, Rays):
        raise ConfigurationError(f"{who}: expected Rays, got {type(rays).__name__}.")
    if color_by not in ('bounces', None):
        # A typo'd mode falling through to the monochrome branch would also
        # drop the per-class legend, so the fan would look like a deliberate
        # color_by=None call.
        raise ConfigurationError(
            f"{who}: color_by={color_by!r} is not a colouring mode; pass "
            "'bounces' (colour by multipath class) or None (one colour)."
        )
    geometry = [k for k in ('source', 'receiver') if k in mpl_kw]
    if geometry:
        # The field plots overlay a geometry given to them; the ray plot
        # draws the run's own, which a second one could contradict.
        raise ConfigurationError(
            f"{who}: {', '.join(f'{k}=' for k in geometry)} is not a "
            f"keyword of the ray plot, which draws the run's own source and "
            f"receivers.",
            remediation="Drop it; show_source=False / show_receivers=False "
                        "turn the run's markers off.")
    depth_every = _checked_decimation(who, 'receiver_depth_decimation',
                                      receiver_depth_decimation)
    range_every = _checked_decimation(who, 'receiver_range_decimation',
                                      receiver_range_decimation)
    if not show_receivers:
        _refuse_receiver_decimation(
            who, "show_receivers=False draws none",
            remediation="Set show_receivers=True, or leave it unset.",
            receiver_depth_decimation=depth_every,
            receiver_range_decimation=range_every)
    elif rays.receiver_ranges is None or rays.receiver_depths is None:
        _refuse_receiver_decimation(
            who, "these rays hold no receivers",
            remediation="Leave it unset: the run drew no receiver.",
            receiver_depth_decimation=depth_every,
            receiver_range_decimation=range_every)
    fig, ax = fig_ax(ax, figsize)

    color_map = RAY_CLASS_COLOURS
    # The class is read only when the fan is coloured by it, and only from
    # rays that all carry bounce counts; a fan without them is drawn grey and
    # keyed 'unclassified', as plot_arrivals does, never as a class no count
    # produced.
    by_class = color_by == 'bounces' and color is None
    counted = all(key in ray for ray in rays.rays
                  for key in ('n_top_bounces', 'n_bot_bounces'))
    kinds = (rays.kinds if by_class and counted
             else [None] * len(rays.rays))
    bounce_counts: dict[Optional[str], int] = {}
    max_r_km = 0.0
    max_z = 0.0
    for ray, kind in zip(rays.rays, kinds):
        r = np.asarray(ray.get('r', []))
        z = np.asarray(ray.get('z', []))
        if r.size == 0:
            continue
        max_r_km = max(max_r_km, m_to_km(float(np.max(r))))
        max_z = max(max_z, float(np.max(z)))
        bounce_counts[kind] = bounce_counts.get(kind, 0) + 1
        # One colour for the fan: the caller's, else the bottom-class blue,
        # which doubles as the neutral colour.
        if color is not None:
            ray_color = color
        elif color_by == 'bounces':
            ray_color = color_map.get(kind, _UNCLASSIFIED_COLOUR)
        else:
            ray_color = color_map['bottom']
        ax.plot(m_to_km(r), z, color=ray_color, alpha=alpha,
                linewidth=linewidth, solid_capstyle='round',
                zorder=ZORDER_RAYS, **mpl_kw)

    invert_yaxis_once(ax)
    depth_for_lim = max_z
    if env is not None:
        depth_for_lim = max(depth_for_lim, float(env.depth))
    if (show_receivers and rays.receiver_ranges is not None
            and rays.receiver_depths is not None and rays.receiver_depths.size):
        # Drawn receiver markers below the deepest ray stay inside the depth
        # axis, matching the x-limit margin that keeps an at-max-range
        # receiver visible.
        depth_for_lim = max(depth_for_lim, float(np.max(rays.receiver_depths)))
    if depth_for_lim > 0:
        # Depth increases downward, so bottom > top. The negative top leaves a
        # sliver of headroom above z = 0 for the surface line and surface-bounce
        # turning points, which otherwise sit exactly on the spine.
        ax.set_ylim(depth_for_lim * 1.08, -depth_for_lim * 0.04)

    if env is not None:
        # Surface line styled to match the AT convention.
        ax.axhline(0, color=SURFACE_LINE_COLOR, linewidth=1.5, alpha=0.55,
                   zorder=ZORDER_SURFACE)
        # Anchor the seafloor overlay from x=0 (source range) out to where
        # the x-axis will END, not to the furthest receiver: the limit below
        # adds a margin so an at-max-range receiver is not clipped to the
        # spine, and a fill anchored on the receiver alone stops short of it,
        # leaving bare chart under the rays past the receiver — the sliver
        # this anchoring exists to avoid.
        if rays.receiver_ranges is not None and len(rays.receiver_ranges):
            r_hi = float(np.max(rays.receiver_ranges)) * _RECEIVER_EDGE_MARGIN
        else:
            r_hi = max_r_km * 1000.0
        ranges_for_overlay = np.array([0.0, r_hi])
        _overlay_seafloor(ax, env, ranges_for_overlay)

    if show_receivers and rays.receiver_ranges is not None and rays.receiver_depths is not None:
        # Markers are slightly smaller than on the env cross-section —
        # receivers are sampling points here, not the visual focus.
        rr_km = _draw_receiver_grid(ax, rays.receiver_ranges,
                                    rays.receiver_depths, max_markersize=7,
                                    depth_every=depth_every,
                                    range_every=range_every)
        # x-axis spans the receiver extent with a small right margin so a
        # receiver sitting at the max range isn't clipped to the spine. The
        # seafloor overlay above is anchored to the same margin.
        r_max = float(np.max(rr_km))
        ax.set_xlim(0.0,
                    r_max * _RECEIVER_EDGE_MARGIN if r_max > 0 else 1.0)
    if show_source and rays.source_depths is not None and rays.source_depths.size:
        # Slightly larger star than the other panels — it has to read against
        # a dense ray fan.
        _draw_geometry(ax, rays.source_depths, source_markersize_bonus=2)

    if show_legend and by_class:
        import matplotlib.lines as mlines
        handles = [
            mlines.Line2D([], [], color=col, linewidth=2,
                          label=f"{kind} ({bounce_counts[kind]})")
            for kind, col in color_map.items()
            if bounce_counts.get(kind, 0) > 0
        ]
        if bounce_counts.get(None, 0) > 0:
            handles.append(mlines.Line2D(
                [], [], color=_UNCLASSIFIED_COLOUR, linewidth=2,
                label=f"{_UNCLASSIFIED_LABEL} ({bounce_counts[None]})"))
        if handles:
            # 'best', not a fixed corner: the receiver sits at the maximum
            # range, and on a bottom-mounted geometry at the seabed too, so
            # 'lower right' lands exactly on the marker the key explains.
            legend = ax.legend(handles=handles, loc='best',
                               fontsize='small', framealpha=0.85)
            # Matplotlib defaults a legend to zorder 5, under this package's
            # seabed fill, seafloor line, receivers and source: the key ends
            # up drawn beneath the picture it explains.
            legend.set_zorder(ZORDER_LEGEND)

    ax.set_xlabel('Range (km)')
    ax.set_ylabel('Depth (m)')
    ax.grid(True, alpha=0.3)
    ax.set_title(_title_or(title, 'Eigenrays' if rays.is_eigen else 'Ray fan'))
    _draw_result_credit(fig, rays, env=env)
    return fig, ax


@typed_plot_error
def plot_arrivals(
    arrivals: Arrivals,
    ax=None,
    *,
    receiver=None,
    figsize: Tuple[float, float] = (10, 4),
    title: Optional[str] = None,
    value: str = 'magnitude',
    dynamic_range_dB: Optional[float] = None,
    **mpl_kw,
):
    """Stem-plot the arrivals of one receiver: received level against delay, by multipath class.

    Colours as on :func:`~uacpy.plot.plot_rays`; a stem's height includes
    absorption. The delay axis spans the energy (``Arrivals.energy_support``),
    in ms when it ends under 2 s; arrivals past its end or under the dB floor are
    counted in the legend, ``N of M``.

    Parameters
    ----------
    arrivals : Arrivals
        The arrivals to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    receiver : (float, float), optional
        ``(depth, range)`` (m): the nearest receiver, as
        :meth:`~uacpy.Arrivals.at` picks it. Needed when the set spans several
        cells. Default is None.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 4).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    value : {'magnitude', 'dB'}, optional
        The received amplitude, or its level in dB re unit source. Default is
        ``'magnitude'``.
    dynamic_range_dB : float, optional
        With ``value='dB'``, how far under the loudest arrival the axis
        reaches. Default is None: 60 dB.
    **mpl_kw
        Matplotlib keywords for the stems (``Axes.vlines``).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not Arrivals, an unknown ``value``,
        ``dynamic_range_dB`` without ``value='dB'``, a set of several cells
        without ``receiver``, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.Arrivals : The carrier; ``arrivals.plot()`` is this call.
    uacpy.plot.plot_rays : The eigenrays behind the arrivals.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> cell = {'delays': [0.100, 0.116], 'amplitudes': [1e-3, 5e-4],
    ...         'phases': [0.0, np.pi], 'n_top_bounces': [0, 1],
    ...         'n_bot_bounces': [0, 0]}
    >>> arrivals = uacpy.Arrivals(by_receiver=[[[cell]]], receiver_depths=[50.0],
    ...                           receiver_ranges=[150.0], frequencies=1000.0)
    >>> fig, ax = uacpy.plot.plot_arrivals(arrivals)
    >>> ax.get_xlabel(), [text.get_text() for text in ax.get_legend().get_texts()]
    ('Delay (ms)', ['direct (1)', 'surface (1)'])
    >>> plt.close(fig)
    """
    return _plot_arrivals(arrivals, ax, who='plot_arrivals', receiver=receiver,
                          figsize=figsize, title=title, value=value,
                          dynamic_range_dB=dynamic_range_dB, **mpl_kw)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_arrivals(
    arrivals: Arrivals,
    ax=None,
    *,
    who: str,
    receiver=None,
    figsize: Tuple[float, float] = (10, 4),
    title: Optional[str] = None,
    value: str = 'magnitude',
    dynamic_range_dB: Optional[float] = None,
    **mpl_kw,
):
    """:func:`plot_arrivals`, its refusals naming ``who``, the call the user
    made (``Arrivals.plot``, ``plot_result``)."""
    if not isinstance(arrivals, Arrivals):
        raise ConfigurationError(
            f"{who}: expected Arrivals, got {type(arrivals).__name__}."
        )
    # These checks run before ``fig_ax``, so a rejected call opens no figure.
    if value not in _MAGNITUDE_VIEWS:
        raise ConfigurationError(
            f"{who}: value={value!r} is not a view of arrivals; pass one of "
            f"{_MAGNITUDE_VIEWS}.")
    dB = value == 'dB'
    if dynamic_range_dB is not None and not dB:
        raise ConfigurationError(
            f"{who}: dynamic_range_dB={dynamic_range_dB!r} has "
            "nothing to clip on the linear amplitude axis. Pass value='dB' "
            "for the level view it bounds, or drop dynamic_range_dB=."
        )
    range_dB = (_ARRIVALS_DYNAMIC_RANGE_DB if dynamic_range_dB is None
                else _checked_dynamic_range_dB(who,
                                               dynamic_range_dB))
    if arrivals.arrivals:
        arrivals = arrivals._one_cell(receiver, who)
    fig, ax = fig_ax(ax, figsize)
    # Keys admit None: an arrival with no bounce counts is counted under
    # None and drawn in the unclassified grey.
    color_map: dict[Optional[str], str] = {
        kind: col for kind, col in RAY_CLASS_COLOURS.items()}
    counts = {k: 0 for k in color_map}
    delays_ms = []
    beyond = []
    hi = 0.0
    # Stem heights are what REACHES the receiver. Bellhop keeps volume
    # absorption in the imaginary travel time, not in the amplitude column
    # (``Arrivals.received_amplitudes``), so drawing the column alone stands
    # a heavily absorbed late path at its lossless height — on a 1 km 40 kHz
    # link the second bounce cluster draws five times taller than it arrives.
    levels = (np.abs(arrivals.received_amplitudes) if arrivals.arrivals
              else None)
    # Baseline every stem stands on, and how many the dB floor hides. On the
    # linear axis the baseline is zero and nothing is ever hidden.
    floor = 0.0
    under = 0
    drawn_ms = []
    # The stems, drawn once the axis has its unit: (delay ms, level, colour).
    stems = []
    if dB and levels is not None:
        # Convert to 20·log10 and put the floor ``range_dB`` under the
        # loudest arrival. A silent arrival is -inf, under every floor, and
        # counted with the arrivals below it; when every arrival is silent
        # no stem is drawn, on a window hung from 0 dB.
        with np.errstate(divide='ignore'):
            levels = 20.0 * np.log10(levels)
        heard = levels[np.isfinite(levels)]
        floor = (float(np.max(heard)) if heard.size else 0.0) - range_dB
    # ``levels`` is None only when there are no arrivals, and then the loop
    # below reads none.
    arrival_levels = np.empty(0) if levels is None else levels
    for index, a in enumerate(arrivals.arrivals):
        # No 'kind' when the table carries no bounce counts: drawn grey and
        # keyed 'unclassified', not as a class no count produced.
        kind = a.get('kind')
        col = color_map.get(kind, _UNCLASSIFIED_COLOUR)
        d_ms = a['delay'] * 1000.0
        # Recorded before the floor test, so the delay axis spans the same
        # arrivals in both views: which stems the level floor hides says
        # nothing about when the energy arrives.
        delays_ms.append(d_ms)
        level = float(arrival_levels[index])
        counts[kind] = counts.get(kind, 0) + 1
        if dB and level < floor:
            # Skip it and count it. Clipped to the floor it would read as a
            # level it does not have, on a stem with no length left to read.
            under += 1
            continue
        drawn_ms.append(d_ms)
        stems.append((d_ms, level, col))
    if delays_ms:
        # The axis follows the ENERGY, not the last ray. A peak-to-peak span
        # is an extremum: one faint straggler stretches it without bound —
        # 8.06 s against a 0.9 s energy span on that same link — and squeezes
        # every arrival that carries something into a few pixels. What falls
        # outside is named below rather than dropped in silence, because an
        # arrival off the end of the axis leaves no trace of itself the way
        # an outlier on a colour scale still does.
        first = min(delays_ms)
        # Every drawn arrival is the one receiver's, so the span is that
        # channel's.
        # The rule of Arrivals.energy_support, on the arrivals as drawn and
        # with a refusal naming the call the user made.
        from uacpy.acoustic_signal.delay_profile import _energy_support
        support_ms = _energy_support(
            arrivals.delays, np.abs(arrivals.received_amplitudes) ** 2,
            who=who) * 1000.0
        span = support_ms if support_ms > 0 else (max(delays_ms) - first)
        if dB and drawn_ms:
            # The energy support collapses when two near-simultaneous
            # arrivals hold all of it: a direct path and its own bottom
            # bounce 0.5 us apart leave a 0.0005 ms axis, and every later
            # arrival falls off the end of a plot that had room for it. The
            # dB view already knows which arrivals cleared the floor, so the
            # axis reaches the last one it actually drew. The linear view
            # keeps the pure energy rule: it has no floor, so it has no such
            # set to span.
            span = max(span, max(drawn_ms) - first)
        lo = first - 0.05 * (span or 1)
        hi = first + span + 0.05 * (span or 1)
    # The unit follows the end of the axis, and the stems, the limits and
    # the legend's delays are all in it. An axis that holds stems of this
    # plotter already — these axes, or ones sharing their x — keeps their
    # unit, and these arrivals are drawn in it: two results either side of
    # the mark would otherwise stand at 1800 and at 2.3 on one axis. The
    # stems say it (:data:`_ARRIVAL_HEAD_GID`), so axes cleared since have
    # no unit to keep.
    earlier = next(
        (str(line.get_gid())[len(_ARRIVAL_HEAD_GID):]
         for other in ax.get_shared_x_axes().get_siblings(ax)
         for line in other.lines
         if str(line.get_gid()).startswith(_ARRIVAL_HEAD_GID)), None)
    in_seconds = (earlier == 's' if earlier
                  else hi >= 1000.0 * _DELAY_AXIS_SECONDS_FROM)
    unit, per_ms = ('s', 1.0e-3) if in_seconds else ('ms', 1.0)
    for d_ms, level, col in stems:
        ax.vlines(d_ms * per_ms, floor, level,
                  **{'colors': col, 'lw': 1.5, 'alpha': 0.85, **mpl_kw})
        ax.plot(d_ms * per_ms, level, 'o', color=col, markersize=4,
                markeredgecolor='black', markeredgewidth=0.4,
                gid=f"{_ARRIVAL_HEAD_GID}{unit}")
    if delays_ms:
        limits = (lo * per_ms, hi * per_ms)
        if earlier:
            # The axis holds the arrivals already on it too.
            limits = (min(limits[0], ax.get_xlim()[0]),
                      max(limits[1], ax.get_xlim()[1]))
        ax.set_xlim(*limits)
        # The end of the axis as drawn, in ms: an arrival past the end of
        # its own result's span is on screen where an earlier result
        # widened the axis, and is not named as beyond it.
        hi = limits[1] / per_ms
        # Over the DRAWN stems: in the dB view the axis reaches the last one
        # drawn, so an arrival past the end is one the floor hid, and it is
        # counted with those below rather than a second time here.
        beyond = [d for d in drawn_ms if d > hi]
    ax.set_xlabel(f'Delay ({unit})')
    ax.set_ylabel('Received level (dB re unit source)' if dB
                  else 'Received amplitude (re unit source)')
    if dB and levels is not None:
        # Bottom on the floor exactly, so the dynamic range can be measured
        # off the axis; 5% of it as headroom above the peak, so the loudest
        # head marker is not drawn on the spine.
        ax.set_ylim(floor, floor + range_dB * 1.05)
    ax.grid(True, alpha=0.3)
    # Legend with per-class counts (skip empty classes).
    import matplotlib.lines as mlines
    handles = [
        mlines.Line2D([], [], color=col, marker='o', linestyle='-',
                      label=f"{_UNCLASSIFIED_LABEL if kind is None else kind} "
                            f"({counts[kind]})")
        for kind, col in ((kind, color_map.get(kind, _UNCLASSIFIED_COLOUR))
                          for kind in counts) if counts[kind] > 0
    ]
    counted = sum(counts.values())
    if beyond:
        # "N of M", not "+N": the class counts above are every arrival the
        # model returned, drawn or not, so these are a SUBSET of them. A
        # leading + read as an addition, inviting 282 + 41 where the answer
        # is 282 - 41 = 241 on screen. In the unit of the delay axis the
        # entry refers to.
        digits = 2 if in_seconds else 0
        handles.append(mlines.Line2D(
            [], [], linestyle='none', marker='',
            label=f"{len(beyond)} of {counted} beyond "
                  f"{hi * per_ms:.{digits}f} {unit} "
                  f"(to {max(beyond) * per_ms:.{digits}f} {unit})"))
    if under:
        # In dB, the unit of the level axis it refers to, as the delay entry
        # above is in the unit of the delay axis. A hidden arrival past the
        # end of the axis is named here, once.
        hidden_beyond = sum(1 for d in delays_ms if d > hi)
        label = f"{under} of {counted} below {floor:.0f} dB"
        if hidden_beyond:
            label += f", of which {hidden_beyond} beyond the axis"
        handles.append(mlines.Line2D(
            [], [], linestyle='none', marker='', label=label))
    if handles:
        # Placed clear of the stems, as plot_rays places its own: pinned to
        # a corner, it can cover the head marker of the last stem drawn.
        ax.legend(handles=handles, loc='best', fontsize='small', framealpha=0.85)
    auto = 'Arrivals'
    rd = getattr(arrivals, 'receiver_depths', None)
    rr = getattr(arrivals, 'receiver_ranges', None)
    if (receiver is not None and arrivals.arrivals
            and rd is not None and rr is not None):
        # The cell the arrivals were selected from, read off the result's
        # own axes; the request is named too when it reads differently.
        first = arrivals.arrivals[0]
        depth = float(np.atleast_1d(rd)[int(first.get('depth_idx', 0))])
        rng = float(np.atleast_1d(rr)[int(first.get('range_idx', 0))])
        auto += f" at {depth:g} m depth, {m_to_km(rng):g} km"
        asked_depth, asked_range = (float(v) for v in receiver)
        if (f"{asked_depth:g}", f"{m_to_km(asked_range):g}") != (
                f"{depth:g}", f"{m_to_km(rng):g}"):
            auto += (f" (requested {asked_depth:g} m, "
                     f"{m_to_km(asked_range):g} km)")
    elif (rd is not None and rr is not None
            and np.size(rd) == 1 and np.size(rr) == 1):
        rd, rr = np.atleast_1d(rd), np.atleast_1d(rr)
        auto += f" at {float(rd[0]):g} m depth, {m_to_km(float(rr[0])):g} km"
    ax.set_title(_title_or(title, auto))
    _draw_result_credit(fig, arrivals)
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────────────────────────────────────


def _selected_modes(who: str, available: int, n_modes,
                    mode_numbers) -> np.ndarray:
    """The 0-based mode columns a mode plotter draws out of ``available``
    modes: ``mode_numbers`` (1-based, as the legend and
    ``Modes.to_dataframe`` number them), else the first ``n_modes``, else
    every mode. The two forms are one choice, so both together are
    refused."""
    if mode_numbers is None:
        n = available if n_modes is None else min(int(n_modes), available)
        return np.arange(n)
    if n_modes is not None:
        raise ConfigurationError(
            f"{who}: got both n_modes={n_modes!r} and mode_numbers=; pass "
            f"one — n_modes for the first N modes, mode_numbers=[...] for "
            f"chosen modes.")
    numbers = np.atleast_1d(np.asarray(mode_numbers))
    if (numbers.size == 0 or numbers.ndim != 1
            or not np.issubdtype(numbers.dtype, np.integer)):
        raise ConfigurationError(
            f"{who}: mode_numbers= is a sequence of mode numbers (integers, "
            f"mode 1 the first); got {mode_numbers!r}.")
    outside = numbers[(numbers < 1) | (numbers > available)]
    if outside.size or np.unique(numbers).size != numbers.size:
        raise ConfigurationError(
            f"{who}: mode_numbers={numbers.tolist()} must be distinct mode "
            f"numbers from 1 to {available}, the modes this result "
            f"carries.",
            remediation="Mode 1 is the first mode; e.g. "
                        "mode_numbers=range(1, 6), or "
                        "np.flatnonzero(mask) + 1 for a boolean mask.")
    return numbers - 1


@typed_plot_error
def plot_mode_shapes(
    modes: Modes,
    ax=None,
    *,
    n_modes: Optional[int] = None,
    mode_numbers: Optional[Sequence[int]] = None,
    figsize: Tuple[float, float] = (8, 6),
    title: Optional[str] = None,
    show_imaginary: bool = False,
    label: Optional[str] = None,
    color=None,
    **mpl_kw,
):
    """Plot the mode shapes ``ψ_m(z)`` as curves against depth; what ``modes.plot()`` draws.

    A mode not trapped (``Modes.trapped`` False) is dotted and marked so in
    the legend; the seafloor recorded in ``modes.media`` is a dashed line.
    ``color`` and ``label`` make one legend entry, to overlay two sets.

    Parameters
    ----------
    modes : Modes
        The mode set to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    n_modes : int, optional
        Draw the first ``n_modes``; not with ``mode_numbers``. Default is None.
    mode_numbers : sequence of int, optional
        The modes to draw, 1-based (``[1, 3, 4]``); not with ``n_modes``.
        Default is None: every mode.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 6).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    show_imaginary : bool, optional
        Overlay ``Im(ψ_m)`` dashed, for complex modes (``backend='krakenc'``).
        Default is False.
    label : str, optional
        One legend entry for the whole set. Default is None: ``m=...`` per mode.
    color : color, optional
        One colour for every curve. Default is None: a colour per mode.
    **mpl_kw
        Matplotlib keywords for every curve; ``linestyle`` overrides the dots.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not Modes, both ``n_modes`` and ``mode_numbers``,
        mode numbers not distinct integers from 1 to the modes held,
        ``show_imaginary`` on real modes, and input or a keyword matplotlib
        cannot take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_modes_heatmap : The same shapes as one image.
    uacpy.Modes : The carrier; ``modes.plot()`` is this call.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> fig, ax = uacpy.plot.plot_mode_shapes(modes, n_modes=2)
    >>> ax.get_title()
    'Mode functions at 100 Hz (n=2)'
    >>> plt.close(fig)
    """
    return _plot_mode_shapes(modes, ax, who='plot_mode_shapes',
                             n_modes=n_modes, mode_numbers=mode_numbers,
                             figsize=figsize, title=title,
                             show_imaginary=show_imaginary, label=label,
                             color=color, **mpl_kw)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_mode_shapes(
    modes: Modes,
    ax=None,
    *,
    who: str,
    n_modes: Optional[int] = None,
    mode_numbers: Optional[Sequence[int]] = None,
    figsize: Tuple[float, float] = (8, 6),
    title: Optional[str] = None,
    show_imaginary: bool = False,
    label: Optional[str] = None,
    color=None,
    **mpl_kw,
):
    """:func:`plot_mode_shapes`, its refusals naming ``who``, the call the
    user made (``Modes.plot``, ``plot_result``)."""
    if not isinstance(modes, Modes):
        raise ConfigurationError(
            f"{who}: expected Modes, got {type(modes).__name__}."
        )
    if show_imaginary and not np.iscomplexobj(modes.phi):
        raise ConfigurationError(
            f"{who}: show_imaginary=True needs complex mode "
            "functions; this Modes result is real (use backend='krakenc')."
        )
    columns = _selected_modes(who, modes.n_modes, n_modes,
                              mode_numbers)
    trapped = modes.trapped
    untrapped = (np.zeros(modes.n_modes, dtype=bool) if trapped is None
                 else ~np.asarray(trapped))
    user_style = 'linestyle' in mpl_kw or 'ls' in mpl_kw
    fig, ax = fig_ax(ax, figsize)
    for k, m in enumerate(columns):
        psi = np.asarray(modes.phi[:, m])
        curve_label = (f"m={m + 1}" + (" (not trapped)" if untrapped[m]
                                       else "")
                       if label is None
                       else (label if k == 0 else '_nolegend_'))
        line, = ax.plot(psi.real if np.iscomplexobj(psi) else psi,
                        modes.depths, label=curve_label, linewidth=1.0,
                        **({} if color is None else {'color': color}),
                        **({'linestyle': ':'} if untrapped[m]
                           and not user_style else {}),
                        **mpl_kw)
        if show_imaginary:
            ax.plot(psi.imag, modes.depths, linestyle='--', linewidth=0.9,
                    color=line.get_color())
    ax.set_xlabel(r'$\psi_m(z)$')
    ax.set_ylabel('Depth (m)')
    invert_yaxis_once(ax)
    seabed = _mode_set_seabed_depth(modes)
    if seabed is not None:
        depth_max = max(max(ax.get_ylim()), seabed * DEPTH_AXIS_HEADROOM)
        ax.set_ylim(depth_max, min(ax.get_ylim()))
        _sink_line_into_sediment(ax.axhline(
            seabed, zorder=ZORDER_SEDIMENT + 6, **BOTTOM_LINE_STYLE_FLAT))
    ax.grid(True, alpha=0.3)
    if label is not None or columns.size <= 12:
        ax.legend(fontsize='small', loc='best')
    n_untrapped = int(np.sum(untrapped[columns]))
    at = f" at {modes.f0:g} Hz" if modes.f0 else ""
    ax.set_title(_title_or(title, f"Mode functions{at} (n={columns.size}"
                           + (f", {n_untrapped} not trapped"
                              if n_untrapped else "") + ")"))
    _draw_result_credit(fig, modes)
    return fig, ax


def _mode_set_seabed_depth(modes: Modes) -> Optional[float]:
    """Depth (m) of the seabed a mode set was solved over: the top of the
    first medium below the water column in its :attr:`Modes.media` table,
    or the base of the last tabulated medium when the water column is the
    only one (the bottom half-space starts there); ``None`` when the table
    records neither."""
    media = modes.media
    if media is None:
        return None
    if media.tops is not None and len(media.tops) > 1:
        return float(media.tops[1])
    return media.bottom_depth


@typed_plot_error
def plot_mode_wavenumbers(
    modes: Modes,
    ax=None,
    *,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    **mpl_kw,
):
    """Plot ``Re(k_m)`` against mode index, ``Im(k_m)`` over it when not zero.

    Parameters
    ----------
    modes : Modes
        The modes to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    **mpl_kw
        Matplotlib keywords for the ``Re(k_m)`` curve.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not Modes, and input or a keyword matplotlib cannot
        take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_mode_speeds : What the eigenvalues mean, as speeds.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> fig, ax = uacpy.plot.plot_mode_wavenumbers(modes)
    >>> ax.get_title()
    'Modal wavenumbers'
    >>> plt.close(fig)
    """
    if not isinstance(modes, Modes):
        raise ConfigurationError(
            f"plot_mode_wavenumbers: expected Modes, got {type(modes).__name__}."
        )
    fig, ax = fig_ax(ax, figsize)
    idx = np.arange(1, modes.n_modes + 1)
    k = np.asarray(modes.k)
    ax.plot(idx, k.real, 'o-', **mpl_kw)
    if np.any(np.abs(k.imag) > 0):
        ax2 = ax.twinx()
        ax2.plot(idx, k.imag, 's--', color='C1')
        ax2.set_ylabel(r'$\mathrm{Im}(k_m)$ (1/m)')
    ax.set_xlabel('Mode index')
    # An integer axis, as plot_modes_heatmap's: mode 4.5 does not exist.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(r'$\mathrm{Re}(k_m)$ (rad/m)')
    ax.grid(True, alpha=0.3)
    ax.set_title(_title_or(title, 'Modal wavenumbers'))
    _draw_result_credit(fig, modes)
    return fig, ax


def _fit_rotated_axis_label(ax, x, candidates, colour, *, y=0.04,
                            fontsize='small', headroom=0.98):
    """Draw the longest of ``candidates`` whose rotated height fits the axes.

    A label anchored inside the axes and rotated 90 degrees has its height set
    in POINTS, while the axes has its height set in inches. Raise the font and
    the two move opposite ways -- on :func:`plot_wavenumber_sampling` the
    label grows 108 -> 240 px between font 9 and font 20 while its axes
    shrinks 236 -> 162 px, because the title and x-label take more of a
    fixed-height figure. They cross, and the label then runs off the top of
    the canvas. ``tight_layout`` cannot help: the
    figure height is fixed and the text is anchored inside the axes.

    So the text is chosen to fit rather than assumed to: longest candidate
    first, falling back to shorter spellings, and only shrinking the type if
    even the shortest will not go. Call it after the layout is settled --
    the axes box is measured as it stands.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # The text is anchored at ``y`` and grows upward, so the room it has is
    # what lies ABOVE that anchor -- not the whole axes; measured against the
    # full height, a label can end just past the top and print through the
    # title.
    available = ax.get_window_extent(renderer).height * (headroom - y)
    text = ax.text(x, y, candidates[0], color=colour, fontsize=fontsize,
                   rotation=90, va='bottom',
                   transform=ax.get_xaxis_transform())
    for candidate in candidates:
        text.set_text(candidate)
        if text.get_window_extent(renderer).height <= available:
            return text
    # Nothing fits at this size: keep the shortest and take the type down,
    # which is still better than printing off the edge of the figure.
    text.set_text(candidates[-1])
    height = text.get_window_extent(renderer).height
    if height > available:
        shrunk = max(4.0, text.get_fontsize() * available / height)
        text.set_fontsize(shrunk)
    return text


@typed_plot_error
def plot_wavenumber_sampling(
    sampling: WavenumberSampling,
    ax=None,
    *,
    figsize: Tuple[float, float] = (9, 3.2),
    title: Optional[str] = None,
    **mpl_kw,
):
    """Draw the wavenumber window a Hankel transform is sampled on; ``ws.plot()``.

    The window ``[omega/c_high, omega/c_low]`` against ``omega/c`` in water and
    seabed (the trapped band); the title gives the alias period and whether
    ``rmax`` fits, in red when not.

    Parameters
    ----------
    sampling : WavenumberSampling
        What :func:`uacpy.acoustics.wavenumber_sampling` returned.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    figsize : (float, float), optional
        New figure size (inches). Default is (9, 3.2).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    **mpl_kw
        Matplotlib keywords for the window band (``Axes.axvspan``).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a WavenumberSampling, and input or a keyword
        matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustics.wavenumber_sampling : The record drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> ws = uacpy.acoustics.wavenumber_sampling(100.0, c_low=1400.0, c_high=1e9,
    ...                                          delta_k=1e-4)
    >>> fig, ax = uacpy.plot.plot_wavenumber_sampling(ws)
    >>> ax.get_xlabel()
    'Horizontal wavenumber $k_r$ (rad/m)'
    >>> plt.close(fig)
    """
    if not isinstance(sampling, WavenumberSampling):
        raise ConfigurationError(
            f"plot_wavenumber_sampling: expected a WavenumberSampling, got "
            f"{type(sampling).__name__}.",
            remediation="Compute it first: ws = uacpy.acoustics."
                        "wavenumber_sampling(frequency, c_low=..., "
                        "c_high=..., delta_k=..., rmax=...); then ws.plot().")
    _owns_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    ax.axvspan(sampling.k_min, sampling.k_max,
               **{'color': 'C0', 'alpha': 0.15,
                  'label': f'sampled window, $\\Delta k$ = '
                           f'{sampling.delta_k:.3g} rad/m', **mpl_kw})
    # Grown UPWARD from the floor, not down from the top: the legend sits in
    # an upper corner, and a label grown down from the top would print under
    # the legend box for a speed marked in that half of the window. The text
    # itself is chosen AFTER the layout below, because how much of it fits
    # depends on the axes height, which depends on the font -- see
    # _fit_rotated_axis_label.
    _markers = []
    for kc, label, colour in ((sampling.seabed_wavenumber, 'seabed', 'C3'),
                              (sampling.water_wavenumber, 'water', 'C0')):
        if kc is not None:
            ax.axvline(kc, color=colour, ls='--', lw=1.2)
            _markers.append((kc, label, colour))
    if (sampling.water_wavenumber is not None
            and sampling.seabed_wavenumber is not None):
        # A seabed SLOWER than the water traps nothing -- there is no angle
        # beyond critical because there is no critical angle. Drawn blind,
        # the span would come out reversed and carry the label, a picture of
        # a trapped band over a channel that has none. k = omega/c, so the
        # faster seabed is the one with the smaller wavenumber.
        if sampling.seabed_wavenumber < sampling.water_wavenumber:
            ax.axvspan(sampling.water_wavenumber, sampling.seabed_wavenumber,
                       color='C2', alpha=0.12, label='trapped band')
        else:
            ax.axvspan(np.nan, np.nan, color='C2', alpha=0.12,
                       label='no trapped band: seabed is the slower medium')

    ax.set_yticks([])
    ax.set_xlabel('Horizontal wavenumber $k_r$ (rad/m)')
    # In km, the unit of every range axis in the package.
    note = (f'alias period $2\\pi/\\Delta k$ = '
            f'{m_to_km(sampling.alias_period):.3g} km')
    if sampling.rmax is not None:
        safe = sampling.fits
        note += (f'; farthest receiver {m_to_km(sampling.rmax):.3g} km '
                 + ('is inside it — necessary, not sufficient: refine until '
                    'the field stops moving' if safe
                    else 'is BEYOND it — the field folds'))
        ax.set_title(_title_or(title, note),
                     color=('black' if safe else 'C3'), fontsize='small')
    else:
        ax.set_title(_title_or(title, note), fontsize='small')
    # Two full-height spans leave no empty corner for 'best' to find, so the
    # corner is chosen here and the omega/c labels are kept out of it above.
    ax.legend(loc='upper left', fontsize='small', framealpha=0.9)
    if _owns_fig:
        fig.tight_layout()
    for kc, label, colour in _markers:
        _fit_rotated_axis_label(
            ax, kc,
            [f' {label} $\\omega/c$ = {kc:.3f}',
             f' {label} $\\omega/c$',
             f' {label}'],
            colour)
    return fig, ax


@typed_plot_error
def plot_greens_function(
    greens_function: GreensFunction,
    ax=None,
    *,
    frequency_index: int = 0,
    source_index: int = 0,
    depth: Optional[float] = None,
    modes: Optional[Modes] = None,
    dynamic_range_dB: Optional[float] = None,
    cmap: Optional[str] = None,
    figsize: Tuple[float, float] = (9, 6),
    title: Optional[str] = None,
    show_colorbar: Optional[bool] = None,
    **mpl_kw,
):
    """Image the depth-separated Green's function ``|G(k_r, z)|`` in dB, or cut it at one depth.

    The :class:`~uacpy.GreensFunction` :func:`uacpy.io.read_grn_file` returns
    (``.plot()`` draws the same); ``modes`` overlays Kraken's ``Re(k_m)`` on
    the poles. A cut has no colour axis, so ``cmap`` and ``show_colorbar`` are
    refused with ``depth``.

    Parameters
    ----------
    greens_function : GreensFunction
        What :func:`uacpy.io.read_grn_file` returns.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    frequency_index : int, optional
        Which frequency of ``data`` ``(nfreq, nsd, nrd, nk)``. Default is 0.
    source_index : int, optional
        Which source depth. Default is 0.
    depth : float, optional
        Cut at the stored receiver depth (m) nearest this one. Default is None:
        the image.
    modes : Modes, optional
        ``Re(k_m)`` overlaid, its model joining the credit footnote. Default is
        None.
    dynamic_range_dB : float, optional
        Reach (dB) of the scale below the panel maximum. Default is None: 60 dB.
    cmap : str, optional
        Colormap. Default is None: ``'viridis'``.
    figsize : (float, float), optional
        New figure size (inches). Default is (9, 6).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    show_colorbar : bool, optional
        Draw the colorbar of the image. Default is None: drawn.
    **mpl_kw
        Matplotlib keywords for the mesh, or the line of a cut.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a GreensFunction, a SPARC snapshot, an index
        past the data, ``modes`` not Modes, ``cmap`` or ``show_colorbar``
        with ``depth``, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.GreensFunction : The record drawn.
    uacpy.plot.plot_wavenumber_sampling : The wavenumber window it is sampled on.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> gf = uacpy.GreensFunction(data=np.ones((1, 1, 2, 3), complex),
    ...                           phase_speeds=[3000.0, 2000.0, 1500.0],
    ...                           receiver_depths=[10.0, 20.0],
    ...                           source_depths=[50.0], frequencies=100.0)
    >>> fig, ax = uacpy.plot.plot_greens_function(gf)
    >>> ax.get_ylabel()
    'Depth (m)'
    >>> plt.close(fig)
    """
    unused = [name for name, value in (('cmap', cmap),
                                       ('show_colorbar', show_colorbar))
              if value is not None and depth is not None]
    if unused:
        raise ConfigurationError(
            f"plot_greens_function: {', '.join(f'{n}=' for n in unused)} "
            f"has no effect on the depth= cut, a line with no colour axis; "
            f"it styles the 2-D |G(k_r, z)| panel.",
            remediation="Drop depth= for the 2-D panel, or drop the "
                        "colour keywords for the cut.")
    floor_dB = -_checked_dynamic_range_dB(
        'plot_greens_function',
        _GREENS_FUNCTION_DYNAMIC_RANGE_DB if dynamic_range_dB is None
        else dynamic_range_dB)
    if not isinstance(greens_function, GreensFunction):
        raise ConfigurationError(
            f"plot_greens_function: expected a GreensFunction, got "
            f"{type(greens_function).__name__}. read_grn_file returns one; "
            f"Scooter records the file at result.metadata['grn_file'] when "
            f"work_dir is pinned.")

    if greens_function.is_snapshot:
        raise ConfigurationError(
            "plot_greens_function: this is a SPARC snapshot, whose first "
            "axis holds output TIMES, not frequencies. The wavenumber axis "
            "here is omega/c at one frequency per slab, so a time slab "
            "would mislabel every k_r. Use a Scooter .grn for this view.")
    G = greens_function.data
    if not 0 <= frequency_index < G.shape[0]:
        raise ConfigurationError(
            f"plot_greens_function: frequency_index {frequency_index} is "
            f"outside the {G.shape[0]} frequency slab(s) in this file.")
    if not 0 <= source_index < G.shape[1]:
        raise ConfigurationError(
            f"plot_greens_function: source_index {source_index} is outside "
            f"the {G.shape[1]} source depth(s) in this file.")

    freq = float(np.asarray(greens_function.frequencies,
                            dtype=float)[frequency_index])
    with np.errstate(divide='ignore'):
        k_r = greens_function.wavenumbers(freq)
    z = np.asarray(greens_function.receiver_depths, dtype=float)
    panel = np.abs(G[frequency_index, source_index])          # (nrd, nk)

    _owns_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    peak = float(np.nanmax(panel)) if np.any(np.isfinite(panel)) else 0.0
    # A panel with no energy has no peak to be relative to: its levels are
    # read re 1, every one -inf, drawn on the floor.
    ref = peak if peak > 0.0 else 1.0

    if depth is None:
        with np.errstate(divide='ignore'):
            level_dB = 20.0 * np.log10(panel / ref)
        im = ax.pcolormesh(k_r, z, _silent_on_floor(level_dB, floor_dB),
                           **{'shading': 'auto',
                              'cmap': (MAGNITUDE_COLORMAP if cmap is None
                                       else cmap),
                              'vmin': floor_dB, 'vmax': 0.0, **mpl_kw})
        if show_colorbar is None or show_colorbar:
            _axes_colorbar(fig, im, ax=ax, label='$|G|$ (dB re panel max)')
        ax.set_ylabel('Depth (m)')
        invert_yaxis_once(ax)
    else:
        j = nearest_drawn_index(z, depth, 'depth',
                                who='plot_greens_function')
        with np.errstate(divide='ignore'):
            cut = 20.0 * np.log10(panel[j] / ref)
        ax.plot(k_r, _silent_on_floor(cut, floor_dB),
                **{'lw': 1.0, 'color': 'C0', **mpl_kw})
        ax.set_ylabel('$|G|$ (dB re panel max)')
        ax.set_ylim(floor_dB, 5.0)
        ax.set_title(_title_or(
            title, f'Green\'s function at z = {z[j]:.1f} m, {freq:g} Hz'))

    if modes is not None:
        if not isinstance(modes, Modes):
            raise ConfigurationError(
                f"plot_greens_function: modes= expects Modes, got "
                f"{type(modes).__name__}.")
        for i, km in enumerate(np.real(np.asarray(modes.k))):
            ax.axvline(km, color='C3', ls=':', lw=0.9, alpha=0.8,
                       label='Kraken $\\mathrm{Re}\\,k_m$' if i == 0 else None)
        ax.legend(loc='upper right', fontsize='small')

    ax.set_xlabel('Horizontal wavenumber $k_r$ (rad/m)')
    if depth is None:
        ax.set_title(_title_or(
            title, f"Depth-separated Green's function $|G(k_r, z)|$"
                   f" at {freq:g} Hz"))
    _draw_result_credit(fig, greens_function, modes, reserve=not _owns_fig)
    if _owns_fig:
        fig.tight_layout()
    return fig, ax


def _recorded_seabed_speed(modes: Modes) -> Optional[float]:
    """The fluid half-space speed (m/s) a mode set records
    (``media.halfspace_sound_speed``), or ``None``."""
    return None if modes.media is None else modes.media.halfspace_sound_speed


@typed_plot_error
def plot_mode_attenuation(
    modes: Modes,
    ax=None,
    *,
    seabed_sound_speed: Optional[float] = None,
    label: Optional[str] = None,
    color=None,
    figsize: Tuple[float, float] = (7, 5.5),
    title: Optional[str] = None,
    **mpl_kw,
):
    """Plot the modal attenuation ``|Im k_m|`` (1/m) against phase speed, log-log.

    The seabed speed is a dashed rule; a mode with no attenuation has no place
    on the log axis. ``label`` and ``color`` let two mode sets overlay.

    Parameters
    ----------
    modes : Modes
        The mode set to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    seabed_sound_speed : float, optional
        Seabed sound speed (m/s) ruled as the trapped/leaky boundary. Default
        is None: ``modes.media.halfspace_sound_speed``, none when unrecorded.
    label : str, optional
        Legend label, adding a legend. Default is None.
    color : color, optional
        Colour of the points. Default is None: the next of the cycle.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 5.5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    **mpl_kw
        Matplotlib keywords for the points (``marker='s'``).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not Modes, and input or a keyword matplotlib cannot
        take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_mode_speeds : The phase speeds by mode index.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> lossy = uacpy.Modes(k=modes.k + 1e-5j, phi=modes.phi, depths=modes.depths,
    ...                     frequencies=100.0)
    >>> fig, ax = uacpy.plot.plot_mode_attenuation(lossy)
    >>> ax.get_xscale(), ax.get_yscale()
    ('log', 'log')
    >>> plt.close(fig)
    """
    if not isinstance(modes, Modes):
        raise ConfigurationError(
            f"plot_mode_attenuation: expected Modes, got "
            f"{type(modes).__name__}.")
    if seabed_sound_speed is None:
        seabed_sound_speed = _recorded_seabed_speed(modes)
    fig, ax = fig_ax(ax, figsize)
    mpl_kw.setdefault('marker', 'o')
    mpl_kw.setdefault('linestyle', 'none')
    mpl_kw.setdefault('markersize', 5)
    ax.plot(modes.phase_speeds, np.abs(np.imag(modes.k)), label=label,
            **({} if color is None else {'color': color}), **mpl_kw)
    if seabed_sound_speed is not None:
        cb = float(seabed_sound_speed)
        # One rule per speed: an overlay of two sets of the same seabed
        # draws it once.
        if not any(line.get_gid() == f'seabed-speed-{cb:g}'
                   for line in ax.lines):
            ax.axvline(cb, color='0.4', linestyle='--', linewidth=1.0,
                       gid=f'seabed-speed-{cb:g}')
            ax.text(cb, 0.02, f' seabed $c_p$ = {cb:g} m/s', color='0.3',
                    fontsize='small', rotation=90, va='bottom',
                    transform=ax.get_xaxis_transform())
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Phase speed $c_p$ (m/s)')
    ax.set_ylabel('Modal attenuation $|\\mathrm{Im}\\,k_m|$ (1/m)')
    ax.grid(True, which='both', alpha=0.3)
    if label is not None:
        ax.legend(fontsize='small', loc='upper left')
    ax.set_title(_title_or(title, f'Modal attenuation at {modes.f0:g} Hz')
                 if modes.f0 else _title_or(title, 'Modal attenuation'))
    _draw_result_credit(fig, modes)
    return fig, ax


@typed_plot_error
def plot_mode_speeds(
    modes: Modes,
    ax=None,
    *,
    seabed_sound_speed: Optional[float] = None,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    **mpl_kw,
):
    """Plot each mode's phase speed against mode index, its group speed over it when known.

    The seabed speed is ruled with the trapped count; group speeds come from
    ``backend='krakenc'`` (``Modes.group_speeds``), and a mode the print file
    skipped leaves a gap.

    Parameters
    ----------
    modes : Modes
        The mode set to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    seabed_sound_speed : float, optional
        Seabed sound speed (m/s) ruled as the trapped/leaky boundary. Default
        is None: ``modes.media.halfspace_sound_speed``, none when unrecorded.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    **mpl_kw
        Matplotlib keywords for both curves.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not Modes, and input or a keyword matplotlib cannot
        take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_mode_wavenumbers : The raw eigenvalues.
    uacpy.plot.plot_dispersion : The speeds against frequency.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> fig, ax = uacpy.plot.plot_mode_speeds(modes)
    >>> ax.get_title()
    'Modal speeds at 100 Hz'
    >>> plt.close(fig)
    """
    if not isinstance(modes, Modes):
        raise ConfigurationError(
            f"plot_mode_speeds: expected Modes, got {type(modes).__name__}.")
    recorded = seabed_sound_speed is None
    if recorded:
        seabed_sound_speed = _recorded_seabed_speed(modes)
    fig, ax = fig_ax(ax, figsize)
    idx = np.arange(1, modes.n_modes + 1)
    cp = modes.phase_speeds
    ax.plot(idx, cp, 'o-', **{'ms': 4, 'color': 'C0',
                              'label': 'phase speed $\\omega/\\mathrm{Re}\\,k_m$',
                              **mpl_kw})

    vg = getattr(modes, 'group_speeds', None)
    if vg is not None and np.any(np.isfinite(vg)):
        ax.plot(idx, vg, 's--', **{'ms': 4, 'color': 'C1',
                                   'label': 'group speed $d\\omega/dk_m$',
                                   **mpl_kw})

    if seabed_sound_speed is not None:
        cb = float(seabed_sound_speed)
        ax.axhline(cb, color='C3', ls='--', lw=1.0)
        # The result's own boundary is its trapped mask; a speed of the
        # caller's takes the same rule, phase speed below the seabed's.
        trapped = modes.trapped if recorded else None
        n_trapped = int(np.sum(cp < cb) if trapped is None
                        else np.sum(trapped))
        # The label sits in the band just above the rule, and that is the
        # one band the phase-speed curve is guaranteed to enter: cp rises
        # with mode index and leaves the rule behind at mode ``n_trapped``,
        # so curve and label want the same pixels wherever the crossing is.
        # Put the label at whichever end of the axis is FARTHER from the
        # crossing. A fixed end cannot work: the right edge collides on a
        # mostly-trapped channel (crossing at the right) and the left edge
        # on a mostly-leaky one. The mode index is the abscissa and the
        # modes are evenly spaced along it, so the trapped fraction is
        # where the crossing falls across the panel.
        crossing = n_trapped / max(modes.n_modes, 1)
        at_left = crossing > 0.5
        ax.text(0.01 if at_left else 0.99, cb,
                f' seabed $c_p$ = {cb:g} m/s — {n_trapped} trapped',
                color='C3', fontsize='small', va='bottom',
                ha='left' if at_left else 'right',
                transform=ax.get_yaxis_transform())

    ax.set_xlabel('Mode index $m$')
    # An integer axis, as plot_modes_heatmap's: mode 4.5 does not exist.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel('Speed (m/s)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize='small')
    ax.set_title(_title_or(title, f'Modal speeds at {modes.f0:g} Hz')
                 if modes.f0 else (_title_or(title, 'Modal speeds')))
    _draw_result_credit(fig, modes)
    return fig, ax


#: The modes :func:`plot_dispersion` draws when neither ``n_modes`` nor
#: ``mode_numbers`` is given: the first three (uacpy guidance, so the
#: solid/dashed pairs of each mode stay readable).
_DISPERSION_N_MODES = 3


@typed_plot_error
def plot_dispersion(
    dispersion,
    ax=None,
    *,
    n_modes: Optional[int] = None,
    mode_numbers: Optional[Sequence[int]] = None,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    **mpl_kw,
):
    """Plot phase and group speed against frequency: the dispersion diagram of a ModeDispersion.

    What ``Modes.dispersion`` returns (``dispersion.plot()``): a mode's phase
    speed solid, its group speed dashed, one colour, where the record holds
    them.

    Parameters
    ----------
    dispersion : ModeDispersion
        The speeds to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    n_modes : int, optional
        Draw the first ``n_modes``; not with ``mode_numbers``. Default is None:
        the first 3, the caption counting them.
    mode_numbers : sequence of int, optional
        The modes to draw, 1-based; not with ``n_modes``. Default is None.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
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
        Without a code: not a ModeDispersion, both ``n_modes`` and
        ``mode_numbers``, mode numbers not distinct integers from 1 to the
        modes held, and input or a keyword matplotlib cannot take, leaving
        no figure.

    See Also
    --------
    uacpy.Modes.dispersion : The record drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> dispersion = uacpy.Modes.dispersion(
    ...     [pekeris_modes(env, f) for f in (100.0, 120.0)])
    >>> fig, ax = uacpy.plot.plot_dispersion(dispersion)
    >>> ax.get_title()
    'Modal dispersion (3 of 8 modes)'
    >>> plt.close(fig)
    """
    if type(dispersion).__name__ != 'ModeDispersion':
        raise ConfigurationError(
            f"plot_dispersion: expected a ModeDispersion; got "
            f"{type(dispersion).__name__}.",
            remediation="Compute it first: d = uacpy.Modes.dispersion("
                        "modes_by_frequency); then d.plot().")
    if n_modes is None and mode_numbers is None:
        n_modes = _DISPERSION_N_MODES
    columns = _selected_modes('plot_dispersion', dispersion.n_modes, n_modes,
                              mode_numbers)
    fig, ax = fig_ax(ax, figsize)
    for i in columns:
        colour = f'C{i % 10}'
        phase = np.asarray(dispersion.phase_speeds[:, i])
        held = np.isfinite(phase)
        if not np.any(held):
            continue
        ax.plot(dispersion.frequencies[held], phase[held], '-',
                **{'color': colour, 'lw': 1.4, 'label': f'mode {i + 1}',
                   **mpl_kw})
        group = np.asarray(dispersion.group_speeds[:, i])
        known = np.isfinite(group)
        if np.any(known):
            ax.plot(dispersion.group_frequencies[known], group[known], '--',
                    **{'color': colour, 'lw': 1.2, **mpl_kw,
                       'label': '_nolegend_'})
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Speed (m/s)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize='small', title='solid: phase   dashed: group',
              title_fontsize='x-small')
    # The default draws the first few modes: the caption says how many the
    # record holds.
    shown = (f' ({columns.size} of {dispersion.n_modes} modes)'
             if columns.size < dispersion.n_modes else '')
    ax.set_title(_title_or(title, f'Modal dispersion{shown}'))
    _draw_result_credit(fig, dispersion)
    return fig, ax


@typed_plot_error
def plot_modes_heatmap(
    modes: Modes,
    ax=None,
    *,
    n_modes: Optional[int] = None,
    mode_numbers: Optional[Sequence[int]] = None,
    figsize: Tuple[float, float] = (8, 6),
    title: Optional[str] = None,
    normalize: bool = True,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: bool = True,
    **mpl_kw,
):
    """Draw ``ψ_m(z)`` as one image over depth and mode index.

    Modes chosen out of order sit side by side, each column labelled with its
    number; ``normalize`` scales each to peak ±1 so high orders stay visible.

    Parameters
    ----------
    modes : Modes
        The modes to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    n_modes : int, optional
        Draw the first ``n_modes``; not with ``mode_numbers``. Default is None.
    mode_numbers : sequence of int, optional
        The modes to draw, 1-based (``[1, 3, 4]``); not with ``n_modes``.
        Default is None: every mode.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 6).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    normalize : bool, optional
        Scale each mode to peak ±1. Default is True.
    cmap : str, optional
        Colormap. Default is None: ``'RdBu_r'``.
    vmin : float, optional
        Lower colour limit. Default is None: -1 with ``normalize``, else minus
        the largest ``|ψ|``.
    vmax : float, optional
        Upper colour limit. Default is None: 1 with ``normalize``, else the
        largest ``|ψ|``.
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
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
        Without a code: not Modes, both ``n_modes`` and ``mode_numbers``,
        mode numbers not distinct integers from 1 to the modes held, and
        input or a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_mode_shapes : The shapes as curves.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> fig, ax = uacpy.plot.plot_modes_heatmap(modes)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Mode index', 'Depth (m)')
    >>> plt.close(fig)
    """
    if not isinstance(modes, Modes):
        raise ConfigurationError(
            f"plot_modes_heatmap: expected Modes, got {type(modes).__name__}."
        )
    columns = _selected_modes('plot_modes_heatmap', modes.n_modes, n_modes,
                              mode_numbers)
    fig, ax = fig_ax(ax, figsize)
    n_plot = columns.size
    phi = np.asarray(modes.phi[:, columns])
    if np.iscomplexobj(phi):
        phi = phi.real
    phi = phi.copy()
    if normalize:
        for i in range(n_plot):
            peak = float(np.max(np.abs(phi[:, i])))
            if peak > 0:
                phi[:, i] /= peak
        vabs = 1.0
    else:
        vabs = float(np.max(np.abs(phi))) if phi.size else 1.0
    vmin = -vabs if vmin is None else vmin
    vmax = vabs if vmax is None else vmax
    numbers = columns + 1
    consecutive = bool(np.all(np.diff(numbers) == 1))
    # ``shading='nearest'`` centres each column on its x, so no (n+1)-long
    # edge array is needed. Chosen modes with gaps sit side by side, each
    # labelled: on their own numbers, 'nearest' would widen a column across
    # every mode left out, drawing modes the selection does not contain.
    idx = numbers if consecutive else np.arange(n_plot)
    im = ax.pcolormesh(idx, modes.depths, phi,
                       **{'cmap': (MODE_SHAPE_COLORMAP if cmap is None
                                   else cmap),
                          'shading': 'nearest', 'vmin': vmin, 'vmax': vmax,
                          **mpl_kw})
    if show_colorbar:
        _axes_colorbar(
            fig, im, ax=ax,
            label='Normalised amplitude' if normalize else r'$\psi_m(z)$',
        )
    ax.set_xlabel('Mode index')
    if consecutive:
        # A mode index is an integer — mode 4.5 does not exist. On a short
        # span the default locator subdivides, five of nine ticks of a
        # four-mode span naming modes the field does not contain.
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.set_xticks(idx, [str(n) for n in numbers])
    ax.set_ylabel('Depth (m)')
    invert_yaxis_once(ax)
    # A Modes carrying no f0 gets no frequency in the title rather than a
    # fabricated 'at 0 Hz', which a published figure would assert as fact.
    # The wording and format are the other mode plots' (' at 200 Hz').
    auto = (f'Mode shapes — {n_plot} modes at {modes.f0:g} Hz'
            if modes.f0 is not None else f'Mode shapes — {n_plot} modes')
    ax.set_title(_title_or(title, auto))
    _draw_result_credit(fig, modes)
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# Reflection coefficient
# ─────────────────────────────────────────────────────────────────────────────


def _coefficient_symbol(rc: ReflectionCoefficient) -> Tuple[str, str]:
    """``(symbol letter, quantity name)`` for what this result actually holds.

    OASR returns a transmission coefficient under ``reflection_type=
    'transmission'`` or ``'P-SV transmission'`` (``models/oases/oasr.py``
    ``_resolve_reflection_type``), and
    that column is an amplitude ratio across the interface, not a reflection
    coefficient — it is not bounded by 1 and it is not the same quantity. A
    result carrying no ``reflection_type`` is a reflection coefficient:
    Bounce writes only BRC/TRC tables, and OASR's own default is 'P-P'.
    """
    if str(rc.reflection_type).endswith('transmission'):
        return 'T', 'Transmission coefficient'
    return 'R', 'Reflection coefficient'


#: The knobs each branch of ``plot_reflection_coefficient`` cannot use.
_REFLECTION_MAP_ONLY = ('angle_on_x', 'frequency_unit', 'cmap', 'vmin', 'vmax',
                        'show_colorbar')
_REFLECTION_LINE_ONLY = ('show_phase', 'mark_critical', 'label', 'color')
_REFLECTION_BRANCH_UNUSED = {
    'broadband': _REFLECTION_LINE_ONLY,
    'narrowband': _REFLECTION_MAP_ONLY,
}

#: Where the decibel-loss view stops. The loss drawn is ``rc.dB``, whose
#: near-null reflections run to hundreds of dB (a null is ``+inf``); a view
#: scaled to them flattens every real loss against its floor, so a loss past
#: this level is drawn at its value and cut by the axis (line, where a null is
#: a gap) or saturates the colour scale (map, where a null takes the top
#: colour).
_LOSS_VIEW_MAX_DB = 120.0


def _loss_name(rc: ReflectionCoefficient) -> str:
    """What ``-20 log10 |R|`` is called for what this result holds.

    'Reflection loss', not 'bottom loss': Bounce writes a top-reflection
    table as readily as a bottom one, and the plotter cannot tell which
    interface the caller bounced off.
    """
    if str(rc.reflection_type).endswith('transmission'):
        return 'Transmission loss'
    return 'Reflection loss'


@typed_plot_error
def plot_reflection_coefficient(
    rc: ReflectionCoefficient,
    ax=None,
    *,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    value: str = 'magnitude',
    show_phase: Optional[bool] = None,
    mark_critical: Optional[bool] = None,
    label: Optional[str] = None,
    color=None,
    angle_on_x: Optional[bool] = None,
    frequency_unit: Optional[str] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: Optional[bool] = None,
    **mpl_kw,
):
    """Plot a reflection coefficient: a line ``|R|(θ)`` if narrowband, a map ``|R|(θ, f)`` if broadband.

    Parameters
    ----------
    rc : ReflectionCoefficient
        The table to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    value : {'magnitude', 'loss', 'phase'}, optional
        ``|R|``, ``-20 log10 |R|`` (dB), or the phase (rad). Default is
        ``'magnitude'``.
    show_phase : bool, optional
        Line: overlay the phase (rad) on a twin axis. Default is None: off.
    mark_critical : bool, optional
        Line: rule the critical angle. Default is None: off.
    label : str, optional
        Line: legend label, adding a legend. Default is None: ``rc.model``,
        else the quantity, no legend.
    color : color, optional
        Line: its colour. Default is None: the next of the cycle.
    angle_on_x : bool, optional
        Map: grazing angle on the abscissa. Default is None: on the ordinate.
    frequency_unit : {'kHz', 'Hz'}, optional
        Map: unit of the frequency axis. Default is None: ``'kHz'``.
    cmap : str, optional
        Colormap. Default is None: ``'viridis'``.
    vmin : float, optional
        Lower colour limit. Default is None: autoscaled.
    vmax : float, optional
        Upper colour limit. Default is None: autoscaled.
    show_colorbar : bool, optional
        Map: draw the colorbar. Default is None: drawn.
    **mpl_kw
        Line: matplotlib keywords for the line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a ReflectionCoefficient, an unknown ``value``,
        ``value='phase'`` with ``show_phase`` or on a map, ``mark_critical``
        without a critical angle, a keyword of the other branch, an unknown
        ``frequency_unit``, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.ReflectionCoefficient : The table drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> table = uacpy.ReflectionCoefficient(angles_deg=[10.0, 20.0, 30.0],
    ...                                     magnitude=[0.5, 0.1, 0.01],
    ...                                     phase=[0.0, 0.0, 0.0])
    >>> fig, ax = uacpy.plot.plot_reflection_coefficient(table, value='loss')
    >>> len(ax.lines), ax.get_ylabel()
    (1, 'Reflection loss (dB)')
    >>> plt.close(fig)
    """
    return _plot_reflection_coefficient(rc, ax,
                                        who='plot_reflection_coefficient',
                                        figsize=figsize, title=title,
                                        value=value, show_phase=show_phase,
                                        mark_critical=mark_critical,
                                        label=label, color=color,
                                        angle_on_x=angle_on_x,
                                        frequency_unit=frequency_unit,
                                        cmap=cmap, vmin=vmin, vmax=vmax,
                                        show_colorbar=show_colorbar, **mpl_kw)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_reflection_coefficient(
    rc: ReflectionCoefficient,
    ax=None,
    *,
    who: str,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    value: str = 'magnitude',
    show_phase: Optional[bool] = None,
    mark_critical: Optional[bool] = None,
    label: Optional[str] = None,
    color=None,
    angle_on_x: Optional[bool] = None,
    frequency_unit: Optional[str] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: Optional[bool] = None,
    **mpl_kw,
):
    """:func:`plot_reflection_coefficient`, its refusals naming ``who``, the
    call the user made (``ReflectionCoefficient.plot``, ``plot_result``)."""
    if not isinstance(rc, ReflectionCoefficient):
        raise ConfigurationError(
            f"{who}: expected ReflectionCoefficient, "
            f"got {type(rc).__name__}."
        )
    if value not in ('magnitude', 'loss', 'phase'):
        raise ConfigurationError(
            f"{who}: value must be 'magnitude', 'loss' "
            f"or 'phase', got {value!r}.")
    if value == 'phase' and show_phase:
        raise ConfigurationError(
            f"{who}: value='phase' draws the phase as the "
            "line and show_phase=True overlays it again on a twin axis; the "
            "two ask for the same curve twice.",
            remediation="Pass value='phase' for a phase panel, or "
                        "show_phase=True to overlay it on the |R| line.")
    supplied = {'show_phase': show_phase, 'mark_critical': mark_critical,
                'label': label, 'color': color, 'angle_on_x': angle_on_x,
                'frequency_unit': frequency_unit, 'cmap': cmap, 'vmin': vmin,
                'vmax': vmax, 'show_colorbar': show_colorbar}
    branch = 'broadband' if rc.is_broadband else 'narrowband'
    unused = [k for k in _REFLECTION_BRANCH_UNUSED[branch]
              if supplied[k] is not None]
    if branch == 'broadband':
        unused += sorted(mpl_kw)
    if unused:
        message = (
            f"{who}: {', '.join(f'{k}=' for k in unused)} "
            f"has no effect on a {branch} result. show_phase=, "
            f"mark_critical=, label=, color= and line keywords apply to the "
            f"single-frequency |R|(θ) line; angle_on_x=, frequency_unit=, "
            f"cmap=, vmin=, vmax= and show_colorbar= to the broadband "
            f"|R|(θ, f) map.")
        if branch == 'broadband':
            raise ConfigurationError(
                message,
                remediation="Pick one frequency first, rc.at(frequency=f), "
                            "for the phase line.")
        raise ConfigurationError(message)
    if rc.is_broadband:
        if value == 'phase':
            raise ConfigurationError(
                f"{who}: value='phase' draws the phase "
                "line of a single-frequency table; this one is broadband.",
                remediation="Pick one frequency first, rc.at(frequency=f).")
        frequency_unit = 'kHz' if frequency_unit is None else frequency_unit
        cmap = MAGNITUDE_COLORMAP if cmap is None else cmap
        fig, ax = fig_ax(ax, figsize)
        if frequency_unit not in ('kHz', 'Hz'):
            raise ConfigurationError(
                f"{who}: frequency_unit must be 'kHz' "
                f"or 'Hz', got {frequency_unit!r}.")
        freqs = np.asarray(rc.frequencies, dtype=float)
        scale = 1000.0 if frequency_unit == 'kHz' else 1.0
        f_axis, f_label = freqs / scale, f'Frequency ({frequency_unit})'
        # rc.magnitude is (angle, frequency); pcolormesh wants C indexed (y, x), so the
        # orientation is read off the result's documented layout rather than
        # inferred from which axis length happens to match.
        values = rc.magnitude if value == 'magnitude' else rc.dB
        saturates = (value == 'loss' and vmax is None
                     and (vmin is None or vmin < _LOSS_VIEW_MAX_DB)
                     and np.nanmax(values) > _LOSS_VIEW_MAX_DB)
        if saturates:
            vmax = _LOSS_VIEW_MAX_DB
        if value == 'loss' and vmax is not None:
            # A null reflection's loss (+inf) is drawn at vmax, the top
            # colour any loss past vmax takes, rather than left blank as a
            # no-data cell is.
            values = np.where(np.isposinf(values), vmax, values)
        if angle_on_x:
            x, y, C = rc.angles_deg, f_axis, values.T
            xlabel, ylabel = 'Grazing angle (°)', f_label
        else:
            x, y, C = f_axis, rc.angles_deg, values
            xlabel, ylabel = f_label, 'Grazing angle (°)'
        im = ax.pcolormesh(x, y, C, shading='nearest', cmap=cmap,
                           vmin=vmin, vmax=vmax)
        letter, quantity_name = _coefficient_symbol(rc)
        bar_label = (f'|{letter}|' if value == 'magnitude'
                     else f'{_loss_name(rc)} (dB)')
        if show_colorbar is None or show_colorbar:
            _axes_colorbar(fig, im, ax=ax, label=bar_label,
                                extend='max' if saturates else 'neither')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        auto = (f'{quantity_name} |{letter}(θ, f)|' if value == 'magnitude'
                else f'{_loss_name(rc)} (θ, f)')
        ax.set_title(_title_or(title, auto))
        _draw_result_credit(fig, rc)
        return fig, ax

    fig, ax = fig_ax(ax, figsize)
    letter, quantity_name = _coefficient_symbol(rc)
    if value == 'magnitude':
        values, ylabel, auto = rc.magnitude, f'|{letter}|', quantity_name
    elif value == 'phase':
        values = rc.phase
        ylabel, auto = f'Phase of {letter} (rad)', f'{quantity_name} phase'
    else:
        values = rc.dB
        ylabel = auto = f'{_loss_name(rc)}'
        ylabel = f'{ylabel} (dB)'
    if mark_critical and rc.critical_angle_deg is None:
        raise ConfigurationError(
            f"{who}: mark_critical=True, but this table "
            "does not carry its critical angle (critical_angle_deg is None).",
            remediation="A Bounce run over a half-space seabed and a fluid "
                        "seabed's uacpy.acoustics.bottom_loss_curve carry "
                        "it; a layered seabed has no single one (its "
                        "apparent critical angle moves with frequency). For "
                        "another table, rule uacpy.acoustics.critical_angle_deg("
                        "sound_speed, water_sound_speed) with ax.axvline.")
    # Every line takes the colour cycle unless color= is given, so a table
    # drawn over another (labelled or not) takes the next colour. An
    # unlabelled line is named by the model that computed the table, when one
    # did, for a legend the caller adds over overlays.
    overlay = bool(ax.lines)
    line, = ax.plot(rc.angles_deg, values,
                    label=(label if label is not None
                           else rc.model or ylabel),
                    **({} if color is None else {'color': color}), **mpl_kw)
    colour = line.get_color()
    if value == 'loss' and np.nanmax(values) > _LOSS_VIEW_MAX_DB:
        # The view autoscaling would give a line whose top is the cut level.
        low = min(np.nanmin(values), _LOSS_VIEW_MAX_DB)
        pad = ax.margins()[1] * (_LOSS_VIEW_MAX_DB - low)
        ax.set_ylim(low - pad, _LOSS_VIEW_MAX_DB + pad)
    critical = rc.critical_angle_deg
    if mark_critical and critical is not None and np.isfinite(critical):
        ax.axvline(critical, color=colour, ls=':', lw=1.0)
    ax.set_xlabel('Grazing angle (°)')
    if label is None and not overlay:
        # One line: the axis takes its colour, which tells it from the phase
        # axis show_phase adds.
        ax.set_ylabel(ylabel, color=colour)
        ax.tick_params(axis='y', labelcolor=colour)
    else:
        # Overlaid lines: an axis in one line's colour would claim it for that
        # line; a labelled one is told apart by the legend.
        ax.set_ylabel(ylabel, color=mpl.rcParams['axes.labelcolor'])
        ax.tick_params(axis='y', labelcolor=mpl.rcParams['ytick.color'])
        if label is not None:
            ax.legend(fontsize='small')
    ax.grid(True, alpha=0.3)
    if show_phase:
        ax_phi = ax.twinx()
        ax_phi.plot(rc.angles_deg, rc.phase, '--', color='C1', label='φ')
        ax_phi.set_ylabel('Phase (rad)', color='C1')
        ax_phi.tick_params(axis='y', labelcolor='C1')
    ax.set_title(_title_or(title, auto))
    _draw_result_credit(fig, rc)
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# Covariance / Replicas
# ─────────────────────────────────────────────────────────────────────────────


#: Receiver-position columns, and the axis each one is drawn as.
_POSITION_AXES = (('x', 'Receiver x (m)'), ('y', 'Receiver y (m)'),
                  ('z', 'Receiver depth (m)'))


def _array_coordinate(positions):
    """``(coordinate, label, is_depth)`` of the one position column along
    which a line array runs, or ``None`` when there is no such column (no
    positions, co-located receivers, or an array spread over two or more
    columns, which has no single coordinate to draw against)."""
    if positions is None:
        return None
    p = np.asarray(positions, dtype=float)
    varying = [i for i in range(p.shape[1]) if np.ptp(p[:, i]) > 0.0]
    if len(varying) != 1:
        return None
    column = p[:, varying[0]]
    if np.any(np.diff(column) == 0.0) or not (
            np.all(np.diff(column) > 0) or np.all(np.diff(column) < 0)):
        return None
    name, label = _POSITION_AXES[varying[0]]
    return column, label, name == 'z'


@typed_plot_error
def plot_covariance(
    covariance: Covariance,
    ax=None,
    *,
    frequency_index: int = 0,
    figsize: Tuple[float, float] = (6, 5),
    title: Optional[str] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: bool = True,
    **mpl_kw,
):
    """Draw one covariance slice ``|C[frequency_index, :, :]|`` as a heatmap.

    A line array along one coordinate is drawn against it, depth downward;
    any other against the receiver index.

    Parameters
    ----------
    covariance : Covariance
        The covariance to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    frequency_index : int, optional
        Which frequency slice. Default is 0.
    figsize : (float, float), optional
        New figure size (inches). Default is (6, 5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    cmap : str, optional
        Colormap. Default is None: ``'viridis'``.
    vmin : float, optional
        Lower colour limit. Default is None: autoscaled.
    vmax : float, optional
        Upper colour limit. Default is None: autoscaled.
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a Covariance, and input or a keyword matplotlib
        cannot take, leaving no figure.

    See Also
    --------
    uacpy.Covariance : The record drawn.
    uacpy.plot.plot_replicas : The replicas it is matched against.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> cov = uacpy.Covariance(covariance=np.ones((1, 4, 4), complex),
    ...                        frequencies=100.0)
    >>> fig, ax = uacpy.plot.plot_covariance(cov)
    >>> ax.get_xlabel(), len(fig.axes)
    ('Receiver j', 2)
    >>> plt.close(fig)
    """
    return _plot_covariance(covariance, ax, who='plot_covariance',
                            frequency_index=frequency_index, figsize=figsize,
                            title=title, cmap=cmap, vmin=vmin, vmax=vmax,
                            show_colorbar=show_colorbar, **mpl_kw)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_covariance(
    covariance: Covariance,
    ax=None,
    *,
    who: str,
    frequency_index: int = 0,
    figsize: Tuple[float, float] = (6, 5),
    title: Optional[str] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: bool = True,
    **mpl_kw,
):
    """:func:`plot_covariance`, its refusals naming ``who``, the call the user
    made (``Covariance.plot``, ``plot_result``)."""
    if not isinstance(covariance, Covariance):
        raise ConfigurationError(
            f"{who}: expected Covariance, got "
            f"{type(covariance).__name__}."
        )
    fig, ax = fig_ax(ax, figsize)
    C = np.abs(covariance.covariance[frequency_index])
    along = _array_coordinate(getattr(covariance, 'receiver_positions', None))
    if along is None:
        im = ax.imshow(C, cmap=MAGNITUDE_COLORMAP if cmap is None else cmap,
                       aspect='auto', origin='upper',
                       vmin=vmin, vmax=vmax, **mpl_kw)
        ax.set_xlabel('Receiver j')
        ax.set_ylabel('Receiver i')
    else:
        coordinate, label, is_depth = along
        im = ax.pcolormesh(coordinate, coordinate, C,
                           **{'cmap': (MAGNITUDE_COLORMAP if cmap is None
                                       else cmap),
                              'shading': 'nearest', 'vmin': vmin,
                              'vmax': vmax, **mpl_kw})
        ax.set_xlabel(f'{label}, j')
        ax.set_ylabel(f'{label}, i')
        if is_depth:
            invert_yaxis_once(ax)
    unit = covariance.unit
    if show_colorbar:
        _axes_colorbar(fig, im, ax=ax, label=f'|C| ({unit})' if unit else '|C|')
    f_hz = (float(covariance.frequencies[frequency_index])
            if covariance.frequencies is not None else None)
    title = _title_or(title, f"Covariance at {f_hz:.1f} Hz"
                      if f_hz is not None else "Covariance")
    if title:
        ax.set_title(title)
    _draw_result_credit(fig, covariance)
    return fig, ax


@typed_plot_error
def plot_replicas(
    replicas: Replicas,
    ax=None,
    *,
    frequency_index: int = 0,
    sensor_index: int = 0,
    y_index: int = 0,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: bool = True,
    **mpl_kw,
):
    """Draw one element's replica magnitude over the candidate ``(depth, range)`` grid.

    Range (or OASN's ``x``) in km, depth in m: the axes
    :func:`~uacpy.plot.plot_matched_field` draws the ambiguity surface on, so
    the panels line up. The default title names the frequency, element and
    ``y`` plane.

    Parameters
    ----------
    replicas : Replicas
        The replica bank to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    frequency_index : int, optional
        Which frequency. Default is 0.
    sensor_index : int, optional
        Which array element. Default is 0.
    y_index : int, optional
        Which ``y`` plane of an OASN ``(depth, x, y)`` grid. Default is 0.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    cmap : str, optional
        Colormap. Default is None: ``'magma'``.
    vmin : float, optional
        Lower colour limit. Default is None: autoscaled.
    vmax : float, optional
        Upper colour limit. Default is None: autoscaled.
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the mesh.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not Replicas, candidates not a ``(depth, range)`` or
        ``(depth, x)`` grid, a ``y_index`` past the grid, and input or a
        keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.Replicas : The bank drawn.
    uacpy.plot.plot_matched_field : The ambiguity surface built from it.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> replicas = uacpy.Replicas(replicas=np.ones((1, 3, 2, 4), complex),
    ...                           candidates={'depth': [10.0, 20.0, 30.0],
    ...                                       'range': [1000.0, 2000.0]},
    ...                           frequencies=100.0)
    >>> fig, ax = uacpy.plot.plot_replicas(replicas)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Candidate range (km)', 'Candidate depth (m)')
    >>> plt.close(fig)
    """
    return _plot_replicas(replicas, ax, who='plot_replicas',
                          frequency_index=frequency_index,
                          sensor_index=sensor_index, y_index=y_index,
                          figsize=figsize, title=title, cmap=cmap, vmin=vmin,
                          vmax=vmax, show_colorbar=show_colorbar, **mpl_kw)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_replicas(
    replicas: Replicas,
    ax=None,
    *,
    who: str,
    frequency_index: int = 0,
    sensor_index: int = 0,
    y_index: int = 0,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: bool = True,
    **mpl_kw,
):
    """:func:`plot_replicas`, its refusals naming ``who``, the call the user
    made (``Replicas.plot``, ``plot_result``)."""
    if not isinstance(replicas, Replicas):
        raise ConfigurationError(
            f"{who}: expected Replicas, got {type(replicas).__name__}."
        )
    names = list(replicas.candidates)
    horizontal = [name for name in names if name in ('range', 'x')]
    if 'depth' not in names or len(horizontal) != 1 or not set(names) <= {
            'depth', horizontal[0], 'y'}:
        raise ConfigurationError(
            f"{who}: draws a candidate (depth, range) or (depth, x) "
            f"grid, with an optional y; these candidates are {names}.")
    n_y = replicas.candidates['y'].size if 'y' in names else 1
    if not -n_y <= y_index < n_y:
        raise ConfigurationError(
            f"{who}: y_index={y_index} is outside the {n_y} candidate "
            f"y node(s).")
    fig, ax = fig_ax(ax, figsize)
    # replicas is (n_freq, *candidates, n_rcv): take one frequency and one
    # array element, and cut the candidate grid at one y node.
    cut = replicas.replicas[frequency_index, ..., sensor_index]
    if 'y' in names:
        cut = np.take(cut, y_index, axis=names.index('y'))
        names = [name for name in names if name != 'y']
    R = np.abs(np.transpose(cut, (names.index('depth'),
                                  names.index(horizontal[0]))))
    im = ax.pcolormesh(
        m_to_km(replicas.candidates[horizontal[0]]),
        replicas.candidates['depth'], R,
        **{'shading': 'nearest',
           'cmap': REPLICA_COLORMAP if cmap is None else cmap,
           'vmin': vmin, 'vmax': vmax, **mpl_kw},
    )
    if show_colorbar:
        _axes_colorbar(fig, im, ax=ax, label='|R|')
    ax.set_xlabel(f'Candidate {horizontal[0]} (km)')
    ax.set_ylabel('Candidate depth (m)')
    invert_yaxis_once(ax)
    freqs = getattr(replicas, 'frequencies', None)
    freqs = np.atleast_1d(freqs if freqs is not None else [])
    at_f = (f", {float(freqs[frequency_index]):g} Hz"
            if freqs.size > abs(frequency_index) else "")
    at_y = (f", y = {float(replicas.candidates['y'][y_index]):g} m"
            if 'y' in replicas.candidates else "")
    ax.set_title(_title_or(
        title, f"Replica |R|, element {sensor_index}{at_f}{at_y}"))
    _draw_result_credit(fig, replicas)
    return fig, ax


def _polar_fig_ax(ax, figsize):
    """``fig_ax`` for a polar plotter: a fresh polar axes when ``ax is None``.

    ``fig_ax`` builds a rectilinear subplot, which silently ignores ``theta``
    as an angle, so a polar plotter needs its own constructor. A supplied
    rectilinear ``ax`` is refused rather than drawn into, because the result
    would be a line of radians against dB that still looks like a plot."""
    import matplotlib.pyplot as plt
    if ax is None:
        fig = plt.figure(figsize=figsize)
        return fig, fig.add_subplot(projection='polar')
    if ax.name != 'polar':
        raise ConfigurationError(
            f"plot_beam_pattern: polar=True needs a polar axes, but ax= is "
            f"a '{ax.name}' axes.",
            remediation="Build it with "
                        "fig.add_subplot(projection='polar'), or pass "
                        "polar=False to draw level against angle instead.",
        )
    return ax.figure, ax


def _resolve_beam_pattern(pattern) -> np.ndarray:
    """Return the ``(N, 2)`` ``[angle_deg, level_dB]`` table ``pattern`` names.

    Accepts what :attr:`uacpy.Source.beam_pattern` accepts — an array, a
    ``.sbp`` path, or ``None`` — so plotting a source and plotting a file on
    disk go through one code path. ``None`` becomes the flat table
    ``ReadPat`` synthesises for an omni source (``misc/beampattern.f90:52-53``
    writes exactly ``[-180, 0], [180, 0]``), which keeps "no pattern" a
    drawable answer rather than an error."""
    from pathlib import Path

    if pattern is None:
        return np.array([[-180.0, 0.0], [180.0, 0.0]])
    if isinstance(pattern, (str, Path)):
        from uacpy.io.refl_io import read_source_beam_pattern
        read = read_source_beam_pattern(pattern)
        return np.column_stack([read.angles_deg, read.levels_dB])
    table = np.asarray(pattern, dtype=float)
    if table.ndim != 2 or table.shape[1] != 2:
        raise ConfigurationError(
            f"plot_beam_pattern: a beam pattern is an (N, 2) "
            f"[angle_deg, level_dB] table; got shape {table.shape}.",
            remediation="Stack the two columns with "
                        "np.column_stack([angles_deg, levels_dB]).",
        )
    if len(table) < 2:
        raise ConfigurationError(
            f"plot_beam_pattern: a beam pattern needs at least 2 "
            f"(angle, level) rows to draw; got {len(table)}.",
            remediation="Pass None for an omnidirectional source.",
        )
    return table


def _mirror_about_zero(angles: np.ndarray,
                       levels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Complete a one-sided table by reflecting it through 0°.

    Only a table that stays on one side of 0° is completed; one that already
    straddles it is returned untouched, so ``mirror=True`` is a no-op on a
    full -180…180 pattern rather than a second reflection."""
    if angles.min() < 0.0 < angles.max():
        return angles, levels
    if angles.min() >= 0.0:
        off_axis = angles > 0.0
        other_angles = -angles[off_axis][::-1]
        other_levels = levels[off_axis][::-1]
        return (np.concatenate([other_angles, angles]),
                np.concatenate([other_levels, levels]))
    off_axis = angles < 0.0
    other_angles = -angles[off_axis][::-1]
    other_levels = levels[off_axis][::-1]
    return (np.concatenate([angles, other_angles]),
            np.concatenate([levels, other_levels]))


#: The sector both renderings span, in signed degrees. It is the whole of
#: what a launch fan can reach and nothing else: a launch steeper than +/-90°
#: has ``COS(alpha) < 0`` in ``ray2D(1)%t`` (``Bellhop/bellhop.f90:453``) and
#: traces to NEGATIVE range only, so it never enters the ``r > 0`` the field
#: is evaluated on — measured, ``alpha = +/-127.5°`` gives ``r`` in
#: ``[-6000, 0]`` while ``alpha = +/-42.5°`` reaches ``+6000``. Outside it
#: there is no launch for a response to describe, so there is nothing to
#: choose between: every pattern draws on the same axes and two of them can
#: be compared by eye.
_LAUNCH_FAN_DEG = (-90.0, 90.0)


#: Angle ticks across the fan. 30°, not the 45° a linear axis would pick:
#: 45 divides 180 into four and so labels neither +/-90, and those two ends
#: are what a reader checks first — whether the table reaches the horizontal
#: and whether it reaches straight down.
_BEAM_PATTERN_TICKS = np.arange(_LAUNCH_FAN_DEG[0], _LAUNCH_FAN_DEG[1] + 1e-9,
                                30.0)
_BEAM_PATTERN_TICK_LABELS = [f'{t:g}\u00b0' for t in _BEAM_PATTERN_TICKS]


def _densify_in_angle(angles, levels, step_deg: float = 1.0):
    """Resample a beam-pattern table onto a ``step_deg`` angle grid.

    Keeps every tabulated angle, and interpolates between them the way the
    engine does: the table is converted to an amplitude factor
    ``10**(dB/20)`` before it is read (``misc/beampattern.f90:59``), so the
    engine is piecewise-linear in AMPLITUDE, not in dB. Interpolating the dB
    column directly would bow each flank the wrong way — 14.7 dB out at worst
    on a 0/-35 dB segment. A table whose own step divides ``step_deg`` comes
    back untouched; one sampled finer but off that grid keeps every row and
    gains collinear points between them, which changes the vertex count and
    not the curve.

    Angles are sorted, so a table listed out of order draws as the curve its
    rows describe. Note that ``ReadPat`` (``misc/beampattern.f90:56``)
    REFUSES such a table — the engine requires strictly increasing angles —
    so a file that draws here may not run.
    """
    angles = np.asarray(angles, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if angles.size < 2:
        return angles, levels
    order = np.argsort(angles)
    angles, levels = angles[order], levels[order]
    if angles[-1] <= angles[0]:
        raise ConfigurationError(
            f"plot_beam_pattern: the table's angles are all "
            f"{angles[0]:g}°, so it spans no angle and there is no pattern to "
            f"draw. Give at least two distinct angles.")
    n = int(np.ceil((angles[-1] - angles[0]) / float(step_deg))) + 1
    grid = np.union1d(angles, np.linspace(angles[0], angles[-1], max(n, 2)))
    amplitude = np.interp(grid, angles, 10.0 ** (levels / 20.0))
    with np.errstate(divide='ignore'):
        return grid, 20.0 * np.log10(amplitude)


@typed_plot_error
def plot_mode_excitation(
    pattern,
    ax=None,
    *,
    show_array_factor: bool = True,
    dynamic_range_dB: Optional[float] = None,
    figsize: Tuple[float, float] = (8.0, 4.5),
    title: Optional[str] = None,
    **mpl_kw,
):
    """Plot what a source array drives: a stem per mode at its grazing angle, the array's pattern over it.

    The ExcitationPattern ``Modes.excitation_pattern`` returns
    (``pattern.plot()``): the stems are the mode filter, the curve the
    free-field pattern folded over ±θ, both in dB re their own maximum. A mode
    with no grazing angle or no excitation has no stem.

    Parameters
    ----------
    pattern : ExcitationPattern
        What to draw.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    show_array_factor : bool, optional
        Draw the free-field curve. Default is True.
    dynamic_range_dB : float, optional
        How far below 0 dB the axis reaches. Default is None: 40 dB.
    figsize : (float, float), optional
        New figure size (inches). Default is (8.0, 4.5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    **mpl_kw
        Matplotlib keywords for the excitation stems.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not an ExcitationPattern, no mode with both a
        grazing angle and an excitation, and input or a keyword matplotlib
        cannot take, leaving no figure.

    See Also
    --------
    uacpy.Modes.excitation_pattern : The record drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.analytic import pekeris_modes
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
    ...                                     attenuation=0.0))
    >>> modes = pekeris_modes(env, 100.0)
    >>> deep = pekeris_modes(env, 100.0, depths=np.linspace(0.0, 100.0, 201))
    >>> array = uacpy.Source(depths=[40.0, 60.0], frequencies=100.0)
    >>> pattern = deep.excitation_pattern(array, sound_speed=1500.0)
    >>> fig, ax = uacpy.plot.plot_mode_excitation(pattern)
    >>> ax.get_xlabel()
    'Mode grazing angle (°)'
    >>> plt.close(fig)
    """
    if type(pattern).__name__ != 'ExcitationPattern':
        raise ConfigurationError(
            f"plot_mode_excitation: expected an ExcitationPattern; got "
            f"{type(pattern).__name__}.",
            remediation="Compute it first: p = modes.excitation_pattern("
                        "source, sound_speed=...); then p.plot().")
    floor_dB = -_checked_dynamic_range_dB(
        'plot_mode_excitation',
        _MODE_EXCITATION_DYNAMIC_RANGE_DB if dynamic_range_dB is None
        else dynamic_range_dB)
    angles = np.asarray(pattern.grazing_angles_deg, dtype=float)
    amp = np.asarray(pattern.excitation, dtype=float)
    good = np.isfinite(angles) & np.isfinite(amp) & (amp > 0.0)
    if not np.any(good):
        raise ConfigurationError(
            "plot_mode_excitation: no mode has both a finite grazing angle "
            "and a non-zero excitation — check that the source depths sit "
            "inside the tabulated mode depths.")
    angles, amp = angles[good], amp[good]
    level = 20.0 * np.log10(amp / amp.max())

    fig, ax = fig_ax(ax, figsize)
    _stem(ax, angles, np.maximum(level, floor_dB), mpl_kw,
          who='plot_mode_excitation', bottom=floor_dB, basefmt=' ',
          linefmt='C0-', markerfmt='C0o', label='mode excitation (waveguide)')
    af = np.asarray(pattern.pattern, dtype=float)
    if show_array_factor and af.max() > 0.0:
        # A null of the pattern (af = 0, -inf dB) is drawn on the floor.
        with np.errstate(divide='ignore'):
            af_dB = 20.0 * np.log10(af / af.max())
        ax.plot(pattern.pattern_angles_deg, np.maximum(af_dB, floor_dB),
                'C3-', lw=1.2, alpha=0.85,
                label=('array beam pattern P=f·A (free field, ±θ)'
                       if pattern.directional else
                       'array factor (free field, folded ±θ)'))
    ax.set_xlabel('Mode grazing angle (°)')
    ax.set_ylabel('Normalised amplitude (dB re max)')
    ax.set_ylim(floor_dB, 3.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower left', fontsize='small')
    ax.set_title(_title_or(
        title, f"Array response — {pattern.n_sources} source(s) over "
               f"{pattern.aperture:g} m"))
    _draw_result_credit(fig, pattern)
    return fig, ax


@typed_plot_error
def plot_beam_power(angles_deg, power=None, ax=None, *, at=None,
                    reference: Optional[str] = 'peak', value: str = 'dB',
                    label: Optional[str] = None,
                    dynamic_range_dB: Optional[float] = None,
                    title: Optional[str] = None,
                    figsize: Tuple[float, float] = (8, 5), **mpl_kw):
    """Plot beam power against look angle, from a BeamformedField or from arrays.

    The receive dual of :func:`~uacpy.plot.plot_beam_pattern`, over the
    sector scanned; ``beams.plot()`` is this call, and ``label`` with ``ax``
    overlays several processors (``bartlett``, ``mvdr``, ``music_spectrum``).

    Parameters
    ----------
    angles_deg : BeamformedField or array_like
        What :func:`uacpy.acoustic_signal.beamform_field` returned, or the look
        angles (deg) of ``power``.
    power : array_like, optional
        The beam power per look angle, with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    at : int, tuple or dict, optional
        The grid point of a BeamformedField run over a grid: an index, or
        nearest coordinates ``{'range': 4000.0}``; refused with arrays.
        Default is None.
    reference : {'peak', None}, optional
        Draw relative to the peak, or None for absolute power. Default is
        ``'peak'``.
    value : {'dB', 'power'}, optional
        ``10*log10`` of the power, or the linear power. Default is ``'dB'``.
    label : str, optional
        Legend label, adding a legend. Default is None.
    dynamic_range_dB : float, optional
        With ``value='dB'``, the floor below the peak where a null is drawn.
        Default is None: 120 dB.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 5).
    **mpl_kw
        Matplotlib keywords for the line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``reference`` or ``value``,
        ``dynamic_range_dB`` without dB, arrays without ``power``, a grid
        result without ``at``, ``at`` with arrays or naming no grid axis,
        and input or a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.beamform_field : The beams drawn.
    uacpy.plot.plot_beam_pattern : A source's launch pattern.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> angles = np.linspace(-60.0, 60.0, 121)
    >>> fig, ax = uacpy.plot.plot_beam_power(angles, np.cos(np.radians(angles)) ** 8)
    >>> ax.get_ylabel()
    'Beam power (dB re peak)'
    >>> plt.close(fig)
    """
    where = ''
    if reference not in (None, 'peak'):
        raise ConfigurationError(
            f"plot_beam_power: reference must be 'peak' (the curve relative "
            f"to its peak) or None (the absolute power); got {reference!r}.")
    if value not in _BEAM_POWER_VIEWS:
        raise ConfigurationError(
            f"plot_beam_power: value={value!r} is not a view of beam power; "
            f"pass one of {_BEAM_POWER_VIEWS}.")
    if dynamic_range_dB is not None and value != 'dB':
        raise ConfigurationError(
            f"plot_beam_power: dynamic_range_dB={dynamic_range_dB!r} floors "
            f"the dB view; the linear power has no floor. Pass value='dB', "
            f"or drop dynamic_range_dB=.")
    if hasattr(angles_deg, 'power'):
        _refuse_axes_after_carrier('plot_beam_power', angles_deg,
                                   [('power', power)])
    if power is None:
        beams = angles_deg
        power = np.asarray(getattr(beams, 'power', None))
        angles = np.asarray(getattr(beams, 'angles_deg', None), dtype=float)
        if power.ndim == 0 or angles.ndim != 1:
            raise ConfigurationError(
                "plot_beam_power: pass a BeamformedField from "
                "beamform_field, or the look angles and the power, "
                "plot_beam_power(angles_deg, power).")
        axes = _beam_grid_axes(beams, power.ndim - 1)
        index = None
        if at is not None:
            index = _beam_grid_index(at, axes)
        elif power.shape[1:] and all(n == 1 for n in power.shape[1:]):
            # A grid of one point (a ``(n_elements, 1)`` pressure) holds one
            # curve: its length-1 axes are dropped, as plot_field drops a
            # field's (``_drop_singleton_axes``).
            index = (0,) * (power.ndim - 1)
        if index is not None:
            power = power[(slice(None),) + index]
            where = ', '.join(
                f"{name}={values[i]:g}" for (name, values), i
                in zip(axes, index) if values is not None)
        if power.ndim != 1:
            raise ConfigurationError(
                f"plot_beam_power: the beamformer ran over a grid, so its "
                f"power is {power.shape} and there is no single curve to "
                f"draw. Pass at= to choose the point — an index into the axes "
                f"after the angle one (a range index, or a frequency bin for "
                f"a broadband run).")
    else:
        if at is not None:
            raise ConfigurationError(
                "plot_beam_power: at= picks a point of a BeamformedField's "
                "grid; array input is one curve already.",
                remediation="Drop at=, or index the power array yourself.")
        angles = np.asarray(angles_deg, dtype=float)
        power = np.real(np.asarray(power))
    # A look angle the processor leaves undefined (NaN: an MVDR of a
    # covariance it cannot invert) stays a gap and takes no part in the
    # peak the curve is drawn relative to, as in ``_floored_dB``.
    defined = np.isfinite(power)
    if value == 'dB':
        # A null look angle sits on the floor below the peak, as on every
        # magnitude-in-dB line (``_floored_dB``), not dropped from it.
        level = _floored_dB(power, power=True,
                            dynamic_range_dB=dynamic_range_dB,
                            who='plot_beam_power')
        if reference == 'peak' and defined.any():
            level = level - np.max(level[defined])
        ylabel = ('Beam power (dB re peak)' if reference == 'peak'
                  else 'Beam power (dB)')
    else:
        level = (power / np.max(power[defined])
                 if reference == 'peak' and defined.any() else power)
        ylabel = ('Beam power (re peak)' if reference == 'peak'
                  else 'Beam power')
    fig, ax = fig_ax(ax, figsize)
    ax.plot(angles, level, label=label, **mpl_kw)
    ax.set_xlabel('Look angle (°)')
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if label is not None:
        ax.legend(fontsize='small')
    ax.set_title(_title_or(title, f'Beam power at {where}' if where
                           else 'Beam power'))
    return fig, ax


def _beam_grid_axes(beams, n_axes):
    """``[(name, coordinates or None), ...]`` for the axes of a beam result
    after its angle axis: its ``grid_coords`` in order, then ``'frequency'``
    for a band."""
    grid = dict(getattr(beams, 'grid_coords', None) or {})
    named = [(name, np.asarray(values, dtype=float))
             for name, values in grid.items()]
    frequencies = getattr(beams, 'frequencies', None)
    if frequencies is not None:
        named.append(('frequency', np.asarray(frequencies, dtype=float)))
    if len(named) != n_axes:
        named = [(f'axis {i + 1}', None) for i in range(n_axes)]
    return named


def _beam_grid_index(at, axes):
    """The index tuple ``at`` selects over ``axes`` (see plot_beam_power)."""
    if isinstance(at, dict):
        names = [name for name, _ in axes]
        unknown = [k for k in at if k not in names
                   or dict(axes)[k] is None]
        if unknown:
            raise ConfigurationError(
                f"plot_beam_power: at= names {unknown}, but the grid's named "
                f"axes are {[n for n, v in axes if v is not None]}.",
                remediation="Pass beamform_field(..., grid_coords={...}) to "
                            "name the grid, or give at= as an index.")
        index = []
        for name, values in axes:
            if name in at:
                index.append(nearest_drawn_index(
                    values, at[name], name, who='plot_beam_power'))
            elif values is not None and values.size == 1:
                index.append(0)
            else:
                raise ConfigurationError(
                    f"plot_beam_power: at= does not name the {name!r} axis "
                    f"({values.size if values is not None else '?'} samples).",
                    remediation=f"Add {name!r} to at=.")
        return tuple(index)
    index = at if isinstance(at, tuple) else (at,)
    if not all(isinstance(i, (int, np.integer)) for i in index):
        raise ConfigurationError(
            f"plot_beam_power: at={at!r} is neither an index nor a dict of "
            f"coordinates.",
            remediation="Pass an int (or tuple of ints) indexing the axes "
                        "after the angle one, or {'range': value}.")
    if len(index) > len(axes):
        raise ConfigurationError(
            f"plot_beam_power: at= gives {len(index)} indices for "
            f"{len(axes)} grid axes.")
    return tuple(int(i) for i in index)


@typed_plot_error
def plot_beam_pattern(
    pattern=None,
    ax=None,
    *,
    polar: bool = True,
    mirror: bool = False,
    fill: bool = True,
    figsize: Tuple[float, float] = (6.5, 6.5),
    title: Optional[str] = None,
    rmin: Optional[float] = None,
    **mpl_kw,
):
    """Plot a source beam pattern, the ``.sbp`` directivity table, in dB against launch angle.

    The angle is Bellhop's launch declination, positive downward, 0° along
    increasing range; levels are drawn as the table gives them, not
    normalised. Both renderings draw the table as the engine interpolates it.

    Parameters
    ----------
    pattern : ndarray, BeamPatternTable, path-like or None, optional
        An ``(N, 2)`` ``[angle_deg, level_dB]`` table, what
        :func:`uacpy.io.read_source_beam_pattern` returns, or a ``.sbp`` file.
        Default is None: omnidirectional, the flat 0 dB circle.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    polar : bool, optional
        Polar axes oriented like the field, else level against angle.
        Default is True.
    mirror : bool, optional
        Reflect a one-sided table through 0°; no engine does. Default is
        False.
    fill : bool, optional
        Shade between the curve and the radial floor, polar only. Default is
        True.
    figsize : (float, float), optional
        New figure size (inches). Default is (6.5, 6.5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    rmin : float, optional
        Inner radius (dB) of the polar axes. Default is None: just below the
        table's minimum.
    **mpl_kw
        Matplotlib keywords for the pattern's line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: a table not ``(N, 2)``, under 2 rows, or spanning no
        angle, ``polar`` with a rectilinear ``ax``, and input or a keyword
        matplotlib cannot take, leaving no figure.

    Warns
    -----
    FallbackWarning
        A table not covering [-90, 90]°: Bellhop extrapolates past its ends.
    ValidityWarning
        The table's strongest level outside the launch fan, off the plot.

    See Also
    --------
    uacpy.plot.plot_beam_power : A receive beam against look angle.
    uacpy.Source : ``beam_pattern`` takes the same table.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_beam_pattern(polar=False)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Launch angle (°)', 'Level (dB)')
    >>> plt.close(fig)
    """
    table = _resolve_beam_pattern(pattern)
    angles, levels = table[:, 0], table[:, 1]
    if mirror:
        angles, levels = _mirror_about_zero(angles, levels)

    lo, hi = float(angles.min()), float(angles.max())
    if lo > -90.0 + 1e-9 or hi < 90.0 - 1e-9:
        _plot_warn(
            f"plot_beam_pattern: the pattern spans [{lo:g}, {hi:g}]° and so "
            f"does not cover the [-90, 90]° a launch fan can reach. Bellhop "
            f"neither mirrors nor wraps a partial table — it extrapolates "
            f"past both ends on linear amplitude (bellhop.f90:273) — so the "
            f"uncovered angles are undefined, not symmetric, and "
            f"Bellhop rejects any launch fan alpha "
            f"reaching into them. Pass mirror=True to reflect the table "
            f"through 0°.", FallbackWarning)

    level_span = float(levels.max() - levels.min())
    floor = (levels.min() - 0.05 * level_span if level_span > 1e-9
             else levels.max() - 10.0)
    default_title = ('Source beam pattern — omnidirectional'
                     if pattern is None else 'Source beam pattern')

    fan_lo, fan_hi = _LAUNCH_FAN_DEG
    # Reported before the branch, not inside one: both renderings limit the
    # angle axis to the fan, so both hide the same rows.
    drawn = (angles >= fan_lo - 1e-9) & (angles <= fan_hi + 1e-9)
    hidden = ~drawn
    if hidden.any() and drawn.any() and levels[hidden].max() > levels[drawn].max() + 1e-9:
        _plot_warn(
            f"plot_beam_pattern: the strongest level in the table "
            f"({levels[hidden].max():g} dB at "
            f"{angles[hidden][np.argmax(levels[hidden])]:g}°) lies outside "
            f"the [{fan_lo:g}, {fan_hi:g}]° a launch fan can reach, so the "
            f"main lobe is not on this plot — and Bellhop would never launch "
            f"into it either. Aim the table into the fan, or pass "
            f"mirror=True if it was written for the other side of 0°.", ValidityWarning)

    # Sample the curve ALONG the angle axis before either branch draws it.
    # Both renderings join consecutive samples with a straight line in the
    # coordinates they draw in, and neither is what the engine reads: the
    # table is converted to an amplitude factor first
    # (``misc/beampattern.f90:59``; Bellhop interpolates it inline at
    # ``bellhop.f90:267-274``). On a polar axes a straight screen segment
    # also cuts a chord across the arc — a two-row 0 dB table, omnidirectional
    # to Bellhop, draws as a chord through the origin, i.e. a deep broadside
    # null. Densifying here keeps the two views showing the same curve;
    # densified in one branch only, they would sit 11.2 dB apart.
    angles, levels = _densify_in_angle(angles, levels)

    if not polar:
        fig, ax = fig_ax(ax, figsize)
        ax.plot(angles, levels, **mpl_kw)
        ax.set_xlabel('Launch angle (°)')
        ax.set_ylabel('Level (dB)')
        # The same limit the polar axes takes. Which launch angles exist is a
        # fact about the fan, not about how the response is drawn.
        ax.set_xlim(fan_lo, fan_hi)
        ax.grid(True, alpha=0.3)
        ax.set_title(_title_or(title, default_title))
        return fig, ax

    fig, ax = _polar_fig_ax(ax, figsize)
    theta = np.deg2rad(angles)
    inner = floor if rmin is None else rmin
    line, = ax.plot(theta, levels, **mpl_kw)
    if fill:
        # A pattern whose sidelobes sit near the radial floor draws as bare
        # spokes: the floor is the origin, so everything but the main lobe has
        # zero radius. Shading the area under the curve gives the lobe back the
        # width the table gave it.
        ax.fill_between(theta, inner, levels,
                        color=line.get_color(), alpha=0.15, linewidth=0)
    # Due east = 0° = increasing range, then clockwise so a positive angle
    # falls below the horizontal — the orientation the field plots use, where
    # the depth axis is inverted and range grows to the right.
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)

    # A limit, not a filter: the whole table stays in the line, so a reader
    # who widens the wedge by hand sees data rather than an empty sector.
    ax.set_thetamin(fan_lo)
    ax.set_thetamax(fan_hi)
    ax.set_thetagrids(_BEAM_PATTERN_TICKS, labels=_BEAM_PATTERN_TICK_LABELS)
    ax.set_rlim(inner, levels.max())
    ax.set_ylabel('Level (dB)', labelpad=22)   # the rectilinear view's label
    # A polar radius is short and every radial label sits on the one spoke, so
    # the ~9 ticks a linear dB axis defaults to overprint one another.
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    # Clear of that thetamin spoke, which runs along the top edge — and through
    # an unpadded title — whenever the wedge opens forward.
    ax.set_title(_title_or(title, default_title), pad=28.0)
    return fig, ax
