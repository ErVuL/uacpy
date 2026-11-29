"""What a plotter draws over the data: the z-orders, the source and receiver
markers, the seafloor, the sea surface and its altimetry, and sea ice."""

from __future__ import annotations

import warnings

import numpy as np

from uacpy.core.environment import Environment
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.units import m_to_km
from uacpy.visualization.style import (ALTIMETRY_COLOR,
                                       BOTTOM_FILL_STYLE_SOLID,
                                       BOTTOM_LINE_STYLE,
                                       BOTTOM_LINE_STYLE_FLAT,
                                       ICE_BOUNDARY_EDGE_COLOR,
                                       ICE_BOUNDARY_FILL_COLOR,
                                       RECEIVER_MARKER_STYLE, SEA_ICE_COLORS,
                                       SEA_ICE_LABEL_COLOR,
                                       SOURCE_MARKER_STYLE)
from uacpy.visualization.plots._grids import _painted_x_span


#: The depth axis runs this factor past the deepest seafloor drawn,
#: so the seabed fill shows below it.
DEPTH_AXIS_HEADROOM = 1.05


ZORDER_SEDIMENT = 2


ZORDER_SURFACE = 4


# Rays draw over the seafloor fill (ZORDER_SEDIMENT + 5 = 7) and its line
# (+ 6 = 8): the direct eigenray of a bottom-mounted link runs a few metres
# above the seabed, inside the drawn line's own width, and is painted over
# when it sits below that line. They stay under the receiver/source markers.
ZORDER_RAYS = 9


# Above the bottom rendering (fill/markers ≤ 7, seafloor line 8 in the
# ray/field overlay and 10 in the bathymetry panel) and the rays, so the
# source/receiver geometry is never occluded.
ZORDER_RECEIVERS = 11


ZORDER_SOURCE = 12


# Above every drawn artist: a legend explains the picture, so nothing in
# it may cover the key. Matplotlib's own default is 5, which sits under
# the seabed fill, the seafloor line, the receivers and the source.
ZORDER_LEGEND = 13


# Dense receiver grids render as solid bars — decimate each axis independently
# so the lattice stays readable. Range typically spans ~10x more samples than
# depth in a survey, so the two axes are capped differently. These are the caps
# for a full-page panel; a smaller one gets fewer dots (see
# :func:`_receiver_dot_caps`).
_MAX_RECEIVER_RANGE_DOTS = 20


_MAX_RECEIVER_DEPTH_DOTS = 10


# Marker widths kept between neighbouring lattice dots.
_RECEIVER_DOT_PITCH = 3.0


def _receiver_dot_caps(ax, markersize):
    """Per-axis dot caps for the receiver lattice drawn on ``ax``.

    A count-only cap is blind to how much room the panel actually has: 20 x 10
    dots read as a lattice on a full-page figure and as a wall of markers over
    the heatmap of a composite panel a fifth the size. Cap by the panel's own
    width and height instead, keeping neighbouring dots ``_RECEIVER_DOT_PITCH``
    marker widths apart, and never above the full-page counts."""
    bbox = ax.get_window_extent()
    px_per_point = ax.figure.dpi / 72.0
    pitch = max(markersize * _RECEIVER_DOT_PITCH * px_per_point, 1.0)
    return (
        max(2, min(_MAX_RECEIVER_RANGE_DOTS, int(bbox.width / pitch))),
        max(2, min(_MAX_RECEIVER_DEPTH_DOTS, int(bbox.height / pitch))),
    )


def _marker_half_width_in_data(ax, markersize_pt):
    """Half a marker's width, in the x data units of ``ax``.

    ``markersize`` is in points, so how much room a marker needs at the edge of
    an axes depends on the figure's size and dpi, not on the data span. Padding
    an axis limit by a fixed fraction of the span therefore clips the marker on
    a narrow panel and over-pads a wide one."""
    half_px = 0.5 * float(markersize_pt) * ax.figure.dpi / 72.0
    inv = ax.transData.inverted()
    return abs(inv.transform((half_px, 0.0))[0] - inv.transform((0.0, 0.0))[0])


def _fill_margins(ax):
    """``(left, right)`` widths, in x data units, that the water mesh, seabed
    fills and seafloor line are painted past the axis limits by.

    :func:`_draw_geometry` widens the left limit by the source star's half
    width and the right one by the furthest receiver dot's, and matplotlib
    clips the fills at the limits, so painting past them keeps the panel
    behind the markers painted. The factor covers the ray fan's larger star
    and a layout pass that shrinks the panel after the widths are measured."""
    return (1.25 * _marker_half_width_in_data(ax, SOURCE_MARKER_STYLE['markersize']),
            1.25 * _marker_half_width_in_data(ax, RECEIVER_MARKER_STYLE['markersize']))


def _draw_geometry(ax, source=None, receiver=None, *, source_range=0.0,
                   max_markersize=8, source_markersize_bonus=0, env=None,
                   receiver_depth_every=None, receiver_range_every=None):
    """Draw the source and receiver markers on a (depth, range) cross-section.

    Shared by the environment, ray and field plotters so the geometry reads
    identically wherever it is shown. ``source`` is a :class:`Source` (or any
    object exposing ``depths``) or a bare array of source depths;
    ``source_range`` is where the source sits — 0 by the package convention
    that range is measured from it. ``receiver`` is decimated by
    :func:`_draw_receiver_grid`, every ``receiver_depth_every``-th /
    ``receiver_range_every``-th receiver when given, and leaves out the
    receivers ``env``'s seafloor puts inside the seabed."""
    # Every marker that may sit on a spine, as (x, half width in data units).
    needs = []
    if receiver is not None and getattr(receiver, 'depths', None) is not None:
        rr_km = _draw_receiver_grid(ax, receiver.ranges, receiver.depths,
                                    max_markersize=max_markersize, env=env,
                                    depth_every=receiver_depth_every,
                                    range_every=receiver_range_every)
        needs.append((float(rr_km.max()), _marker_half_width_in_data(
            ax, min(RECEIVER_MARKER_STYLE.get('markersize', 8), max_markersize))))
    source_depths = getattr(source, 'depths', source)
    if source_depths is not None and np.size(source_depths):
        style = dict(SOURCE_MARKER_STYLE)
        if source_markersize_bonus:
            style['markersize'] = (style.get('markersize', 15)
                                   + source_markersize_bonus)
        x = m_to_km(np.atleast_1d(source_range))[0]
        for sd in np.atleast_1d(source_depths):
            ax.plot([x], [float(sd)], zorder=ZORDER_SOURCE, **style)
        needs.append((x, _marker_half_width_in_data(ax, style.get('markersize', 15))))
    # Widen the axis so every marker is whole: markers keep default clipping
    # (a later zoom must hide out-of-view markers), so a limit on a marker's
    # centre cuts half of it away. The pad is the marker's own half width in
    # pixels, which is more data on a wider axis, so the limits are the fixed
    # point of "pad measured on the axis it produces" — solved for the
    # marker that reaches furthest past each spine.
    x_lo, x_hi = ax.get_xlim()
    lo, hi = min(x_lo, x_hi), max(x_lo, x_hi)
    span = hi - lo
    left = min(((x - p, x, p / span) for x, p in needs if x - p < lo),
               default=(lo, lo, 0.0))
    right = max(((x + p, x, p / span) for x, p in needs if x + p > hi),
                default=(hi, hi, 0.0))
    if left[2] or right[2]:
        new_span = (right[1] - left[1]) / (1.0 - left[2] - right[2])
        ax.set_xlim(left[1] - left[2] * new_span, right[1] + right[2] * new_span)


def _lattice_indices(n, cap):
    """At most ``cap`` indices into ``n`` samples, the first and the last
    included, so the outermost receiver is always marked, spaced as evenly
    as the sample grid allows.

    An exact stride is used when one divides ``n - 1`` and still keeps at
    least half the cap: every gap is then the same (41 ranges against a cap
    of 20: every 4th, 11 dots). Otherwise the indices are
    ``linspace(0, n - 1, k)`` rounded, with ``k`` held to at most half the
    samples so no gap is a single sample beside a two-sample one; gaps then
    differ by at most one sample. The stride is never 1 while ``n``
    exceeds the cap, and the last two dots are never a single sample apart
    while the rest are wider."""
    if n <= cap:
        return np.arange(n)
    for intervals in range(cap - 1, 0, -1):
        if (n - 1) % intervals == 0:
            if intervals + 1 >= cap / 2:
                return np.arange(0, n, (n - 1) // intervals)
            break
    k = min(cap, (n - 1) // 2 + 1)
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))


def _lattice(n, cap, every=None):
    """The indices into ``n`` samples a lattice of markers is drawn on:
    every ``every``-th sample from the first when the caller decimates
    (``1``: every one), else :func:`_lattice_indices` at ``cap``. The one
    rule the receiver dots and the vector plotters' arrows share."""
    if every is None:
        return _lattice_indices(n, cap)
    return np.arange(0, n, every)


def _draw_receiver_grid(ax, ranges, depths, *, max_markersize,
                        zorder=ZORDER_RECEIVERS, env=None, depth_every=None,
                        range_every=None):
    """Draw the decimated receiver lattice; return the full range axis in km.

    Each axis is thinned by :func:`_lattice`: every ``depth_every``-th /
    ``range_every``-th receiver from the first when given, else as many as
    the panel holds (:func:`_receiver_dot_caps`), first and last included.

    With ``env``, a lattice point deeper than the seafloor at its range is
    left out: it sits in the seabed, where most engines return no field, and a
    marker there would read as a receiver in the water. Markers keep default
    clipping so a later user zoom hides out-of-view receivers instead of
    painting them across the figure."""
    rr_km = m_to_km(np.atleast_1d(ranges))
    rd = np.atleast_1d(depths)
    style = dict(RECEIVER_MARKER_STYLE)
    style['markersize'] = min(style.get('markersize', 8), max_markersize)
    max_r, max_d = _receiver_dot_caps(ax, style['markersize'])
    RR, RD = np.meshgrid(rr_km[_lattice(rr_km.size, max_r, range_every)],
                         rd[_lattice(rd.size, max_d, depth_every)])
    RR, RD = RR.ravel(), RD.ravel()
    if env is not None:
        bathymetry = env.bathymetry
        if env.bathymetry.varies_with_range:
            seafloor = np.interp(RR, m_to_km(bathymetry.ranges),
                                 bathymetry.depths)
        else:
            seafloor = np.full(RR.shape, float(env.depth))
        in_water = RD <= seafloor
        RR, RD = RR[in_water], RD[in_water]
    ax.plot(RR, RD, zorder=zorder, **style)
    return rr_km


def _sink_line_into_sediment(line) -> None:
    """Shift a seafloor line down by half its own width, in screen points,
    so the whole stroke lies on the sediment side of the boundary and its
    upper edge IS the boundary.

    A stroke centred on the seabed puts half its width into the water: 2 pt
    on a 1 km depth axis covers the bottom 3 m of the water column, which is
    where a bottom-mounted link's direct path runs, whatever z-order the rays
    are drawn at. Depth axes point downward, so "into the sediment" is
    screen-down, a negative display-y offset; fixed in points, it follows the
    line width through a zoom."""
    from matplotlib.transforms import ScaledTranslation
    half_inch = line.get_linewidth() / 2.0 / 72.0
    line.set_transform(line.get_transform() + ScaledTranslation(
        0.0, -half_inch, line.axes.figure.dpi_scale_trans))


def _overlay_seafloor(ax, env: Environment, ranges: np.ndarray, *,
                      painted=None, fill=True) -> None:
    """Draw the seafloor on top of a (depth, range) heatmap.

    Uses high z-orders (sediment + 5, line + 6) so the bathymetry sits
    above contour lines and TL data, as the Acoustics Toolbox fills the
    seabed over a TL panel (``Matlab/Plot/plotbty.m``: ``hold on`` then
    ``fill``). Bathymetry is clipped to the painted span — the x-extent of
    the heatmap ``painted`` (its cell edges, :func:`_painted_x_span`) or,
    with no heatmap, the ``ranges`` span — plus a marker's width past each
    end (:func:`_fill_margins`), from the source range when the data start
    beyond it — and anchored at both ends, and the y-axis is extended
    downward when the seafloor dips below the data extent so the sediment
    fill stays visible. The x limits are set to that span, so the panel
    shows every painted cell whole. The boundary stroke is sunk into the
    sediment (:func:`_sink_line_into_sediment`) so nothing in the water
    column — a ray skimming the bottom, the lowest field row — is covered by
    it. ``fill=False`` draws the boundary line alone, so the values a field
    holds below the seafloor stay visible (``plot_field(seabed='line')``)."""
    if env is None:
        return
    data_r_km = m_to_km(ranges)
    if painted is not None:
        x_lo, x_hi = _painted_x_span(painted)
    elif data_r_km.size:
        x_lo, x_hi = float(data_r_km.min()), float(data_r_km.max())
    else:
        x_lo, x_hi = ax.get_xlim()
    if x_hi <= x_lo:
        return  # nothing to overlay on a zero-width axis
    ax.set_xlim(x_lo, x_hi)
    m_lo, m_hi = _fill_margins(ax)
    fill_lo, fill_hi = min(x_lo, 0.0) - m_lo, x_hi + m_hi

    if env.bathymetry.varies_with_range:
        r_km = m_to_km(env.bathymetry.ranges)
        z = env.bathymetry.depths
        # Runs whichever way the two spans differ. A bathymetry NARROWER than
        # the field needs the end anchors just as much as a wider one needs the
        # clip: without them the fill stops at the last bathymetry sample and
        # the panel shows a water column with no seabed under it, while the
        # model held that depth out to the end of the field. ``np.interp``
        # clamps outside the profile, so the anchors continue the end value —
        # the same constant extension the models apply.
        if r_km.size >= 2:
            inside = (r_km > fill_lo) & (r_km < fill_hi)
            z_ends = np.interp([fill_lo, fill_hi], r_km, z)
            r_km = np.concatenate(([fill_lo], r_km[inside], [fill_hi]))
            z = np.concatenate(([z_ends[0]], z[inside], [z_ends[1]]))
        # The depth headroom follows the seafloor over the DATA span: the
        # painted margins beyond it are a marker's width and set no limit.
        max_seafloor = float(np.max(np.interp(np.clip(r_km, x_lo, x_hi), r_km, z)))
        depth_max = max(max(ax.get_ylim()),
                        max_seafloor * DEPTH_AXIS_HEADROOM)
        if depth_max > max(ax.get_ylim()):
            ax.set_ylim(depth_max, min(ax.get_ylim()))
        if fill:
            ax.fill_between(r_km, z, depth_max, zorder=ZORDER_SEDIMENT + 5,
                            **BOTTOM_FILL_STYLE_SOLID)
        (line,) = ax.plot(r_km, z, zorder=ZORDER_SEDIMENT + 6,
                          **BOTTOM_LINE_STYLE)
        _sink_line_into_sediment(line)
    else:
        depth_max = max(max(ax.get_ylim()), env.depth * DEPTH_AXIS_HEADROOM)
        if depth_max > max(ax.get_ylim()):
            ax.set_ylim(depth_max, min(ax.get_ylim()))
        if fill:
            ax.fill_between(
                [fill_lo, fill_hi], env.depth, depth_max,
                zorder=ZORDER_SEDIMENT + 5, **BOTTOM_FILL_STYLE_SOLID,
            )
        line = ax.axhline(env.depth, zorder=ZORDER_SEDIMENT + 6,
                          **BOTTOM_LINE_STYLE_FLAT)
        _sink_line_into_sediment(line)
    ax.set_xlim(x_lo, x_hi)


def _draw_sea_ice(ax, sea_ice):
    """Sea-ice cover as a thick surface line coloured by concentration.

    ``sea_ice`` is a concentration 0–1 (uniform), or the
    :class:`~uacpy.data.AlongTrack` of concentration
    :func:`uacpy.data.fetch_sea_ice_concentration_transect` returns
    (**range-varying** — e.g. an ice edge), its ranges in metres drawn on the
    panel's km axis. Any other value, or an ``AlongTrack`` of another
    quantity, is refused. Drawn as one bold line riding the water
    surface, coloured **dark → violet** with the local concentration (dark = thin /
    open leads, bright violet = consolidated pack). Nothing is drawn for an
    ice-free section.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from uacpy.data import AlongTrack
    if np.isscalar(sea_ice):
        if not 0.0 <= float(sea_ice) <= 1.0:
            raise ConfigurationError(
                f"sea_ice={sea_ice!r} is not a concentration 0-1.",
                remediation="Pass the ice-covered fraction (0.85 for 85 % "
                            "cover).")
        x0, x1 = ax.get_xlim()
        rngs = np.array([x0, x1], dtype=float)
        conc = np.array([float(sea_ice)] * 2, dtype=float)
    elif isinstance(sea_ice, AlongTrack):
        if sea_ice.quantity != 'sea_ice_concentration':
            raise ConfigurationError(
                f"sea_ice: the AlongTrack holds {sea_ice.quantity!r}, not "
                f"'sea_ice_concentration'.",
                remediation="Pass the track "
                            "fetch_sea_ice_concentration_transect returns.")
        rngs = m_to_km(np.asarray(sea_ice.ranges, dtype=float))
        conc = np.asarray(sea_ice.data, dtype=float)
    else:
        raise ConfigurationError(
            f"sea_ice: a {type(sea_ice).__name__} is neither a uniform "
            f"concentration nor an AlongTrack.",
            remediation="Pass a concentration 0-1 for uniform cover, or the "
                        "AlongTrack fetch_sea_ice_concentration_transect "
                        "returns (build AlongTrack(ranges=, lats=, lons=, "
                        "data=, unit='1', quantity='sea_ice_concentration') "
                        "for a track of your own).")
    # An all-NaN concentration track means no drawable ice; numpy reports
    # that nanmean through warnings.warn ("Mean of empty slice"), which the
    # isfinite guard already converts into the no-op return below.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice',
                                category=RuntimeWarning)
        mean_conc = np.nanmean(conc)
    if rngs.size < 2 or not np.isfinite(mean_conc) or mean_conc <= 0:
        return
    lo, hi = ax.get_ylim()                             # inverted: surface = hi
    ax.set_ylim(lo, hi - 0.06 * (lo - hi))             # headroom for the line
    pts = np.column_stack([rngs, np.full(rngs.shape, hi)]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    ice_cmap = LinearSegmentedColormap.from_list('ice', list(SEA_ICE_COLORS))
    lc = LineCollection(segs, cmap=ice_cmap, norm=Normalize(0.0, 1.0),
                        linewidths=4.5, capstyle='round',
                        zorder=ZORDER_SURFACE + 0.5)   # over the ice band
    lc.set_array(0.5 * (conc[:-1] + conc[1:]))
    ax.add_collection(lc)
    # Its own label, below the ice-band's "ice", so the two never overprint;
    # boxed and over the markers, as the source and peak legends are, so a
    # receiver drawn at that height does not print through it.
    ax.text(0.985, 0.86, "sea-ice concentration", transform=ax.transAxes,
            ha='right', va='top', fontsize='small', style='italic',
            color=SEA_ICE_LABEL_COLOR, zorder=ZORDER_LEGEND,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      alpha=0.85, edgecolor='none'))


def _draw_surface_boundary(ax, env):
    """Draw the top boundary from ``env.surface`` (a :class:`Surface` carrier).

    An elastic or non-vacuum half-space surface (e.g. an ice cover) rides the
    water surface as a hatched solid band; a vacuum / pressure-release surface
    leaves the plain free surface untouched. A range-dependent surface (a
    marginal ice zone) is drawn as per-range zones, mirroring the bottom. A
    rough surface is named with its RMS roughness (``σ``).
    """
    surface = env.surface
    props = getattr(surface, 'nodes', None)
    if not props:
        return

    def _is_solid(bp):
        at = getattr(bp, 'acoustic_type', None)
        return (getattr(bp, 'shear_speed', 0.0) or 0.0) > 0 or \
            at == 'half-space'

    x0, x1 = ax.get_xlim()
    ranges = getattr(surface, 'ranges', None)
    if ranges is None or len(props) == 1:
        zones = [(x0, x1, props[0])]
    else:
        rk = m_to_km(ranges)
        bnds = [x0] + [0.5 * (rk[i] + rk[i + 1]) for i in range(len(rk) - 1)] + [x1]
        zones = [(bnds[i], bnds[i + 1], props[i]) for i in range(len(props))]

    lo, hi = ax.get_ylim()                  # inverted: hi = surface (depth 0)
    band = 0.045 * abs(lo - hi)
    drew = False
    for r_lo, r_hi, bp in zones:
        if not _is_solid(bp):
            continue
        ax.fill_between([r_lo, r_hi], hi, hi - band,
                        color=ICE_BOUNDARY_FILL_COLOR, hatch='xx',
                        edgecolor=ICE_BOUNDARY_EDGE_COLOR, linewidth=0.5,
                        zorder=ZORDER_SURFACE)
        drew = True
    if drew:
        ax.set_ylim(lo, hi - 1.25 * band)   # headroom above the surface
        ax.text(0.985, 0.93, "ice", transform=ax.transAxes, ha='right',
                va='top', fontsize='small', style='italic',
                color=ICE_BOUNDARY_EDGE_COLOR,
                zorder=ZORDER_SOURCE)
    # A rough surface has no shape on a depth axis metres deep (its RMS
    # height is a statistic, not a profile): it is named, with its RMS
    # roughness, below the surface at the left.
    sigmas = sorted({float(getattr(bp, 'roughness', 0.0) or 0.0)
                     for bp in props} - {0.0})
    if sigmas:
        rms = (f"{sigmas[0]:g} m" if len(sigmas) == 1
               else f"{sigmas[0]:g}–{sigmas[-1]:g} m")
        ax.text(0.015, 0.93 if not drew else 0.86,
                f"rough surface, σ = {rms} RMS", transform=ax.transAxes,
                ha='left', va='top', fontsize='small', style='italic',
                color=ICE_BOUNDARY_EDGE_COLOR, zorder=ZORDER_SOURCE)


def _draw_altimetry(ax, env):
    """Draw the sea-surface *shape* from ``env.altimetry`` (an
    :class:`Altimetry` carrier): the height profile riding mean sea level
    (heights positive up → above z = 0). A flat / absent altimetry leaves the
    plain free surface.
    """
    alti = env.altimetry
    ranges = getattr(alti, 'ranges', None)
    heights = getattr(alti, 'heights', None)
    if ranges is None or heights is None or np.asarray(ranges).size < 2:
        return
    r_km = m_to_km(ranges)
    z = -np.asarray(heights, dtype=float)          # positive up → negative depth
    if not np.any(np.abs(z) > 0):
        return
    ax.plot(r_km, z, color=ALTIMETRY_COLOR, lw=1.6, zorder=ZORDER_SURFACE)
    ax.fill_between(r_km, 0.0, z, color=ALTIMETRY_COLOR, alpha=0.15,
                    zorder=ZORDER_SURFACE - 1)
    lo, hi = ax.get_ylim()
    if float(np.min(z)) < hi:                       # crest above z=0 → headroom
        ax.set_ylim(lo, float(np.min(z)) * 1.2)
