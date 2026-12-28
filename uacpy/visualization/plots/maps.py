"""Geographic maps: bathymetry, overview and sea-ice, with relief shading and graticules."""

from __future__ import annotations

import contextlib
import numbers

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as _mcolors
import matplotlib.collections as _mcoll
import matplotlib.patheffects as _patheffects
import matplotlib.ticker as _mticker
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_erosion
from typing import Optional, Sequence, Tuple, Union

from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.geo import EARTH_RADIUS
from uacpy.core.units import km_to_m
from uacpy.visualization.style import (SEA_ICE_MAP_COLORMAP,
                                      SEA_ICE_MAP_LAND_COLOR,
                                      SOURCE_MARKER_STYLE)
from uacpy.visualization.plots._credits import (_credit_attributions,
                                                _credit_held, _draw_credit,
                                                _model_attribution)
from uacpy.visualization.plots._figure import (_colorbar_extend,
                                               _ConstrainedFigure, _plot_warn,
                                               _title_or, typed_plot_error)
from uacpy.visualization.plots._grids import (_cell_edge_extent,
                                              _geographic_axes,
                                              _unwrap_lon_axis)
from uacpy.visualization.plots._inputs import (_checked_decimation,
                                               _refuse_axes_after_carrier,
                                               _refuse_receiver_decimation)
from uacpy.visualization.plots._overlays import _draw_sea_ice
from uacpy.visualization.plots._values import _default_value, _value_label
# plot_overview composes a map panel with the TL field and the environment
# cross-section, so it reaches across to those plotters.
from uacpy.visualization.plots.fields import (plot_field, _at_one_depth,
                                              _draw_contours,
                                              _draw_field, _drawn_levels,
                                              _value_mesh)
from uacpy.visualization.plots.environment import plot_environment


#: Sea-ice map zoom window, in grid pixels (see ``plot_sea_ice_map``).
_ZOOM_MIN_SPAN_PX = 6.0
_ZOOM_SPAN_PAD = 0.7
_ZOOM_MARGIN_PX = 16.0
_ZOOM_WIDTH_RATIO = 1.6

#: The isobaths ``plot_bathymetry_map(contours=True)`` draws: 0-5800 m every
#: 200 m (uacpy guidance).
_DEFAULT_ISOBATHS_M = list(range(0, 6000, 200))

#: How every isobath is drawn: dark navy over the depth colours, under the
#: land fill (zorder 2) so a line never crosses the coast.
_ISOBATH_STYLE = {'colors': '#0c1830', 'linewidths': 0.8, 'alpha': 0.85,
                  'zorder': 1.5}

#: Land on the bathymetry map drawn without a coastline (``basemap=False``).
_PLAIN_MAP_LAND_COLOR = '#d9cdb8'

#: How the sea-ice map's concentration contours are drawn.
_SEA_ICE_CONTOUR_STYLE = {'color': 'black', 'linewidth': 1.0, 'zorder': 3}

BATHYMETRY_CMAP = _mcolors.LinearSegmentedColormap.from_list('uacpy_bathy', [
    '#86c4cf', '#5aa6bd', '#3f86ab', '#2f6c98',
    '#235485', '#193f6e', '#112c54', '#0a1d3d',
])


_LABEL_OFFSET_PT = 6.0


def _endpoint_label_offset(ax, here, other):
    """Offset (points) of a transect end label: inside the axes, beside the
    line.

    Of the four diagonal offsets, those that would carry the label out of the
    axes are dropped first — a transect starting at the window's corner
    otherwise pushed its label over the title — and the survivor closest to
    perpendicular to the line wins, so the label sits beside the line rather
    than on it.
    """
    to_px = ax.figure.dpi / 72.0
    p, q = ax.transData.transform([here, other])
    along = (q - p) / (np.hypot(*(q - p)) or 1.0)

    def label_stays_inside(offset):                # 2.5 offsets ~ the label's extent
        x, y = p + np.asarray(offset) * to_px * 2.5
        return ax.bbox.x0 < x < ax.bbox.x1 and ax.bbox.y0 < y < ax.bbox.y1
    candidates = [(sx * _LABEL_OFFSET_PT, sy * _LABEL_OFFSET_PT)
                  for sx in (1, -1) for sy in (1, -1)]
    kept = [c for c in candidates if label_stays_inside(c)] or candidates
    return min(kept, key=lambda c: abs(np.dot(np.asarray(c) / np.hypot(*c),
                                              along)))


def _draw_land(ax, rings, turns, lon_rng, lat_rng):
    """Fill the land rings that reach the ``lon_rng`` × ``lat_rng`` window, each
    shifted by every longitude ``turn``, as one collection.

    A ring is kept when its bounding box (after the shift) overlaps the window,
    which keeps a ring enclosing the whole window too; every other ring would be
    clipped away by the axes, so drawing it only costs time."""
    kept = []
    for ring in rings:
        x, y = ring[:, 0], ring[:, 1]
        if y.max() < lat_rng[0] or y.min() > lat_rng[1]:
            continue
        for turn in turns:
            if x.max() + turn >= lon_rng[0] and x.min() + turn <= lon_rng[1]:
                kept.append(np.column_stack([x + turn, y]))
    land = _mcoll.PolyCollection(kept, facecolors='#e9e3d4', edgecolors='0.3',
                                 linewidths=0.6, zorder=2)
    ax.add_collection(land, autolim=False)
    return land


@typed_plot_error
def plot_bathymetry_map(
    lats,
    lons=None,
    depth=None,
    ax=None,
    *,
    transect=None,
    basemap: bool = True,
    coastline_resolution: str = '50m',
    graticule: Union[float, str, None] = 'auto',
    graticule_minor: Optional[float] = None,
    cmap=None,
    relief: bool = True,
    relief_exag: float = 15.0,
    contours=None,
    figsize: Tuple[float, float] = (9, 7.5),
    title: Optional[str] = None,
    aspect=None,
    source_point=None,
    show_data_credit=True,
    show_colorbar: bool = True,
    **mpl_kw,
):
    """Plot a bathymetry grid as a geographic map, shaded relief under a lat/lon graticule.

    The BathyGrid of :func:`uacpy.data.fetch_bathy_grid`, or its three arrays.

    Parameters
    ----------
    lats : BathyGrid or array_like
        The grid, or its 1-D latitude axis (deg).
    lons : array_like, optional
        The 1-D longitude axis (deg), with array input. Default is None.
    depth : ndarray, optional
        ``(n_lat, n_lon)`` depths (m, positive down, NaN land), with array
        input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    transect : ((float, float), (float, float)), optional
        An A→B line, ``((lat, lon), (lat, lon))``. Default is None.
    basemap : bool, optional
        Draw the Natural Earth coastline. Default is True.
    coastline_resolution : {'110m', '50m', '10m'}, optional
        Coastline scale. Default is ``'50m'``.
    graticule : float or str, optional
        Labelled graticule spacing (deg); None for none. Default is
        ``'auto'``: fitted to the map.
    graticule_minor : float, optional
        Unlabelled graticule spacing (deg). Default is None: none.
    cmap : str or Colormap, optional
        Depth colormap. Default is None: the package's ``BATHYMETRY_CMAP``.
    relief : bool, optional
        Shade the relief (hillshade). Default is True.
    relief_exag : float, optional
        Vertical exaggeration of the shading. Default is 15.0.
    contours : bool, float or sequence of float, optional
        Isobaths (m); True for every 200 m to 5800 m. Default is None.
    figsize : (float, float), optional
        New figure size (inches). Default is (9, 7.5).
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    aspect : float or str, optional
        Axes aspect. Default is None: ``1/cos(lat)``, equirectangular.
    source_point : (float, float), optional
        ``(lat, lon)`` of the source, marked. Default is None.
    show_data_credit : bool, Environment, Result or sequence, optional
        Footnote credit: True: the grid's ``provenance``; None or False: none;
        or an Environment, Result, or list of DataSource or str. Default is True.
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the depth image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: neither a BathyGrid nor the three arrays, and input
        or a keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    FallbackWarning
        With ``basemap``, no coastline source answers: drawn without land.
    IOWarning
        With ``basemap``, a cached coastline unreadable: the live one is read.
    NumericsWarning
        A contour level outside the map's range: not drawn.

    See Also
    --------
    uacpy.plot.plot_overview : The map beside the TL and the environment.
    uacpy.visualization.land_polygons : The coastline rings.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> lats, lons = np.linspace(43.0, 44.0, 60), np.linspace(7.0, 8.5, 90)
    >>> depth = 1500.0 * np.hypot(lons - 8.5, lats[:, None] - 44.0)
    >>> fig, ax = uacpy.plot.plot_bathymetry_map(lats, lons, depth, basemap=False)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Longitude', 'Latitude')
    >>> plt.show()
    """
    from uacpy.visualization.basemap import land_polygons

    provenance = None
    if hasattr(lats, 'depths'):
        _refuse_axes_after_carrier('plot_bathymetry_map', lats,
                                   [('lons', lons), ('depth', depth)])
    if lons is None and depth is None and hasattr(lats, 'depths'):
        # A BathyGrid: its arrays, and the dataset record its credit names.
        provenance = getattr(lats, 'provenance', None)
        lats, lons, depth = lats.lats, lats.lons, lats.depths
    elif lons is None or depth is None:
        raise ConfigurationError(
            "plot_bathymetry_map: pass the BathyGrid fetch_bathy_grid "
            "returns, or all three arrays (lats, lons, depth).")
    for name, spacing in (('graticule', graticule),
                          ('graticule_minor', graticule_minor)):
        if spacing is None or (name, spacing) == ('graticule', 'auto'):
            continue
        if not (isinstance(spacing, numbers.Real) and 0 <= spacing < np.inf):
            raise ConfigurationError(
                f"plot_bathymetry_map: {name} is a spacing in degrees or "
                f"None{", or 'auto'" * (name == 'graticule')}; got {spacing!r}.")
    lats = np.asarray(lats, dtype=float)
    lons, lon_wrapped = _unwrap_lon_axis(lons)
    dm = np.ma.masked_invalid(depth)
    lon_rng, lat_rng = (lons.min(), lons.max()), (lats.min(), lats.max())
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    cm = plt.get_cmap(BATHYMETRY_CMAP if cmap is None else cmap)
    # Plate carrée: degrees are plotted raw as (x, y) = (lon, lat), no
    # coordinate transform. The latitude foreshortening is applied to the axes
    # instead, via set_aspect below, so tick values stay in real degrees.
    # Over an unwrapped antimeridian window an overlay handed a raw longitude
    # (a transect end at -178) belongs beside the grid it annotates (182), so it
    # is moved to the turn nearest the window's own centre. A window that does
    # not cross leaves every coordinate exactly as it was given.
    if lon_wrapped:
        lon_mid = 0.5 * (lon_rng[0] + lon_rng[1])
        proj = (lambda la, lo: (lon_mid + (float(lo) - lon_mid + 180.0) % 360.0
                                - 180.0, la))
    else:
        proj = (lambda la, lo: (lo, la))

    if basemap:
        rings = land_polygons(resolution=coastline_resolution)
        cm = cm.with_extremes(bad='none')                  # transparent: sea shows through
        ax.set_facecolor('#d7ebf7')                        # sea
        pc = _draw_depth(ax, lons, lats, depth, cm, relief, relief_exag, 1,
                         **mpl_kw)
        # Natural Earth cuts its rings at ±180, so an unwrapped window reaching
        # past the antimeridian is covered by a second copy of the land a turn
        # away — without it the half of the window over the dateline draws as
        # open sea. Both turns are laid down and the axes clip to the window.
        turns = (-360.0, 0.0, 360.0) if lon_wrapped else (0.0,)
        if rings is not None:                              # land OVER the depth: covers
            _draw_land(ax, rings, turns, lon_rng, lat_rng) # coastal grid-cell bleed + crisp border
        ax.set_xlim(*lon_rng)
        ax.set_ylim(*lat_rng)
    else:
        # Land is tan with or without relief: the flat mesh paints a NaN cell
        # in the colormap's ``bad`` colour, the relief image leaves it
        # transparent over the axes face.
        cm = cm.with_extremes(bad=_PLAIN_MAP_LAND_COLOR)
        ax.set_facecolor(_PLAIN_MAP_LAND_COLOR)
        pc = _draw_depth(ax, lons, lats, depth, cm, relief, relief_exag, 1,
                         **mpl_kw)
    _draw_graticule(ax, lon_rng, lat_rng, graticule, graticule_minor, proj)
    # Equirectangular: on the ground 1° of longitude is cos(lat) as long as 1°
    # of latitude, so stretching the y axis by 1/cos(lat) makes the panel
    # distance-isotropic at the mid-latitude of the window — with and without
    # the coastline basemap.
    ax.set_aspect(aspect if aspect is not None
                  else 1.0 / np.cos(np.radians(np.mean(lat_rng))))

    if contours is True and dm.count() > 1:
        # The package's own isobath set: none is a level the caller named,
        # so one out of the map's depth range is simply not drawn.
        cs = ax.contour(lons, lats, dm, levels=_DEFAULT_ISOBATHS_M,
                        **_ISOBATH_STYLE)
        ax.clabel(cs, inline=True, fontsize='small')
    elif contours is not None and contours is not False:
        # Depths the caller named follow the rule of every map plotter: one
        # outside the map's range is reported, a degenerate grid warns.
        _draw_contours(ax, lons, lats, np.ma.filled(dm.astype(float), np.nan),
                       contours, who='plot_bathymetry_map', fmt='%g',
                       linewidth=_ISOBATH_STYLE['linewidths'], unit=' m',
                       color=_ISOBATH_STYLE['colors'],
                       alpha=_ISOBATH_STYLE['alpha'],
                       zorder=_ISOBATH_STYLE['zorder'])

    if transect is not None:
        (a_lat, a_lon), (b_lat, b_lon) = transect
        pa, pb = proj(a_lat, a_lon), proj(b_lat, b_lon)
        # zorder 5/6 keep the transect line + A/B labels above the graticule
        # drawn on top of the map, so 'B' isn't crossed out by gridlines.
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], '-', color='crimson', lw=2.5,
                marker='o', mec='k', zorder=5, label='transect')
        for lbl, here, other in (('A', pa, pb), ('B', pb, pa)):
            dx, dy = _endpoint_label_offset(ax, here, other)
            ax.annotate(lbl, here, color='crimson', fontweight='bold',
                        xytext=(dx, dy), textcoords='offset points',
                        ha='left' if dx > 0 else 'right',
                        va='bottom' if dy > 0 else 'top', zorder=6,
                        path_effects=[_patheffects.withStroke(
                            linewidth=2.5, foreground='white')])
        # 'best' keeps the legend off the transect line and its end markers;
        # 'upper left' sits on the start marker of a transect from that corner.
        ax.legend(loc='best')
    if source_point is not None:
        s_lat, s_lon = source_point
        sp = proj(s_lat, s_lon)
        ax.plot(sp[0], sp[1], zorder=7, **SOURCE_MARKER_STYLE)

    if show_colorbar:
        _map_colorbar(fig, ax, pc, "Water depth (m)")
    ax.set_title(_title_or(title, "Bathymetry"))
    _draw_credit(fig, _credit_attributions(
        [provenance] if show_data_credit is True and provenance is not None
        else show_data_credit), reserve=not own_fig)
    if own_fig:
        # The credit is the figure's supxlabel, which tight_layout lays out
        # with the panels.
        fig.tight_layout()
    return fig, ax


def _beside(lons, centre):
    """``lons``, monotone, moved by whole turns to the one nearest the
    ``centre`` longitude of the map they are drawn on."""
    return lons + 360.0 * np.round((centre - np.mean(lons)) / 360.0)


def _over_the_map(bathymetry, lats, lons, who):
    """``(lats, lons, depths)``, ascending, of a ``BathyGrid`` over the map
    with cells at ``lats`` and ``lons``: one row or column more on each side,
    or the grid's last one held to the edge of the map's outer cells. A grid
    of the whole globe continues past its ends; a warning tells of a grid that
    stops short of a cell."""
    grid_lons = _beside(_unwrap_lon_axis(bathymetry.lons)[0], np.mean(lons))
    columns = np.arange(grid_lons.size)
    step = np.max(np.abs(np.diff(grid_lons)), initial=0.0)
    if np.ptp(grid_lons) + step > 360.0 - 1e-6:
        around = np.concatenate([grid_lons + turn for turn in (-360, 0, 360)])
        grid_lons, first = np.unique(np.round(around, 9), return_index=True)
        columns = first % columns.size
    short, taken, coords = False, [], []
    for grid, index, cells in (
            (np.asarray(bathymetry.lats, dtype=float), None, lats),
            (grid_lons, columns, lons)):
        order = np.argsort(grid)
        grid = grid[order]
        index = order if index is None else index[order]
        low, high = np.min(cells), np.max(cells)
        half = np.max(np.abs(np.diff(cells)), initial=0.0) / 2
        short |= grid[0] > low + 1e-9 or grid[-1] < high - 1e-9
        first = max(np.searchsorted(grid, low - half) - 1, 0)
        last = np.searchsorted(grid, high + half, side='right') + 1
        grid, index = grid[first:last], index[first:last]
        if low - half < grid[0] <= low + 1e-9:
            grid, index = np.r_[low - half, grid], np.r_[index[0], index]
        if high - 1e-9 <= grid[-1] < high + half:
            grid, index = np.r_[grid, high + half], np.r_[index, index[-1]]
        coords.append(grid)
        taken.append(index)
    if short:
        _plot_warn(f"{who}: bathymetry= does not cover the whole map; no land "
                   f"is drawn past it.", NumericsWarning)
    return *coords, np.asarray(bathymetry.depths, dtype=float)[np.ix_(*taken)]


def _water_share(depths):
    """1 on the water cells of a depth grid, 0 on its land (NaN): the coast is
    its 0.5 level, halfway between two cells whatever the depth of the wet
    one."""
    return np.isfinite(depths).astype(float)


def _without_the_land(field, lons, seafloor):
    """The map, its longitudes ``lons`` in one piece, with NaN where
    :func:`_draw_land_from_above` puts land, whose levels then fit no colour
    and carry no contour or label. The cells along the coast stay, so the levels run up to it."""
    grid_lats, grid_lons, depths = seafloor
    water = _water_share(depths)
    if water.min() == 1.0 or min(water.shape) < 2:
        return field
    share = RegularGridInterpolator((grid_lats, grid_lons), water, bounds_error=False,
                                    fill_value=1.0)
    cells = np.meshgrid(field.coords['latitude_deg'], lons, indexing='ij')
    land = binary_erosion(share(tuple(cells)) < 0.5, np.ones((3, 3)),
                          border_value=1)
    return field.replace(data=np.where(land, np.nan, field.data))


def _draw_land_from_above(ax, seafloor):
    """The land and the coastline of ``seafloor`` (:func:`_over_the_map`)."""
    lats, lons, depths = seafloor
    water = _water_share(depths)
    if water.min() == 0.0 and min(water.shape) > 1:
        ax.contourf(lons, lats, water, levels=[-1.0, 0.5],
                    colors=[_PLAIN_MAP_LAND_COLOR], zorder=2.3)
        if water.max() == 1.0:
            ax.contour(lons, lats, water, levels=[0.5], colors='black',
                       linewidths=0.8, zorder=2.4)


@contextlib.contextmanager
def _limits_kept(ax):
    """Draw over ``ax`` without a trace in its limits, now or at the next
    autoscale, which stays as it was."""
    on = ax.get_autoscalex_on(), ax.get_autoscaley_on()
    ax.get_xlim(), ax.get_ylim()                 # a pending autoscale, done
    seen = ax.dataLim.frozen()
    ax.autoscale(False)
    try:
        yield
    finally:
        ax.dataLim.set(seen)
        ax.set_autoscalex_on(on[0])
        ax.set_autoscaley_on(on[1])


@typed_plot_error
def plot_exposure_map(
    field,
    ax=None,
    *,
    track=None,
    bathymetry=None,
    depth: Optional[float] = None,
    contours: Optional[Sequence[float]] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_colorbar: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (9, 6),
    **mpl_kw,
):
    """Draw the cumulative exposure of a moving source on a latitude-longitude map.

    The map :meth:`~uacpy.Field.accumulate_shots` or
    :meth:`~uacpy.Field.accumulate_passage` returns, and what its ``plot``
    calls.

    Parameters
    ----------
    field : Field
        ``kind='sound_exposure'`` on ``('latitude_deg', 'longitude_deg')``, a
        ``'depth'`` axis first or not.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    track : array_like, optional
        ``(lat, lon)`` points the source goes through, drawn as a line.
        Default is None.
    bathymetry : BathyGrid, optional
        Draws the land, over the levels there, and the coastline. Default is
        None.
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
        New figure size (inches). Default is (9, 6).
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
        Without a code: not a sound exposure on a latitude-longitude map,
        several depths without ``depth``, a ``track`` that is not
        ``(lat, lon)`` rows, a ``bathymetry`` that is not a BathyGrid,
        a bool or non-finite ``contours``, and input or a keyword matplotlib
        cannot take, leaving no figure.

    Warns
    -----
    NumericsWarning
        A contour outside the map's range, not drawn; a ``bathymetry`` that
        does not cover the map.

    See Also
    --------
    uacpy.exposure_fans : The runs the map is summed from.
    uacpy.data.fetch_bathy_grid : The grid ``bathymetry`` takes.
    uacpy.plot.plot_track_exposure : Exposure around a straight track.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> lats, lons = np.linspace(56.88, 56.95, 40), np.linspace(-6.39, -6.19, 60)
    >>> away = np.hypot(lats[:, None] - 56.91, 0.55 * (lons + 6.29))
    >>> plan = uacpy.Field(
    ...     data=160.0 - 300.0 * away, kind='sound_exposure', unit='dB',
    ...     coords={'latitude_deg': lats, 'longitude_deg': lons})
    >>> grid = uacpy.data.BathyGrid(
    ...     lats=lats, lons=lons,
    ...     depths=np.where(lons > -6.22, np.nan, 80.0 - 600.0 * away))
    >>> fig, ax = uacpy.plot.plot_exposure_map(
    ...     plan, track=[(56.92, -6.34), (56.90, -6.25)], bathymetry=grid)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Longitude', 'Latitude')
    >>> plt.show()
    """
    who = 'plot_exposure_map'
    axes = ['latitude_deg', 'longitude_deg']
    if (getattr(field, 'kind', None) != 'sound_exposure'
            or [name for name in field.coords if name != 'depth'] != axes):
        got = (f"kind={field.kind!r} on axes {list(field.coords)}"
               if hasattr(field, 'kind') and hasattr(field, 'coords')
               else type(field).__name__)
        raise ConfigurationError(
            f"{who}: needs the sound exposure on a latitude-longitude map "
            f"that accumulate_shots and accumulate_passage return; got {got}.")
    field = _at_one_depth(field, depth, who)
    lats = np.asarray(field.coords['latitude_deg'], dtype=float)
    lons = _unwrap_lon_axis(field.coords['longitude_deg'])[0]
    if track is not None:
        track = np.asarray(track, dtype=float)
        if track.ndim != 2 or track.shape[1] != 2 or not len(track):
            raise ConfigurationError(
                f"{who}: track= takes (lat, lon) rows, shape (n, 2); got "
                f"shape {track.shape}.")
        if not np.isfinite(track).all():
            raise ConfigurationError(
                f"{who}: track= holds a point that is not finite.")
    if bathymetry is not None:
        if not all(hasattr(bathymetry, name)
                   for name in ('lats', 'lons', 'depths', 'provenance')):
            raise ConfigurationError(
                f"{who}: bathymetry= takes the BathyGrid fetch_bathy_grid "
                f"returns; got {type(bathymetry).__name__}.")
        seafloor = _over_the_map(bathymetry, lats, lons, who)
        field = _without_the_land(field, lons, seafloor)

    fig, ax = _draw_field(
        field, ax, who=who, contours=contours, cmap=cmap, vmin=vmin, vmax=vmax,
        show_colorbar=show_colorbar, title=title, figsize=figsize, **mpl_kw)
    with _limits_kept(ax):
        if bathymetry is not None:
            _draw_land_from_above(ax, seafloor)
        if track is not None:
            ax.plot(_beside(np.unwrap(track[:, 1], period=360.0),
                            np.mean(lons)), track[:, 0],
                    color='black', linewidth=1.2, zorder=3,
                    marker='o' if len(track) == 1 else None)
    if bathymetry is not None and bathymetry.provenance is not None:
        _draw_credit(fig, _credit_attributions([bathymetry.provenance]))
    return fig, ax


@typed_plot_error
def plot_overview(
    env,
    map_data,
    *,
    map_fn=None,
    transect=None,
    tl=None,
    source=None,
    receiver=None,
    receiver_depth_decimation: Optional[int] = None,
    receiver_range_decimation: Optional[int] = None,
    figsize: Optional[Tuple[float, float]] = None,
    map_title: str = "Map",
    tl_title: str = "Transmission loss",
    env_title: str = "Environment",
    title: Optional[str] = None,
    show_data_credit=True,
    sea_ice=None,
    map_kwargs: Optional[dict] = None,
    tl_kwargs: Optional[dict] = None,
    fig=None,
):
    """Draw a fetched environment in one figure: a map, the transmission loss and the environment.

    Parameters
    ----------
    env : Environment
        The environment of the bottom-right panel.
    map_data : BathyGrid or SeaIceGrid
        The map's data, handed to ``map_fn``.
    map_fn : callable, optional
        The map plotter, a ``(data, ax=, transect=, source_point=, title=,
        **map_kwargs)`` call. Default is None:
        :func:`~uacpy.plot.plot_bathymetry_map`.
    transect : ((float, float), (float, float)), optional
        The A→B line ``((lat, lon), (lat, lon))`` drawn on the map. Default is
        None.
    tl : Field, optional
        The transmission loss; None leaves its panel blank. Default is None.
    source : Source, optional
        Marked on the environment and TL panels. Default is None.
    receiver : Receiver, optional
        Marked on the environment panel. Default is None.
    receiver_depth_decimation : int, optional
        Mark every n-th receiver depth. Default is None: thinned to fit.
    receiver_range_decimation : int, optional
        Mark every n-th receiver range. Default is None: thinned to fit.
    figsize : (float, float), optional
        Size (inches) of a new figure. Default is None: (15.5, 5.2).
    map_title : str, optional
        Title of the map panel. Default is ``'Map'``.
    tl_title : str, optional
        Title of the TL panel. Default is ``'Transmission loss'``.
    env_title : str, optional
        Title of the environment panel. Default is ``'Environment'``.
    title : str, optional
        Figure title. Default is None: none.
    show_data_credit : bool, Environment, Result or sequence, optional
        Footnote credit: True: ``env.data_sources`` and the map's provenance;
        None or False: none. Default is True.
    sea_ice : float or AlongTrack, optional
        Ice on the environment and TL panels, a concentration 0 to 1 or a
        fetched transect. Default is None.
    map_kwargs : dict, optional
        Keywords of the map plotter. Default is None.
    tl_kwargs : dict, optional
        Keywords of :func:`~uacpy.plot.plot_field` for the TL panel. Default
        is None.
    fig : matplotlib.figure.Figure or SubFigure, optional
        Figure the panels are drawn into. Default is None: a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure drawn in.
    axes : numpy.ndarray of matplotlib.axes.Axes
        The ``(ax_map, ax_tl, ax_env)`` panels.

    Raises
    ------
    ConfigurationError
        ``plot.keyword_unused`` (a decimation without ``receiver``),
        ``count.not_whole`` (a decimation below 1 or not whole); without a
        code: ``map_data`` a tuple, list or array, a map plotter handed the
        wrong record, ``figsize`` beside ``fig``, and the refusals of the
        panels' plotters, and input or a keyword matplotlib cannot take,
        leaving no figure.

    Warns
    -----
    FallbackWarning
        With ``basemap``, no coastline source answers: drawn without land.
    IOWarning
        With ``basemap``, a cached coastline unreadable: the live one is read.

    See Also
    --------
    uacpy.plot.plot_bathymetry_map : The default map.
    uacpy.plot.plot_sea_ice_map : A sea-ice map, as ``map_fn``.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.data import BathyGrid
    >>> lats, lons = np.linspace(43.0, 44.0, 60), np.linspace(7.0, 8.5, 90)
    >>> depth = 1500.0 * np.hypot(lons - 8.5, lats[:, None] - 44.0)
    >>> env = uacpy.Environment(bathymetry=[(0.0, 100.0), (10000.0, 200.0)],
    ...                         ssp=[(0.0, 1520.0), (200.0, 1495.0)], bottom='sand')
    >>> fig, axes = uacpy.plot.plot_overview(
    ...     env, BathyGrid(lats=lats, lons=lons, depths=depth),
    ...     map_kwargs={'basemap': False})
    >>> axes.shape, axes[0].get_title()
    ((3,), 'Map')
    >>> plt.show()
    """
    depth_every = _checked_decimation('plot_overview',
                                      'receiver_depth_decimation',
                                      receiver_depth_decimation)
    range_every = _checked_decimation('plot_overview',
                                      'receiver_range_decimation',
                                      receiver_range_decimation)
    if receiver is None:
        _refuse_receiver_decimation(
            'plot_overview', "no receiver= was given",
            receiver_depth_decimation=depth_every,
            receiver_range_decimation=range_every)
    owns_fig = fig is None
    if owns_fig:
        # Laid out by the constrained engine, as every multi-panel plotter's
        # own figure is (_grid_figure): the panels' titles, labels and inset
        # colorbars take their room.
        fig = plt.figure(figsize=(15.5, 5.2) if figsize is None else figsize,
                         layout='constrained', FigureClass=_ConstrainedFigure)
        spacing = {}
    elif figsize is not None:
        raise ConfigurationError(
            "plot_overview: figsize= sizes a new figure, and fig= hands in one "
            "that already has its size — give one of them.")
    else:
        # The caller's figure is laid out as the caller set it up; these
        # gaps leave the right-hand titles and labels room without an engine.
        spacing = dict(hspace=0.55, wspace=0.1)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], **spacing)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_tl = fig.add_subplot(gs[0, 1])
    ax_env = fig.add_subplot(gs[1, 1])

    # The panels are drawn by the single-panel plotters; the figure is
    # credited once below, by this composite's own show_data_credit.
    with _credit_held(fig):
        # Left panel: any map drawer with a (transect, source_point, title,
        # ax) interface — e.g. plot_bathymetry_map (default) or
        # plot_sea_ice_map. The geographic source sits at the transect start.
        geo_source = transect[0] if transect is not None else None
        (map_fn or plot_bathymetry_map)(
            *_map_positional_args(map_data, map_fn), ax=ax_map,
            transect=transect, source_point=geo_source,
            title=map_title, **(map_kwargs or {}))

        if tl is not None:
            # Suppress plot_field's width-stealing fig.colorbar(fraction=) and draw
            # the TL colorbar as an inset instead, mirroring the env panel's inset
            # cp bars. A stealing colorbar shrinks only ax_tl, leaving the two
            # right-column panels unequal; an inset bar steals no axes width, so
            # both panels keep the full gridspec cell and line up.
            tl_kw = dict(tl_kwargs or {})
            # The TL bar is this composite's inset, so tl_kwargs' show_colorbar
            # decides that inset rather than reaching plot_field.
            show_tl_colorbar = tl_kw.pop('show_colorbar', None)
            # Only the source is marked here: the TL heatmap's cells ARE the
            # receiver grid, so receiver dots would repeat the field's own
            # sampling over it. The environment panel below carries them.
            plot_field(tl, ax=ax_tl, env=env, source=source,
                       title=tl_title, show_colorbar=False, **tl_kw)
            tl_mappable = _value_mesh(ax_tl)
            if tl_mappable is not None and show_tl_colorbar is not False:
                tl_cax = ax_tl.inset_axes((1.04, 0.0, 0.03, 1.0))
                # The bar annotates whatever view tl_kwargs asked plot_field
                # for, so it is labelled from the field and that view — a
                # hardcoded 'TL (dB)' would caption linear |p| as a loss in dB.
                tl_value = tl_kw.get('value') or _default_value(tl)
                fig.colorbar(
                    tl_mappable, cax=tl_cax, label=_value_label(tl, tl_value),
                    extend=_colorbar_extend(
                        _drawn_levels(tl, tl_value, who='plot_overview'),
                        tl_mappable.get_clim()))
            if sea_ice is not None:
                _draw_sea_ice(ax_tl, sea_ice)
        else:
            ax_tl.text(0.5, 0.5, "no TL result", ha='center', va='center',
                       transform=ax_tl.transAxes)
            ax_tl.set_xticks([])
            ax_tl.set_yticks([])

        # The environment panel paints out to the furthest range it knows; a
        # range-independent environment without ``receiver=`` knows none, so it
        # is handed the TL panel's right limit — the far edge of its last painted
        # cell — the x limit it is synced to below.
        plot_environment(env, ax=ax_env, source=source, receiver=receiver,
                        receiver_depth_decimation=receiver_depth_decimation,
                        receiver_range_decimation=receiver_range_decimation,
                        show_bottom_colorbar=True, sea_ice=sea_ice,
                        x_max=(km_to_m(max(ax_tl.get_xlim()))
                               if tl is not None and 'range' in tl.coords
                               else None))
        ax_env.set_title(env_title)

    # Both right-column panels keep their full gridspec cell — neither
    # colorbar steals axes width (the TL bar is the inset above; the env cp
    # bars are inset by plot_environment) — so they share x0/width by
    # construction. Sync the x-limits so the equal-width panels line up
    # range-for-range.
    if tl is not None:
        ax_env.set_xlim(ax_tl.get_xlim())

    credit = _credit_attributions(show_data_credit, carrier=env)
    map_provenance = getattr(map_data, 'provenance', None)
    if show_data_credit is True and map_provenance is not None:
        credit += _credit_attributions([map_provenance])
    _draw_credit(fig, credit, model=_model_attribution(tl), center_ax=ax_map)

    if title:
        fig.suptitle(title, fontsize='large', fontweight='bold')
    return fig, np.array([ax_map, ax_tl, ax_env], dtype=object)


def _map_positional_args(map_data, map_fn) -> tuple:
    """The positional arguments ``plot_overview`` hands its map plotter: the
    default bathymetry map draws a BathyGrid's ``(lats, lons, depths)``; a
    ``map_fn`` takes ``map_data`` as its one argument."""
    from uacpy.data import BathyGrid
    if isinstance(map_data, (tuple, list)):
        raise ConfigurationError(
            f"plot_overview: map_data is a {type(map_data).__name__}; the map "
            f"takes a record, not loose arrays.",
            remediation="Pass the BathyGrid fetch_bathy_grid returns, or "
                        "build BathyGrid(lats=, lons=, depths=) from your "
                        "arrays; pass the SeaIceGrid fetch_sea_ice_grid "
                        "returns with map_fn=plot_sea_ice_map.")
    if map_fn is not None:
        return (map_data,)
    if not isinstance(map_data, BathyGrid):
        raise ConfigurationError(
            f"plot_overview: the bathymetry map draws a BathyGrid; map_data "
            f"is a {type(map_data).__name__}.",
            remediation="Pass the BathyGrid fetch_bathy_grid returns, or "
                        "build BathyGrid(lats=, lons=, depths=) from your "
                        "arrays.")
    return (map_data.lats, map_data.lons, map_data.depths)


@typed_plot_error
def plot_sea_ice_map(grid, ax=None, *, transect=None,
                     source_point=None, cmap=None, graticule: float = 5.0,
                     zoom: bool = True,
                     concentration_label='Sea-ice concentration (fraction)',
                     contours: Optional[Sequence[float]] = None,
                     title=None,
                     figsize: Tuple[float, float] = (6.5, 6.5),
                     show_data_credit=True, show_colorbar: bool = True,
                     **mpl_kw):
    """Plot a sea-ice concentration grid (0 to 1, NaN land) as a polar map.

    The SeaIceGrid of :func:`uacpy.data.fetch_sea_ice_grid`.

    Parameters
    ----------
    grid : SeaIceGrid
        The concentration grid; an array on an NSIDC grid goes into
        ``SeaIceGrid(concentration=..., hemi=..., month=...)`` first.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    transect : ((float, float), (float, float)), optional
        An A→B line, ``((lat, lon), (lat, lon))``. Default is None.
    source_point : (float, float), optional
        ``(lat, lon)`` of the source, marked. Default is None.
    cmap : str, optional
        Colormap. Default is None: ``'Blues_r'``.
    graticule : float, optional
        Graticule spacing (deg). Default is 5.0.
    zoom : bool, optional
        Frame a regional window around the transect or source, not the
        hemisphere. Default is True.
    concentration_label : str, optional
        Colorbar label. Default is ``'Sea-ice concentration (fraction)'``.
    contours : sequence of float, optional
        Concentrations (0 to 1) drawn labelled. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (6.5, 6.5).
    show_data_credit : bool, Environment, Result or sequence, optional
        Footnote credit: True: the grid's ``provenance``; None or False: none;
        or an Environment, Result, or list of DataSource or str. Default is True.
    show_colorbar : bool, optional
        Draw the concentration colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the concentration image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a SeaIceGrid, the NSIDC grid coordinates missing
        from the offline cache, and input or a keyword matplotlib cannot
        take, leaving no figure.

    Warns
    -----
    NumericsWarning
        A contour level outside the map's range: not drawn.

    See Also
    --------
    uacpy.plot.plot_bathymetry_map : The depth map.
    uacpy.data.fetch_sea_ice_grid : The grid drawn.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> try:
    ...     uacpy.plot.plot_sea_ice_map(np.zeros((2, 2)))
    ... except uacpy.ConfigurationError as exc:
    ...     print(type(exc).__name__)
    ConfigurationError
    """
    from uacpy.data.seaice_local import SeaIceGrid, sea_ice_pixel
    if not isinstance(grid, SeaIceGrid):
        raise ConfigurationError(
            f"plot_sea_ice_map: the sea-ice map draws a SeaIceGrid, whose "
            f"hemisphere places the graticule, transect and zoom; got a "
            f"{type(grid).__name__}.",
            remediation="Pass the SeaIceGrid fetch_sea_ice_grid(month, hemi=...) "
                        "returns, or build SeaIceGrid(concentration=..., "
                        "hemi=..., month=...) from your array.")
    hemi = grid.hemi
    concentration = np.asarray(grid.concentration, dtype=float)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    cm = plt.get_cmap(SEA_ICE_MAP_COLORMAP if cmap is None else cmap
                      ).with_extremes(bad=SEA_ICE_MAP_LAND_COLOR)   # land / no-data
    im = ax.imshow(np.ma.masked_invalid(concentration),
                   **{'cmap': cm, 'vmin': 0.0, 'vmax': 1.0, 'origin': 'upper',
                      **mpl_kw})
    # On the image's own pixel coordinates (column, row), which the
    # graticule, the transect and the zoom also use.
    _draw_contours(ax, np.arange(concentration.shape[1]),
                   np.arange(concentration.shape[0]), concentration, contours,
                   who='plot_sea_ice_map', fmt='%g', **_SEA_ICE_CONTOUR_STYLE)

    if graticule:                                  # labelled lat/lon graticule
        sgn = 1 if hemi == 'N' else -1
        suffix = 'N' if hemi == 'N' else 'S'

        def _line(pts):
            pts = [p for p in pts if p is not None]
            if len(pts) > 1:
                ax.plot([c for _, c in pts], [r for r, _ in pts], color='0.4',
                        lw=0.6, alpha=0.45, zorder=2)
        # Builds the graticule grids as plain floats rather than the numpy
        # scalars ``arange`` yields, because they are fed to
        # ``sea_ice_pixel``, whose ``Coordinate`` is a ``tuple[float, float]``.
        # ``np.float64`` subclasses ``float``, so this is for the annotation
        # a checker reads rather than for what the values do.
        lon_s = [float(lon) for lon in np.arange(-180.0, 181.0, 2.0)]
        for lat_c in [float(lat)                               # parallels
                      for lat in np.arange(50.0, 90.0, graticule) * sgn]:
            _line([sea_ice_pixel((lat_c, lo), hemi=hemi) for lo in lon_s])
            p0 = sea_ice_pixel((lat_c, 0.0), hemi=hemi)
            if p0:
                ax.annotate(f"{abs(int(lat_c))}°{suffix}", (p0[1], p0[0]),
                            color='0.25', fontsize='x-small', ha='center', va='center',
                            zorder=2, bbox=dict(boxstyle='round,pad=0.1',
                                                fc='white', ec='none', alpha=0.6))
        lat_s = [float(lat) for lat in np.arange(50.0, 89.0, 1.0) * sgn]
        for lon_c in [float(lon)
                      for lon in np.arange(-180.0, 180.0, 30.0)]:  # meridians
            _line([sea_ice_pixel((la, lon_c), hemi=hemi) for la in lat_s])

    pa = pb = ps = None
    if transect is not None:
        (a_lat, a_lon), (b_lat, b_lon) = transect
        pa = sea_ice_pixel((a_lat, a_lon), hemi=hemi)
        pb = sea_ice_pixel((b_lat, b_lon), hemi=hemi)
        if pa and pb:
            # zorder 5/6 keep the transect + A/B labels above the graticule.
            ax.plot([pa[1], pb[1]], [pa[0], pb[0]], '-', color='crimson', lw=2.5,
                    marker='o', mec='k', zorder=5, label='transect')
    if source_point is not None:
        ps = sea_ice_pixel(source_point, hemi=hemi)
        if ps:
            ax.plot(ps[1], ps[0], zorder=7, **SOURCE_MARKER_STYLE)

    # Frame a regional window around the transect/source (square pixels kept, the
    # window widened to the panel) so the map fills the axis like the depth map,
    # rather than showing the whole hemisphere with the region a speck. In grid
    # pixels (25 km on the NSIDC grid): the half-height is _ZOOM_SPAN_PAD times
    # the focus span (never under _ZOOM_MIN_SPAN_PX) — the span plus a fifth
    # of it on each side — plus a fixed _ZOOM_MARGIN_PX (400 km) of context,
    # and the half-width is _ZOOM_WIDTH_RATIO times the half-height.
    focus = [p for p in (pa, pb, ps) if p]
    if zoom and focus:
        rr = [p[0] for p in focus]
        cc = [p[1] for p in focus]
        cy, cx = 0.5 * (min(rr) + max(rr)), 0.5 * (min(cc) + max(cc))
        half = (max(max(rr) - min(rr), max(cc) - min(cc), _ZOOM_MIN_SPAN_PX)
                * _ZOOM_SPAN_PAD + _ZOOM_MARGIN_PX)
        ny, nx = concentration.shape
        ax.set_xlim(max(cx - _ZOOM_WIDTH_RATIO * half, -0.5),
                    min(cx + _ZOOM_WIDTH_RATIO * half, nx - 0.5))
        ax.set_ylim(min(cy + half, ny - 0.5), max(cy - half, -0.5))  # origin='upper'

    if pa and pb:
        # After the zoom, so the label offsets are measured on the final
        # window: the same inside-the-axes, beside-the-line placement
        # plot_bathymetry_map gives its A/B labels.
        for lbl, here, other in (('A', pa, pb), ('B', pb, pa)):
            dx, dy = _endpoint_label_offset(ax, (here[1], here[0]),
                                            (other[1], other[0]))
            ax.annotate(lbl, (here[1], here[0]), color='crimson',
                        fontweight='bold', xytext=(dx, dy),
                        textcoords='offset points',
                        ha='left' if dx > 0 else 'right',
                        va='bottom' if dy > 0 else 'top', zorder=6,
                        path_effects=[_patheffects.withStroke(
                            linewidth=2.5, foreground='white')])
        # 'best' keeps the legend off the transect line and its end markers,
        # as on the bathymetry map; a fixed corner sits on a transect that
        # starts in it.
        ax.legend(loc='best')
    if show_colorbar:
        _map_colorbar(fig, ax, im, concentration_label)
    ax.set_title(_title_or(title, "Sea-ice concentration"))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():                   # match the depth-map frame
        spine.set_edgecolor('0.2')
        spine.set_linewidth(1.0)
    _draw_credit(fig, _credit_attributions(
        [grid.provenance]
        if show_data_credit is True and grid.provenance is not None
        else show_data_credit), reserve=not own_fig)
    if own_fig:
        # The credit is the figure's supxlabel, which tight_layout lays out
        # with the panels.
        fig.tight_layout()
    return fig, ax


def _map_colorbar(fig, ax, mappable, label):
    """A colorbar the height of the map on ``ax``.

    A map keeps its aspect (the sea-ice image's square pixels, the depth
    map's 1/cos(latitude)), so its drawn box is shorter than its slot
    whenever the map is wider than the slot, and a bar sized from the slot
    overhangs it (720 px of bar beside a 295 px map). The bar takes its
    width from the slot, as every other colorbar on this surface does, so a
    composite (plot_overview) keeps its spacing; it is shrunk to the height
    the map will draw at. ``fraction`` and ``pad`` are matplotlib's own
    defaults."""
    slot = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    fraction, pad = 0.15, 0.05
    aspect = ax.get_aspect()
    drawn_h = slot.height
    if not isinstance(aspect, str):
        drawn_h = min(slot.height, slot.width * (1.0 - fraction - pad)
                      * aspect * abs(y1 - y0) / abs(x1 - x0))
    return fig.colorbar(mappable, ax=ax, label=label, fraction=fraction,
                        pad=pad, shrink=drawn_h / slot.height)


def _draw_depth(ax, lons, lats, depth, cmap, relief, exag, zorder,
                **mpl_kw):
    """Draw the depth field as shaded relief (``relief``) or flat ``pcolormesh``,
    ``mpl_kw`` passed to the artist drawn.

    Shaded relief reveals real seafloor texture (slopes, canyons, seamounts) and
    avoids the smooth-"dome" look of a flat sequential colormap on bowl-shaped
    bathymetry. Returns a mappable for the colorbar. Land (NaN) is transparent.
    """
    dm = np.ma.masked_invalid(depth)
    finite = np.asarray(depth, dtype=float)[np.isfinite(depth)]
    # Hillshading takes ``np.gradient`` of the grid (matplotlib
    # ``LightSource.hillshade``), which needs at least two samples along each
    # axis and something to differentiate. Fall back to the flat mesh for a
    # grid too small or too flat to shade, rather than shading a degenerate one.
    if (not relief or finite.size < 4 or min(np.shape(depth)) < 3
            or np.ptp(finite) < 1e-9):
        return ax.pcolormesh(lons, lats, dm, **{'cmap': cmap,
                                                'shading': 'auto',
                                                'zorder': zorder, **mpl_kw})

    base = plt.get_cmap(cmap)
    norm = _mcolors.Normalize(float(finite.min()), float(finite.max()))
    # Cell size in metres, which the hillshade needs to turn ``vert_exag`` into
    # a real slope: n samples span n-1 intervals. One degree of arc on the
    # sphere the package's geodesy uses (``EARTH_RADIUS``); longitude degrees
    # shrink by cos(lat).
    metres_per_degree = np.radians(1.0) * EARTH_RADIUS
    dy = (lats.max() - lats.min()) / (lats.size - 1) * metres_per_degree
    dx = ((lons.max() - lons.min()) / (lons.size - 1) * metres_per_degree
          * np.cos(np.radians(float(lats.mean()))))
    # Land holes take the shallowest depth, so they are the high ground of the
    # relief and the coastline does not shade as a chasm. Their colour is
    # irrelevant — they end up transparent.
    filled = np.where(np.isnan(depth), norm.vmin, depth)
    nan_mask = np.isnan(depth)
    # imshow's extent below is anchored to (min-lat, min-lon) with
    # origin='lower', so the array must run south→north / west→east. Flip
    # any descending input axis to that canonical order — otherwise a
    # descending lat_range/lon_range renders the relief mirrored relative to
    # the flat pcolormesh path (which follows the real coordinate order).
    if lats.size > 1 and lats[-1] < lats[0]:
        filled = filled[::-1, :]
        nan_mask = nan_mask[::-1, :]
    if lons.size > 1 and lons[-1] < lons[0]:
        filled = filled[:, ::-1]
        nan_mask = nan_mask[:, ::-1]
    # Colour by depth, but light the *relief*: the surface handed to the shader
    # is seafloor height (-depth), or a seamount reads as a pit. And
    # ``LightSource.hillshade`` negates dy ("dy is implicitly negative",
    # matplotlib ``colors.py``) because it assumes row 0 is the top of the
    # image, while ``filled`` runs south→north under origin='lower' — so -dy
    # cancels that and azdeg means what it says. Measured on a Gaussian
    # seamount, azdeg=315 lights the flank bearing 315 deg.
    rgb = base(norm(filled))
    shaded = _mcolors.LightSource(azdeg=315, altdeg=45).shade_rgb(
        rgb, -filled, blend_mode='soft', vert_exag=exag, dx=dx, dy=-dy)
    rgb[..., :3] = shaded[..., :3]
    rgb[nan_mask, 3] = 0.0                              # land → transparent
    # Pad to the cell EDGES: imshow stretches the array onto the outer edges of
    # extent, so passing the first/last centres contracts the relief by
    # (N-1)/N about the grid centre and it stops registering with the
    # graticule, the contours, the coastline and the markers — all of which use
    # the true coordinates, as does the flat pcolormesh branch above.
    ax.imshow(rgb, **{'extent': _cell_edge_extent(lons, lats),
                      'origin': 'lower', 'zorder': zorder,
                      'interpolation': 'nearest', 'aspect': 'auto',
                      **mpl_kw})
    return plt.cm.ScalarMappable(norm=norm, cmap=base)


def _draw_graticule(ax, lon_range, lat_range, major, minor, proj):
    """The labelled lat/lon graticule of the depth map: ``major`` the spacing
    of the labelled lines, ``'auto'`` for that of every other map
    (:func:`_geographic_axes`), and ``minor`` that of fine unlabelled ones.
    ``None`` or 0 on either drops its lines, and ``major``'s labels with
    them."""
    def seq(rng, step):
        return np.arange(np.ceil(rng[0] / step) * step, rng[1] + 1e-6, step)

    def at(step):                 # fixed locators, which move no axes limit
        return (_mticker.FixedLocator([proj(0.0, lon)[0]
                                       for lon in seq(lon_range, step)]),
                _mticker.FixedLocator([proj(lat, 0.0)[1]
                                       for lat in seq(lat_range, step)]))

    if major:
        if major != 'auto':
            for axis, locator in zip((ax.xaxis, ax.yaxis), at(major)):
                axis.set_major_locator(locator)
        _geographic_axes(ax)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_axisbelow(False)                         # the minor lines
    if minor:
        for axis, locator in zip((ax.xaxis, ax.yaxis), at(minor)):
            axis.set_minor_locator(locator)
        ax.grid(which='minor', color='1.0', lw=0.3, alpha=0.25)
