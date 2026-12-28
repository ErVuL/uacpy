"""Cell geometry of a heatmap: cell edges and image extents, uniform axes,
the (depth, range) image."""

from __future__ import annotations

from typing import Tuple

import matplotlib.ticker as _mticker
import numpy as np

from uacpy.core.units import m_to_km
from uacpy.visualization.plots._figure import invert_yaxis_once


def _cell_edges(coord, half):
    """Cell edges for a centre-sampled coordinate axis.

    Interior edges are the sample midpoints, the outer two mirror the first and
    last interval. A length-1 axis has no interval to mirror, so it gets a band
    of ``±half`` around its single sample."""
    c = np.asarray(coord, dtype=float)
    if c.size == 1:
        return np.array([c[0] - half, c[0] + half])
    mid = 0.5 * (c[:-1] + c[1:])
    return np.concatenate(([2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]))


#: Half-width, in decades, of the cell a single frequency is drawn over on a
#: log axis: its decidecade band, ``f·10^(±1/20)`` (IEC 61260-1:2014 base-10
#: band edges, as :func:`uacpy.acoustic_signal.decidecade_bands`).
_SINGLE_LOG_CELL_HALF_DECADES = 0.05


def _log_cell_edges(coord):
    """Cell edges for a positive, centre-sampled axis drawn on a log scale:
    :func:`_cell_edges` of ``log10(coord)``, so the interior edges are the
    geometric midpoints ``√(c_i·c_{i+1})`` and each cell is centred on its
    sample on the log axis. Linear midpoints put the first edge of a wide
    ladder at or below zero (1, 10, 50 kHz: -3.5 kHz), where a log axis
    cannot place it."""
    c = np.asarray(coord, dtype=float)
    return 10.0 ** _cell_edges(np.log10(c), _SINGLE_LOG_CELL_HALF_DECADES)


def _cell_edge_extent(x: np.ndarray, y: np.ndarray):
    """Edge-aligned ``imshow`` extent for centre-sampled ``x``/``y`` axes.

    ``imshow`` stretches the array onto the OUTER edges of ``extent``, so
    passing the first and last *centres* contracts the field by ``(N-1)/N``
    about its middle — zero error at the centre, half a rendered pixel at the
    edges, which is where every overlay (graticule, contours, markers) then
    disagrees with the data. Pad by half a cell on each side instead.

    Returns ``(left, right, bottom, top)`` for ``origin='lower'``, always
    ASCENDING: the axes are canonicalised via min/max, so the caller must
    flip its data rows/columns to ascending order to match — exactly what
    ``maps.py`` does before calling (its ``[::-1]`` flips). Handing a
    descending axis here WITHOUT flipping the data mirrors the image.
    Assumes a uniform grid, which is ``imshow``'s own assumption anyway.
    """
    # The cell edges every heatmap is drawn on (:func:`_cell_edges`), a
    # half-unit band around a single sample.
    x_edges = _cell_edges(x, 0.5)
    y_edges = _cell_edges(y, 0.5)
    return (x_edges.min(), x_edges.max(), y_edges.min(), y_edges.max())


#: Largest spread of an axis' sample spacing, as a fraction of its span, at
#: which ``imshow``'s evenly stretched rows still sit on the samples.
_UNIFORM_GRID_TOLERANCE = 1e-6


def _is_uniform_axis(coord) -> bool:
    """Whether ``coord`` is evenly spaced, the one grid ``imshow`` can draw.

    ``imshow`` stretches the rows evenly between the extent's two ends, so on
    a receiver grid dense near the surface a row lands where the next-coarser
    spacing would put it: a stripe at 60 m drawn at 73–83 m. The spread of the
    spacing is measured against the axis' own span."""
    c = np.asarray(coord, dtype=float)
    if c.size < 3:
        return True
    step = np.diff(c)
    return float(np.ptp(step)) <= _UNIFORM_GRID_TOLERANCE * abs(c[-1] - c[0])


def _depth_range_heatmap(ax, ranges, depths, data, **kw):
    """Draw a ``(depth, range)`` panel at its true coordinates.

    ``imshow`` on an evenly spaced grid, where it is exact and one
    ``set_array`` per animation frame is cheap; ``pcolormesh`` with
    ``shading='nearest'`` on any other grid, which centres each cell on its
    own sample (:func:`_is_uniform_axis` says why ``imshow`` cannot). Range is
    drawn in km, depth increasing downward. ``aspect`` applies to either."""
    aspect = kw.pop('aspect', None)
    if _is_uniform_axis(ranges) and _is_uniform_axis(depths):
        if aspect is not None:
            kw['aspect'] = aspect
        return ax.imshow(data, extent=_imshow_extent(ranges, depths),
                         origin='upper', **kw)
    im = ax.pcolormesh(m_to_km(np.asarray(ranges, dtype=float)),
                       np.asarray(depths, dtype=float), data,
                       shading='nearest', **kw)
    invert_yaxis_once(ax)
    if aspect is not None:
        ax.set_aspect(aspect)
    return im


def _unwrap_lon_axis(lons):
    """``(lons, wrapped)`` — a longitude axis made monotone over the antimeridian.

    :func:`uacpy.data.fetch_bathy_grid` returns an axis that runs eastward but
    is wrapped into [-180, 180), so a range crossing the antimeridian arrives as
    ``[178 … 179.9, -179.9 … -178]``. Read literally that is a full-globe span in
    the wrong order: ``min``/``max`` inflate the window to the whole world, and
    the descending-axis test of the depth map fires on the wrap and mirrors
    the relief east–west. Adding a turn at each wrap restores the real 4°
    eastward span (``[178 … 182]``), which the extent, the graticule, the
    contours and the hillshade cell size then all read correctly.

    An axis with no wrap comes back untouched, so a plainly ascending or plainly
    descending input keeps its own handling. A step of exactly 360° is two
    samples on the same meridian — the two ends of a full-globe axis — and is a
    real span rather than a wrap, so it is left alone as well.
    """
    lons = np.asarray(lons, dtype=float)
    d = np.diff(lons)
    turn = np.where((-360.0 < d) & (d < -180.0), 360.0,
                    np.where((180.0 < d) & (d < 360.0), -360.0, 0.0))
    if not turn.any():
        return lons, False
    return np.concatenate(([lons[0]], lons[0] + np.cumsum(d + turn))), True


def _lon_label_value(lon):
    """A tick's longitude folded into [-180, 180] for its label, so a tick at
    182° in an unwrapped antimeridian window reads 178°W. A tick already in
    range keeps its own value, sign included at the antimeridian itself."""
    lon = float(lon)
    if -180.0 <= lon <= 180.0:
        return lon
    folded = (lon + 180.0) % 360.0 - 180.0
    return 180.0 if folded == -180.0 else folded


def _lon_tick_label(lon):
    """A longitude tick's label: folded into [-180, 180] and suffixed with its
    hemisphere, so a tick at 182° reads 178°W."""
    value = _lon_label_value(lon)
    return f"{abs(value):.8g}°{'E' if value >= 0 else 'W'}"


def _lat_tick_label(lat):
    """A latitude tick's label, suffixed with its hemisphere."""
    return f"{abs(lat):.8g}°{'N' if lat >= 0 else 'S'}"


#: The labelled lines of every latitude-longitude map.
_GRATICULE_STYLE = {'color': '1.0', 'lw': 0.6, 'alpha': 0.45}


class _LongitudeLocator(_mticker.MaxNLocator):
    """Round longitudes, as many as the axis is wide enough to label:
    matplotlib counts on labels shorter than ``6.275°W``."""

    def __init__(self):
        super().__init__(6, steps=[1, 2, 2.5, 5, 10])

    def __call__(self):
        # A tick space is three font sizes wide.
        self.set_params(nbins=int(np.clip(self.axis.get_tick_space() / 2.1,
                                          1, 6)))
        return super().__call__()


def _geographic_axes(ax):
    """The axes of every map with longitude (deg) on x and latitude (deg) on
    y: named, ticks with their hemisphere, and the grid over the map. Tick
    spacing, positions and labels the caller set stay."""
    for axis, name, label in ((ax.xaxis, 'Longitude', _lon_tick_label),
                              (ax.yaxis, 'Latitude', _lat_tick_label)):
        axis.set_label_text(name)
        if isinstance(axis.get_major_formatter(), _mticker.ScalarFormatter):
            axis.set_major_formatter(
                _mticker.FuncFormatter(lambda v, _pos, label=label: label(v)))
    if isinstance(ax.xaxis.get_major_locator(), _mticker.AutoLocator):
        ax.xaxis.set_major_locator(_LongitudeLocator())
    ax.set_axisbelow(False)
    ax.grid(which='major', **_GRATICULE_STYLE)


def _flip_y(extent):
    """Swap an extent's y bounds, for an ``origin='upper'`` axis whose ordinate
    increases downward (intercept time, depth)."""
    left, right, bottom, top = extent
    return (left, right, top, bottom)


def _imshow_extent(ranges: np.ndarray, depths: np.ndarray):
    """``imshow`` extent for a (depth, range) field: cell edges, range in km,
    depth increasing downward — :func:`_cell_edge_extent` flipped."""
    return _flip_y(_cell_edge_extent(m_to_km(np.asarray(ranges, dtype=float)),
                                     np.asarray(depths, dtype=float)))


def _painted_x_span(artist) -> Tuple[float, float]:
    """``(lo, hi)`` x-extent, in data units, of the heatmap ``artist`` an
    overlay sits on: the outer cell edges of a ``QuadMesh``, the extent of an
    image. Both reach half a cell past the outermost sample centre."""
    if hasattr(artist, 'get_coordinates'):
        xs = np.asarray(artist.get_coordinates())[..., 0]
        return float(np.nanmin(xs)), float(np.nanmax(xs))
    x0, x1 = artist.get_extent()[:2]
    return float(min(x0, x1)), float(max(x0, x1))
