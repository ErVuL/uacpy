"""Cell geometry of a heatmap: cell edges and image extents, uniform axes,
the (depth, range) image."""

from __future__ import annotations

from typing import Tuple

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
