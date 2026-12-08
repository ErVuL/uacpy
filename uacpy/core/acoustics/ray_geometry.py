"""Ray-path geometry on plain arrays: how close a ray polyline comes to a
point."""

from typing import Tuple

import numpy as np

__all__ = ['polyline_miss_distance']


def polyline_miss_distance(ranges, depths, target_range: float,
                           target_depth: float) -> Tuple[float, int]:
    """Return the closest approach (m) of a polyline to a point, and the vertex index there.

    Measured to the segments, not the vertices, so a ray through the point
    misses it by 0, not by half its step.

    Parameters
    ----------
    ranges : array_like
        Ranges of the polyline's vertices, m.
    depths : array_like
        Depths of the polyline's vertices, m.
    target_range : float
        Range of the point, m.
    target_depth : float
        Depth of the point, m.

    Returns
    -------
    distance : float
        The closest approach, m; ``inf`` for an empty polyline, the distance
        to it for a single point.
    index : int
        The vertex nearest the closest approach, where a caller can clip the
        polyline; 0 for an empty one.

    See Also
    --------
    uacpy.Rays : The ray paths it measures.

    Examples
    --------
    >>> from uacpy.acoustics import polyline_miss_distance
    >>> polyline_miss_distance([0.0, 100.0, 200.0], [0.0, 10.0, 0.0], 50.0, 5.0)
    (0.0, 0)
    """
    r = np.asarray(ranges, dtype=float)
    z = np.asarray(depths, dtype=float)
    if r.size == 0:
        return float('inf'), 0
    if r.size == 1:
        return float(np.hypot(r[0] - target_range, z[0] - target_depth)), 0
    dr = r[1:] - r[:-1]
    dz = z[1:] - z[:-1]
    seg_sq = dr * dr + dz * dz
    wr = target_range - r[:-1]
    wz = target_depth - z[:-1]
    # Position of the foot of the perpendicular along each segment. Clipped
    # to [0, 1] so a target beyond an end measures to the END POINT, not to
    # the infinite line the segment lies on. A repeated vertex gives a
    # zero-length segment; it collapses to its start point.
    with np.errstate(invalid='ignore', divide='ignore'):
        u = np.where(seg_sq > 0.0, (wr * dr + wz * dz) / seg_sq, 0.0)
    u = np.clip(u, 0.0, 1.0)
    distances = np.hypot(wr - u * dr, wz - u * dz)
    j = int(np.argmin(distances))
    nearest_vertex = j + 1 if (u[j] > 0.5 and j + 1 < r.size) else j
    return float(distances[j]), nearest_vertex
