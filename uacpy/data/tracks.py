"""Tracks and transects as geographic points: distances, bearings and evenly
spaced points on the great circles every transect fetcher samples. Nothing here
reads a dataset.
"""

from typing import Tuple

import numpy as np

from uacpy.core._validate import (
    require_finite, require_non_negative, require_positive_finite_scalar,
    require_real_scalar,
)
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.geo import (
    Coordinate, EARTH_RADIUS, _transect_bearings_deg, as_coordinates,
    central_angle, geodesic_waypoints, great_circle_destination,
)
from uacpy.data._geo import checked_n_points

__all__ = ['destination', 'points_along', 'transect_length',
           'transect_waypoints']

#: m, how far short of a whole number of spacings a path may fall and still
#: hold its end (:func:`points_along`): the rounding of its coordinates.
_PATH_TOLERANCE = 1e-3


def destination(point: Coordinate, *, bearing_deg: float,
                distance: float) -> Coordinate:
    """Return the point at a bearing and a distance from ``point``.

    Along the great circle the transect fetchers sample.

    Parameters
    ----------
    point : (float, float)
        Start ``(lat, lon)``, decimal degrees.
    bearing_deg : float
        Compass bearing at ``point``, degrees from north toward east.
    distance : float
        Distance along the surface, m, ``>= 0``.

    Returns
    -------
    (float, float)
        ``(lat, lon)``, decimal degrees, the longitude in ``[-180, 180)``.

    Raises
    ------
    ConfigurationError
        ``value.not_finite``, ``value.not_a_number`` (``bearing_deg``,
        ``distance``), ``value.negative`` (``distance``); without a code: a
        malformed ``point``.

    See Also
    --------
    fetch_radials : A fan of transects, each cut at the coast.
    transect_length : The distance between two points.

    Examples
    --------
    >>> import uacpy
    >>> lat, lon = uacpy.data.destination((45.0, -6.0), bearing_deg=90.0,
    ...                                   distance=10e3)
    >>> round(lat, 3), round(lon, 3)
    (45.0, -5.873)
    """
    bearing = require_real_scalar(bearing_deg, 'destination: bearing_deg',
                                  parameter='bearing_deg')
    require_finite(bearing, 'destination: bearing_deg',
                   parameter='bearing_deg')
    length = require_real_scalar(distance, 'destination: distance',
                                 parameter='distance')
    require_non_negative(length, 'destination: distance',
                         parameter='distance')
    lat, lon = great_circle_destination(point, bearing, length)
    return float(lat), float(lon)


def points_along(path, *, spacing: float) -> np.ndarray:
    """Return evenly spaced points along a path of several legs.

    The spacing runs on through the turns: the shots of a survey line, or the
    waypoints of :func:`uacpy.exposure_fans`.

    Parameters
    ----------
    path : array_like
        The ``(lat, lon)`` points the path joins by great circles, in order,
        decimal degrees, shape ``(n, 2)``, at least two.
    spacing : float
        Distance along the path between two points, m.

    Returns
    -------
    numpy.ndarray
        ``(lat, lon)`` rows from the start of the path, decimal degrees; its end
        only where a whole number of spacings reaches it.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``spacing``), ``points.wrong_shape``, ``points.too_few``,
        ``transect.coincident_endpoints`` (one place alone) (``path``); without
        a code: a row of ``path`` that is no coordinate.

    See Also
    --------
    destination : One point at a bearing and a distance.
    uacpy.Field.accumulate_shots : Sums the shots of a track.

    Examples
    --------
    >>> import uacpy
    >>> path = [(56.920, -6.340), (56.925, -6.275), (56.908, -6.248)]
    >>> uacpy.data.points_along(path, spacing=1000.0).shape
    (7, 2)
    """
    who = 'points_along'
    spacing = require_positive_finite_scalar(spacing, who, 'spacing', ' m')
    path = as_coordinates(path, f'{who}: path', 'path')
    if len(path) < 2:
        raise ConfigurationError(
            f"{who}: path holds one point; it needs at least two.",
            code='points.too_few', parameter='path')
    # A point given twice in a row adds no length.
    path = path[np.r_[True, np.any(np.diff(path, axis=0) != 0.0, axis=1)]]
    if len(path) < 2:
        raise ConfigurationError(
            f"{who}: every point of path is the same.",
            code='transect.coincident_endpoints', parameter='path')
    lengths = [transect_length(a, b) for a, b in zip(path[:-1], path[1:])]
    starts = np.concatenate([[0.0], np.cumsum(lengths)])
    count = int((starts[-1] + _PATH_TOLERANCE) // spacing) + 1
    along = np.minimum(np.arange(count) * spacing, starts[-1])
    leg = np.clip(np.searchsorted(starts, along, side='right') - 1, 0,
                  len(lengths) - 1)
    points = np.empty((count, 2))
    for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
        on = leg == k
        points[on] = np.column_stack(great_circle_destination(
            a, float(_transect_bearings_deg(a, b, 0.0)),
            along[on] - starts[k]))
    return points


def transect_length(start: Coordinate, end: Coordinate) -> float:
    """Return the great-circle length from ``start`` to ``end``, m.

    The geodesic the transect fetchers sample, so it is the largest range of a
    fetched transect; 0.0 for coincident ends.

    Parameters
    ----------
    start, end : (float, float)
        Transect endpoints ``(lat, lon)``, decimal degrees; ranges run from
        ``start``.

    Returns
    -------
    float
        The length, m.

    See Also
    --------
    transect_waypoints : Points along the same geodesic.

    Examples
    --------
    >>> import uacpy
    >>> length = uacpy.data.transect_length((45.0, -6.0), (45.0, -5.0))
    >>> round(length / 1000.0, 1)
    78.6
    """
    return central_angle(start, end) * EARTH_RADIUS


def transect_waypoints(start: Coordinate, end: Coordinate, *, n_points: int
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return evenly spaced waypoints on the great circle ``start`` to ``end``.

    The geodesic every transect fetcher samples, so data of your own lands on
    the same range axis as the fetched layers.

    Parameters
    ----------
    start, end : (float, float)
        Transect endpoints ``(lat, lon)``, decimal degrees; ranges run from
        ``start``.
    n_points : int
        Waypoints, at least 2.

    Returns
    -------
    lats, lons : numpy.ndarray
        The waypoints, decimal degrees, shape ``(n_points,)``.
    ranges : numpy.ndarray
        Their range from ``start``, m, 0 to :func:`transect_length`.

    Raises
    ------
    ConfigurationError
        ``transect.coincident_endpoints``, ``transect.antipodal_endpoints``
        (``end``); without a code: an ``n_points`` that is not a count of at
        least 2.

    See Also
    --------
    transect_length : The geodesic's length.
    destination : The point at a bearing and a distance.
    fetch_environment : Takes a bathymetry built on these ranges.

    Examples
    --------
    >>> import uacpy
    >>> lats, lons, ranges = uacpy.data.transect_waypoints(
    ...     (45.0, -6.0), (45.0, -5.0), n_points=5)
    >>> ranges.shape, round(float(ranges[-1]))
    ((5,), 78626)
    """
    n_points = checked_n_points(n_points, 'transect_waypoints')
    return geodesic_waypoints(start, end, n_points)
