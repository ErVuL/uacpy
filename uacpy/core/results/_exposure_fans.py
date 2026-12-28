"""The energy sum of shots or of a passage over fans of transects, on a
latitude-longitude map: what :meth:`Field.accumulate_shots` and
:meth:`Field.accumulate_passage` compute."""

from __future__ import annotations

import numpy as np

from uacpy.core.geo import (EARTH_RADIUS, _transect_bearings_deg,
                            central_angle, great_circle_destination)

__all__ = ['FAN_AXES', 'accumulate_energy', 'passage_steps']

#: The axes of the map :func:`uacpy.exposure_fans` returns.
FAN_AXES = ('waypoint', 'source_depth', 'bearing_deg', 'depth', 'range')

#: m, the least source depth of the power-law interpolation in depth.
_LEAST_SOURCE_DEPTH = 1e-3

#: Steps of a passage while the source crosses the narrowest interval between
#: two source depths of the fans: energy as the square of the depth is then
#: summed within 0.02 dB.
_STEPS_PER_DEPTH_INTERVAL = 8

#: degrees, how near a direction lies to a bearing of the fan to be on it.
_BEARING_TOLERANCE = 1e-6


def _axes_at(lats, lons):
    """Unit vectors ``(up, east, north)`` at places in degrees, each
    ``(..., 3)`` in the Earth's frame."""
    la, lo = np.broadcast_arrays(np.radians(lats), np.radians(lons))
    up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                   np.sin(la)], axis=-1)
    east = np.stack([-np.sin(lo), np.cos(lo), np.zeros(lo.shape)], axis=-1)
    return up, east, np.cross(up, east)


def _track_weights(place, waypoints):
    """``(first, second, share of the second)``: the two waypoints around the
    point of the track nearest to ``place``, all as unit vectors."""
    if len(waypoints) == 1:
        return 0, 0, 0.0
    start, step = waypoints[:-1], np.diff(waypoints, axis=0)
    squared = np.einsum('ij,ij->i', step, step)
    # A waypoint given twice makes a leg of no length: its start.
    share = np.clip(np.einsum('ij,ij->i', place - start, step)
                    / np.where(squared > 0.0, squared, np.inf), 0.0, 1.0)
    away = np.linalg.norm(start + share[:, None] * step - place, axis=1)
    leg = int(np.argmin(away))
    return leg, leg + 1, share[leg]


def _bearing_weights(turn, bearings):
    """``(first, second, share of the second, covered)`` of the fan's bearings
    around each compass angle ``turn``, all in degrees, across north too. An
    angle between two bearings half a circle apart or more is not covered."""
    second = np.searchsorted(bearings, turn, side='right') % bearings.size
    first = second - 1                             # -1 is the last bearing
    gap = (bearings[second] - bearings[first]) % 360.0
    gap = np.where(gap == 0.0, 360.0, gap)                 # a lone bearing
    share = ((turn - bearings[first]) % 360.0) / gap
    on_one = np.minimum(share, 1.0 - share) * gap < _BEARING_TOLERANCE
    return first % bearings.size, second, share, (gap < 180.0) | on_one


def _held_past_silence(energy):
    """``energy`` at the near and at the far end of every range step, a silent
    end taking the level of the other: a coast or a seabed lies somewhere in
    that step, and the water up to it is not silent."""
    near = energy
    far = np.concatenate([energy[..., 1:], energy[..., -1:]], axis=-1)
    return np.where(near == 0.0, far, near), np.where(far == 0.0, near, far)


def passage_steps(track, times, depths, longest, source_depths):
    """``(places, depths, seconds)`` of the steps that stand for a passage,
    each at the middle of its part of a leg, at most ``longest`` metres long
    and a part of the interval between two ``source_depths`` of the fans deep.
    ``track`` is ``(n, 2)`` degrees and ``times`` (s) and ``depths`` (m)
    hold one value per row; speed and depth change evenly along a leg."""
    deepest = (np.diff(source_depths).min() / _STEPS_PER_DEPTH_INTERVAL
               if len(source_depths) > 1 else np.inf)
    places, at_depths, seconds = [], [], []
    for a, b, start, stop, top, end in zip(track[:-1], track[1:], times[:-1],
                                           times[1:], depths[:-1],
                                           depths[1:]):
        length = central_angle(a, b) * EARTH_RADIUS
        # A source that stays where it is, as deep as it is, makes one step.
        count = max(int(np.ceil(length / longest)),
                    int(np.ceil(abs(end - top) / deepest)), 1)
        share = (np.arange(count) + 0.5) / count
        bearing = (float(_transect_bearings_deg(a, b, 0.0)) if length > 0.0
                   else 0.0)
        places.append(np.column_stack(great_circle_destination(
            a, bearing, share * length)))
        at_depths.append(top + share * (end - top))
        seconds.append(np.full(count, (stop - start) / count))
    return (np.concatenate(places), np.concatenate(at_depths),
            np.concatenate(seconds))


def accumulate_energy(energy, *, waypoints, source_depths, bearings, ranges,
                      shots, shot_depths, weights, lats, lons):
    """Energy each ``(depth, lat, lon)`` receives from every shot.

    ``energy`` is one shot's, linear, on ``(waypoint, source depth, bearing,
    depth, range)``, and counts ``weights`` times for each shot; ``waypoints``
    and ``shots`` are ``(n, 2)`` degrees and ``bearings`` ascend within
    ``[0, 360)``. Energy is interpolated linearly between waypoints, bearings and
    ranges, as a power law between source depths; it holds over the range step
    a coast lies in. A cell nearer than the first range takes the energy
    there; a shot past the last range, or in a direction its fan does not
    cover, gives none, and a cell no shot covers is NaN.
    """
    n_depths, n_ranges = energy.shape[3:]
    cells, _, _ = _axes_at(np.asarray(lats)[:, None], np.asarray(lons))
    cells = cells.reshape(-1, 3)
    track, _, _ = _axes_at(*waypoints.T)
    places, easts, norths = _axes_at(*shots.T)
    steps = _held_past_silence(energy)
    log_depths = np.log(np.maximum(source_depths, _LEAST_SOURCE_DEPTH))
    total = np.zeros((len(cells), n_depths))
    reached = np.zeros(len(cells), dtype=bool)
    for place, east, north, depth, times in zip(places, easts, norths,
                                                shot_depths, weights):
        a, b, share = _track_weights(place, track)
        # A term of no weight is left out: its level may be missing (NaN).
        fans = [end[a] if share == 0.0 else end[b] if share == 1.0
                else (1.0 - share) * end[a] + share * end[b] for end in steps]
        if len(source_depths) > 1:
            upper = int(np.clip(np.searchsorted(source_depths, depth), 1,
                                len(source_depths) - 1))
            t = ((np.log(max(depth, _LEAST_SOURCE_DEPTH))
                  - log_depths[upper - 1])
                 / (log_depths[upper] - log_depths[upper - 1]))
            fans = [fan[upper - 1] ** (1.0 - t) * fan[upper] ** t
                    for fan in fans]
        else:
            fans = [fan[0] for fan in fans]
        chord = cells - place
        distance = 2.0 * EARTH_RADIUS * np.arcsin(
            np.minimum(np.linalg.norm(chord, axis=1) / 2.0, 1.0))
        near = np.flatnonzero(distance <= ranges[-1])
        turn = np.degrees(np.arctan2(chord[near] @ east,
                                     chord[near] @ north)) % 360.0
        first, second, across, covered = _bearing_weights(turn, bearings)
        near, first, second, across = (
            values[covered] for values in (near, first, second, across))
        reached[near] = True
        distance = distance[near]
        j = np.clip(np.searchsorted(ranges, distance, side='right') - 1, 0,
                    max(n_ranges - 2, 0))
        k = np.minimum(j + 1, n_ranges - 1)
        out = np.clip((distance - ranges[j])
                      / np.where(k > j, ranges[k] - ranges[j], 1.0), 0.0, 1.0)
        # One row per (bearing, range), the depths side by side in memory.
        for fan, part in zip(fans, (1.0 - out, out)):
            rows = np.moveaxis(fan, 1, 2).reshape(-1, n_depths)
            for bearing, weight in ((first, 1.0 - across), (second, across)):
                weight = times * weight * part
                used = np.flatnonzero(weight)
                total[near[used]] += weight[used, None] * rows.take(
                    (bearing * n_ranges + j)[used], axis=0)
    total[~reached] = np.nan
    return total.T.reshape(n_depths, len(lats), len(lons))
