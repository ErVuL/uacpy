"""The attitude of a sensor's axes: the rotation matrix of a yaw, a pitch and
a roll, the angles read back from such a matrix, and two attitudes composed.
:class:`~uacpy.core.results.vector.VectorField` keeps an attitude with its
components and turns them with these; the lengths and directions of a vector
stay in :mod:`uacpy.core.acoustics.velocity`."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _attitude_matrix(yaw_deg, pitch_deg, roll_deg) -> np.ndarray:
    """The matrix ``C = Rz(yaw) Ry(pitch) Rx(roll)`` that takes a vector's
    components on the tilted axes to its components on the axes the
    angles (degrees) are measured from: yaw turns x toward y, pitch is
    positive nose up and roll positive starboard down."""
    cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    cr, sr = np.cos(np.deg2rad(roll_deg)), np.sin(np.deg2rad(roll_deg))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


#: Degrees below which an angle of an attitude is none: what composing a
#: tilt with its inverse leaves of it (about 1e-15°), far below any attitude
#: a sensor measures.
_NO_ANGLE_DEG = 1e-9


def _fold_degrees(angle: float) -> float:
    """``angle`` as an equivalent one in (-180, 180], left as it is when it
    already is: the range of a stored roll."""
    if -180.0 < angle <= 180.0:
        return angle
    folded = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if folded == -180.0 else folded


def _fold_heading(angle):
    """``angle`` (degrees), a turn about the vertical, as the one equivalent
    every stored bearing and yaw takes, in [0, 360) as a compass bearing is
    (the transect bearings of
    :func:`~uacpy.core.geo._transect_bearings_deg`); one within
    :data:`_NO_ANGLE_DEG` of 0 or 360 is 0. A scalar gives a ``float``, an
    array an array of the same shape, folded cell by cell; NaN, a direction
    that does not exist, stays NaN."""
    if np.ndim(angle) == 0:
        folded = float(angle) % 360.0
        if folded < _NO_ANGLE_DEG or 360.0 - folded < _NO_ANGLE_DEG:
            return 0.0
        return folded
    folded = np.mod(np.asarray(angle, dtype=float), 360.0)
    return np.where((folded < _NO_ANGLE_DEG)
                    | (360.0 - folded < _NO_ANGLE_DEG), 0.0, folded)


def _canonical_angles(yaw: float, pitch: float,
                      roll: float) -> Tuple[float, float, float]:
    """The one record of the attitude ``(yaw, pitch, roll)`` (degrees),
    every angle in its range by exact arithmetic (an angle already in it is
    kept as it is): yaw in [0, 360) (:func:`_fold_heading`), pitch in
    [-90, 90], roll in (-180, 180]. A pitch beyond ±90° is the same
    rotation as ``(yaw + 180, ±180 - pitch, roll + 180)``. At a pitch of
    ±90° yaw and roll turn about one axis, so the roll is set to 0 and the
    difference (pitch +90°) or the sum (pitch -90°) is left in the yaw: an
    equivalent attitude, not the angles given."""
    pitch = _fold_degrees(pitch)
    if abs(pitch) > 90.0:
        pitch = float(np.copysign(180.0, pitch)) - pitch
        yaw, roll = yaw + 180.0, roll + 180.0
    roll = _fold_degrees(roll)
    if abs(pitch) == 90.0:
        yaw = yaw - roll if pitch > 0 else yaw + roll
        roll = 0.0
    return (_fold_heading(yaw), pitch + 0.0, roll + 0.0)


def _attitude_angles(matrix: np.ndarray) -> Tuple[float, float, float]:
    """``(yaw, pitch, roll)`` in degrees of the ``C`` of
    :func:`_attitude_matrix`, as :func:`_canonical_angles` records them."""
    across = float(np.hypot(matrix[2, 1], matrix[2, 2]))
    if across < 1e-14:
        yaw = float(np.arctan2(-matrix[0, 1], matrix[1, 1]))
        pitch = float(np.copysign(np.pi / 2, -matrix[2, 0]))
        roll = 0.0
    else:
        # Yaw from the first column, then the pitch and roll from what is
        # left once it is taken out (``Ry(pitch) Rx(roll)``), whose entries
        # are not small near a pitch of ±90°.
        yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
        cy, sy = np.cos(yaw), np.sin(yaw)
        rest = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]]
                        ) @ matrix
        pitch = float(np.arctan2(-rest[2, 0], rest[0, 0]))
        roll = float(np.arctan2(-rest[1, 2], rest[1, 1]))
    return _canonical_angles(*(float(np.rad2deg(a))
                               for a in (yaw, pitch, roll)))


def _composed_attitude(current, angles) -> Tuple[float, float, float]:
    """The attitude of axes tilted by ``angles`` from axes already at
    ``current`` (both ``(yaw, pitch, roll)`` in degrees), recorded by
    :func:`_canonical_angles`. A current attitude of a yaw alone is added
    to exactly (no trigonometry), the common case of a heading followed by
    one tilt; any other is composed as matrices."""
    yaw, pitch, roll = angles
    if not (current[1] or current[2]):
        return _canonical_angles(current[0] + yaw, pitch, roll)
    return _attitude_angles(_attitude_matrix(*current)
                            @ _attitude_matrix(*angles))
