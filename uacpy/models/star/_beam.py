"""A source beam pattern as point sources on the axis, the only sources an
axisymmetric field holds."""

from pathlib import Path

import numpy as np

from uacpy.core.acoustics.arrays import element_directivity
from uacpy.io.refl_io import read_source_beam_pattern

#: Half length and spacing of the vertical array, in wavelengths, and the
#: weight that keeps its amplitudes small where the pattern does not need them.
_HALF_LENGTH = 2.0
_SPACING = 0.25
_REGULARISATION = 1e-3


def axial_sources(beam_pattern, depth: float, wavelength: float, room: float):
    """Depths and complex amplitudes of the point sources whose far field is
    ``beam_pattern``, and the largest amplitude error of it within 80 degrees
    of the horizontal. ``room`` is the distance (m) from ``depth`` to the
    nearest boundary, which bounds the array."""
    if beam_pattern is None:
        return np.array([depth]), np.ones(1, dtype=complex), 0.0
    if isinstance(beam_pattern, Path):
        beam_pattern = np.asarray(read_source_beam_pattern(beam_pattern))
    angles = np.linspace(-89.0, 89.0, 357)
    wanted = element_directivity(beam_pattern, angles)
    half = int(min(_HALF_LENGTH, 0.9 * room / wavelength) / _SPACING)
    offsets = np.arange(-half, half + 1) * _SPACING * wavelength
    steering = np.exp(-2j * np.pi / wavelength
                      * np.outer(np.sin(np.radians(angles)), offsets))
    weight = np.sqrt(np.cos(np.radians(angles)))[:, None]
    a = weight * steering
    amplitudes = np.linalg.solve(
        a.conj().T @ a + _REGULARISATION * angles.size * np.eye(offsets.size),
        a.conj().T @ (weight[:, 0] * wanted))
    error = np.abs(steering @ amplitudes - wanted)[np.abs(angles) <= 80.0]
    return depth + offsets, amplitudes, float(error.max())
