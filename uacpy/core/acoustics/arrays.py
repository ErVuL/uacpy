"""Free-field line-array physics on plain arrays.

The plane-wave replicas a beamformer correlates against
(:func:`steering_vectors`), the complex array factor a line of point sources
radiates (:func:`array_factor`), and one element's tabulated beam pattern as
a linear amplitude (:func:`element_directivity`). By the product theorem the
far field of an array of identical elements is their product;
:class:`~uacpy.core.source.Source` evaluates its own array through these, and
:mod:`uacpy.acoustic_signal` beamforms with the first. All are free-field
quantities: in a waveguide the array's effect is its modal excitation
(:meth:`~uacpy.core.results.Modes.excitation`).
"""

import numpy as np

from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.exceptions import ConfigurationError
from uacpy.core._validate import require_positive_finite_scalar

__all__ = [
    'steering_vectors', 'array_factor', 'element_directivity',
]


def steering_vectors(positions, angles_deg, frequency: float,
                     sound_speed: float = DEFAULT_SOUND_SPEED):
    """Return unit plane-wave steering vectors for a line array.

    ``exp(-i k z_n sin θ)/√N``, ``θ`` from broadside: a wave at ``+θ`` reaches
    the smallest coordinate first, a downward-travelling wave on a vertical
    array with ``z`` down.

    Parameters
    ----------
    positions : array_like
        Element coordinates along the array axis, m, 1-D.
    angles_deg : array_like
        Look angles from broadside, degrees, positive down.
    frequency : float
        Frequency, Hz, positive and finite.
    sound_speed : float, optional
        Sound speed, m/s, positive and finite. Default is 1500.0.

    Returns
    -------
    numpy.ndarray
        ``(n_angles, n_elements)``, complex, each row of unit norm.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``frequency``,
        ``sound_speed``). Without a code: positions not 1-D.

    See Also
    --------
    bartlett : The power of each look.
    uacpy.acoustics.array_factor : The same phases seen from the source.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import steering_vectors
    >>> e = steering_vectors([0.0, 0.5], [0.0, 30.0], 1500.0)
    >>> e.shape, np.linalg.norm(e, axis=1).round(6).tolist()
    ((2, 2), [1.0, 1.0])
    """
    z = np.atleast_1d(np.asarray(positions, dtype=float))
    if z.ndim != 1:
        # np.outer flattens, so an (N, 2) coordinate array would come back as
        # a unit-norm (n_angles, 2N) manifold — the right shape for a 2N-element
        # array that does not exist. The snapshot covariance checks ndim for
        # the same reason.
        raise ConfigurationError(
            f"steering_vectors: positions must be 1-D element coordinates "
            f"along the array axis (m); got shape {z.shape}. For a planar or "
            f"volumetric array, project the coordinates onto the array axis.")
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    frequency = require_positive_finite_scalar(
        frequency, "steering_vectors", "frequency", " Hz")
    sound_speed = require_positive_finite_scalar(
        sound_speed, "steering_vectors", "sound_speed", " m/s")
    k = 2.0 * np.pi * frequency / sound_speed
    phase = np.outer(np.sin(np.deg2rad(angles)), z)
    # The MINUS sign is the replica convention: this is what you correlate
    # a snapshot against, so it is the conjugate of the field a source
    # array radiates. array_factor is
    # sqrt(N) * conj(this, about the phase centre) @ w, and says so. It is the
    # conjugate of Acoustics-Toolbox Matlab/planewave_rep.m:32, whose +i vector
    # Matlab/beamform.m:20 applies as e * p; under the e^{+iwt} of
    # KrakenField/EvaluateMod.f90:42 an arrival at +theta carries
    # e^{-ikz sin(theta)}, so e^H p peaks at +theta only with this sign.
    e = np.exp(-1j * k * phase)
    return e / np.sqrt(z.size)


def array_factor(positions, weights, angles_deg, frequency: float,
                 sound_speed: float = DEFAULT_SOUND_SPEED) -> np.ndarray:
    """Return the complex free-field array factor of a line of point sources.

    Measured from the array's phase centre, the mean of the element positions,
    at angles from the horizontal; :func:`uacpy.acoustic_signal.steering_vectors` seen
    from the source.

    Parameters
    ----------
    positions : array_like
        Element positions along the array axis, m, 1-D.
    weights : array_like
        Complex element weights, one per position.
    angles_deg : array_like
        Angles from the horizontal, degrees, positive down.
    frequency : float
        Frequency, Hz, positive and finite.
    sound_speed : float, optional
        Reference speed setting the wavenumber, m/s. Default is 1500.0.

    Returns
    -------
    numpy.ndarray
        The complex array factor, one entry per angle.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``frequency``,
        ``sound_speed``). Without a code: positions not 1-D.

    See Also
    --------
    uacpy.acoustic_signal.steering_vectors : The replica it conjugates.
    element_directivity : The element pattern it multiplies.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import array_factor
    >>> af = array_factor([0.0, 0.75, 1.5, 2.25], np.ones(4), [0.0, 30.0],
    ...                   1000.0)
    >>> np.abs(af).round(3).tolist()
    [4.0, 0.0]
    """
    positions = np.atleast_1d(np.asarray(positions, dtype=float))
    offsets = positions - positions.mean()
    replicas = steering_vectors(offsets, angles_deg, frequency, sound_speed)
    return np.sqrt(offsets.size) * np.conj(replicas) @ np.asarray(weights)


def element_directivity(beam_pattern, angles_deg) -> np.ndarray:
    """Return a tabulated element beam pattern as a linear amplitude at ``angles_deg``.

    The element factor of the product theorem, interpolated in amplitude as
    the engines read the table.

    Parameters
    ----------
    beam_pattern : numpy.ndarray or None
        The ``(N, 2)`` ``[angle_deg, level_dB]`` table of an ``.sbp`` file,
        or None for an omnidirectional element (ones everywhere).
    angles_deg : array_like
        Angles to evaluate at, degrees.

    Returns
    -------
    numpy.ndarray
        Linear amplitude at each angle.

    Raises
    ------
    ConfigurationError
        Without a code: a table that is not ``(N, 2)``.

    See Also
    --------
    array_factor : The array factor it multiplies.
    uacpy.Source : Carries the beam pattern to the engines.

    Examples
    --------
    >>> from uacpy.acoustics import element_directivity
    >>> element_directivity([[0.0, 0.0], [90.0, -20.0]], [0.0, 90.0]).tolist()
    [1.0, 0.1]
    """
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    if beam_pattern is None:
        return np.ones(angles.shape, dtype=float)
    table = np.asarray(beam_pattern, dtype=float)
    if table.ndim != 2 or table.shape[1] != 2:
        raise ConfigurationError(
            f"element_directivity: beam_pattern must be an (N, 2) "
            f"[angle_deg, level_dB] table; got shape {table.shape}.")
    return np.interp(angles, table[:, 0],
                     np.power(10.0, table[:, 1] / 20.0))
