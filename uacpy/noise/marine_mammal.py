"""Marine-mammal auditory weighting (Southall et al. 2019) on level spectra.

The weighting itself, ``W(f)`` [dB] for each hearing group, is
:func:`auditory_weighting`; its formula, parameter table and references live
with the other frequency weightings in :mod:`uacpy.core.acoustics.weighting`,
which also filters a pressure record (:func:`~uacpy.acoustics.weighted_pressure`)
and serves every ``weighting=`` argument. This module applies it to a level
spectrum (:func:`apply_weighting`) and integrates a weighted level density
(:func:`weighted_level`).
"""

from __future__ import annotations

import numpy as np

from uacpy.core.acoustics.levels import _band_level
from uacpy.core.acoustics.weighting import (  # noqa: F401  (re-exported by uacpy.noise)
    EXPOSURE_THRESHOLDS,
    HEARING_GROUPS,
    WEIGHTING_PARAMS,
    auditory_weighting,
    frequency_weighting,
)
from uacpy.core.exceptions import ConfigurationError
from uacpy.core._validate import normalize_axis


def apply_weighting(level_dB, *, frequency, weighting, axis: int = -1):
    """Return a per-frequency level spectrum with a frequency weighting added, ``L + W(f)``, dB.

    A frequency at or below 0 Hz carries no weight (``-inf``); a no-energy bin
    stays ``-inf``.

    Parameters
    ----------
    level_dB : float or array_like
        Level per frequency, dB, frequency along ``axis``; one level is
        weighted at every frequency.
    frequency : float or array_like
        Frequency, Hz: one value, or one per sample along ``axis``.
    weighting : str, callable or tuple of array_like
        A hearing group of :data:`HEARING_GROUPS` (Southall et al. 2019), a
        function ``W(frequency) -> dB``, or a ``(frequencies, W_dB)`` table.
    axis : int, optional
        The frequency axis of ``level_dB``. Default is -1.

    Returns
    -------
    float or ndarray
        Weighted level, dB.

    Raises
    ------
    ConfigurationError
        ``weighting.not_a_gain`` (a weighting of NaN or
        ``+inf`` dB), ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``; without a code: a ``frequency`` not 1-D, a length
        that does not match ``axis``, an unknown hearing group, a table not two
        1-D arrays of one length.

    See Also
    --------
    weighted_level : The broadband level of a weighted density.
    uacpy.acoustics.frequency_weighting : The weighting ``W(f)``.

    Examples
    --------
    >>> from uacpy.noise import apply_weighting
    >>> apply_weighting([100.0, 100.0], frequency=[100.0, 10000.0],
    ...                 weighting='VHF').round(1).tolist()
    [26.5, 94.3]
    """
    level = np.asarray(level_dB, dtype=float)
    f = np.asarray(frequency, dtype=float)
    if f.ndim > 1:
        raise ConfigurationError(
            f"apply_weighting: frequency is one value or one axis of "
            f"values; got shape {f.shape}.")
    weight = frequency_weighting(frequency, weighting)
    if level.ndim == 0 or f.ndim == 0:
        return (level + weight)[()]
    axis = normalize_axis(level, axis, "apply_weighting")
    if level.shape[axis] != f.size:
        raise ConfigurationError(
            f"apply_weighting: level_dB has {level.shape[axis]} samples "
            f"along axis={axis} (shape {level.shape}) but frequency has "
            f"{f.size}; one level per frequency along axis=.")
    return np.moveaxis(np.moveaxis(level, axis, -1) + weight, -1, axis)


def weighted_level(psd_dB, *, frequency, weighting, axis: int = -1):
    """Return the broadband weighted level of a level-density spectrum, ``10·log10 ∫ 10^((L+W)/10) df``.

    Each sample a bin to the midpoints of its neighbours, as
    :func:`uacpy.acoustic_signal.band_levels` sums; a DC bin carries no weight.

    Parameters
    ----------
    psd_dB : array_like
        Level density, dB re ref²/Hz: one spectrum, or one per cell of the
        other axes.
    frequency : array_like
        Frequencies, Hz, at least two, one per sample along ``axis``, in any
        order, none repeated.
    weighting : str, callable or tuple of array_like
        A hearing group of :data:`HEARING_GROUPS` (Southall et al. 2019), a
        function ``W(frequency) -> dB``, or a ``(frequencies, W_dB)`` table.
    axis : int, optional
        The frequency axis of ``psd_dB``. Default is -1.

    Returns
    -------
    float or ndarray
        Weighted level, dB: a float for one spectrum, ``psd_dB``'s shape
        without ``axis`` otherwise; ``-inf`` when every weighted level is.

    Raises
    ------
    ConfigurationError
        ``weighting.not_a_gain`` (a weighting of NaN or
        ``+inf`` dB), ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``axis.not_increasing`` (a repeated frequency);
        without a code: fewer than
        two frequencies, a scalar ``psd_dB``, a length that does not match
        ``axis``, the weighting refusals of :func:`apply_weighting`.

    See Also
    --------
    apply_weighting : The weighted spectrum itself.
    uacpy.acoustic_signal.welch : A level density to weight.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.noise import weighted_level
    >>> f = np.linspace(10.0, 10_000.0, 1000)
    >>> round(float(weighted_level(np.full(f.size, 60.0), frequency=f,
    ...                            weighting='HF')), 1)
    92.6
    """
    f = np.atleast_1d(np.asarray(frequency, dtype=float))
    # A lone sample has no neighbour to set its bin's width, so it spans no
    # bandwidth and is refused. A scalar is normalised to shape (1,) first,
    # so it is refused with the same message rather than crashing on indexing.
    if f.size < 2:
        raise ConfigurationError(
            f"weighted_level: integrating the weighted density over frequency "
            f"needs at least two frequencies to span a bandwidth; got "
            f"{f.size}.",
            remediation="For the weighted level at a single frequency use "
                        "apply_weighting(psd_dB, frequency=f, "
                        "weighting=weighting).")
    psd = np.asarray(psd_dB, dtype=float)
    if psd.ndim == 0:
        raise ConfigurationError(
            f"weighted_level: psd_dB is one value; it holds one level per "
            f"frequency along axis=, {f.size} here.")
    axis = normalize_axis(psd, axis, "weighted_level")
    if psd.shape[axis] != f.size:
        raise ConfigurationError(
            f"weighted_level: psd_dB has {psd.shape[axis]} samples along "
            f"axis={axis} (shape {psd.shape}) but frequency has {f.size}; "
            f"one level per frequency along axis=.")
    order = np.argsort(f)
    density = np.moveaxis(psd, axis, -1)[..., order]
    weighted = density + frequency_weighting(f[order], weighting)
    return _band_level(weighted, f[order], None, None, -1,
                       who="weighted_level", density_name='psd_dB',
                       frequencies_name='frequency')
