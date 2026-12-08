"""Ship underwater radiated noise — RNL and equivalent monopole source level,
measured or modelled.

Converts a far-field hydrophone measurement of a passing ship into its Radiated
Noise Level (RNL) and the equivalent Monopole Source Level (MSL), per
ISO 17208-1/-2; without a measurement,
:func:`ship_source_level_wales_heitmeyer` is the mean monopole source spectrum
of a merchant ship (Wales and Heitmeyer 2002, as Ainslie 2010 Eq. 8.195 gives
it). The MSL removes the sea-surface (Lloyd's mirror) interference
assuming a pressure-release surface, giving the omni-directional point-source
description that long-range propagation models consume. Levels are reported in
decidecade bands (see :mod:`uacpy.acoustic_signal.bands`).

Standards
---------
The Radiated Noise Level here is conformant with both **ISO 17208-1:2016** and
**ANSI/ASA S12.64-2009** — the two are harmonized and use the RNL metric
unmodified (S12.64 was the basis for ISO 17208-1). The Monopole Source Level
conversion (the Lloyd's-mirror ``ΔL``) is from **ISO 17208-2:2019** §4,
Formulas 1-3, which post-processes the ANSI/ISO-17208-1 RNL.

References
----------
ISO 17208-1:2016 / ISO 17208-2:2019, *Underwater acoustics — Quantities and
    procedures for description and measurement of underwater sound from ships*
    (Part 2 §4, Formulas 1-3: ``d_s = 0.7 D``, ``L_s = L_RN + ΔL``, and ΔL).
ANSI/ASA S12.64-2009, *Quantities and Procedures for Description and Measurement
    of Underwater Sound from Ships — Part 1* (harmonized RNL).
"""

from __future__ import annotations

import warnings

import numpy as np

from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core._validate import require_positive_finite_scalar
from uacpy.core._warn_frames import USER_FRAME_SKIP

# Combined RNL measurement uncertainty by band (ISO 17208-2:2019 §5), in dB.
# Reference figures to report alongside a measured level; no function here
# applies them, since the uncertainty of a *modelled* level is the model's.
#: ISO 17208-2:2019 RNL measurement uncertainty, dB, by band: ``'low'``
#: 10-100 Hz, ``'mid'`` 125 Hz-16 kHz, ``'high'`` above 20 kHz.
RNL_UNCERTAINTY_DB = {
    "low": 5.0,     # 10 Hz - 100 Hz bands
    "mid": 3.0,     # 125 Hz - 16 kHz bands
    "high": 4.0,    # > 20 kHz bands
}


def radiated_noise_level(received_spl_dB, distance):
    """Return the radiated noise level ``L_p + 20*log10(r)`` of a far-field measurement, ISO 17208-1.

    Parameters
    ----------
    received_spl_dB : float or array_like
        Received decidecade-band SPL, dB re 1 µPa²; ``-inf`` (a silent band)
        stays ``-inf``.
    distance : float or array_like
        Slant range from the ship's reference point to the hydrophone, m,
        each above 0 and finite.

    Returns
    -------
    float or ndarray
        Radiated noise level, dB re 1 µPa² m².

    Raises
    ------
    ConfigurationError
        Without a code: a distance not above 0 or not finite.

    See Also
    --------
    monopole_source_level : The source level under the surface image.

    Examples
    --------
    >>> from uacpy.noise import radiated_noise_level
    >>> float(radiated_noise_level(100.0, 1000.0))
    160.0
    """
    r = np.asarray(distance, dtype=float)
    # Written as the negation of the admissible condition so NaN is refused
    # too: every comparison against NaN is False, so `r <= 0` alone would let
    # a NaN range through to a NaN level. `isfinite` is the other half — an
    # infinite range would return +inf, "no ship is loud enough to hear", the
    # safe-looking direction for a source level to be wrong in.
    if not np.all(np.isfinite(r) & (r > 0)):
        raise ConfigurationError(
            f"radiated_noise_level: distance must be > 0 m and finite; got "
            f"{int(np.count_nonzero(~(np.isfinite(r) & (r > 0))))} bad "
            f"value(s) of {r.size}, first {float(np.ravel(r)[np.argmax(~(np.isfinite(r) & (r > 0)).ravel())])!r}.")
    spl = np.asarray(received_spl_dB, dtype=float)
    return (spl + 20.0 * np.log10(r))[()]


def nominal_source_depth(draught):
    """Return the nominal monopole source depth ``0.7 * draught``, ISO 17208-2 Formula 1.

    Parameters
    ----------
    draught : float or array_like
        Ship draught, m, above 0 and finite: one, or one per ship.

    Returns
    -------
    float or ndarray
        Source depth, m.

    Raises
    ------
    ConfigurationError
        Without a code: a draught not above 0 or not finite.

    See Also
    --------
    lloyd_mirror_correction : The surface-image correction at that depth.

    Examples
    --------
    >>> from uacpy.noise import nominal_source_depth
    >>> float(nominal_source_depth(10.0))
    7.0
    """
    d = np.asarray(draught, dtype=float)
    if not np.all(np.isfinite(d) & (d > 0)):
        raise ConfigurationError(
            f"nominal_source_depth: draught must be > 0 m and finite; got "
            f"{draught!r}.")
    return 0.7 * float(d) if d.ndim == 0 else 0.7 * d


def lloyd_mirror_correction(frequency, source_depth, sound_speed=DEFAULT_SOUND_SPEED):
    """Return the surface-image correction ``ΔL = L_s - L_RN``, dB, ISO 17208-2 Formula 3.

    A pressure-release surface seen broadside: -3.01 dB at high frequency, large
    and positive at low frequency; the inputs broadcast.

    Parameters
    ----------
    frequency : float or array_like
        Decidecade band centre, Hz.
    source_depth : float or array_like
        Source depth, m, at least 0 and finite.
    sound_speed : float, optional
        Sound speed, m/s, above 0 and finite. Default is 1500.0.

    Returns
    -------
    float or ndarray
        ``ΔL``, dB.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number`` (``sound_speed``); without a code, a
        ``source_depth`` negative or not finite.

    See Also
    --------
    monopole_source_level : Adds it to a radiated noise level.
    nominal_source_depth : The depth to use.

    Examples
    --------
    >>> from uacpy.noise import lloyd_mirror_correction
    >>> round(float(lloyd_mirror_correction(1000.0, 7.0)), 2)
    -3.04
    """
    # ``kd`` enters only as even powers, so a negative depth returns exactly
    # what its positive twin does: an upstream sign error would be invisible.
    # Zero is admitted — it is the physical surface-mounted limit the
    # ``errstate`` below is for — and NaN is refused by the negated form.
    d = np.asarray(source_depth, dtype=float)
    if not np.all(np.isfinite(d) & (d >= 0)):
        raise ConfigurationError(
            f"lloyd_mirror_correction: source_depth must be >= 0 m and "
            f"finite; got {source_depth!r}. The correction depends on "
            f"(k*d)**2 and (k*d)**4 only, so a negative depth would return "
            f"the same value as its positive twin.")
    c = require_positive_finite_scalar(
        sound_speed, "lloyd_mirror_correction", "sound_speed", " m/s")
    k = 2.0 * np.pi * np.asarray(frequency, dtype=float) / c
    kd = k * d
    num = 2.0 * kd ** 4 + 14.0 * kd ** 2
    den = 14.0 + 2.0 * kd ** 2 + kd ** 4
    # At kd→0 (surface-mounted source) num→0 and ΔL→+inf: the pressure-release
    # image exactly cancels the source. That limit is physical, so allow it
    # without polluting NumPy's warning state.
    with np.errstate(divide='ignore'):
        return -10.0 * np.log10(num / den)


def monopole_source_level(rnl_dB, frequency, source_depth, sound_speed=DEFAULT_SOUND_SPEED):
    """Return the equivalent monopole source level ``L_s = L_RN + ΔL``, ISO 17208-2 Formula 2.

    Parameters
    ----------
    rnl_dB : float or array_like
        Radiated noise level, dB re 1 µPa² m².
    frequency : float or array_like
        Decidecade band centres, Hz.
    source_depth : float or array_like
        Nominal source depth, m (``0.7 * draught``), at least 0 and finite.
    sound_speed : float, optional
        Sound speed, m/s, above 0 and finite. Default is 1500.0.

    Returns
    -------
    float or ndarray
        Source level, dB re 1 µPa² m².

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number`` (``sound_speed``); without a code, a
        ``source_depth`` negative or not finite.

    See Also
    --------
    radiated_noise_level : The RNL from a measurement.
    ship_source_level_wales_heitmeyer : A mean ship spectrum instead.

    Examples
    --------
    >>> from uacpy.noise import monopole_source_level
    >>> round(float(monopole_source_level(170.0, 1000.0, 7.0)), 2)
    166.96
    """
    return np.asarray(rnl_dB, dtype=float) + lloyd_mirror_correction(
        frequency, source_depth, sound_speed)


#: The band (Hz) the Wales and Heitmeyer (2002) ensemble was measured over
#: (Ainslie 2010, sect. 8.3.1.3).
_WH02_MEASURED_BAND_HZ = (30.0, 1200.0)

#: The highest frequency (Hz) of Ainslie's extrapolation of the WH02 mean
#: (sect. 8.3.1.4, Fig. 8.16).
_WH02_EXTRAPOLATED_MAX_HZ = 15000.0


def _wh02_mean(f_hz):
    """Ainslie (2010) Eq. (8.195), dB re 1 µPa² m²/Hz at ``f_hz`` (Hz)."""
    return (230.0 - 35.94 * np.log10(f_hz)
            + 9.17 * np.log10(1.0 + (f_hz / 340.0) ** 2))


def ship_source_level_wales_heitmeyer(frequency):
    """Return the mean merchant-ship monopole source spectral density, dB re 1 µPa² m²/Hz.

    The Wales and Heitmeyer (2002) ensemble mean, extended above 1200 Hz with
    Ainslie's ``-23·log10 f``; no speed or length term.

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz, above 0 and finite.

    Returns
    -------
    float or ndarray
        Source spectral density level, dB re 1 µPa² m²/Hz, shaped like
        ``frequency``.

    Raises
    ------
    ConfigurationError
        Without a code: an empty, non-finite or non-positive frequency.

    Warns
    -----
    ValidityWarning
        A frequency outside 30 Hz to 15 kHz, measured below 1200 Hz and
        extrapolated above.

    See Also
    --------
    nominal_source_depth : The depth a propagation model places it at.
    uacpy.acoustics.band_level : Integrates it over a band.

    Examples
    --------
    >>> from uacpy.noise import ship_source_level_wales_heitmeyer
    >>> round(float(ship_source_level_wales_heitmeyer(100.0)), 2)
    158.45
    """
    who = "ship_source_level_wales_heitmeyer"
    f = np.asarray(frequency, dtype=float)
    lo, hi = _WH02_MEASURED_BAND_HZ[0], _WH02_EXTRAPOLATED_MAX_HZ
    if f.size == 0:
        raise ConfigurationError(
            f"{who}: frequency is empty.",
            remediation="Pass at least one frequency in 30-15000 Hz.")
    flat = np.atleast_1d(f)
    bad = flat[~(np.isfinite(flat) & (flat > 0.0))]
    if bad.size:
        raise ConfigurationError(
            f"{who}: frequency must be finite and positive (Hz); the "
            f"spectrum is a function of log10 f. Got {bad[0]!r}.",
            remediation="Pass positive frequencies in Hz.")
    out = flat[(flat < lo) | (flat > hi)]
    if out.size:
        warnings.warn(
            f"{who}: {out.size} of {f.size} frequencies ({out.min():g}-"
            f"{out.max():g} Hz) lie outside {lo:g}-{hi:g} Hz. The Wales and "
            f"Heitmeyer (2002) mean was measured over "
            f"{_WH02_MEASURED_BAND_HZ[0]:g}-{_WH02_MEASURED_BAND_HZ[1]:g} Hz "
            f"and extrapolated to {hi:g} Hz (Ainslie 2010, sect. 8.3.1.3-"
            f"8.3.1.4); the levels there are the same expressions evaluated "
            f"with no data to compare.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    edge = _WH02_MEASURED_BAND_HZ[1]
    level = np.where(f <= edge, _wh02_mean(f),
                     _wh02_mean(edge) - 23.0 * np.log10(f / edge))
    return float(level) if level.ndim == 0 else level

