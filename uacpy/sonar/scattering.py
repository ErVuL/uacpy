"""Boundary and volume scattering-strength laws for reverberation modelling.

Scattering strength ``S`` (dB) is the ratio of the intensity scattered by a
unit area (boundary) or unit volume to the incident plane-wave intensity,
referred to 1 m. It is negative for weak scatterers.

References
----------
Urick, R.J. (1983). *Principles of Underwater Sound*, 3rd ed., Ch. 8.
Chapman, R.P. & Harris, J.H. (1962). JASA 34(10), 1592-1597.
Mackenzie, K.V. (1961). JASA 33(11), 1498-1504 (Lambert bottom backscatter).
Etter, P.C. *Underwater Acoustic Modeling and Simulation*, Ch. 9.
Abraham, D.A. *Underwater Acoustic Signal Processing*, eq. (2.69).
Jensen et al. *Computational Ocean Acoustics*, §1.7.1 eq. (1.83).
APL-UW (1994). *High-Frequency Ocean Environmental Acoustic Models Handbook*,
Technical Report APL-UW TR 9407, Section II.B (Surface: Backscatter) — the
10-100 kHz sea-surface model, ``apl_uw_surface_backscatter``. Its seabed
counterpart lives in :mod:`uacpy.sonar.bottom_scattering`.
"""

from __future__ import annotations

import numpy as np

import warnings
from typing import Optional

from scipy.optimize import brentq

from uacpy.core.acoustics import bubble_surface_loss
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core._validate import require_positive_finite_scalar
from uacpy.core.units import knots_to_mps, mps_to_knots
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.constants import DEFAULT_SOUND_SPEED

# Mackenzie (1961) deep-water bottom backscattering constant 10*log10(mu) [dB].
# He measured it constant at this value for both 530 and 1030 Hz (Etter,
# *Underwater Acoustic Modeling and Simulation*, eq. 9.6). For unconsolidated
# sediments the empirical spread is -25 to -35 dB, with -29 dB a common first
# guess (Jensen et al., *Computational Ocean Acoustics*, §1.7.2) — pass mu_dB to
# pick another point in that range.
#: Lambert bottom-backscattering constant 10 log10(mu), dB (Mackenzie,
#: 1961).
LAMBERT_MU_DB = -27.0

#: Energy conservation caps Lambert's coefficient at mu = 1/pi (-4.97 dB):
#: JKPS §1.7.2 Eq. (1.85), ``S_B = -5 + 10 log sin^2 theta``, "the first term,
#: -5 dB, is the proportionality constant arising from an assumption that all
#: the incident energy is scattered and redistributed into the water column
#: with no transmission into the bottom".
_LAMBERT_MU_CEILING_DB = 10.0 * np.log10(1.0 / np.pi)

#: Grazing angle past which Lambert's law stops matching the data. Etter
#: Sect. 9.3.3: the relationship "appears to provide a good approximation to the
#: observed data for many deep-water bottoms at grazing angles below about
#: 45 deg". JKPS Sect. 1.7.2 finds the law fits the high-frequency MODEL
#: curves of its Fig. 1.28b (APL-UW, 30 kHz) "for grazing angles up to
#: 60-70°"; Etter's bound is the one set against observed deep-water data,
#: and is used here.
_LAMBERT_GOOD_GRAZING_DEG = 45.0

#: Band Chapman & Harris (1962) FITTED. JKPS Sect. 1.7.1: the curves are
#: "derived from measurements over the frequency range of 400-6400 Hz and wind
#: speed up to 15 m/s".
_CH_FIT_FREQ_HZ = (400.0, 6400.0)

#: Wind-speed ceiling of that fit, from the same sentence.
_CH_MAX_WIND_MS = 15.0

#: Grazing angle past which the formula is an extrapolation. JKPS Sect. 1.7.1:
#: "This simplified formula performs well for grazing angles below 40-50 deg,
#: but fails to account for the high-angle roughness effects." Abraham
#: Sect. 3.5.3 settles the range: "the Chapman-Harris model was derived from
#: measurements with less than a 40 deg grazing angle". The fitted data's
#: edge is the one to warn at, as the 400-6400 Hz band check does for
#: frequency.
_CH_GOOD_GRAZING_DEG = 40.0

#: Outer grazing angle Chapman & Scott (1964) took DATA to, which is a wider
#: claim than accuracy. Etter Sect. 9.3.1: "Chapman and Scott (1964) later
#: validated these results over the frequency range 0.1 kHz to 6.4 kHz for
#: grazing angle below 80 deg." Quoted in the message, not used as the
#: threshold — a measurement range is not an accuracy bound.
_CH_SCOTT_GRAZING_DEG = 80.0
_CH_SCOTT_FREQ_HZ = (100.0, 6400.0)


#: Rayleigh parameter past which the small-roughness (perturbation) treatment
#: of a rough interface stops being a perturbation. Abraham Sect. 3.2.7.6: the
#: horizontal-facet reflections "span more than one cycle of a narrowband
#: signal when the Rayleigh parameter is greater than about one", at which
#: point "the reflections from the non-horizontal surface slopes play a
#: significant role". Brekhovskikh & Lysanov Sect. 9.1 put the same boundary
#: qualitatively: "At P << 1 the roughness of the surface is small... The
#: value P >> 1 corresponds to large roughness which causes considerable
#: sound scattering in a relatively wide angular interval."
_RAYLEIGH_PERTURBATION_LIMIT = 1.0


def rayleigh_parameter(frequency, rms_roughness, grazing_deg, sound_speed=DEFAULT_SOUND_SPEED):
    """Return the Rayleigh parameter ``P = 2 k σ sin θ``, the RMS phase a rough interface imposes.

    ``P << 1`` is acoustically smooth, reflection coherent; ``P >~ 1``
    scatters most of what arrives, past small-roughness perturbation theory.

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz.
    rms_roughness : float or array_like
        RMS roughness height of the interface, m, at least 0.
    grazing_deg : float or array_like
        Grazing angle from the interface, degrees; 90 is normal incidence,
        where ``P`` is largest.
    sound_speed : float, optional
        Sound speed in the water at the interface, m/s, above 0 and finite.
        Default is 1500.0.

    Returns
    -------
    ndarray
        ``P``, radians, broadcast over the inputs.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sound_speed``); without a code, a negative ``rms_roughness``.

    See Also
    --------
    coherent_reflection_factor : The loss ``P`` implies for the mean field.
    perturbative_grazing_limit : The angle at which ``P`` reaches 1.

    Notes
    -----
    Abraham (*Underwater Acoustic Signal Processing*, eq. 3.140) calls ``P²``
    the Rayleigh parameter.

    Examples
    --------
    A 0.5 m RMS sea at 10 degrees grazing: a mirror at 100 Hz, a scatterer at
    10 kHz.

    >>> import numpy as np
    >>> from uacpy.sonar import rayleigh_parameter
    >>> float(np.round(rayleigh_parameter(100.0, 0.5, 10.0), 3))
    0.073
    >>> float(np.round(rayleigh_parameter(10_000.0, 0.5, 10.0), 2))
    7.27
    """
    f = np.asarray(frequency, dtype=float)
    sigma = np.asarray(rms_roughness, dtype=float)
    theta = np.asarray(grazing_deg, dtype=float)
    c = require_positive_finite_scalar(
        sound_speed, "rayleigh_parameter", "sound_speed", " m/s")
    if np.any(sigma < 0):
        raise ConfigurationError(
            "rayleigh_parameter: rms_roughness is an RMS height and cannot be "
            "negative.")
    k = 2.0 * np.pi * f / c
    return 2.0 * k * sigma * np.sin(np.deg2rad(theta))


def coherent_reflection_factor(frequency, rms_roughness, grazing_deg,
                               sound_speed=DEFAULT_SOUND_SPEED):
    """Return the factor ``exp(-P²/2)`` a rough interface multiplies the coherent reflection by.

    ``P`` from :func:`rayleigh_parameter`; multiply a smooth-interface
    reflection coefficient by it for the mean one.

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz.
    rms_roughness : float or array_like
        RMS roughness height of the interface, m, at least 0.
    grazing_deg : float or array_like
        Grazing angle, degrees.
    sound_speed : float, optional
        Sound speed in the water at the interface, m/s, above 0 and finite.
        Default is 1500.0.

    Returns
    -------
    ndarray
        The amplitude factor, in (0, 1], broadcast over the inputs.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sound_speed``); without a code, a negative ``rms_roughness``.

    See Also
    --------
    rayleigh_parameter : The ``P`` it is computed from.
    uacpy.acoustics.reflection_coeff : A smooth-interface coefficient.

    Examples
    --------
    >>> from uacpy.sonar import coherent_reflection_factor
    >>> round(float(coherent_reflection_factor(1000.0, 0.1, 10.0)), 4)
    0.9895
    """
    p = rayleigh_parameter(frequency, rms_roughness, grazing_deg, sound_speed)
    return np.exp(-0.5 * p ** 2)


def perturbative_grazing_limit(frequency, rms_roughness, sound_speed=DEFAULT_SOUND_SPEED):
    """Return the steepest grazing angle (degrees) at which roughness is still a perturbation.

    Solves ``P = 2 k σ sin θ = 1`` for ``θ``; 90.0 when ``2 k σ <= 1``,
    perturbative at every angle.

    Parameters
    ----------
    frequency : float
        Frequency, Hz, at least 0.
    rms_roughness : float
        RMS roughness height of the interface, m, at least 0.
    sound_speed : float, optional
        Sound speed in the water at the interface, m/s, above 0 and finite.
        Default is 1500.0.

    Returns
    -------
    float
        Grazing angle, degrees.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sound_speed``); without a code, a negative ``frequency`` or
        ``rms_roughness``.

    See Also
    --------
    rayleigh_parameter : ``P`` at given angles.
    uacpy.OASS : A perturbation treatment of rough interfaces.

    Examples
    --------
    >>> from uacpy.sonar import perturbative_grazing_limit
    >>> round(float(perturbative_grazing_limit(1000.0, 0.5)), 2)
    13.81
    """
    f = np.asarray(frequency, dtype=float)
    sigma = np.asarray(rms_roughness, dtype=float)
    # Without these an invalid input would return 90.0 -- "perturbative at
    # every angle" -- the most reassuring answer the function can give.
    c = require_positive_finite_scalar(
        sound_speed, "perturbative_grazing_limit", "sound_speed", " m/s")
    if np.any(sigma < 0):
        raise ConfigurationError(
            "perturbative_grazing_limit: rms_roughness is an RMS height and "
            "cannot be negative.")
    if np.any(f < 0):
        raise ConfigurationError(
            "perturbative_grazing_limit: frequency cannot be negative.")
    k = 2.0 * np.pi * f / c
    with np.errstate(divide='ignore', invalid='ignore'):
        sin_theta = np.where(2.0 * k * sigma > 0.0,
                             1.0 / (2.0 * k * sigma), np.inf)
    return np.degrees(np.arcsin(np.clip(sin_theta, 0.0, 1.0)))


def _non_perturbative_roughness_notice(who: str, frequency, rms_roughness,
                                       sound_speed=DEFAULT_SOUND_SPEED,
                                       grazing_deg=None) -> Optional[str]:
    """The notice for a perturbation treatment of roughness being
    over-driven, or ``None`` inside the theory.

    Small-roughness perturbation theory has no failure mode a caller can see:
    it returns a smooth, plausible scattered field well past the point where
    it stops describing one. The Rayleigh parameter is the only thing that
    marks the boundary, so compute it and say where it falls.

    With ``grazing_deg`` the check is against those angles. Without it — the
    full-field case, where the run spans every angle at once — the message
    reports the grazing angle at which ``P`` reaches 1, so the caller knows
    which part of the answer is inside the theory.
    """
    sigma = np.asarray(rms_roughness, dtype=float)
    if not np.any(np.isfinite(sigma) & (sigma > 0.0)):
        return None

    if grazing_deg is not None:
        p = np.asarray(rayleigh_parameter(frequency, rms_roughness,
                                          grazing_deg, sound_speed),
                       dtype=float)
        p = p[np.isfinite(p)]
        if not p.size or float(np.max(np.abs(p))) <= _RAYLEIGH_PERTURBATION_LIMIT:
            return None
        where = (f"reaches {float(np.max(np.abs(p))):.2f} at the requested "
                 f"grazing angles")
    else:
        limit = np.asarray(perturbative_grazing_limit(
            frequency, rms_roughness, sound_speed), dtype=float)
        finite = limit[np.isfinite(limit)]
        if not finite.size or float(np.min(finite)) >= 90.0:
            return None
        where = (f"passes {_RAYLEIGH_PERTURBATION_LIMIT:g} above "
                 f"{float(np.min(finite)):.1f} deg grazing")

    return (
        f"{who}: the Rayleigh parameter P = 2*k*sigma*sin(theta) {where}, "
        f"where small-roughness perturbation theory stops applying "
        f"(JKPS Sect. 1.7; Abraham Sect. 3.2.7.6: the facet reflections "
        f"\"span more than one cycle\" once P exceeds about one). Shallower "
        f"angles remain inside the theory, so a long-range multipath answer "
        f"can be sound while steep backscatter from the same run is not. "
        f"uacpy.sonar.rayleigh_parameter and perturbative_grazing_limit "
        f"compute these directly.")


def _warn_outside_chapman_harris_fit(theta, frequency_hz: float,
                                    wind_speed_kn: float) -> None:
    """Warn where the Chapman-Harris fit is being read outside its envelope.

    It is a fit to measurements, not an approximation to a computable
    quantity, so there is no exact reference to bound its error against — the
    fitted envelope is the only information about how far a value can be
    trusted. It does not fail loudly either: the form stays smooth, monotone
    and physically plausible far outside the band, so an extrapolated value is
    indistinguishable from a validated one. Evaluated at 10 kn and 10 deg
    grazing it runs from -76.50 dB at 100 Hz to -28.76 dB at 200 kHz, a 48 dB
    span across which nothing in the return value marks which part was ever
    measured.

    The two sources do not agree on the grazing limit, so both are
    carried. JKPS Sect. 1.7.1 is the accuracy statement and sets the threshold
    (40-50 deg); Etter Sect. 9.3.1 reports the wider angle Chapman & Scott
    (1964) took DATA over (80 deg), which is a claim about measurement
    coverage rather than about the formula being right there.
    """
    lo, hi = _CH_FIT_FREQ_HZ
    if not lo <= frequency_hz <= hi:
        s_lo, s_hi = _CH_SCOTT_FREQ_HZ
        extra = ("" if s_lo <= frequency_hz <= s_hi else
                 f" It is also outside the {s_lo:g}-{s_hi:g} Hz range Chapman "
                 f"& Scott (1964) validated (Etter Sect. 9.3.1).")
        warnings.warn(
            f"chapman_harris_surface: frequency {frequency_hz:g} Hz is "
            f"outside the {lo:g}-{hi:g} Hz band Chapman & Harris (1962) "
            f"fitted (JKPS Sect. 1.7.1); the value is an extrapolation of an "
            f"empirical fit and carries no validated error bound.{extra} "
            f"apl_uw_surface_backscatter covers 10-100 kHz.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    wind_ms = float(knots_to_mps(wind_speed_kn))
    if wind_ms > _CH_MAX_WIND_MS:
        warnings.warn(
            f"chapman_harris_surface: wind speed {float(wind_speed_kn):g} kn "
            f"exceeds the {float(mps_to_knots(_CH_MAX_WIND_MS)):.3g} kn "
            f"({_CH_MAX_WIND_MS:g} m/s) ceiling "
            f"of the measurements Chapman & Harris (1962) fitted "
            f"(JKPS Sect. 1.7.1).",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )

    steep = np.asarray(theta, dtype=float)
    steep = steep[np.isfinite(steep) & (steep > _CH_GOOD_GRAZING_DEG)]
    if steep.size:
        warnings.warn(
            f"chapman_harris_surface: {steep.size} grazing angle(s) exceed "
            f"{_CH_GOOD_GRAZING_DEG:g} deg (steepest "
            f"{float(steep.max()):g} deg). The model was derived from "
            f"measurements below 40 deg (Abraham Sect. 3.5.3), and JKPS "
            f"Sect. 1.7.1 says it \"performs well for grazing angles below "
            f"40-50 deg, but fails to account for the high-angle roughness "
            f"effects\". Chapman & Scott (1964) took data out to "
            f"{_CH_SCOTT_GRAZING_DEG:g} deg (Etter Sect. 9.3.1), but that is "
            f"measurement coverage, not an accuracy bound.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )


def lambert_bottom(grazing_deg, mu_dB: float = LAMBERT_MU_DB):
    """Return the bottom backscattering strength of Lambert's law, ``mu_dB + 20*log10(sin θ)``.

    Parameters
    ----------
    grazing_deg : float or array_like
        Grazing angle from the horizontal, degrees.
    mu_dB : float, optional
        Lambert coefficient ``10*log10(mu)``, dB: Mackenzie's deep-water value
        by default (:data:`LAMBERT_MU_DB`). Default is -27.0.

    Returns
    -------
    ndarray
        Backscattering strength, dB; ``-inf`` at zero grazing.

    Warns
    -----
    ValidityWarning
        ``mu_dB`` above ``10*log10(1/pi)``, the energy-conservation ceiling; a
        negative or non-finite angle (a non-finite level); an angle above 45
        degrees.

    See Also
    --------
    uacpy.sonar.apl_uw_bottom_backscatter : The TR 9407 model for 10-100 kHz,
        with the frequency and sediment dependence this law lacks.

    Notes
    -----
    For silt to coarse sand, measured ``mu_dB`` lies between -25 and -35 dB;
    -29 dB is a common first guess (Jensen et al., *Computational Ocean
    Acoustics*, §1.7.2).

    Examples
    --------
    >>> from uacpy.sonar import lambert_bottom
    >>> lambert_bottom([10.0, 30.0]).round(2).tolist()
    [-42.21, -33.02]
    """
    theta_deg = np.asarray(grazing_deg, dtype=float)
    # Negative and non-finite angles reach the same warning the surface law
    # gives them, for the same reason: ``sin`` of a negative angle is negative
    # and ``sin(inf)`` is NaN, so both return a non-finite level; this warning
    # names the function and the argument, which numpy's "invalid value
    # encountered in log10" does not. theta = 0 stays the documented -inf, so
    # this warns rather than raising.
    if mu_dB > _LAMBERT_MU_CEILING_DB:
        warnings.warn(
            f"lambert_bottom: mu_dB={mu_dB:g} dB is above "
            f"{_LAMBERT_MU_CEILING_DB:.2f} dB (mu = 1/pi), the ceiling energy "
            f"conservation puts on Lambert's coefficient (JKPS §1.7.2, Eq. "
            f"1.85: all incident energy scattered back into the water), so "
            f"the bottom scatters back more than it receives. Measured "
            f"deep-water values sit near {LAMBERT_MU_DB:g} dB.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    if np.any(~np.isfinite(theta_deg) | ~(theta_deg >= 0)):
        warnings.warn(
            "lambert_bottom: grazing angle(s) that are negative or non-finite "
            "return a non-finite level — grazing angles are measured from "
            "horizontal and must be >= 0 and finite.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    # The documented steep-angle bound, enforced as the surface law enforces
    # its own.
    steep = theta_deg[np.isfinite(theta_deg)
                      & (theta_deg > _LAMBERT_GOOD_GRAZING_DEG)]
    if steep.size:
        warnings.warn(
            f"lambert_bottom: {steep.size} grazing angle(s) exceed "
            f"{_LAMBERT_GOOD_GRAZING_DEG:g} deg (steepest "
            f"{float(steep.max()):g} deg). Etter Sect. 9.3.3: Lambert's law "
            f"\"appears to provide a good approximation to the observed data "
            f"for many deep-water bottoms at grazing angles below about "
            f"45 deg\"; above it the sin^2 form is an extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    theta = np.deg2rad(theta_deg)
    # ``invalid`` joins ``divide`` because the warning above names the cases
    # that raise it: without that named warning, a negative or non-finite angle
    # escapes only as numpy's anonymous "invalid value encountered", which
    # points at this file rather than at the caller's argument. The surface law
    # silences both the same way.
    with np.errstate(divide="ignore", invalid="ignore"):
        return mu_dB + 20.0 * np.log10(np.sin(theta))


def chapman_harris_surface(*, frequency: float, grazing_deg,
                           wind_speed_kn: float):
    """Return the sea-surface backscattering strength of Chapman & Harris (1962), dB.

    ``S_s = 3.3 β log10(θ/30) - 42.4 log10 β + 2.6``,
    ``β = 158 (v f^(1/3))^(-0.58)``, ``v`` in knots. The keywords are those of
    :func:`apl_uw_surface_backscatter`, in its order.

    Parameters
    ----------
    frequency : float
        Frequency, Hz, above 0 and finite.
    grazing_deg : float or array_like
        Grazing angle from the horizontal, degrees.
    wind_speed_kn : float
        Near-surface wind speed, knots, above 0 and finite: the fit's unit.

    Returns
    -------
    ndarray
        Surface backscattering strength, dB.

    Raises
    ------
    ConfigurationError
        Without a code: a ``frequency`` or ``wind_speed_kn`` not above 0 or not
        finite.

    Warns
    -----
    ValidityWarning
        A frequency outside the fitted 400-6400 Hz, a wind above 15 m/s, an
        angle above 40 degrees, a negative or non-finite angle.

    See Also
    --------
    uacpy.sonar.apl_uw_surface_backscatter : The TR 9407 bubble-plus-roughness
        model for 10-100 kHz.

    Examples
    --------
    >>> from uacpy.sonar import chapman_harris_surface
    >>> s = chapman_harris_surface(frequency=1000.0, grazing_deg=[10.0, 30.0],
    ...                            wind_speed_kn=10.0)
    >>> s.round(2).tolist()
    [-58.65, -41.44]
    """
    v = float(wind_speed_kn)       # the fit's v_kn
    f = float(frequency)
    # Negated admissible condition so NaN is refused: ``nan <= 0`` is False and
    # a NaN wind speed or frequency would return a silent NaN scattering
    # strength. ``isfinite`` is the other half of the message's "and finite":
    # ``inf > 0`` is True, and either argument infinite sends ``beta`` to 0, so
    # the ``-42.4*log10(beta)`` term returns +inf — an infinitely loud sea
    # surface — while the extrapolation warning below fires as if the value
    # were merely out of band.
    if (not np.isfinite(v) or not (v > 0.0)
            or not np.isfinite(f) or not (f > 0.0)):
        raise ConfigurationError(
            f"chapman_harris_surface: wind_speed_kn and frequency must be > 0 "
            f"and finite; got wind_speed_kn={float(wind_speed_kn)!r}, "
            f"frequency={f!r}."
        )
    theta = np.asarray(grazing_deg, dtype=float)
    _warn_outside_chapman_harris_fit(theta, f, float(wind_speed_kn))
    beta = 158.0 * (v * f ** (1.0 / 3.0)) ** (-0.58)
    # -42.4 with beta = 158*(v_kn*f^(1/3))^-0.58 is Abraham, *Underwater
    # Acoustic Signal Processing*, eq. (2.69) — the form implemented here, wind
    # speed in knots. Jensen et al., *Computational Ocean Acoustics* eq. (1.83)
    # writes the same -42.4 with beta = 107*(w_ms*f^(1/3))^-0.58 in m/s, which
    # is the same coefficient rescaled (107*1.94384^0.58 = 157.3).
    # The literature is split on the second coefficient: Etter, *Underwater
    # Acoustic Modeling and Simulation* eq. (9.2), citing Urick (1983) Ch. 8 for
    # the same knots-based beta, prints -42.2. The difference is 0.21 dB at
    # 10 kn / 1 kHz; uacpy follows the two sources that agree.
    # theta = 0 (horizontal) is -inf, the honest degenerate answer, matching
    # lambert_bottom; silence only the divide warning that case raises. A
    # NEGATIVE or non-finite angle is bad input, diagnosed like lambert_bottom
    # rather than silenced. Written as ``~(theta >= 0)`` so NaN is caught:
    # ``nan < 0`` is False, and a NaN angle would otherwise give a NaN level
    # with no warning at all. ``isfinite`` is needed alongside it because
    # ``+inf`` satisfies ``>= 0`` and would escape the warning entirely — and
    # it is the one bad angle that does NOT go to NaN: ``log10(inf/30)`` is +inf, so the level
    # comes back +inf, which is why the warning promises a non-finite level
    # rather than NaN specifically.
    if np.any(~np.isfinite(theta) | ~(theta >= 0)):
        warnings.warn(
            "chapman_harris_surface: grazing angle(s) that are negative or "
            "non-finite "
            "return a non-finite level — grazing angles are measured from "
            "horizontal and must be >= 0 and finite.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 3.3 * beta * np.log10(theta / 30.0) - 42.4 * np.log10(beta) + 2.6


def column_scattering_strength(sv_dB, thickness: float):
    """Return a volume scattering strength integrated over a layer, ``S_v + 10*log10(thickness)``.

    The equivalent per-unit-area strength of a scattering layer, to combine
    with boundary strengths.

    Parameters
    ----------
    sv_dB : float or array_like
        Volume scattering strength, dB re 1/m.
    thickness : float
        Layer thickness, m, above 0 and finite.

    Returns
    -------
    float or ndarray
        Column scattering strength, dB.

    Raises
    ------
    ConfigurationError
        Without a code: a ``thickness`` not above 0 or not finite.

    See Also
    --------
    uacpy.sonar.volume_reverberation : Reverberation from ``S_v`` directly.

    Examples
    --------
    >>> from uacpy.sonar import column_scattering_strength
    >>> float(column_scattering_strength(-70.0, 100.0))
    -50.0
    """
    # Negated admissible condition so a NaN thickness is refused instead of
    # propagating into a silent NaN column strength. ``isfinite`` is the other
    # half of the message's "and finite": ``inf > 0`` is True, so an infinitely
    # thick layer would give an infinite column strength, which poisons any
    # boundary strength it is combined with.
    if not np.isfinite(thickness) or not (thickness > 0.0):
        raise ConfigurationError(
            f"column_scattering_strength: thickness must be > 0 and finite; "
            f"got {thickness!r}."
        )
    return np.asarray(sv_dB, dtype=float) + 10.0 * np.log10(thickness)


# ── APL-UW TR 9407 sea-surface backscatter (10-100 kHz) ──────────────────────
# Section II.B of the handbook: the backscattering strength of a wind-driven
# sea surface as the sum of scattering by the near-surface bubble layer
# (Eqs. 2-8) and by the air-sea interface — Bragg scattering from small-scale
# ripples at low and moderate angles (Eqs. 9-10) and specular facets near
# vertical (Eqs. 11-12), joined by a logistic interpolation (Eqs. 13-15) and
# attenuated by the two-way passage through the bubble layer (Eq. 16, with the
# surface bubble loss of II.C.4 that ``bubble_surface_loss`` implements).
# Equation numbers are the report's (Section II). Wind speed is in m/s 10 m
# above the surface, frequency in Hz here (the report's fits take kHz).
# Bases the report names: McDaniel & Gorman (1982), JASA 72; McDaniel (1993),
# JASA 93.

#: Reradiation damping coefficient of a resonant bubble (Eq. 4).
_DELTA_R = 0.0136
#: Wind speed above which the bubble density follows the ``(U/11)^3.5`` law
#: (Eq. 5).
_BUBBLE_WIND_BREAK_MS = 11.0
#: Small-scale (Bragg) roughness cross section is zero above this angle
#: (Eq. 9); the interpolation of Eqs. 13-15 smooths the step.
_BRAGG_MAX_DEG = 85.0
#: Wind speed below which the mean-square facet slope is held at 0.0034
#: (Eq. 12).
_FACET_WIND_FLOOR_MS = 1.0
#: The facet lobe's -15 dB point defines the interpolation angle (p. II-9).
_FACET_LOBE_DB = 15.0
#: Below this grazing angle the strength is extrapolated linearly from its
#: values at 1 and 0.5 degrees, as II.B.5.a recommends.
_EXTRAPOLATE_BELOW_DEG = 0.5
#: Band the handbook covers; its comparisons ran 12-70 kHz (II.B.5.b).
_FREQUENCY_LIMITS_HZ = (10e3, 100e3)
#: Strongest wind the report compared the model with data at: NOREX85,
#: U = 17 m/s (Figure 8, p. II-14). Its accuracy statement (II.B.5.b) is
#: "for wind speeds greater than about 8 m/s" with no upper bound, so the
#: data coverage is the only ceiling it gives.
_MAX_COMPARED_WIND_MPS = 17.0


def _bubble_cross_section(theta_rad, f_khz: float, wind_mps: float):
    """Eqs. 2-6: backscattering by the near-surface bubble layer."""
    if wind_mps < _BUBBLE_WIND_BREAK_MS:
        beta_v = 10.0 ** (-5.2577 + 0.4701 * wind_mps) * (f_khz / 25.0) ** 0.85
    else:
        beta_v = (10.0 ** (-5.2577 + 0.4701 * _BUBBLE_WIND_BREAK_MS)
                  * (f_khz / 25.0) ** 0.85
                  * (wind_mps / _BUBBLE_WIND_BREAK_MS) ** 3.5)
    delta = 2.55e-2 * f_khz ** (1.0 / 3.0)                       # Eq. 6
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        beta = beta_v / np.sin(theta_rad)                        # Eq. 3
        bracket = (1.0 + 8.0 * beta * np.exp(-2.0 * beta)
                   - np.exp(-4.0 * beta)) / (2.0 * beta)
        sigma_b = beta_v / (4.0 * np.pi) * _DELTA_R / delta * bracket
    # beta -> inf (grazing 0) is the saturation limit sin(theta) delta_r /
    # (8 pi delta) (Eq. 7), which is 0 there; a NaN from 0/0 means that.
    return np.where(np.isfinite(sigma_b), sigma_b, 0.0)


def _facet_slope_sq(wind_mps: float) -> float:
    """Eq. 12: mean-square surface slope."""
    if wind_mps < _FACET_WIND_FLOOR_MS:
        return 0.0034
    return 4.6e-3 * np.log(2.1 * wind_mps ** 2)


def _facet_cross_section(theta_rad, s2: float):
    """Eq. 11: specular-point facets, gamma = 90 deg - theta."""
    g = np.pi / 2.0 - theta_rad
    with np.errstate(over='ignore'):
        return (1.0 / np.cos(g) ** 4) / (4.0 * np.pi * s2) * np.exp(-np.tan(g) ** 2 / s2)


def _facet_transition_deg(s2: float) -> float:
    """The smallest grazing angle at which the facet lobe has fallen
    ``_FACET_LOBE_DB`` below its vertical peak (p. II-9), found on the
    continuous lobe rather than on the 1-degree grid the report's plots
    used. With Eq. 11, ``ln[sigma_f(g)/sigma_f(0)] = -4 ln cos(g) -
    tan^2(g)/s^2``, so the edge is ``tan^2(g)/s^2 + 4 ln cos(g) = 1.5 ln 10``
    (``g = 90 deg - theta``)."""
    target = _FACET_LOBE_DB / 10.0 * np.log(10.0)

    def excess(g):
        return np.tan(g) ** 2 / s2 + 4.0 * np.log(np.cos(g)) - target

    g = brentq(excess, 1e-9, np.pi / 2.0 - 1e-9)
    return 90.0 - np.degrees(g)


def _strength(theta_deg: np.ndarray, f_hz: float, wind_mps: float) -> np.ndarray:
    theta = np.deg2rad(theta_deg)
    f_khz = f_hz / 1000.0
    sigma_b = _bubble_cross_section(theta, f_khz, wind_mps)
    a_u = 1.3e-5 * wind_mps ** 2                                  # Eq. 10
    sigma_sc = np.where(theta_deg <= _BRAGG_MAX_DEG,
                        a_u * np.tan(theta) ** 4, 0.0)           # Eq. 9
    s2 = _facet_slope_sq(wind_mps)
    sigma_f = _facet_cross_section(theta, s2)
    theta_f = _facet_transition_deg(s2)
    fx = 1.0 / (1.0 + np.exp(np.clip(0.524 * (theta_f - theta_deg),
                                     -40.0, 40.0)))              # Eqs. 13, 15
    sigma_r1 = fx * sigma_f + (1.0 - fx) * sigma_sc              # Eq. 14
    # Eq. 16: the two-way passage through the bubble layer. SBL is a power
    # loss; the helper returns the amplitude multiplier 10^(-SBL/20), so its
    # square is 10^(-SBL/10).
    extinction = bubble_surface_loss(mps_to_knots(wind_mps), f_hz, grazing_deg=theta_deg) ** 2
    sigma_r = sigma_r1 * extinction
    with np.errstate(divide='ignore'):
        return 10.0 * np.log10(sigma_r + sigma_b)


def apl_uw_surface_backscatter(*, frequency: float, grazing_deg,
                               wind_speed_kn: float):
    """Return the sea-surface backscattering strength of APL-UW TR 9407 II.B, dB.

    ``10 log10(σ_r + σ_b)``: the near-surface bubble layer, Bragg scattering
    from ripples and specular facets near vertical. Keywords as
    :func:`chapman_harris_surface`.

    Parameters
    ----------
    frequency : float
        Frequency, Hz, above 0 and finite; the report's band is 10-100 kHz.
    grazing_deg : float or array_like
        Grazing angle from the horizontal, degrees, 0 to 90, finite; below 0.5
        degrees extrapolated linearly from 1 and 0.5 degrees.
    wind_speed_kn : float
        Wind speed 10 m above the surface, knots, at least 0 and finite;
        converted to the report's m/s.

    Returns
    -------
    ndarray
        Backscattering strength, dB, the shape of ``grazing_deg``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``frequency``); without a code, an angle outside 0 to 90 degrees or
        not finite, a negative or non-finite ``wind_speed_kn``.

    Warns
    -----
    ValidityWarning
        A frequency outside 10-100 kHz, a wind above 17 m/s (33 kn), the
        strongest the report compared with.

    See Also
    --------
    uacpy.sonar.chapman_harris_surface : The empirical fit for 0.4-6.4 kHz.
    uacpy.noise.WenzNoise : The wind-driven noise from the same wind.

    Examples
    --------
    >>> from uacpy.sonar import apl_uw_surface_backscatter
    >>> s = apl_uw_surface_backscatter(frequency=20e3, grazing_deg=[10.0, 30.0],
    ...                                wind_speed_kn=10.0)
    >>> s.round(2).tolist()
    [-39.54, -38.29]
    """
    theta_deg = np.asarray(grazing_deg, dtype=float)
    if np.any(~np.isfinite(theta_deg) | (theta_deg < 0.0) | (theta_deg > 90.0)):
        raise ConfigurationError(
            f"apl_uw_surface_backscatter: grazing angles must be finite and "
            f"within 0-90 deg; got {grazing_deg!r}.")
    f = require_positive_finite_scalar(
        frequency, "apl_uw_surface_backscatter", "frequency", " Hz")
    u = float(knots_to_mps(wind_speed_kn))    # TR 9407's U, in m/s
    if not (np.isfinite(u) and u >= 0.0):
        raise ConfigurationError(
            f"apl_uw_surface_backscatter: wind_speed_kn must be >= 0 and "
            f"finite (knots); got {wind_speed_kn!r}.")
    lo, hi = _FREQUENCY_LIMITS_HZ
    if not lo <= f <= hi:
        warnings.warn(
            f"apl_uw_surface_backscatter: frequency {f:g} Hz is outside the "
            f"{lo/1e3:g}-{hi/1e3:g} kHz band of TR 9407 (compared with data at "
            f"12-70 kHz, II.B.5.b); the value is an extrapolation.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    if u > _MAX_COMPARED_WIND_MPS:
        warnings.warn(
            f"apl_uw_surface_backscatter: wind_speed_kn {float(wind_speed_kn):g} "
            f"kn is above the {float(mps_to_knots(_MAX_COMPARED_WIND_MPS)):.3g} kn "
            f"({_MAX_COMPARED_WIND_MPS:g} m/s) of the strongest wind TR 9407 "
            f"compared the model with (NOREX85, Figure 8, p. II-14); the "
            f"value is an extrapolation with no accuracy statement.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)

    out = _strength(np.maximum(theta_deg, _EXTRAPOLATE_BELOW_DEG), f, u)
    low = theta_deg < _EXTRAPOLATE_BELOW_DEG
    if np.any(low):
        s_half, s_one = _strength(np.array([_EXTRAPOLATE_BELOW_DEG, 1.0]), f, u)
        slope = (s_one - s_half) / (1.0 - _EXTRAPOLATE_BELOW_DEG)
        out = np.where(low, s_half + slope * (theta_deg - _EXTRAPOLATE_BELOW_DEG), out)
    return out
