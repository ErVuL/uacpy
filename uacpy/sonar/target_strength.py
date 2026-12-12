"""Geometric-regime target strength of simple rigid shapes.

Monostatic TS in dB re 1 m², ``TS = 10·log10(σ_diff)`` with the
differential cross-section conventions of Urick Table 9.1 (reproduced in
Abraham §3.4):

* Sphere (radius a):                 ``TS = 10·log10(a²/4)``
* Convex body (principal radii):     ``TS = 10·log10(a₁a₂/4)``
* Ellipsoid (along semi-axis a):     ``TS = 20·log10(bc/2a)``
* Cylinder (broadside):              ``TS = 10·log10(aL²/2λ)``
* Plate (normal incidence):          ``TS = 20·log10(A/λ)``

Every function warns below its geometric-regime bound: ``ka > 10`` for
the sphere family (Abraham §3.4: "reasonably accurate when ka > 10"),
``ka > 1`` on the cylinder radius (Urick's ``ka ≫ 1`` condition;
Abraham's reference cylinder runs at ka ≈ 4), and both plate dimensions
above one wavelength (``kw > 2π``, since the plate's check scale is a
full dimension rather than a radius). All formulas assume the far field
(``r > L²/λ``, ``L`` the cylinder's length or the plate's longer side). Aspect
patterns for the cylinder and plate are valid near broadside / normal
incidence only: they null at end-on even though real end-caps and edges
still reflect (Abraham Fig. 3.24 keeps separate end-cap terms).

These feed the ``target_strength_dB`` argument of
:func:`uacpy.sonar.active_signal_excess` /
:func:`uacpy.sonar.active_signal_excess_field`.
"""

from __future__ import annotations

import warnings

import numpy as np

from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core._validate import require_positive_finite_scalar
from uacpy.core._warn_frames import USER_FRAME_SKIP

# Geometric-scattering validity bounds. Sphere-family: the rigid-sphere
# approximation is "reasonably accurate when ka > 10" (Abraham §3.4,
# after eq. 3.218). Cylinder: Urick Table 9.1 requires only ka >> 1 on the
# radius, and Abraham's reference cylinder (Fig. 3.24) runs at ka ≈ 4; the
# ka > 1 bound that stands for ">>" is uacpy guidance.
#
# The plate needs its own, larger bound. Its check scale is a full dimension,
# not a radius, so ka > 1 would pass any plate wider than λ/2π ≈ 0.16λ — deep
# in the Rayleigh regime, where the physical-optics 20·log10(A/λ) has no
# validity at all (a 0.2 × 0.2 m plate at λ = 1 m would give TS = -28.0 dB
# unflagged). Urick Table 9.1 and Abraham §3.4 both require every dimension
# ≫ λ, so the bound is set at exactly one wavelength, k·w = 2π (uacpy
# guidance for "≫"), and the formula only becomes accurate well above it.
_KA_MIN_SPHERE = 10.0
_KA_MIN_CYLINDER = 1.0
_KA_MIN_PLATE = 2.0 * np.pi


def _require_positive(value, label: str) -> float:
    """Validate a scalar dimension / frequency / sound speed and return it as
    ``float`` — the package's one positive-finite-scalar guard, under the
    ``"target strength"`` prefix."""
    return require_positive_finite_scalar(value, "target strength", label)


def _require_positive_frequencies(frequency):
    """``frequency`` as a float array, one frequency or many, each > 0
    and finite; a scalar goes through :func:`_require_positive` and its
    message."""
    if np.ndim(frequency) == 0:
        return np.asarray(_require_positive(frequency, 'frequency'))
    f = np.asarray(frequency, dtype=float)
    bad = ~(np.isfinite(f) & (f > 0))
    if f.size == 0 or np.any(bad):
        raise ConfigurationError(
            f"target strength: frequency must be > 0 Hz and finite; got "
            f"{int(np.count_nonzero(bad))} bad value(s) of {f.size}.")
    return f


def _warn_below_geometric(scale_m: float, frequency, sound_speed,
                          label: str, ka_min: float) -> None:
    """Warn when ``k·scale`` falls below the geometric-regime bound, where
    the geometric formula is no bound either way: the rigid sphere's form
    function oscillates about it (1.07 at ka = 3.6, 0.63 at 1.8; Medwin &
    Clay, *Fundamentals of Acoustical Oceanography*, Table 7.1) and a
    pressure-release sphere rises above it at low ka (Abraham, *Underwater
    Acoustic Signal Processing*, sect. 3.4.3.3, Fig. 3.22).

    Skipped when ``frequency`` is ``None`` — the frequency-flat
    formulas (sphere / convex / ellipsoid) accept an optional frequency
    purely for this validity check.
    """
    if frequency is None:
        return
    f = _require_positive(frequency, 'frequency')
    c = _require_positive(sound_speed, 'sound_speed')
    ka = 2.0 * np.pi * f / c * scale_m
    if ka < ka_min:
        warnings.warn(
            f"{label}: k·a = {ka:.2f} < {ka_min:g} — below the "
            f"geometric-scattering regime, where the true TS departs from "
            f"this limit in either direction: it oscillates about it in the "
            f"resonance region and, at low k·a, falls as (ka)^4 for a rigid "
            f"body but rises for a pressure-release one (Medwin & Clay, "
            f"Table 7.1; Abraham, sect. 3.4.3.3).",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )


def ts_sphere(
    radius,
    *,
    frequency=None,
    sound_speed=DEFAULT_SOUND_SPEED,
) -> float:
    """Return the target strength ``10·log10(a²/4)`` of a rigid sphere, dB re 1 m².

    Frequency-flat in the geometric regime: a 2 m radius gives 0 dB.

    Parameters
    ----------
    radius : float
        Sphere radius ``a``, m, above 0 and finite.
    frequency : float, optional
        Frequency, Hz, above 0; read only to warn below the geometric regime
        (``ka < 10``). Default is None: no check.
    sound_speed : float, optional
        Sound speed, m/s, for the check. Default is 1500.0.

    Returns
    -------
    float
        Target strength, dB re 1 m².

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``: a dimension, ``frequency`` or ``sound_speed``.

    Warns
    -----
    ValidityWarning
        ``k`` times the radius below 10: outside the geometric regime.

    See Also
    --------
    ts_convex : Any smooth convex body.
    uacpy.sonar.active_signal_excess : Takes it as ``target_strength_dB``.

    Examples
    --------
    >>> from uacpy.sonar import ts_sphere
    >>> ts_sphere(2.0)
    0.0
    """
    a = _require_positive(radius, 'radius')
    _warn_below_geometric(a, frequency, sound_speed, 'ts_sphere',
                          _KA_MIN_SPHERE)
    return float(10.0 * np.log10(a ** 2 / 4.0))


def ts_convex(
    radius1,
    radius2,
    *,
    frequency=None,
    sound_speed=DEFAULT_SOUND_SPEED,
) -> float:
    """Return the target strength ``10·log10(a₁a₂/4)`` of a smooth convex body, dB re 1 m².

    ``a₁``, ``a₂`` are the principal radii of curvature at the point nearest
    the sonar; equal radii give :func:`ts_sphere`.

    Parameters
    ----------
    radius1 : float
        First principal radius of curvature, m, above 0 and finite.
    radius2 : float
        Second principal radius of curvature, m, above 0 and finite.
    frequency : float, optional
        Frequency, Hz, above 0; read only to warn below the geometric regime
        (``ka < 10``). Default is None: no check.
    sound_speed : float, optional
        Sound speed, m/s, for the check. Default is 1500.0.

    Returns
    -------
    float
        Target strength, dB re 1 m².

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``: a dimension, ``frequency`` or ``sound_speed``.

    Warns
    -----
    ValidityWarning
        ``k`` times the smaller radius below 10: outside the geometric regime.

    See Also
    --------
    ts_sphere : Equal radii.
    ts_ellipsoid : An ellipsoid by its semi-axes.

    Examples
    --------
    >>> from uacpy.sonar import ts_convex
    >>> round(ts_convex(1.0, 16.0), 2)
    6.02
    """
    a1 = _require_positive(radius1, 'radius1')
    a2 = _require_positive(radius2, 'radius2')
    return _ts_convex(a1, a2, frequency, sound_speed, 'ts_convex')


def _ts_convex(a1, a2, frequency, sound_speed, who):
    """:func:`ts_convex` on validated radii; ``who`` names the public
    function in the below-geometric warning."""
    _warn_below_geometric(min(a1, a2), frequency, sound_speed,
                          who, _KA_MIN_SPHERE)
    return float(10.0 * np.log10(a1 * a2 / 4.0))


def ts_ellipsoid(
    a,
    b,
    c,
    *,
    frequency=None,
    sound_speed=DEFAULT_SOUND_SPEED,
) -> float:
    """Return the target strength ``20·log10(bc/2a)`` of an ellipsoid seen along semi-axis ``a``, dB re 1 m².

    :func:`ts_convex` with the radii at the tip of the ``a`` axis
    (``b²/a``, ``c²/a``); permute the semi-axes for another aspect.

    Parameters
    ----------
    a : float
        Semi-axis along the line of sight, m, above 0 and finite.
    b : float
        Second semi-axis, m, above 0 and finite.
    c : float
        Third semi-axis, m, above 0 and finite.
    frequency : float, optional
        Frequency, Hz, above 0; read only to warn below the geometric regime
        (``ka < 10``). Default is None: no check.
    sound_speed : float, optional
        Sound speed, m/s, for the check. Default is 1500.0.

    Returns
    -------
    float
        Target strength, dB re 1 m².

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``: a dimension, ``frequency`` or ``sound_speed``.

    Warns
    -----
    ValidityWarning
        ``k`` times the smaller radius at the tip below 10: outside the geometric regime.

    See Also
    --------
    ts_convex : The same from radii of curvature.

    Examples
    --------
    >>> from uacpy.sonar import ts_ellipsoid
    >>> round(ts_ellipsoid(4.0, 1.0, 1.0), 2)
    -18.06
    """
    a = _require_positive(a, 'a')
    b = _require_positive(b, 'b')
    c = _require_positive(c, 'c')
    return _ts_convex(b ** 2 / a, c ** 2 / a, frequency, sound_speed,
                      'ts_ellipsoid')


def _sinc2_ts(sigma_broadside, k_dim, angle_deg):
    """``10·log10[sigma_broadside · sinc²β · cos²θ]``, ``β = k_dim·sinθ`` (the
    physical-optics aspect pattern); ``-inf`` at nulls, float for a scalar.
    ``sigma_broadside`` and ``k_dim`` may carry a frequency axis that
    broadcasts against ``angle_deg``."""
    theta = np.deg2rad(np.asarray(angle_deg, dtype=float))
    beta = k_dim * np.sin(theta)
    # numpy's sinc is the normalized one, sinc(x) = sin(pi*x)/(pi*x), so the
    # argument is divided by pi to recover Abraham's unnormalized [sin b / b].
    # This also supplies the b -> 0 limit of 1 at broadside for free.
    pattern = np.sinc(beta / np.pi) ** 2 * np.cos(theta) ** 2
    with np.errstate(divide='ignore'):
        ts = 10.0 * np.log10(sigma_broadside * pattern)
    return float(ts) if np.ndim(ts) == 0 else ts


def ts_cylinder(
    radius,
    length,
    *,
    frequency,
    angle_deg=0.0,
    sound_speed=DEFAULT_SOUND_SPEED,
):
    """Return the target strength of a rigid finite cylinder, ``10·log10[(aL²/2λ) sinc²β cos²θ]``.

    ``β = kL sin θ``, ``θ`` from broadside; dB re 1 m², near broadside only.

    Parameters
    ----------
    radius : float
        Cylinder radius ``a``, m, above 0 and finite.
    length : float
        Cylinder length ``L``, m, above 0 and finite.
    frequency : float or array_like
        Frequency or frequencies, Hz, each above 0 and finite; broadcasts
        against ``angle_deg``, the regime check reading the lowest.
    angle_deg : float or array_like, optional
        Aspect angle from broadside, degrees. Default is 0.0.
    sound_speed : float, optional
        Sound speed, m/s, above 0 and finite. Default is 1500.0.

    Returns
    -------
    float or ndarray
        Target strength, dB re 1 m²; ``-inf`` at an exact pattern null.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``: a dimension, ``frequency`` or ``sound_speed``. Without a code: a frequency of an array not above 0 or
        not finite.

    Warns
    -----
    ValidityWarning
        ``k`` times the radius below 1: outside the geometric regime.

    See Also
    --------
    ts_plate : The flat-plate pattern.

    Notes
    -----
    Valid in the far field, beyond ``L²/λ``. End-on the pattern nulls, where
    real end caps still reflect.

    Examples
    --------
    >>> from uacpy.sonar import ts_cylinder
    >>> round(float(ts_cylinder(0.5, 10.0, frequency=10e3)), 2)
    22.22
    """
    a = _require_positive(radius, 'radius')
    L = _require_positive(length, 'length')
    f = _require_positive_frequencies(frequency)
    c = _require_positive(sound_speed, 'sound_speed')
    _warn_below_geometric(a, float(f.min()), c, 'ts_cylinder',
                          _KA_MIN_CYLINDER)
    lam = c / f
    k = 2.0 * np.pi / lam
    return _sinc2_ts(a * L ** 2 / (2.0 * lam), k * L, angle_deg)


def ts_plate(
    width,
    height,
    *,
    frequency,
    angle_deg=0.0,
    sound_speed=DEFAULT_SOUND_SPEED,
):
    """Return the target strength of a rigid rectangular plate, ``10·log10[(wh/λ)² sinc²β cos²θ]``.

    ``β = k w sin θ``, ``θ`` from normal incidence, rotating about the height
    axis; dB re 1 m², ``20·log10(A/λ)`` at normal incidence.

    Parameters
    ----------
    width : float
        Plate dimension in the rotation plane, m, above 0 and finite.
    height : float
        Plate dimension along the rotation axis, m, above 0 and finite.
    frequency : float or array_like
        Frequency or frequencies, Hz, each above 0 and finite; broadcasts
        against ``angle_deg``, the regime check reading the lowest.
    angle_deg : float or array_like, optional
        Angle from normal incidence, degrees. Default is 0.0.
    sound_speed : float, optional
        Sound speed, m/s, above 0 and finite. Default is 1500.0.

    Returns
    -------
    float or ndarray
        Target strength, dB re 1 m²; ``-inf`` at an exact pattern null.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``: a dimension, ``frequency`` or ``sound_speed``. Without a code: a frequency of an array not above 0 or
        not finite.

    Warns
    -----
    ValidityWarning
        A dimension below one wavelength (``k w < 2π``).

    See Also
    --------
    ts_cylinder : The cylinder pattern.

    Examples
    --------
    >>> from uacpy.sonar import ts_plate
    >>> round(float(ts_plate(1.0, 1.0, frequency=10e3)), 2)
    16.48
    """
    w = _require_positive(width, 'width')
    h = _require_positive(height, 'height')
    f = _require_positive_frequencies(frequency)
    c = _require_positive(sound_speed, 'sound_speed')
    _warn_below_geometric(min(w, h), float(f.min()), c, 'ts_plate',
                          _KA_MIN_PLATE)
    lam = c / f
    k = 2.0 * np.pi / lam
    return _sinc2_ts((w * h / lam) ** 2, k * w, angle_deg)
