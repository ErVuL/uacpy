"""What a boundary does to a plane wave.

:func:`reflection_coeff` is the plane-wave coefficient of a fluid or an elastic
half-space — complex, so it carries the phase — and
:func:`uacpy.acoustics.bottom_loss_curve` (in
:mod:`uacpy.core.results.reflection`, as the
:class:`~uacpy.core.results.ReflectionCoefficient` it returns) sweeps it over
grazing angle for a named sediment. :func:`pekeris_root` picks the Pekeris
branch of the complex square root: a trapped mode decays into the half-space,
and the root stays continuous where a leaky one grows with depth.
:func:`scholte_wave_speed` is the speed of the wave a liquid and a solid
half-space carry along their interface with no incident wave (the Scholte
wave); the derived ``c_low`` of the wavenumber engines counts it
(:func:`uacpy.core.engine_defaults.scholte_waves`).

The sediment sits against a water column, and :func:`reflection_coeff`
defaults it to the package's one water: the nominal ``DEFAULT_SOUND_SPEED``
(1500 m/s) and ``DEFAULT_WATER_DENSITY`` (1.027 g/cm³, the value every
deck writes). It speaks the package's units — grazing degrees, m/s, g/cm³,
dB/wavelength.
"""


import warnings

import numpy as np
from typing import Union

from uacpy.core.constants import DEFAULT_SOUND_SPEED, DEFAULT_WATER_DENSITY
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import (DENSITY_UNITS_SUSPECT,
                                  MAX_SHEAR_TO_SOUND_SPEED)

__all__ = [
    'reflection_coeff',
    'critical_angle_deg',
    'scholte_wave_speed',
    'pekeris_root',
]


def reflection_coeff(
    grazing_deg: Union[float, np.ndarray],
    *,
    sound_speed: float,
    density: float,
    attenuation: float = 0.0,
    shear_speed: float = 0.0,
    shear_attenuation: float = 0.0,
    water_sound_speed: float = DEFAULT_SOUND_SPEED,
    water_density: float = DEFAULT_WATER_DENSITY,
) -> Union[float, np.ndarray, complex]:
    """Return the plane-wave reflection coefficient of a fluid or elastic half-space.

    The Rayleigh coefficient of a fluid, or with ``shear_speed`` that of a
    solid, in the package's units and its travelling-wave phase convention.

    Parameters
    ----------
    grazing_deg : float or array_like
        Grazing angle, degrees, 0 along the interface to 90 at normal
        incidence.
    sound_speed : float
        Compressional speed of the half-space, m/s.
    density : float
        Density of the half-space, g/cm³.
    attenuation : float, optional
        Compressional attenuation, dB/wavelength. Default is 0.0.
    shear_speed : float, optional
        Shear speed, m/s; 0 is a fluid. Default is 0.0.
    shear_attenuation : float, optional
        Shear attenuation, dB per shear wavelength. Default is 0.0.
    water_sound_speed : float, optional
        Sound speed of the water above, m/s. Default is 1500.0.
    water_density : float, optional
        Density of the water above, g/cm³; ``1.0`` reproduces a textbook
        curve drawn against unit water density. Default is 1.027.

    Returns
    -------
    complex or ndarray
        Reflection coefficient, a linear multiplier, its phase in the
        ``exp(+iωt)`` convention of every engine's result; the shape of
        ``grazing_deg``.

    Raises
    ------
    ConfigurationError
        Without a code: a grazing angle outside 0 to 90 degrees, a speed or
        density not positive and finite, a density above 20 (a kg/m³ number),
        a negative or non-finite attenuation or shear speed.

    Warns
    -----
    FallbackWarning
        ``shear_attenuation`` without a shear speed: it is not used.

    See Also
    --------
    bottom_loss_curve : The coefficient over grazing angle, as a result.
    critical_angle_deg : The angle below which a fast seabed reflects totally.

    Examples
    --------
    >>> from uacpy.acoustics import reflection_coeff
    >>> round(float(abs(reflection_coeff(45.0, sound_speed=1600.0,
    ...                                     density=1.2))), 4)
    0.1461
    """
    grazing = np.asarray(grazing_deg, dtype=float)
    if np.any(grazing < 0.0) or np.any(grazing > 90.0 + 1e-9):
        raise ConfigurationError(
            f"reflection_coeff: grazing_deg is the grazing angle in degrees, "
            f"within [0, 90]; got {grazing_deg!r}.")
    for name, value in (('sound_speed', sound_speed), ('density', density),
                        ('water_sound_speed', water_sound_speed),
                        ('water_density', water_density)):
        if not (np.isfinite(value) and value > 0.0):
            raise ConfigurationError(
                f"reflection_coeff: {name} must be positive and finite; got "
                f"{value!r}.")
    for name, value in (('density', density), ('water_density', water_density)):
        if value > DENSITY_UNITS_SUSPECT:
            raise ConfigurationError(
                f"reflection_coeff: {name}={value:g} reads as kg/m³; the "
                f"argument is g/cm³.",
                remediation=f"Pass {name}={value / 1000.0:g}.")
    for name, value in (('attenuation', attenuation),
                        ('shear_attenuation', shear_attenuation)):
        if not (np.isfinite(value) and value >= 0.0):
            raise ConfigurationError(
                f"reflection_coeff: {name} must be a non-negative "
                f"dB/wavelength; got {value!r}.")
    if not (np.isfinite(shear_speed) and shear_speed >= 0.0):
        raise ConfigurationError(
            f"reflection_coeff: shear_speed must be >= 0 m/s and finite "
            f"(0 is a fluid); got {shear_speed!r}.")
    if shear_speed == 0.0 and shear_attenuation > 0.0:
        warnings.warn(
            f"reflection_coeff: shear_attenuation={shear_attenuation:g} is "
            f"not used: with shear_speed=0 the half-space is a fluid and "
            f"carries no shear wave.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    # Brekhovskikh & Lysanov on the angle θ from the normal, with the normal
    # wavenumbers over the water's k: q_w = cos θ in the water, and in the
    # half-space q = √(ν² − sin²θ) for the index ν = c_w/c of each wave,
    # made complex by its loss tangent (§3.1). Past a critical angle the
    # root is +i|…|, the wave bounded away from the boundary (§3.4.1 d): the
    # principal root of a complex argument.
    theta = np.pi / 2.0 - np.deg2rad(grazing)
    sin2 = np.sin(theta) ** 2
    q_w = np.cos(theta)
    density_ratio = float(density) / float(water_density)

    def index_and_root(speed, attenuation_per_wavelength):
        # A dB/wavelength attenuation A as the loss tangent A·ln10/(40π), the
        # conversion Bellhop applies (Bellhop/ReadEnvironmentBell.f90:527).
        loss_tangent = (attenuation_per_wavelength * np.log(10.0)
                        / (40.0 * np.pi))
        index = (float(water_sound_speed) / float(speed)
                 * complex(1.0, loss_tangent))
        return index, np.sqrt(index**2 - sin2)

    _, q_p = index_and_root(sound_speed, float(attenuation))
    # Eq. (3.1.12) multiplied through by q_p: the half-space's side of the
    # impedance balance, against q_p on the water's.
    side = density_ratio * q_w
    if shear_speed > 0.0:
        # Eq. (3.4.22): Z_in = Z1·cos²2γ1 + Zt·sin²2γ1 against Z, with
        # Z1 ∝ ρ1/q_p, Zt ∝ ρ1/q_s and Z ∝ ρ/q_w; sin²2γ1 = 4 sin²θ q_s²/ns⁴
        # and cos 2γ1 = 1 − 2 sin²θ/ns². Multiplied through by q_p·q_w, it
        # stays finite at grazing (q_w = 0, V = −1) and at the compressional
        # critical angle (q_p = 0, V = 1).
        ns, q_s = index_and_root(shear_speed, float(shear_attenuation))
        cos_2gamma = 1.0 - 2.0 * sin2 / ns**2
        side = side * (cos_2gamma**2 + 4.0 * sin2 * q_s * q_p / ns**4)
    # B&L write exp(-iωt); the package reports exp(+iωt), the conjugate.
    v = np.conj((side - q_p) / (side + q_p))
    return v.real if np.all(v.imag == 0) else v


def critical_angle_deg(
    sound_speed: float,
    water_sound_speed: float = DEFAULT_SOUND_SPEED,
) -> float:
    """Return the grazing angle (degrees) below which a faster seabed reflects totally.

    The same ratio of speeds as a mode's grazing angle, seen from the boundary.

    Parameters
    ----------
    sound_speed : float
        Speed of the seabed wave, m/s: compressional for the compressional
        angle, shear for the shear one.
    water_sound_speed : float, optional
        Sound speed of the water at the seabed, m/s. Default is 1500.0.

    Returns
    -------
    float
        The critical angle, degrees; NaN for a seabed not faster than the
        water, which has none.

    Raises
    ------
    ConfigurationError
        Without a code: a speed not above 0.

    See Also
    --------
    reflection_coeff : The coefficient on both sides of it.
    modal_grazing_angles_deg : The angle of a mode.

    Examples
    --------
    >>> from uacpy.acoustics import critical_angle_deg
    >>> round(critical_angle_deg(1600.0), 2)
    20.36
    """
    c_b = float(sound_speed)
    c_w = float(water_sound_speed)
    if not (c_b > 0.0 and c_w > 0.0):
        raise ConfigurationError(
            f"critical_angle_deg: both speeds must be > 0 m/s; got "
            f"bottom={c_b}, water={c_w}.")
    if c_b <= c_w:
        return float('nan')
    return float(np.degrees(np.arccos(c_w / c_b)))


#: Bisection steps of :func:`scholte_wave_speed`: each halves the bracket
#: on ``s = (v/c_s)²``, which starts inside ``(0, 1]``, so 100 steps leave it
#: below double-precision spacing.
_SCHOLTE_BISECTIONS = 100


def scholte_wave_speed(
    sound_speed: Union[float, np.ndarray],
    shear_speed: Union[float, np.ndarray],
    density: Union[float, np.ndarray],
    *,
    water_sound_speed: Union[float, np.ndarray] = DEFAULT_SOUND_SPEED,
    water_density: Union[float, np.ndarray] = DEFAULT_WATER_DENSITY,
) -> Union[float, np.ndarray]:
    """Return the phase speed (m/s) of the Scholte wave on a liquid-solid interface.

    The interface wave, slower than the solid's shear wave and the liquid,
    independent of frequency; ``water_density=0`` gives the Rayleigh wave. The
    inputs broadcast.

    Parameters
    ----------
    sound_speed : float or array_like
        Compressional speed of the solid, m/s, above 0.
    shear_speed : float or array_like
        Shear speed of the solid, m/s, non-negative.
    density : float or array_like
        Density of the solid, g/cm³, above 0.
    water_sound_speed : float or array_like, optional
        Sound speed of the liquid, m/s, above 0. Default is 1500.0.
    water_density : float or array_like, optional
        Density of the liquid, g/cm³, non-negative; only its ratio to
        ``density`` enters. Default is 1.027.

    Returns
    -------
    float or ndarray
        The Scholte-wave speed, m/s, a float for scalars; NaN where the solid
        carries no shear, where ``shear_speed`` is at least
        ``(√3/2)·sound_speed``, or where the root is not bracketed.

    Raises
    ------
    ConfigurationError
        Without a code: a speed or density not finite or outside the ranges
        above.

    See Also
    --------
    reflection_coeff : The plane-wave reflection of the same solid.

    Examples
    --------
    >>> from uacpy.acoustics import scholte_wave_speed
    >>> round(scholte_wave_speed(1800.0, 600.0, 1.8, water_density=1.0), 1)
    524.5
    """
    names = ('sound_speed', 'shear_speed', 'density', 'water_sound_speed',
             'water_density')
    cp, cs, rho_solid, c, rho = np.broadcast_arrays(*(
        np.asarray(v, dtype=float) for v in (
            sound_speed, shear_speed, density, water_sound_speed,
            water_density)))
    for name, value, allowed in zip(
            names, (cp, cs, rho_solid, c, rho),
            (cp > 0.0, cs >= 0.0, rho_solid > 0.0, c > 0.0, rho >= 0.0)):
        if not np.all(np.isfinite(value) & allowed):
            bound = '≥ 0' if name in ('shear_speed', 'water_density') else '> 0'
            raise ConfigurationError(
                f"scholte_wave_speed: {name} must be finite and {bound}; "
                f"got {value[~(np.isfinite(value) & allowed)].ravel()[0]:g}.")

    with np.errstate(divide='ignore'):
        q, r, ratio = (cs / cp) ** 2, (cs / c) ** 2, rho / rho_solid
        high = np.minimum(1.0, np.minimum(1.0 / r, 1.0 / q)) * (1.0 - 1e-12)

    def excess(s):
        with np.errstate(invalid='ignore'):
            return (4.0 * np.sqrt((1.0 - s) * (1.0 - s * q)) - (2.0 - s) ** 2
                    - ratio * s * s * np.sqrt(1.0 - s * q)
                    / np.sqrt(1.0 - s * r))

    low = np.full(c.shape, 1e-9)
    bracketed = ((cs > 0.0) & (cs < MAX_SHEAR_TO_SOUND_SPEED * cp)
                 & (excess(low) > 0.0)
                 & (excess(high) < 0.0))
    for _ in range(_SCHOLTE_BISECTIONS):
        middle = 0.5 * (low + high)
        above = excess(middle) > 0.0
        low = np.where(above, middle, low)
        high = np.where(above, high, middle)
    speed = np.where(bracketed, cs * np.sqrt(0.5 * (low + high)), np.nan)
    return float(speed) if speed.ndim == 0 else speed


def pekeris_root(gamma2: np.ndarray) -> np.ndarray:
    """Return the Pekeris branch of the complex square root.

    The principal root where a mode is trapped, so that it decays away from
    the boundary, continued across the negative real axis, where a leaky mode
    grows with depth.

    Parameters
    ----------
    gamma2 : array_like
        Squared vertical wavenumber, ``k**2 - k_halfspace**2``, complex.

    Returns
    -------
    ndarray
        The vertical wavenumber on the Pekeris branch, complex.

    See Also
    --------
    modal_attenuation : Uses the half-space decay it gives.

    Examples
    --------
    >>> from uacpy.acoustics import pekeris_root
    >>> pekeris_root([4.0, -4.0]).tolist()
    [(2+0j), 2j]
    """
    gamma2 = np.asarray(gamma2, dtype=complex)
    return np.where(
        np.real(gamma2) >= 0.0,
        np.sqrt(gamma2),
        1j * np.sqrt(-gamma2),
    )
