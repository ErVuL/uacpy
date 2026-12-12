"""Bubble acoustics: resonance, bubbly-water speed, surface bubble loss.

A bubble is a mass-spring resonator: "Gas bubbles in sea water are most
efficient sound scatterers", resonant ones absorb as well as scatter, and at
high concentration they change the water's compressibility and so its sound
speed (Brekhovskikh & Lysanov, *Fundamentals of Ocean Acoustics*,
"Scattering and Absorption of Sound by Gas Bubbles in Water").
:func:`bubble_resonance` gives the Minnaert frequency of one bubble,
:func:`bubble_sound_speed` the speed through a void-fraction mixture (Wood's
equation: air's compressibility with water's density, so at intermediate void
fractions the mixture carries sound slower than either pure phase), and
:func:`bubble_surface_loss` the per-bounce loss a wind-driven layer adds to a
surface reflection.
"""

import numpy as np
from typing import Union, Optional

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.units import knots_to_mps
from uacpy.core._validate import DENSITY_UNITS_SUSPECT
from uacpy.core.constants import (
    DEFAULT_SOUND_SPEED, DEFAULT_WATER_DENSITY, STANDARD_ATMOSPHERE,
    STANDARD_GRAVITY,
)


#: Air's ratio of specific heats, the default bubble gas.
AIR_HEAT_CAPACITY_RATIO = 1.4

__all__ = [
    'AIR_HEAT_CAPACITY_RATIO',
    'bubble_resonance',
    'bubble_surface_loss',
    'bubble_sound_speed',
]


def bubble_resonance(
    radius: Union[float, np.ndarray],
    depth: float = 0.0,
    gamma: float = AIR_HEAT_CAPACITY_RATIO,
    p0: float = STANDARD_ATMOSPHERE,
    water_density: float = DEFAULT_WATER_DENSITY,
) -> Union[float, np.ndarray]:
    """Return the breathing resonance frequency (Hz) of a free gas bubble in water.

    The adiabatic small-bubble resonance at the bubble's hydrostatic pressure,
    without surface tension, thermal, viscous or radiation damping.

    Parameters
    ----------
    radius : float or array_like
        Bubble radius, m.
    depth : float, optional
        Depth of the bubble, m. Default is 0.0.
    gamma : float, optional
        Ratio of specific heats of the gas, 1.4 for air. Default is 1.4.
    p0 : float, optional
        Atmospheric pressure at the surface, Pa. Default is 101325.0.
    water_density : float, optional
        Water density, g/cm³. Default is 1.027.

    Returns
    -------
    float or ndarray
        Resonance frequency, Hz, the shape of ``radius``.

    Raises
    ------
    ConfigurationError
        Without a code: ``water_density`` above 20, a kg/m³ number.

    See Also
    --------
    bubble_sound_speed : The speed of bubbly water well below this frequency.

    Examples
    --------
    >>> from uacpy.acoustics import bubble_resonance
    >>> round(float(bubble_resonance(100e-6)), 2)
    32397.97
    """
    if water_density > DENSITY_UNITS_SUSPECT:
        raise ConfigurationError(
            f"bubble_resonance: water_density={water_density:g} reads as "
            f"kg/m³; the argument is g/cm³.",
            remediation=f"Pass water_density={water_density / 1000.0:g}.")
    rho_kg_m3 = water_density * 1000.0                    # g/cm³ → kg/m³
    # The gas at the bubble's hydrostatic pressure, stiffened adiabatically:
    # ω0 = (1/a)·√(3γ p_A/ρ) (Ainslie, Principles of Sonar Performance
    # Modelling, eq. 5.137).
    pressure = p0 + rho_kg_m3 * STANDARD_GRAVITY * depth
    omega = np.sqrt(3.0 * gamma * pressure / rho_kg_m3) / radius
    return omega / (2.0 * np.pi)


def bubble_surface_loss(
    wind_speed_kn: float,
    frequency: Union[float, np.ndarray],
    grazing_deg: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Return the surface-bubble loss of a surface bounce (APL-UW 1994) as an amplitude factor.

    The loss of the near-surface bubble layer the wind makes, for one bounce at
    ``grazing_deg``.

    Parameters
    ----------
    wind_speed_kn : float
        Wind speed 10 m above the surface, knots, non-negative.
    frequency : float or array_like
        Frequency, Hz, above 0. The model applies from 10 to 100 kHz
        (Ainslie, *Principles of Sonar Performance Modelling*, §8.1.1.2.2).
    grazing_deg : float or array_like
        Grazing angle of the surface-bounce path, degrees from the surface, 0
        to 90.

    Returns
    -------
    float or ndarray
        Amplitude multiplier in ``[0, 1]``, 1.0 for no loss and 0.0 at
        ``grazing_deg=0``; ``-20 * np.log10(multiplier)`` is the loss in
        positive dB.

    Raises
    ------
    ConfigurationError
        Without a code: a negative or non-finite ``wind_speed_kn``, a frequency
        not above 0 or not finite, a grazing angle outside 0 to 90 degrees.

    See Also
    --------
    uacpy.acoustics.reflection_coeff : The seabed's plane-wave reflection.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import bubble_surface_loss
    >>> mult = bubble_surface_loss(20.0, 10000.0, grazing_deg=10.0)
    >>> round(float(-20 * np.log10(mult)), 2)
    2.0
    """
    if not np.isfinite(wind_speed_kn) or wind_speed_kn < 0:
        raise ConfigurationError(
            f"bubble_surface_loss: wind_speed_kn must be a non-negative finite "
            f"speed in knots; got {wind_speed_kn!r}. A negative one takes the "
            f"U < 6 m/s branch and comes back as a multiplier near 1.0 — "
            f"reported as almost no surface loss.")
    f_hz = np.asarray(frequency, dtype=float)
    if not np.all(np.isfinite(f_hz)) or np.any(f_hz <= 0):
        raise ConfigurationError(
            f"bubble_surface_loss: frequency must be positive and finite "
            f"(Hz); got {frequency!r}. f**0.85 takes a negative frequency to "
            f"a complex multiplier and a zero one to 1.0, i.e. no loss.")
    grazing = np.asarray(grazing_deg, dtype=float)
    if (not np.all(np.isfinite(grazing)) or np.any(grazing < 0.0)
            or np.any(grazing > 90.0)):
        raise ConfigurationError(
            f"bubble_surface_loss: grazing_deg is the grazing angle in "
            f"degrees from the surface and must lie in [0, 90]; got "
            f"{grazing_deg!r}. Below 0, sin(theta) goes negative and the "
            f"multiplier comes back above 1 — a surface that amplifies the "
            f"ray it reflects.")

    sin_theta = np.sin(np.deg2rad(grazing))
    f = f_hz / 1000.0  # Convert to kHz
    wind_ms = float(knots_to_mps(wind_speed_kn))    # the model's wind, m/s

    # Grazing incidence is sin(theta) = 0, where SBL diverges and the
    # multiplier goes to its 0.0 limit; the division states that rather than
    # tripping a RuntimeWarning on the way there.
    with np.errstate(divide='ignore'):
        # Lurton, An Introduction to Underwater Acoustics, eq. 2.29 (after
        # APL-UW 1994): the law at the wind speed, held at its 6 m/s value
        # below the breaking-wave threshold and scaled there by the
        # exponential.
        sbl = 1.26e-3 * max(wind_ms, 6.0)**1.57 * f**0.85 / sin_theta
    if wind_ms < 6.0:
        sbl = sbl * np.exp(1.2 * (wind_ms - 6.0))
    return 10.0 ** (-sbl / 20.0)


def bubble_sound_speed(
    void_fraction: Union[float, np.ndarray],
    water_sound_speed: Optional[float] = None,
    gas_sound_speed: float = 340,
    gas_density_ratio: float = 1000,
) -> Union[float, np.ndarray]:
    """Return the low-frequency sound speed (m/s) of bubbly water, Wood's equation.

    Valid well below the bubbles' resonance (:func:`bubble_resonance`), for any
    void fraction and bubble sizes; the function takes no frequency.

    Parameters
    ----------
    void_fraction : float or array_like
        Gas volume over total volume.
    water_sound_speed : float, optional
        Sound speed of the water, m/s. Default is None: 1500 m/s.
    gas_sound_speed : float, optional
        Sound speed of the gas, m/s, air's near 15 °C. Default is 340.
    gas_density_ratio : float, optional
        Water density over gas density, a round ratio (surface air is about
        860). Default is 1000.

    Returns
    -------
    float or ndarray
        Sound speed of the mixture, m/s, the shape of ``void_fraction``.

    See Also
    --------
    bubble_resonance : The frequency the result holds well below.

    Notes
    -----
    The defaults describe one fixed gas. At depth, set ``gas_sound_speed`` and
    ``gas_density_ratio`` from ``E_b = γ p_A`` and the gas density there.

    Examples
    --------
    >>> from uacpy.acoustics import bubble_sound_speed
    >>> round(float(bubble_sound_speed(1e-5)), 2)
    1372.39
    """
    if water_sound_speed is None:
        water_sound_speed = DEFAULT_SOUND_SPEED

    # Wood's equation with densities over the water's: the mixture's density
    # is the volume average of the phases', and so is its compressibility
    # 1/E, with E = ρc² for each phase; c = 1/√(ρ·(1/E)).
    gas_density = 1.0 / gas_density_ratio
    mixture_density = void_fraction * gas_density + (1.0 - void_fraction)
    mixture_compressibility = (
        void_fraction / (gas_density * gas_sound_speed**2)
        + (1.0 - void_fraction) / water_sound_speed**2)
    return 1.0 / np.sqrt(mixture_density * mixture_compressibility)
