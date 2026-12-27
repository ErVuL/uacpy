"""The discretisation of a multimodal PE launch: the domain depth, the number
of sine functions and the range step, each derived where its knob is unset."""

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.models._checks import speed_bounds, total_media_depth
from uacpy.models.multimodal_pe._settings import MultimodalGrid
from uacpy.models.pe_grid import (
    DX_LADDER_STEPS_PER_WAVELENGTH, _bands, _propagator_taylor, optimal_c0,
)
from uacpy.models.ram._domain import steepest_slope_deg, water_speed_bounds

#: Widest propagation angle (degrees) carried when ``angle_max_deg`` is unset
#: (uacpy guidance: twice RAM's, the use of a wide-angle method).
DEFAULT_ANGLE_MAX_DEG = 60.0

#: Budget of accumulated Padé error when ``accuracy`` is unset: RAM's target.
DEFAULT_ACCURACY = 1e-3

#: Seabed (in wavelengths at its fastest speed) kept between the deepest
#: interface and the absorbing layer (uacpy guidance: on a 100 m Pekeris guide
#: at 100 Hz, 0.5 to 4 wavelengths give the same field to 0.05 %).
SEABED_PAD_WAVELENGTHS = 1.0

#: Sine functions per half wavelength of the slowest medium over the domain
#: depth (uacpy guidance: on the same guide the field differs from the
#: wavenumber integral by 0.5 % from 2 to 4).
BASIS_PER_HALF_WAVELENGTH = 3.0

#: The seafloor may move by one part in this many of the shortest wavelength
#: per range step (uacpy guidance: on a 2 degree slope at 100 Hz the field is
#: within 0.4 % of its limit, and the error grows as the step squared).
SEAFLOOR_STEPS_PER_WAVELENGTH = 40.0

#: Ratio of the range-step ladder the Padé error is searched on.
_DR_LADDER_RATIO = 1.2


def spectral_band(env, *, c0, angle_max_deg):
    """``(c0, xi_min, xi_max)``: the reference speed, ``c0`` as given or
    :func:`~uacpy.models.pe_grid.optimal_c0`, and the band of
    ``ξ = (k_r/k0)² − 1`` between the slowest water and the steeper of
    ``angle_max_deg`` and the seabed's critical angle."""
    c_min, c_max = water_speed_bounds(env)
    fastest = speed_bounds(env)[1]
    if c0 is None:
        c0 = optimal_c0(c_min, c_max, angle_max_deg, c_max_all=fastest)
    band = _bands(c0, c_min, c_max, angle_max_deg, c_max_all=fastest)
    return float(c0), band['xi_min'], band['xi_max']


def numerator_degree(n_pade: int, damp_evanescent: bool) -> int:
    """The degree of the Padé numerator: one under ``n_pade`` where the step
    has to vanish for steeply evanescent waves."""
    return int(n_pade) - bool(damp_evanescent)


def step_error(k0_dr: float, n_pade: int, degree: int, xi_min: float,
               xi_max: float) -> float:
    """The largest error over ``[xi_min, xi_max]`` of the step the solver
    marches with, the ``[degree/n_pade]`` Padé approximant of
    ``exp(i·k0_dr·(√(1+ξ) − 1))``."""
    c = _propagator_taylor(k0_dr, 1.0, 2 * n_pade + 1)
    rows = degree + np.arange(1, n_pade + 1)
    index = rows[:, None] - np.arange(1, n_pade + 1)
    a = np.where(index >= 0, c[index], 0.0)
    q = np.append(1.0, np.linalg.solve(a, -c[rows]))
    p = np.convolve(c, q)[:degree + 1]
    xi = np.linspace(xi_min, xi_max, 201)
    exact = np.exp(1j * k0_dr * (np.sqrt(1 + xi + 0j) - 1))
    return float(np.max(np.abs(
        np.polyval(p[::-1], xi) / np.polyval(q[::-1], xi) - exact)))


def range_step(env, frequency: float, rmax: float, *, c0, n_pade, degree,
               accuracy, xi_min, xi_max) -> float:
    """The range step of a march to ``rmax``: the longest whose Padé error,
    added up over the steps, stays within ``accuracy``, and over which the
    seafloor moves by at most ``λ/SEAFLOOR_STEPS_PER_WAVELENGTH``; never
    under an eighth of the reference wavelength."""
    shortest = c0 / frequency / DX_LADDER_STEPS_PER_WAVELENGTH
    slope = np.tan(np.deg2rad(steepest_slope_deg(env)))
    dr = rmax
    if slope > 0.0:
        dr = min(dr, speed_bounds(env)[0] / frequency
                 / SEAFLOOR_STEPS_PER_WAVELENGTH / slope)
    # Past ten wavelengths no Padé order allowed meets a usable budget.
    dr = min(dr, 80.0 * shortest)
    k0 = 2.0 * np.pi * frequency / c0
    while dr > shortest and not (
            step_error(k0 * dr, n_pade, degree, xi_min, xi_max)
            * np.ceil(rmax / dr) <= accuracy):
        dr /= _DR_LADDER_RATIO
    return float(min(max(dr, shortest), rmax))


def resolve_grid(env, source, receiver, frequency: float, *, c0, xi_min,
                 xi_max, accuracy, knobs) -> MultimodalGrid:
    """The :class:`MultimodalGrid` of one launch; a knob the model
    ``knobs`` sets is taken as given."""
    slowest, fastest = speed_bounds(env)
    interface = total_media_depth(env)
    deepest = max(interface, float(np.max(source.depths)))
    width = knobs.absorber_width_wavelengths * fastest / frequency
    zmax = knobs.zmax
    if zmax is None:
        zmax = (max(deepest, float(receiver.depths.max()))
                + SEABED_PAD_WAVELENGTHS * fastest / frequency + width)
    absorber_top = float(zmax) - width
    if absorber_top < deepest:
        raise ConfigurationError(
            f"MultimodalPE: zmax={float(zmax):g} m puts the absorbing layer "
            f"({width:.4g} m thick at {frequency:g} Hz) above the deepest "
            f"interface or source, at {deepest:g} m.",
            remediation=f"Pass zmax of at least {deepest + width:.6g} m, a "
                        f"thinner absorber_width_wavelengths, or leave zmax "
                        f"unset.",
            code='zmax.above_the_media', parameter='zmax')
    n_basis = knobs.n_basis
    if n_basis is None:
        n_basis = int(np.ceil(BASIS_PER_HALF_WAVELENGTH * 2.0 * frequency
                              / slowest * float(zmax)))
    rmax = float(receiver.ranges.max()) or 1.0
    dr = knobs.dr
    if dr is None:
        dr = (range_step(env, frequency, rmax, c0=c0, n_pade=knobs.n_pade,
                         degree=numerator_degree(knobs.n_pade,
                                                 knobs.damp_evanescent),
                         accuracy=accuracy, xi_min=xi_min, xi_max=xi_max)
              if env.is_range_dependent else rmax)
    return MultimodalGrid(
        frequency=float(frequency), n_basis=int(n_basis), dr=float(dr),
        n_steps=max(1, int(np.ceil(rmax / float(dr) * (1.0 - 1e-12)))),
        absorber_top=absorber_top, zmax=float(zmax))
