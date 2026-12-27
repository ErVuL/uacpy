"""The discretisation of a multimodal PE launch: the domain depth, the number
of sine functions and the range step, each derived where its knob is unset."""

from typing import List, Tuple

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.models._checks import speed_bounds, total_media_depth
from uacpy.models.multimodal_pe._settings import MultimodalGrid
from uacpy.models.pe_grid import (
    DX_LADDER_STEPS_PER_WAVELENGTH, _propagator_taylor,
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

#: Sine functions per water depth at the source over the domain depth, the
#: larger count in water thinner than a wavelength (uacpy guidance: over sand
#: at a depth of 0.1 wavelength the field is then within 0.2 dB of the
#: wavenumber integral, 3.5 dB off without it).
BASIS_PER_WATER_DEPTH = 2.0

#: Most range steps a launch may take.
MAX_RANGE_STEPS = 1_000_000

#: The seafloor may move by one part in this many of the shortest wavelength
#: per range step (uacpy guidance: on a 2 degree slope at 100 Hz the field is
#: within 0.4 % of its limit, and the error grows as the step squared).
SEAFLOOR_STEPS_PER_WAVELENGTH = 40.0

#: Ratio of the range-step ladder the Padé error is searched on.
_DR_LADDER_RATIO = 1.2


def spectral_band(env, *, c0, angle_max_deg):
    """``(c0, xi_min, xi_max)``: the band of ``ξ = (k_r/k0)² − 1`` between the
    horizontal wave of the slowest water and the steeper of the path at
    ``angle_max_deg`` in the fastest water and the seabed's critical angle;
    ``c0`` as given, or the speed that centres the band on 0, where the Padé
    approximant is exact (the criterion of Lytaev 2023, Eq. 15)."""
    c_min, c_max = water_speed_bounds(env)
    steepest = min(np.cos(np.deg2rad(angle_max_deg)) / c_max,
                   1.0 / speed_bounds(env)[1])
    if c0 is None:
        c0 = np.sqrt(2.0 / (c_min**-2 + steepest**2))
    return (float(c0), float((c0 * steepest)**2 - 1.0),
            float((c0 / c_min)**2 - 1.0))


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


def changes_along_range(env) -> np.ndarray:
    """The ranges (m) a step has to end at: where the seabed goes from one
    column to the next, midway between them, and each range the sound speed
    is given at."""
    changes = []
    if env.bottom.is_range_dependent:
        ranges = np.unique(np.asarray(env.bottom.ranges, dtype=float))
        changes.append((ranges[1:] + ranges[:-1]) / 2.0)
    if env.ssp.is_range_dependent:
        changes.append(np.asarray(env.ssp.ranges, dtype=float))
    return np.unique(np.concatenate(changes)) if changes else np.empty(0)


def range_sections(env, rmax: float, dr: float) -> List[Tuple[float, int]]:
    """``(step, number of steps)`` of each section of the march from range 0
    to ``rmax``: the sections end at :func:`changes_along_range`, each cut
    into equal steps of at most ``dr``."""
    if not env.is_range_dependent:
        return [(rmax, 1)]
    changes = changes_along_range(env)
    # Changes a millimetre apart are one: a step needs a length.
    inside = changes[(changes > 1e-3) & (changes < rmax - 1e-3)]
    inside = inside[np.diff(inside, prepend=-1.0) > 1e-3]
    lengths = np.diff(np.concatenate([[0.0], inside, [rmax]]))
    counts = np.maximum(1, np.ceil(lengths / dr * (1.0 - 1e-12)))
    if counts.sum() > MAX_RANGE_STEPS:
        raise ConfigurationError(
            f"MultimodalPE: dr={dr:g} m takes {counts.sum():.3g} range steps "
            f"to {rmax:g} m, over the {MAX_RANGE_STEPS} a launch may take.",
            remediation="Pass a longer dr, or leave dr and c0 unset.",
            code='dr.too_many_steps', parameter='dr')
    return [(float(length / count), int(count))
            for length, count in zip(lengths, counts)]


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
        water = float(env.bathymetry.eval(range=0.0))
        n_basis = int(np.ceil(float(zmax) * max(
            BASIS_PER_HALF_WAVELENGTH * 2.0 * frequency / slowest,
            BASIS_PER_WATER_DEPTH / water)))
    rmax = float(receiver.ranges.max()) or 1.0
    dr = knobs.dr
    if not env.is_range_dependent:
        dr = rmax
    elif dr is None:
        dr = range_step(env, frequency, rmax, c0=c0, n_pade=knobs.n_pade,
                        degree=numerator_degree(knobs.n_pade,
                                                knobs.damp_evanescent),
                        accuracy=accuracy, xi_min=xi_min, xi_max=xi_max)
    return MultimodalGrid(
        frequency=float(frequency), n_basis=int(n_basis), dr=float(dr),
        n_steps=sum(n for _, n in range_sections(env, rmax, float(dr))),
        absorber_top=absorber_top, zmax=float(zmax))
