"""Padé-error-based grid optimizer for the acoustic parabolic equation.

Reference
---------
Lytaev, M.S. (2023). *Mesh Optimization for the Acoustic Parabolic
Equation.* Journal of Marine Science and Engineering, 11(3), 496.
https://doi.org/10.3390/jmse11030496

The PE marches on a uniform ``(Δx, Δz)`` grid using a rational Padé
approximation of the propagator ``exp(ikΔx(√(1+ξ) − 1))``. This module:

* Splits the spectrum (:func:`_bands`) into an **accuracy band** — the
  water column's propagating components out to the wider of the caller's
  aperture and the seabed's critical angle, everything that carries energy
  to the far field — and a **stability band**, the rest of the medium's
  hull (Lytaev §4.1), held non-amplifying only. Scored on the whole hull,
  a hard rock seabed puts the branch point ``ξ = −1`` inside the interval
  and every grid is refused; scored on the aperture alone, a rock seabed
  (critical angle 51°) reads better than sand while measuring 3 dB rms
  worse at 1–5 km, its trapped modes between 30° and 51° unseen.
* Picks a reference sound speed ``c₀`` (:func:`optimal_c0`, Eq. 15 on the
  accuracy band) so that band straddles the Padé sweet spot ``ξ = 0``.
* Computes the Padé approximation error on the accuracy band and a
  Numerov vertical-FD error from ``Δz`` at that band's steepest component.
* Searches for the coarsest ``(Δx, Δz)`` whose total error stays under a
  user accuracy budget ``ε`` over ``n_steps = ⌈rmax/Δx⌉`` range steps.

``c₀`` is a user input; the optimizer picks ``(Δx, Δz)`` against that
value. It is the *algorithmic* expansion point of the parabolic equation
— the speed factored out as ``exp(ik₀x)`` — not a physical medium speed.
For the error-optimal ``c₀`` from Eq. 15, call :func:`optimal_c0`
explicitly and pass the result back in via the ``c0`` argument.

The Padé coefficients are derived numerically from the Taylor series of
``f(ξ) = exp(ikΔx(√(1+ξ)−1))`` so the same code handles any order
``[p/p]``. The diagonal ``[p/p]`` form is used because it is the standard
choice for one-way propagators (see Collins 1993). The Collins binaries
march that approximant with one accuracy row traded for the stability
constraint ``P(−3) = 0`` (``ns = 1``, ``epade``), whose per-step error on
the propagating band is 4–12× the pure ``[p/p]`` one scored here; at the
grids this module selects the Padé term is orders of magnitude under the
``Δz`` term, so the selection and the reported error are unchanged by it.

The score ``τ·n_steps`` bounds the accumulated error of the STEEPEST
scored component; the field error measured against Kraken on a 9 × 19
receiver grid is 3–10× below it (sand, silt, rock at 100–200 Hz), and the
near field — r ≲ 15·Δx, components steeper than the band — is outside it.

The receiver grid stays user-controlled — the optimizer reshapes only
the internal march grid.
"""

from __future__ import annotations

from collections import namedtuple
from typing import Optional, Tuple

import numpy as np

from uacpy.acoustic_signal._results import ResultTuple
from uacpy.core.exceptions import ConfigurationError

#: The Padé order ``[p/p]`` a default RAM run marches (``RAM(n_pade=)``) and
#: the grid functions here score by default, so a search answers RAM's own
#: question: Collins' sample deck ``np = 8`` (ram.pdf p.12, Fig. 2), the
#: ``[7/8]`` order of every table in Lytaev (2023), and the Acoustics
#: Toolbox's RAM writer (``Matlab/Slicer/write_ram_in.m:82``).
DEFAULT_N_PADE = 8

#: Source aperture (degrees) a default RAM run takes before its seabed term,
#: and the grid functions here score by default: the aperture of the worked
#: example in Lytaev (2023) §5.1 ("We will proceed from the maximum
#: propagation angle θmax = 30°"). Jensen et al. (*Computational Ocean
#: Acoustics*, Sect. 6.2.4) treat the aperture as application-dependent ("a
#: 20° equation for one application and a 30° equation for another").
DEFAULT_ANGLE_MAX_DEG = 30.0

#: Grid-accuracy target (the total budget ``max |τ · n_steps|``) a default
#: RAM run takes and the grid functions here score by default: the target of
#: every example in Lytaev (2023) §5.1, "In all the examples, target
#: accuracy ε is set to 10⁻³".
DEFAULT_RAM_ACCURACY = 1e-3


class GridChoice(ResultTuple, namedtuple('GridChoice', (
        'dr', 'dz', 'predicted_error', 'growth', 'c0', 'kz_max', 'alpha',
        'n_pade', 'xi_min', 'xi_max', 'xi_stab_min', 'xi_stab_max',
        'trapped_end_binds'))):
    """The ``(Δx, Δz)`` :func:`optimize_grid` chose (or scored), with the
    bands it was scored on: a named tuple with the package's result
    exports (``to_dict`` / ``to_xarray`` / ``to_netcdf``).

    Attributes
    ----------
    dr, dz : float
        Range and depth steps (m).
    predicted_error : float
        ``τ · n_steps`` at the grid.
    growth : float
        ``max |P/Q| − 1`` per step over the stability band outside the
        accuracy band; 0 when there is none.
    c0 : float
        The reference sound speed (m/s), echoed back.
    kz_max : float
        Vertical wavenumber (rad/m) of the steepest scored component.
    alpha : float
        The vertical-FD scheme parameter.
    n_pade : int
        The Padé order scored.
    xi_min, xi_max : float
        The accuracy band at ``c0``.
    xi_stab_min, xi_stab_max : float
        The stability band.
    trapped_end_binds : bool
        Whether the steepest scored component is the seabed's
        critical-angle mode.
    """

    __slots__ = ()

    def _field_units(self):
        return {'dr': 'm', 'dz': 'm', 'predicted_error': '', 'growth': '',
                'c0': 'm/s', 'kz_max': 'rad/m', 'alpha': '', 'n_pade': '',
                'xi_min': '', 'xi_max': '', 'xi_stab_min': '',
                'xi_stab_max': '', 'trapped_end_binds': ''}


class GrowthMargin(ResultTuple, namedtuple('GrowthMargin', (
        'floor', 'floor_leak', 'floor_xi', 'floor_excess', 'growth', 'leak',
        'xi', 'grazing_deg', 'excess'), defaults=(None,) * 5)):
    """How far a rams0.5 march sits from divergence
    (:func:`rams_growth_margin`): the rotation's own ``dr``-independent
    growth (``floor*``) and, for a given ``dr``, the step's (``None``
    without one). A named tuple with the package's result exports.

    Attributes
    ----------
    floor, floor_leak : float
        The rotation's growth (:func:`rotated_growth_floor`) and the seabed's
        leak (Np/m) at the steep component where their excess is largest.
    floor_xi : float
        That component's ``ξ``.
    floor_excess : float
        ``floor − leak/safety`` there; positive: no range step can cure it.
    growth, leak : float or None
        The step's amplification and the seabed's leak (Np/m) at the
        component where ``growth − leak/safety`` is largest.
    xi, grazing_deg : float or None
        That component's ``ξ`` and grazing angle (degrees).
    excess : float or None
        ``growth − leak/safety``; positive means the rule predicts
        divergence.
    """

    __slots__ = ()

    def _field_units(self):
        return {'floor': 'Np/m', 'floor_leak': 'Np/m', 'floor_xi': '',
                'floor_excess': 'Np/m', 'growth': 'Np/m', 'leak': 'Np/m',
                'xi': '', 'grazing_deg': '°', 'excess': 'Np/m'}


class GridInfeasibleError(ConfigurationError):
    """No ``(Δx, Δz)`` candidate meets :func:`optimize_grid`'s accuracy
    budget ``ε`` at the requested frequency, sound-speed band, aperture and
    range."""

# ─────────────────────────────────────────────────────────────────────────────
# Padé approximant of exp(ik·Δx·(√(1+ξ) − 1))
# ─────────────────────────────────────────────────────────────────────────────


def _propagator_taylor(dx: float, k0: float, n_terms: int) -> np.ndarray:
    """Maclaurin coefficients of ``f(ξ) = exp(ikΔx(√(1+ξ) − 1))`` to order
    ``n_terms-1``.

    Built by composition: ``√(1+ξ) − 1 = Σ_{j≥1} C(1/2, j) · ξ^j`` (binomial
    series of the square root, minus the constant term), then
    ``exp(ik·Δx·g(ξ))`` expanded via the ordinary series for ``exp``.
    """
    # Build g(ξ) = √(1+ξ) - 1 series via the binomial expansion.
    g = np.zeros(n_terms, dtype=complex)
    # Coefficient of ξ^j in √(1+ξ) is binomial(1/2, j) for j>=0; subtract
    # the j=0 term (which equals 1) to drop the "-1".
    coeff = 1.0
    for j in range(1, n_terms):
        # binomial(1/2, j) = binomial(1/2, j-1) · (1/2 - (j-1)) / j
        coeff = coeff * (0.5 - (j - 1)) / j
        g[j] = coeff
    # Convolve to compose: f = exp(α·g) where α = i·k₀·Δx.
    alpha = 1j * k0 * dx
    # Series for exp(α·g): use Cauchy product. f = sum_{m>=0} (α^m / m!) · g^m.
    f = np.zeros(n_terms, dtype=complex)
    f[0] = 1.0
    g_pow = np.zeros(n_terms, dtype=complex)
    g_pow[0] = 1.0
    fact = 1.0
    for m in range(1, n_terms):
        # g_pow ← g_pow * g (truncated to n_terms)
        new_pow = np.zeros(n_terms, dtype=complex)
        for i in range(n_terms):
            if g_pow[i] == 0:
                continue
            for j in range(1, n_terms - i):
                new_pow[i + j] += g_pow[i] * g[j]
        g_pow = new_pow
        fact *= m
        f += (alpha ** m / fact) * g_pow
        if not np.any(g_pow != 0):
            break
    return f


def _pade_pp(taylor: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """Diagonal ``[p/p]`` Padé approximant from Taylor coefficients.

    Solves the standard Padé linear system: given ``f(ξ) ≈ Σ c_k ξ^k``,
    find ``P, Q`` with ``deg P = deg Q = p`` and ``Q(0) = 1`` such that
    ``f · Q − P = O(ξ^{2p+1})``.

    Returns ``(P, Q)`` as length-``p+1`` arrays of polynomial coefficients
    in ascending degree order (``P[0] + P[1]ξ + … + P[p]ξ^p``).
    """
    if len(taylor) < 2 * p + 1:
        raise ConfigurationError(
            f"Need ≥ {2 * p + 1} Taylor coefficients for a [{p}/{p}] Padé; "
            f"got {len(taylor)}."
        )
    c = taylor[: 2 * p + 1]

    # The denominator coefficients q_1..q_p solve a Hankel-type system.
    # With Q(0) = 1, the matching equations of order p+1..2p give:
    #     sum_{j=1..p} c_{p+1-j+m} · q_j = -c_{p+1+m},   m = 0..p-1
    A = np.zeros((p, p), dtype=complex)
    b = np.zeros(p, dtype=complex)
    for m in range(p):
        for j in range(1, p + 1):
            A[m, j - 1] = c[p + 1 - j + m]
        b[m] = -c[p + 1 + m]
    q_rest = np.linalg.solve(A, b)
    Q = np.zeros(p + 1, dtype=complex)
    Q[0] = 1.0
    Q[1:] = q_rest

    # Numerator: P[m] = sum_{j=0..min(m,p)} c_{m-j} · q_j  for m=0..p.
    P = np.zeros(p + 1, dtype=complex)
    for m in range(p + 1):
        s = 0.0 + 0.0j
        for j in range(min(m, p) + 1):
            s += c[m - j] * Q[j]
        P[m] = s
    return P, Q


def _propagator_pade(dx: float, k0: float,
                     p: int) -> Tuple[np.ndarray, np.ndarray]:
    """``[p/p]`` Padé coefficients ``(P, Q)`` of one propagator step.

    A function of ``(dx, k0, p)`` alone. ``Δz`` reaches
    :func:`combined_error` through the spectral spread ``Δξ`` rather than
    through the approximant, so a whole ``Δz`` ladder scored at one ``Δx``
    shares a single build.
    """
    return _pade_pp(_propagator_taylor(dx, k0, n_terms=2 * p + 5), p)


def _eval_poly(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Horner evaluation of ``Σ coeffs[k] · x^k`` (ascending order)."""
    out = np.zeros_like(x, dtype=complex)
    for c in coeffs[::-1]:
        out = out * x + c
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Error functionals
# ─────────────────────────────────────────────────────────────────────────────


def numerov_error(
    dz: float, k0: float, angle_max_deg: float,
    alpha: float = 0.0, n_samples: int = 401,
    kz_max: Optional[float] = None,
) -> float:
    """Max FD error of the depth operator on ``k_z ∈ [-k₀ sin θ_max, 0]``,
    or on ``[-kz_max, 0]`` when ``kz_max`` (rad/m, the accuracy band's
    steepest component, :func:`_bands`) is given.

    ``angle_max_deg`` is in degrees, the unit of every angle of this
    module's public functions.

    Lytaev (2023), Eq. (13) — *Mesh Optimization for the Acoustic
    Parabolic Equation*, https://doi.org/10.3390/jmse11030496.
    For ``alpha = 0`` this is the standard 3-point second-order operator;
    ``alpha = 1/12`` is the 4th-order Numerov correction.

    Parameters
    ----------
    dz : float
        Depth step (m).
    k0 : float
        Reference wavenumber (rad/m).
    angle_max_deg : float
        Maximum propagation angle, in degrees.
    alpha : float, optional
        Operator correction; 1/12 is Numerov. Default 0.
    n_samples : int, optional
        Samples of the ``k_z`` interval. Default 401.
    kz_max : float, optional
        Steepest component (rad/m) of the accuracy band, in place of
        ``k0 sin(angle_max_deg)``.
    """
    return _numerov_error(dz, k0, np.deg2rad(float(angle_max_deg)),
                          alpha=alpha, n_samples=n_samples, kz_max=kz_max)


def _numerov_error(dz: float, k0: float, angle_max_rad: float, *,
                   alpha: float = 0.0, n_samples: int = 401,
                   kz_max: Optional[float] = None) -> float:
    """:func:`numerov_error` with the angle in radians."""
    if dz <= 0:
        return float("inf")
    kz_min = -(k0 * np.sin(angle_max_rad) if kz_max is None
               else float(kz_max))
    kz = np.linspace(kz_min, 0.0, n_samples)
    s = np.sin(0.5 * kz * dz)
    # Continuous: Δz²·k_z².  Discrete (with optional Numerov α):
    #   D_{Δz} e^{ikz·} → (1/Δz²)·(-4 sin² − α·16 sin⁴) · e^{ikz·}
    discrete_neg_kz2 = (-4.0 * s ** 2 - alpha * 16.0 * s ** 4) / (dz ** 2)
    # Compare with exact -k_z².
    return float(np.max(np.abs(discrete_neg_kz2 - (-(kz ** 2)))))


# How much the Padé operator may exceed unit modulus on the evanescent part of
# the spectrum before the candidate grid is rejected. A proper Padé
# approximation of the square-root propagator is non-amplifying there; the
# slack absorbs rounding only.
_EVANESCENT_GROWTH_TOL = 1e-9


def _step_error(
    dx: float, dz: float, k0: float, p: int,
    xi_min: float, xi_max: float,
    angle_max_rad: float, alpha: float = 0.0,
    n_xi: int = 161, n_offsets: int = 5,
    pade: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    kz_max: Optional[float] = None,
    xi_stab_min: Optional[float] = None,
    xi_stab_max: Optional[float] = None,
) -> Tuple[float, float]:
    """``(τ, growth)`` of one step. τ(Δx, Δz) is the worst case of
    ``|f(ξ₁) - P(ξ₂)/Q(ξ₂)|`` over ``ξ₁ ∈ [ξ_min, ξ_max]``, ``|ξ₂-ξ₁| ≤ Δξ``
    where ``Δξ = h(Δz)/k₀²`` is the discretisation-induced wander of ``ξ``;
    growth is ``max |P/Q| − 1`` over the stability band outside the
    accuracy band (``0`` when there is none).

    ``angle_max_rad`` is in radians (passed to :func:`_numerov_error`,
    together with ``kz_max`` when given).
    ``xi_stab_min`` / ``xi_stab_max`` widen the sampled interval to the
    stability band (:func:`_bands`), on which the approximant is not held
    to ``f``: its evanescent part (``ξ < −1``) only has to be
    non-amplifying, the test below. Left ``None`` the accuracy band is the
    whole interval, and its own evanescent part, if any, is the part tested.

    Lytaev (2023), τ formula above Eq. (14) —
    https://doi.org/10.3390/jmse11030496. The discretisation spread
    forces the Padé operator (which is built around ξ = 0) to remain
    accurate not just on ``[ξ_min, ξ_max]`` but at all *nearby* points
    too — the propagator is phase-sensitive in ξ, so a small ξ shift
    can rotate the complex value substantially.

    ``pade`` accepts an already-built ``(P, Q)`` from
    :func:`_propagator_pade`, which is how :func:`optimize_grid` keeps the
    build out of its Δz ladder. It must have been built at this call's
    ``(dx, k0, p)``; ``None`` builds it here.
    """
    h = _numerov_error(dz, k0, angle_max_rad, alpha=alpha, kz_max=kz_max)
    delta_xi = h / (k0 ** 2)

    # Depends only on (dx, k0, p) — see _propagator_pade.
    P, Q = _propagator_pade(dx, k0, p) if pade is None else pade

    lo = xi_min if xi_stab_min is None else min(float(xi_stab_min), xi_min)
    hi = xi_max if xi_stab_max is None else max(float(xi_stab_max), xi_max)
    xi1_grid = np.linspace(lo, hi, n_xi)
    # The accuracy band itself, sampled at its ends whatever the spacing.
    in_band = (xi1_grid >= xi_min) & (xi1_grid <= xi_max)
    if xi_stab_min is not None or xi_stab_max is not None:
        xi1_grid = np.concatenate([xi1_grid, [xi_min, xi_max]])
        in_band = np.concatenate([in_band, [True, True]])
    if delta_xi > 0:
        offsets = np.linspace(-delta_xi, delta_xi, n_offsets)
    else:
        offsets = np.array([0.0])

    # Exact propagator at ξ₁, on the COMPLEX branch. ξ drops below -1 over the
    # evanescent part of the angular spectrum, which the auto grid reaches
    # whenever sin(angle_max_deg) > sqrt(2)·c_min/c_max — with the shipped 30°
    # default, any seabed faster than ~2.83× the water speed (basalt, granite,
    # limestone under a slope). A REAL sqrt returns NaN there, `abs(NaN - pq)`
    # is NaN, and `NaN > err_max` is False, so err_max would keep its 0.0
    # initialiser and EVERY candidate grid score a perfect zero: optimize_grid
    # would take the coarsest rung of both ladders (dx = rmax/2,
    # dz = DZ_MAX), a march measured 360 dB rms from Scooter under a logged
    # "predicted error 0.00e+00". The complex branch evaluates the evanescent
    # propagator exp(-k0·dx·|Im√|) that belongs there.
    f_xi1 = np.exp(1j * k0 * dx
                   * (np.sqrt((1.0 + xi1_grid).astype(complex)) - 1.0))
    # Accuracy is required only where the propagator OSCILLATES (ξ ≥ -1).
    # Below that it decays, those components never reach the receiver, and
    # demanding the Padé reproduce them rejects grids that solve the problem
    # correctly — measured on a basalt seabed (c_max/c_min = 3.5),
    # dx = 10 m / dz = 0.05 m matches Scooter to 1.77 dB rms while a
    # whole-interval test scores it unusable. What the scheme must not do in
    # the evanescent band is AMPLIFY, so that part is checked for stability
    # instead of accuracy.
    propagating = xi1_grid >= -1.0
    scored = propagating & in_band
    err_max = 0.0
    growth = 0.0
    for off in offsets:
        xi2 = xi1_grid + off
        pq = _eval_poly(P, xi2) / _eval_poly(Q, xi2)
        if scored.any():
            m = float(np.max(np.abs(f_xi1 - pq)[scored]))
            if not np.isfinite(m):
                # A non-finite score must never read as "no error" — that is
                # exactly what let the coarsest grid look perfect. Report the
                # candidate as unusable so the search rejects it; if every
                # candidate is unusable, optimize_grid raises rather than
                # returning a grid nothing vouched for.
                return float('inf'), float('inf')
            if m > err_max:
                err_max = m
        if not propagating.all():
            # Measured 1.000000 for every candidate on the basalt case, so
            # this is a safety net rather than a discriminator: a Padé that
            # grew the evanescent spectrum would blow the march up.
            g = float(np.max(np.abs(pq[~propagating])))
            if not np.isfinite(g) or g > 1.0 + _EVANESCENT_GROWTH_TOL:
                return float('inf'), float('inf')
        if not scored.all():
            # The propagating part outside the aperture is damped or garbled
            # by design (Collins' ns constraint): the Padé approximant's
            # precision falls away from ξ = 0 and "a stable numerical scheme
            # should suppress the waves with wave numbers outside the desired
            # segment" (Lytaev 2022, §4.1, §5.2); reported, not thresholded.
            g = float(np.max(np.abs(pq[~scored])))
            growth = float('inf') if not np.isfinite(g) else max(growth, g - 1.0)
    return err_max, growth


def combined_error(
    dx: float, dz: float, k0: float, n_pade: int,
    xi_min: float, xi_max: float,
    angle_max_deg: float, alpha: float = 0.0,
    n_xi: int = 161, n_offsets: int = 5,
    pade: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    kz_max: Optional[float] = None,
    xi_stab_min: Optional[float] = None,
    xi_stab_max: Optional[float] = None,
) -> float:
    """Per-step error τ(Δx, Δz) of a PE march step: the worst case of
    ``|f(ξ₁) − P(ξ₂)/Q(ξ₂)|`` over the accuracy band ``[xi_min, xi_max]``
    widened by the depth operator's spread (Lytaev 2023, τ formula above
    Eq. 14 — https://doi.org/10.3390/jmse11030496).

    Parameters
    ----------
    dx, dz : float
        Range and depth steps (m).
    k0 : float
        Reference wavenumber (rad/m).
    n_pade : int
        Padé order.
    xi_min, xi_max : float
        The accuracy band of ``ξ``.
    angle_max_deg : float
        Maximum propagation angle, in degrees.
    alpha : float, optional
        Depth-operator correction; 1/12 is Numerov. Default 0.
    n_xi, n_offsets : int, optional
        Samples of the band and of the ``ξ`` spread. Defaults 161 and 5.
    pade : (ndarray, ndarray), optional
        A ``(P, Q)`` already built at ``(dx, k0, n_pade)``; ``None`` builds it.
    kz_max : float, optional
        Steepest component (rad/m) of the band, in place of
        ``k0 sin(angle_max_deg)``.
    xi_stab_min, xi_stab_max : float, optional
        The stability band, on which the approximant must not amplify;
        ``None`` takes the accuracy band.
    """
    return _step_error(
        dx, dz, k0, n_pade, xi_min, xi_max, np.deg2rad(float(angle_max_deg)),
        alpha=alpha, n_xi=n_xi, n_offsets=n_offsets, pade=pade,
        kz_max=kz_max, xi_stab_min=xi_stab_min, xi_stab_max=xi_stab_max)[0]


# ─────────────────────────────────────────────────────────────────────────────
# Spectral bands and the reference sound speed (Eq. 15)
# ─────────────────────────────────────────────────────────────────────────────


def _bands(
    c0: float, c_min: float, c_max: float, angle_max_deg: float,
    c_min_all: Optional[float] = None, c_max_all: Optional[float] = None,
) -> dict:
    """The two ``ξ`` bands scored at ``c₀`` (``angle_max_deg`` in **degrees**;
    ``c_min`` / ``c_max`` the water column, ``c_min_all`` / ``c_max_all``
    the whole domain, default the water bounds).

    Accuracy band ``[xi_min, xi_max]``: ``(c₀/c_min)² − 1`` down to the
    lower of Lytaev §4.1's aperture end ``−sin²θ + (c₀/c_max)² − 1`` and
    the trapped-mode end ``(c₀/c_max_all)² − 1`` — the component grazing
    the fastest medium at its critical angle (``trapped_end_binds``; this
    end is uacpy guidance, measured as the module docstring states).
    Stability band ``[xi_stab_min, xi_stab_max]``: the whole medium's hull
    with the aperture term. ``kz_max_over_k0``: the steepest scored
    component's vertical wavenumber over ``k₀`` — ``sin θ`` while the
    aperture binds, the critical-angle component's in the slowest water
    otherwise.
    """
    c0, c_min, c_max = float(c0), float(c_min), float(c_max)
    c_min_all = c_min if c_min_all is None else min(float(c_min_all), c_min)
    c_max_all = c_max if c_max_all is None else max(float(c_max_all), c_max)
    sin2 = np.sin(np.deg2rad(float(angle_max_deg))) ** 2
    xi_aperture = -sin2 + (c0 / c_max) ** 2 - 1.0
    xi_trapped = (c0 / c_max_all) ** 2 - 1.0
    trapped = bool(xi_trapped < xi_aperture)
    kz2 = (c0 / c_min) ** 2 - (c0 / c_max_all) ** 2 if trapped else sin2
    xi_min, xi_max = min(xi_aperture, xi_trapped), (c0 / c_min) ** 2 - 1.0
    return dict(
        xi_min=float(xi_min), xi_max=float(xi_max),
        xi_stab_min=float(min(-sin2 + (c0 / c_max_all) ** 2 - 1.0, xi_min)),
        xi_stab_max=float(max((c0 / c_min_all) ** 2 - 1.0, xi_max)),
        kz_max_over_k0=float(np.sqrt(max(kz2, 0.0))),
        trapped_end_binds=trapped,
    )


def optimal_c0(c_min: float, c_max: float, angle_max_deg: float,
               c_max_all: Optional[float] = None) -> float:
    """Picks ``c₀`` so the accuracy band centres on the Padé sweet spot
    ``ξ = 0``: Lytaev (2023) Eq. (15) — *Mesh Optimization for the Acoustic
    Parabolic Equation*, https://doi.org/10.3390/jmse11030496 — on
    whichever end bounds the band (:func:`_bands`).

    ``angle_max_deg`` is in **degrees**. ``c_min`` / ``c_max`` bound the water
    column; a seabed ``c_max_all`` faster than ``c_max`` adds the trapped
    end's own symmetric solution (``ξ_min = −ξ_max`` there: Eq. 15 of
    ``(c_min, c_max_all)`` at zero aperture), and the candidate leaving the
    band's larger ``|ξ|`` smaller wins — 1591 m/s on 1500 m/s water over
    sand (1600), 2047 m/s over hard rock (5500).

    Parameters
    ----------
    c_min, c_max : float
        Water-column speed bounds (m/s).
    angle_max_deg : float
        Maximum propagation angle, in degrees.
    c_max_all : float, optional
        The fastest speed (m/s) anywhere, a seabed included.
    """
    def eq15(c_hi, theta):
        s2 = np.sin(np.deg2rad(float(theta))) ** 2
        return float(c_min * c_hi * np.sqrt((2.0 + s2) / (c_min ** 2 + c_hi ** 2)))

    candidates = [eq15(c_max, angle_max_deg)]
    if c_max_all is not None and float(c_max_all) > float(c_max):
        candidates.append(eq15(float(c_max_all), 0.0))

    def half_width(c0):
        b = _bands(c0, c_min, c_max, angle_max_deg, c_max_all=c_max_all)
        return max(abs(b['xi_min']), abs(b['xi_max']))

    return min(candidates, key=half_width)


# ─────────────────────────────────────────────────────────────────────────────
# Main optimizer
# ─────────────────────────────────────────────────────────────────────────────

# Bounds of the Δz search ladder (m) and the geometric ratio both ladders
# use: search bounds, uacpy guidance.
DZ_MIN = 0.01
DZ_MAX = 5.0
LADDER_RATIO = 1.5

#: Depth steps per wavelength at the fine end of the Δz ladder when that is
#: finer than :data:`DZ_MIN` (above 750 Hz in 1500 m/s water). 0.01 m is
#: λ/30 at 5 kHz and λ/15 at 10 kHz, where no grid met even the loosest
#: budget on a 100 m sand channel to 2 km; the grids found once the ladder
#: reached λ/200 were λ/65 (5 kHz) and λ/90 (10 kHz).
DZ_LADDER_STEPS_PER_WAVELENGTH = 200.0

#: The fine end of the Δx ladder: a range step of one eighth of the
#: reference wavelength ``c0/f``, never below 0.5 m; the ladder rises from
#: there to half the range (uacpy guidance: the search scores every rung, so
#: the end only bounds where it starts).
DX_LADDER_STEPS_PER_WAVELENGTH = 8.0
DX_LADDER_MIN = 0.5


def dz_ladder_end(frequency: float, c_min: float) -> float:
    """The fine end (m) of the Δz search ladder: :data:`DZ_MIN`, or
    ``λ/`` :data:`DZ_LADDER_STEPS_PER_WAVELENGTH` at the slowest speed
    ``c_min`` when that is finer."""
    return min(DZ_MIN, float(c_min) / (max(float(frequency), 1.0)
                                       * DZ_LADDER_STEPS_PER_WAVELENGTH))


def _ladder(low: float, high: float) -> list:
    """Geometric ladder from ``low`` to ``high``, coarsest first."""
    rungs = []
    v = float(low)
    while v <= high:
        rungs.append(v)
        v *= LADDER_RATIO
    rungs.append(float(high))
    return sorted(set(rungs), reverse=True)


def optimize_grid(
    *,
    frequency: float,
    c_min: float,
    c_max: float,
    rmax: float,
    c0: float,
    angle_max_deg: float = DEFAULT_ANGLE_MAX_DEG,
    eps: float = DEFAULT_RAM_ACCURACY,
    n_pade: int = DEFAULT_N_PADE,
    alpha: float = 0.0,
    tau_cache: Optional[dict] = None,
    c_min_all: Optional[float] = None,
    c_max_all: Optional[float] = None,
    grid: Optional[Tuple[float, float]] = None,
) -> GridChoice:
    """Find the coarsest ``(Δx, Δz)`` whose accumulated error stays under
    ``ε`` over ``⌈rmax/Δx⌉`` march steps for the given ``c₀`` — or, with
    ``grid=(dr, dz)``, score that pair instead of searching.

    The search sees Lytaev's error model only. RAM applies its own
    stability floors and array caps to the returned ``Δz`` afterwards and
    re-reports the accuracy of the grid it actually marches through the
    ``grid`` form, so a search's ``predicted_error`` describes the
    unadjusted pair.

    Parameters
    ----------
    frequency, c_min, c_max : float
        Operating frequency (Hz) and the slowest / fastest sound speeds
        of the water column (m/s) — the medium of the accuracy band.
    c_min_all, c_max_all : float, optional
        Slowest / fastest sound speeds anywhere in the domain, seabed
        included, bounding the stability band (:func:`_bands`).
        Default: the water bounds, i.e. one band as in Lytaev §4.1.
    rmax : float
        Maximum range (m) the PE will march to.
    c0 : float
        Reference sound speed (m/s). The RAM wrapper resolves its
        default via :func:`optimal_c0` before calling in here; pass any
        pinned user value through unchanged.
    angle_max_deg : float
        Maximum propagation angle in **degrees**. Default
        :data:`DEFAULT_ANGLE_MAX_DEG` (30°, Lytaev 2023 §5.1).
    eps : float
        Total accuracy budget (max ``|τ · n_steps|``). Default
        :data:`DEFAULT_RAM_ACCURACY` (1e-3, Lytaev 2023 §5.1).
        Unused with ``grid``.
    n_pade : int
        Padé order ``p`` of the ``[p/p]`` approximant. Default
        :data:`DEFAULT_N_PADE` (8), the order a default RAM run marches.
    alpha : float
        Vertical-FD scheme parameter. ``0.0`` = standard second-order
        tridiagonal (rams0.5 / ramsurf1.5). ``1/12`` = 4th-order Numerov
        (Lytaev's enhancement, which no Collins binary marches).
    tau_cache : dict, optional
        Memo for the per-step error τ(Δx, Δz), shareable across calls. τ is
        a property of the grid and the medium; ``eps`` is only the threshold
        it is compared against, so RAM's ε-relaxation ladder
        (``ram._grid.optimize_grid_relaxing``) otherwise rescores an identical
        candidate set on every retry. Each key carries every input τ depends
        on, so a cache handed to a call with different physics misses rather
        than answering from the wrong medium. This is **not** a search knob:
        the ``(Δx, Δz)`` selected and its ``predicted_error`` are the same
        values with the cache as without.
    grid : (float, float), optional
        A ``(dr, dz)`` to score in place of the ladders; the result then
        describes that pair whatever its error (``inf`` when unusable).
        With one of the two ``None`` the other is held and only the
        ``None`` one is searched on its ladder under ``eps``: the coarsest
        ``dz`` for a given ``dr`` (``(dr, None)``), or ``dr`` for a given
        ``dz`` (``(None, dz)``).

    Returns
    -------
    GridChoice
        The grid, its ``predicted_error`` and ``growth``, and the bands it
        was scored on (attribute access: ``choice.dr``).

    Raises
    ------
    GridInfeasibleError
        If no candidate ``(Δx, Δz)`` meets the accuracy budget (a
        :class:`~uacpy.core.exceptions.ConfigurationError`). The message
        states the search, not a remedy: RAM catches it to relax ``ε`` /
        ``θ_max`` and raises its own ``ConfigurationError`` when the whole
        ladder fails.
    """
    c0_use = float(c0)
    k0 = 2.0 * np.pi * frequency / c0_use
    angle_max_rad = np.deg2rad(float(angle_max_deg))
    bands = _bands(c0_use, c_min, c_max, angle_max_deg,
                   c_min_all=c_min_all, c_max_all=c_max_all)
    xi_min, xi_max = bands['xi_min'], bands['xi_max']
    xi_stab_min, xi_stab_max = bands['xi_stab_min'], bands['xi_stab_max']
    kz_max = k0 * bands.pop('kz_max_over_k0')

    # Candidate ladders, scanned in full; the pair maximising ``dx·dz``
    # among those inside the budget wins.
    dx_top = rmax * 0.5
    held = (None, None) if grid is None else tuple(grid)
    score_only = None not in held
    dx_candidates = ([float(held[0])] if held[0] is not None else
                     _ladder(max(DX_LADDER_MIN, c0_use / frequency
                                 / DX_LADDER_STEPS_PER_WAVELENGTH), dx_top))
    if held[1] is not None:
        dz_candidates = [float(held[1])]
    else:
        # The ladder deliberately runs below any caller's own Δz floor. Floors
        # are applied to the RESULT (RAM's ``c_min/(15 f)`` cost floor,
        # ``ram._grid.compute_grid_lytaev``), so a rung under the floor still
        # selects a marchable grid once floored — and flooring the ladder
        # instead was measured to make the marched field WORSE, because the
        # extra ε relaxation it forces licenses a coarser Δx (800 Hz over 2 km
        # moved further from a converged ramgeo march). What the caller must
        # not do is report this search's ε as the marched grid's accuracy; RAM
        # rescores that grid and reports both.
        dz_candidates = _ladder(dz_ladder_end(frequency, c_min), DZ_MAX)

    cache = {} if tau_cache is None else tau_cache

    best = None
    best_product = -1.0
    for dx in dx_candidates:
        n_steps = int(np.ceil(rmax / dx))
        # One Padé build per Δx instead of one per (Δx, Δz): the approximant
        # is a function of (dx, k0, n_pade) alone (:func:`_propagator_pade`), while
        # the ladder below moves only Δz. Built lazily so a retry whose whole
        # Δz ladder is already memoised builds nothing.
        pade = None
        for dz in dz_candidates:
            key = (dx, dz, k0, n_pade, xi_min, xi_max, xi_stab_min, xi_stab_max,
                   kz_max, alpha)
            scored = cache.get(key)
            if scored is None:
                if pade is None:
                    pade = _propagator_pade(dx, k0, n_pade)
                scored = cache[key] = _step_error(
                    dx, dz, k0, n_pade, xi_min, xi_max, angle_max_rad, alpha=alpha,
                    pade=pade, kz_max=kz_max,
                    xi_stab_min=xi_stab_min, xi_stab_max=xi_stab_max,
                )
            tau, growth = scored
            total = tau * n_steps
            if score_only or total < eps:
                product = dx * dz
                if product > best_product:
                    best_product = product
                    best = dict(
                        dr=float(dx), dz=float(dz),
                        predicted_error=float(total), growth=float(growth),
                    )
    if best is None:
        # RAM catches this to walk its ε / θ_max relaxation ladder.
        raise GridInfeasibleError(
            f"No (Δx, Δz) candidate satisfies ε={eps:.2e} for "
            f"f={frequency:.1f} Hz, c₀={c0_use:.0f} m/s, θ_max={float(angle_max_deg):.1f}°, "
            f"rmax={rmax:.0f} m on the accuracy band "
            f"ξ ∈ [{xi_min:.3f}, {xi_max:.3f}] with the Δz ladder "
            f"[{dz_ladder_end(frequency, c_min):.3g}, {DZ_MAX:g}] m and "
            f"the Δx ladder "
            f"[{dx_candidates[-1]:.3g}, {dx_top:.3g}] m."
        )
    return GridChoice(
        c0=c0_use, kz_max=float(kz_max), alpha=float(alpha), n_pade=int(n_pade),
        **bands, **best,
    )


def grid_error(
    *,
    dr: float,
    dz: float,
    frequency: float,
    c_min: float,
    c_max: float,
    rmax: float,
    c0: float,
    angle_max_deg: float = DEFAULT_ANGLE_MAX_DEG,
    n_pade: int = DEFAULT_N_PADE,
    alpha: float = 0.0,
    tau_cache: Optional[dict] = None,
    c_min_all: Optional[float] = None,
    c_max_all: Optional[float] = None,
) -> float:
    """Accumulated Padé error ``τ · n_steps`` at an arbitrary ``(dr, dz)``:
    :func:`optimize_grid`'s ``predicted_error`` for ``grid=(dr, dz)``.

    Parameters
    ----------
    dr, dz : float
        The range and depth steps (m).
    frequency, c_min, c_max, rmax, c0 : float
        As in :func:`optimize_grid`.
    angle_max_deg, n_pade, alpha, tau_cache, c_min_all, c_max_all : optional
        As in :func:`optimize_grid` (``angle_max_deg`` in degrees; ``n_pade``
        default :data:`DEFAULT_N_PADE`, RAM's own order).
    """
    return optimize_grid(
        frequency=frequency, c_min=c_min, c_max=c_max, rmax=rmax, c0=c0,
        angle_max_deg=angle_max_deg, n_pade=n_pade, alpha=alpha,
        tau_cache=tau_cache, c_min_all=c_min_all, c_max_all=c_max_all,
        grid=(dr, dz)).predicted_error


def rams_dz_shear_cap(c_shear_min: float, frequency: float,
                      per_wavelength: float = 14.0) -> float:
    """Upper bound on ``Δz`` for the rams0.5 elastic march: the shear
    wavelength must be resolved, so ``Δz <= λ_s / per_wavelength``.

    Collins (1991), JASA 89(3) 1050-1057 — the higher-order-Padé elastic PE
    rams0.5 implements — states the grid of all four of its worked examples,
    and ``λ_s/Δz`` is 85 (ex. A), 24 (B), **14** (C) and 64 (D). 14 is the
    coarsest grid the author himself uses, so it is the coarsest value with a
    citation behind it; anything coarser rests on measurement alone.

    Measured against OASES (wavenumber integration, exact for these
    range-independent elastic half-spaces) on example D's own environment and
    on a 50 Hz shelf case: ``λ_s/14`` gives 0.81 dB and 3.58 dB, while
    ``0.55 λ_s`` gives 134 dB and 141 dB, the march having diverged.

    Returns ``0`` for fluid envs (``c_shear_min == 0``).

    Parameters
    ----------
    c_shear_min : float
        Slowest shear speed (m/s); 0 for a fluid environment.
    frequency : float
        Frequency (Hz).
    per_wavelength : float, optional
        Depth steps per shear wavelength. Default 14.
    """
    if c_shear_min <= 0:
        return 0.0
    return float(c_shear_min / (per_wavelength * max(frequency, 1.0)))


# ── rams0.5's rotated Crank-Nicolson range step: amplification, and the
#    range step it can march without diverging ─────────────────────────────
#
# With ``irot = 1`` rams0.5 does not march the split-step Padé exponential
# scored above. ``rpade`` (``third_party/ramsurf/rams0.5.f:859-892``) rotates
# the branch cut of the square root by ``theta`` (Milinazzo, Zala & Brooke
# 1997) and then takes ONE Crank-Nicolson step per Padé term,
# ``(1 + pd1·ξ)/(1 + pd2·ξ)`` with ``pd1,2 = rot2 ± ½ i k0 dr rot1``. The
# rotated square root itself maps the propagating band to |·| ≤ 1 + 4e-4
# (θ = 45°, np = 6) and the evanescent band ξ < −1 to |·| < 1: it is stable.
# The Crank-Nicolson step of it is not: its modulus error grows as
# ``(k0 dr)³`` for small ``k0 dr`` and peaks on the steep propagating
# components just above cutoff, ξ ≈ −0.9 (grazing ≈ 70°), where one step
# multiplies the component by ``G = 1.015`` at ``k0 dr = 4`` and ``1.05`` at
# ``6``. Whether the march diverges is then a race per metre between that
# growth and the physical loss of those steep components, which leave the
# water column on every bottom bounce: the seabed's reflection loss at their
# grazing angle, once per ``2h/tan θ`` of range. Measured on a 100 m sand
# channel (1700 m/s, 1.8 g/cm³, 0.5 dB/λ, c_s = 300 m/s): every grid whose
# growth rate was under the leak rate ran (1 kHz at dr = 1 m, 1.5 kHz at
# 0.5 m, 2 kHz at 0.25 m; over 50 m, 1 kHz at 1.5 m) and every grid above it
# returned a field that had blown up within the first 500 m (1.5 kHz at 1 m,
# 2 kHz at 0.5 m); the channel's 5 kHz grids are refused by rams0.5's
# depth-slot bound (50 856 slots against mz = 40 004). Scored with the leak
# below (np = 6, θ = 45°, c0 = 1591 m/s), the growth/leak ratio is at most
# 1.06 on every grid that ran and at least 1.90 on every grid that
# diverged, so the fluid-Rayleigh leak estimate places the threshold where
# it was measured. On a 200 m channel 1 kHz at dr = 1 m diverged (ratio
# 1.90), as the halved leak rate predicts. At np = 8, the RAM default, the same channel was
# marched again against a converged dr = 0.2 m run (a grid counted as growing
# when its field 1.5-2 km out read more than 6 dB louder than that run's):
# every grid at a growth/leak ratio up to 0.96 ran and every grid from 1.16
# up grew (1.5 kHz at 1 m, 2 kHz at 0.5 m, 1 kHz at 1 m in 200 m of water),
# so the same threshold and safety hold at the higher order, which lowers
# the growth itself (2 kHz at 0.4 m: ratio 1.26 at np = 6, 0.05 at np = 8).
# The rule replaces neither the
# λ/5 accuracy cap nor the shear dz cap; it binds where they do not — at
# high frequency and in deep water, where a fixed fraction of a wavelength
# lets the growth rate (∝ k0 at fixed k0·dr) outrun the leak. The leak
# estimate is the fluid-fluid Rayleigh coefficient with the seabed's
# attenuation; shear conversion only adds loss, so the estimate is
# conservative on an elastic seabed. ``safety`` halves the leak the rule may
# lean on, which leaves every measured grid on the side it was observed on
# with a factor of 2 in hand (uacpy guidance).
#
# ``ξ`` is measured against the PE reference k0 = ω/c0 throughout (the
# operator rams0.5 steps is ``X = (k_r/k0)² − 1``), so a component's
# horizontal wavenumber against the WATER's is ``k_r/k_w = √(1+ξ)·c_w/c0``
# and the seabed's critical angle sits at ``ξ = (c0/c_s)² − 1``. The two
# coincide with the water-referenced forms only when c0 = c_w; the default
# c0 (Lytaev's Eq. 15) is above the water speed over any fast seabed.
RAMS_STABILITY_SAFETY = 2.0
_RAMS_XI_GRID = np.linspace(-0.999, -1e-3, 2000)


def rotated_pade_coefficients(n_pade: int, rams_rotation_angle_deg: float):
    """``(rot1, rot2, rot0)`` of rams0.5's ``rpade`` — the rotated
    rational-linear square root ``√(1+ξ) ≈ rot0 + Σ rot1 ξ/(1 + rot2 ξ)``
    (``rams0.5.f:859-892``, before the Crank-Nicolson step is folded in).

    Parameters
    ----------
    n_pade : int
        Padé order.
    rams_rotation_angle_deg : float
        Rotation angle (deg).
    """
    tfact = np.exp(-1j * np.deg2rad(float(rams_rotation_angle_deg)) / 2.0)
    den = float(2 * int(n_pade) + 1)
    rot0 = 1.0 + 0.0j
    rot1, rot2 = [], []
    for j in range(1, int(n_pade) + 1):
        pade1 = (2.0 / den) * np.sin(j * np.pi / den) ** 2
        pade2 = np.cos(j * np.pi / den) ** 2
        shift = 1.0 + pade2 * (tfact ** 2 - 1.0)
        rot1.append(tfact * pade1 / shift ** 2)
        rot2.append(tfact ** 2 * pade2 / shift)
        rot0 += pade1 * (tfact ** 2 - 1.0) / shift
    return np.array(rot1), np.array(rot2), complex(rot0 / tfact)


def rotated_cn_growth(xi, k0: float, dr: float, n_pade: int,
                      rams_rotation_angle_deg: float) -> np.ndarray:
    """Per-metre amplification ``ln|G(ξ)| / dr`` (Np/m) of one rams0.5 range
    step on the spectral component ``ξ = (k_r/k0)² − 1``: the product of the
    ``n_pade`` Crank-Nicolson factors ``(1 + pd1 ξ)/(1 + pd2 ξ)`` and the
    carrier ``g0 = exp(i k0 dr rot0)`` (``rams0.5.f:780-850, 848-851``).
    Positive is growth. Vectorised over ``xi``.

    Parameters
    ----------
    xi : array_like
        Spectral components ``ξ = (k_r/k0)² − 1``.
    k0 : float
        Reference wavenumber (rad/m).
    dr : float
        Range step (m).
    n_pade : int
        Padé order.
    rams_rotation_angle_deg : float
        Rotation angle (deg).
    """
    xi = np.asarray(xi, dtype=float)
    rot1, rot2, rot0 = rotated_pade_coefficients(n_pade, rams_rotation_angle_deg)
    s = 0.5j * float(k0) * float(dr)
    log_g = np.full(xi.shape, np.log(abs(np.exp(1j * float(k0) * float(dr)
                                                    * rot0))))
    for a, b in zip(rot1, rot2):
        log_g += np.log(np.abs((1.0 + b * xi + s * a * xi)
                               / (1.0 + b * xi - s * a * xi)))
    return log_g / float(dr)


def rotated_growth_floor(xi, k0: float, n_pade: int,
                         rams_rotation_angle_deg: float) -> np.ndarray:
    """The part of :func:`rotated_cn_growth` no range step removes: the
    per-metre amplification ``−k0·Im s(ξ)`` (Np/m) of the rotated square
    root ``s(ξ)`` itself, which is what the Crank-Nicolson step converges
    to as ``dr → 0``. It scales with ``k0 = 2πf/c0``; at 1 kHz and
    c0 = 1500 m/s, θ = 45°, it peaks just above cutoff at 3.9e-4 Np/m with
    np = 6 (ξ ≈ −0.89) and 2.4e-4 with np = 8 (ξ ≈ −0.93) — a rotation that
    maps the steepest propagating components slightly into the lower
    half-plane — and it stays below 1e-6 Np/m at θ ≤ 20° (2.8e-7 at 20°).

    Parameters
    ----------
    xi : array_like
        Spectral components ``ξ = (k_r/k0)² − 1``.
    k0 : float
        Reference wavenumber (rad/m).
    n_pade : int
        Padé order.
    rams_rotation_angle_deg : float
        Rotation angle (deg).
    """
    xi = np.asarray(xi, dtype=float)
    rot1, rot2, rot0 = rotated_pade_coefficients(n_pade, rams_rotation_angle_deg)
    s = rot0 + sum(a * xi / (1.0 + b * xi) for a, b in zip(rot1, rot2))
    return -float(k0) * s.imag


def seabed_leak_rate(xi, *, c0: float, water_sound_speed: float,
                     water_density: float, seabed_sound_speed: float,
                     seabed_density: float,
                     seabed_attenuation: float,
                     depth: float) -> np.ndarray:
    """Per-metre loss (Np/m) of the steep component ``ξ`` to the seabed of a
    ``depth`` m channel: the fluid-fluid Rayleigh reflection loss at its
    grazing angle, paid once per bottom-bounce cycle ``2·depth/tan θ``.
    ``ξ = (k_r/k0)² − 1`` with ``k0 = ω/c0``, so the grazing angle in the
    water is ``arccos(√(1+ξ)·c_w/c0)``. Components at or below grazing 0
    (``ξ`` above the water band) return 0.

    Parameters
    ----------
    xi : array_like
        Spectral components ``ξ = (k_r/k0)² − 1``.
    c0 : float
        PE reference sound speed (m/s).
    water_sound_speed : float
        Water sound speed (m/s) at the seabed.
    water_density : float
        Water density (g/cm³).
    seabed_sound_speed : float
        Seabed compressional speed (m/s).
    seabed_density : float
        Seabed density (g/cm³).
    seabed_attenuation : float
        Seabed attenuation (dB/wavelength).
    depth : float
        Water depth (m).
    """
    from uacpy.core.acoustics import reflection_coeff
    xi = np.asarray(xi, dtype=float)
    kr_over_kw = (np.sqrt(np.clip(1.0 + xi, 0.0, None))
                  * float(water_sound_speed) / float(c0))
    grazing = np.arccos(np.clip(kr_over_kw, 0.0, 1.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.abs(reflection_coeff(
            np.rad2deg(grazing),
            sound_speed=float(seabed_sound_speed),
            density=float(seabed_density),
            attenuation=float(seabed_attenuation),
            water_sound_speed=float(water_sound_speed),
            water_density=float(water_density)))
        leak = -np.log(np.clip(r, 1e-12, 1.0)) * np.tan(grazing) / (2.0 * float(depth))
    return np.where(kr_over_kw < 1.0, leak, 0.0)


def _rams_steep_band(c0: float, water_sound_speed: float, seabed_sound_speed: float):
    """The ``ξ`` grid of the steep band the stability rule is scored on:
    from just above cutoff up to the seabed's critical angle (the whole
    propagating band when the seabed is slower than the water). Below the
    critical angle the step's growth is a small accuracy error that the
    sediment's own loss masks — measured 0.06 dB bias against Kraken over
    5 km — not a stability question."""
    if seabed_sound_speed > water_sound_speed:
        # k_r = ω/c_s at the critical angle, so ξ = (k_r/k0)² − 1 = (c0/c_s)² − 1.
        xi_crit = (float(c0) / float(seabed_sound_speed)) ** 2 - 1.0
    else:
        xi_crit = -1e-3
    xi_top = min(max(xi_crit, -0.999 + 1e-6), -1e-3)
    return _RAMS_XI_GRID[_RAMS_XI_GRID <= xi_top]


def rams_growth_margin(dr: Optional[float], *, frequency: float, c0: float,
                       water_sound_speed: float, water_density: float,
                       seabed_sound_speed: float, seabed_density: float,
                       seabed_attenuation: float, depth: float,
                       n_pade: int, rams_rotation_angle_deg: float,
                       safety: float = RAMS_STABILITY_SAFETY) -> GrowthMargin:
    """How far the rams0.5 march at ``dr`` sits from divergence, as a
    :class:`GrowthMargin`: at the steep component where
    ``growth − leak/safety`` is largest, the step's amplification and the
    seabed's leak (both Np/m), that ``ξ``, and the excess itself — positive
    means the rule predicts divergence — and the same three for the
    rotation's own ``dr``-independent growth (:func:`rotated_growth_floor`),
    which a positive ``floor_excess`` says no range step can cure. With
    ``dr=None`` the step's fields are ``None``.

    Parameters
    ----------
    dr : float or None
        Range step (m); ``None`` returns only the floor entries.
    frequency : float
        Frequency (Hz).
    c0 : float
        PE reference sound speed (m/s).
    water_sound_speed : float
        Water sound speed (m/s) at the seabed.
    water_density : float
        Water density (g/cm³).
    seabed_sound_speed : float
        Seabed compressional speed (m/s).
    seabed_density : float
        Seabed density (g/cm³).
    seabed_attenuation : float
        Seabed attenuation (dB/wavelength).
    depth : float
        Water depth (m).
    n_pade : int
        Padé order.
    rams_rotation_angle_deg : float
        Rotation angle (deg).
    safety : float, optional
        Factor the leak is divided by. Default
        :data:`RAMS_STABILITY_SAFETY`.
    """
    xi = _rams_steep_band(c0, water_sound_speed, seabed_sound_speed)
    k0 = 2.0 * np.pi * float(frequency) / float(c0)
    leak = seabed_leak_rate(
        xi, c0=c0, water_sound_speed=water_sound_speed,
        water_density=water_density,
        seabed_sound_speed=seabed_sound_speed, seabed_density=seabed_density,
        seabed_attenuation=seabed_attenuation,
        depth=depth)
    floor = rotated_growth_floor(xi, k0, n_pade, rams_rotation_angle_deg)
    floor_excess = floor - leak / float(safety)
    j = int(np.argmax(floor_excess))
    out = GrowthMargin(floor=float(floor[j]), floor_leak=float(leak[j]),
                       floor_xi=float(xi[j]),
                       floor_excess=float(floor_excess[j]))
    if dr is None:
        return out
    growth = rotated_cn_growth(xi, k0, dr, n_pade, rams_rotation_angle_deg)
    excess = growth - leak / float(safety)
    i = int(np.argmax(excess))
    grazing = np.degrees(np.arccos(np.clip(
        np.sqrt(1.0 + xi[i]) * float(water_sound_speed) / float(c0), 0.0, 1.0)))
    return out._replace(growth=float(growth[i]), leak=float(leak[i]),
                        xi=float(xi[i]), grazing_deg=float(grazing),
                        excess=float(excess[i]))


def rams_stable_dr(dr_max: float, *, frequency: float, c0: float,
                   water_sound_speed: float, water_density: float,
                   seabed_sound_speed: float, seabed_density: float,
                   seabed_attenuation: float, depth: float,
                   n_pade: int, rams_rotation_angle_deg: float,
                   safety: float = RAMS_STABILITY_SAFETY) -> Optional[float]:
    """The largest range step ``<= dr_max`` at which the rams0.5 rotated
    Crank-Nicolson march is predicted not to diverge: the step's growth rate
    on every steep component stays under the seabed's leak rate divided by
    ``safety`` (:func:`rams_growth_margin`, whose keywords these are). The
    growth rate rises monotonically with ``dr`` (as ``dr²`` for small
    ``k0·dr``), so a bisection on ``log dr`` finds the boundary to 1 %.
    Returns ``None`` when the rotation's own growth already exceeds the leak
    (``floor_excess > 0``): a smaller ``rams_rotation_angle_deg`` or a higher order is then
    the only remedy — see :func:`rams_stable_theta`; also ``None`` when no
    step down to ``2⁻³⁰`` of the ceiling is found stable.

    Parameters
    ----------
    dr_max : float
        The largest range step (m) to consider.
    frequency : float
        Frequency (Hz).
    c0 : float
        PE reference sound speed (m/s).
    water_sound_speed : float
        Water sound speed (m/s) at the seabed.
    water_density : float
        Water density (g/cm³).
    seabed_sound_speed : float
        Seabed compressional speed (m/s).
    seabed_density : float
        Seabed density (g/cm³).
    seabed_attenuation : float
        Seabed attenuation (dB/wavelength).
    depth : float
        Water depth (m).
    n_pade : int
        Padé order.
    rams_rotation_angle_deg : float
        Rotation angle (deg).
    safety : float, optional
        Factor the leak is divided by. Default
        :data:`RAMS_STABILITY_SAFETY`.
    """
    params = dict(frequency=frequency, c0=c0,
                  water_sound_speed=water_sound_speed,
                  water_density=water_density, seabed_sound_speed=seabed_sound_speed,
                  seabed_density=seabed_density,
                  seabed_attenuation=seabed_attenuation,
                  depth=depth, n_pade=n_pade, rams_rotation_angle_deg=rams_rotation_angle_deg,
                  safety=safety)
    if rams_growth_margin(None, **params).floor_excess > 0.0:
        return None
    # The search is monotone only while the step is a fraction of a
    # wavelength: past k0·dr ~ 2π the Crank-Nicolson factor saturates and
    # its growth *per metre* falls again, which would read as "stable" a
    # step no march survives. One wavelength is the ceiling.
    k0 = 2.0 * np.pi * float(frequency) / float(c0)
    dr_hi = min(float(dr_max), 2.0 * np.pi / k0)
    if rams_growth_margin(dr_hi, **params).excess <= 0.0:
        return dr_hi
    dr_lo = dr_hi
    for _ in range(30):
        dr_lo *= 0.5
        if rams_growth_margin(dr_lo, **params).excess <= 0.0:
            break
    else:
        return None
    for _ in range(12):
        mid = float(np.sqrt(dr_hi * dr_lo))
        if rams_growth_margin(mid, **params).excess <= 0.0:
            dr_lo = mid
        else:
            dr_hi = mid
    return dr_lo


#: Rotation angles tried, largest first, when the default rotation's own
#: growth outruns the seabed's leak: Milinazzo, Zala & Brooke (1997) show the
#: evanescent spectrum handled better the larger the angle, so the largest
#: angle that is stable is the one to name. The same paper finds "rotation of
#: the branch cut to higher angles implies higher-order coefficients are
#: necessary", and NRL's RAMS guide raises theta only "to the point that you
#: don't see NaN" (ramsurf/readme.orig) — the smallest stable angle; the
#: largest is uacpy guidance, measured with :func:`rams_growth_margin`.
RAMS_THETA_LADDER_DEG = (45.0, 40.0, 30.0, 25.0, 20.0, 15.0, 10.0, 5.0)


def rams_stable_theta(*, frequency: float, c0: float,
                      water_sound_speed: float, water_density: float,
                      seabed_sound_speed: float, seabed_density: float,
                      seabed_attenuation: float, depth: float,
                      n_pade: int, rams_rotation_angle_deg: float,
                      safety: float = RAMS_STABILITY_SAFETY) -> Optional[float]:
    """The largest rotation angle on :data:`RAMS_THETA_LADDER_DEG` at or
    below the requested ``rams_rotation_angle_deg`` whose own growth
    (:func:`rotated_growth_floor`) stays under the seabed's leak over
    ``safety``; ``None`` when none does (a higher ``n_pade``, or a
    wavenumber-integration model, is then the way out). The keywords are
    :func:`rams_growth_margin`'s.

    Parameters
    ----------
    frequency : float
        Frequency (Hz).
    c0 : float
        PE reference sound speed (m/s).
    water_sound_speed : float
        Water sound speed (m/s) at the seabed.
    water_density : float
        Water density (g/cm³).
    seabed_sound_speed : float
        Seabed compressional speed (m/s).
    seabed_density : float
        Seabed density (g/cm³).
    seabed_attenuation : float
        Seabed attenuation (dB/wavelength).
    depth : float
        Water depth (m).
    n_pade : int
        Padé order.
    rams_rotation_angle_deg : float
        The requested rotation angle (deg).
    safety : float, optional
        Factor the leak is divided by. Default
        :data:`RAMS_STABILITY_SAFETY`.
    """
    params = dict(frequency=frequency, c0=c0,
                  water_sound_speed=water_sound_speed,
                  water_density=water_density, seabed_sound_speed=seabed_sound_speed,
                  seabed_density=seabed_density,
                  seabed_attenuation=seabed_attenuation,
                  depth=depth, n_pade=n_pade, safety=safety)
    for theta in RAMS_THETA_LADDER_DEG:
        if theta > float(rams_rotation_angle_deg) + 1e-9:
            continue
        if rams_growth_margin(None, rams_rotation_angle_deg=theta, **params).floor_excess <= 0.0:
            return theta
    return None
