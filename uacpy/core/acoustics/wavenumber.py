"""Wavenumber-domain acoustics on plain arrays.

What a spectral (wavenumber-integration) result gives you once you hold
``G(k)`` — from a Scooter/SPARC ``.grn`` file, from another code, from an
analytic kernel you wrote down. The methods of
:class:`~uacpy.core.results.GreensFunction` call these same functions.
"""

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning, ValidityWarning,
)
from uacpy.core._export import ExportRecord
from uacpy.core._fourier import dtft_at
from uacpy.core._plotting import plotter
from uacpy.core._warn_frames import USER_FRAME_SKIP

__all__ = [
    'wavenumber_taper', 'hankel_transform', 'alias_period',
    'ranges_fit_alias_period', 'wavenumbers_from_phase_speeds',
    'snapshot_frequency_component', 'wavenumber_sampling',
    'WavenumberSampling',
]


def wavenumbers_from_phase_speeds(phase_speeds: np.ndarray,
                                  frequency: float) -> np.ndarray:
    """Return the horizontal wavenumbers (rad/m) of a phase-speed grid at one frequency.

    A spectral solver stores its phase-speed grid, as SCOOTER does, so the
    frequency selects the axis.

    Parameters
    ----------
    phase_speeds : array_like
        Phase speeds, m/s, shape ``(n_k,)``.
    frequency : float
        Frequency, Hz.

    Returns
    -------
    ndarray
        Wavenumbers, rad/m, in the grid's order; ``inf`` for a zero speed.

    See Also
    --------
    modal_phase_speeds : The inverse, for mode wavenumbers.

    Examples
    --------
    >>> from uacpy.acoustics import wavenumbers_from_phase_speeds
    >>> wavenumbers_from_phase_speeds([1500.0, 3000.0], 100.0).round(4).tolist()
    [0.4189, 0.2094]
    """
    c = np.asarray(phase_speeds, dtype=float)
    return 2.0 * np.pi * float(frequency) / c


def snapshot_frequency_component(
    snapshots: np.ndarray,
    times: np.ndarray,
    frequency: float,
    *,
    source_waveform: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return the component at ``frequency`` of a field sampled at uniform ``times``.

    Evaluated at the frequency itself, not the nearest DFT bin. With
    ``source_waveform``, the transfer function; without it, the steady-tone
    amplitude under a Hann window, phase referenced to ``t = 0``.

    Parameters
    ----------
    snapshots : array_like
        The time-sampled field, time on axis 0, shape ``(n_t, ...)``.
    times : array_like
        Uniform output times, s, at least two, shape ``(n_t,)``.
    frequency : float
        Frequency, Hz, at most the Nyquist frequency of ``times``.
    source_waveform : array_like, optional
        The source pulse sampled at ``times``, shape ``(n_t,)``. Default is
        None: the steady-tone amplitude.

    Returns
    -------
    ndarray
        The complex component, shape ``snapshots.shape[1:]``.

    Raises
    ------
    ConfigurationError
        Without a code: fewer than two times, a frequency past Nyquist, a
        ``source_waveform`` of another length or with no energy at
        ``frequency``.

    See Also
    --------
    uacpy.SPARC : Writes the snapshots this reads.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import snapshot_frequency_component
    >>> t = np.arange(200) / 100.0
    >>> tone = np.cos(2 * np.pi * 10.0 * t)[:, None] * np.ones(3)
    >>> np.round(np.abs(snapshot_frequency_component(tone, t, 10.0)), 3).tolist()
    [1.0, 1.0, 1.0]
    """
    who = "snapshot_frequency_component"
    times = np.asarray(times)
    nt = len(times)
    if nt < 2:
        raise ConfigurationError(
            f"{who}: times holds {nt} output time(s); a frequency component "
            f"needs at least two to transform.",
            remediation="Pass snapshots sampled at two or more times (for a "
                        "SPARC run: a larger n_time_samples).")
    dt = float(times[1] - times[0])
    nyquist = 0.5 / dt
    if frequency > nyquist:
        raise ConfigurationError(
            f"{who}: frequency {frequency:.3f} Hz exceeds the Nyquist "
            f"{nyquist:.3f} Hz of times' {dt:.6g} s step.",
            remediation="Sample the snapshots more finely in time (for a "
                        "SPARC run: raise n_time_samples or shorten "
                        "time_max).")
    # The transform at ``frequency`` itself, off-bin, phase referenced to
    # t = 0 of ``times``. SPARC's snapshot is complex-typed
    # (Scooter/sparc.f90:42, written at Scooter/sparc.f90:283-289) but the
    # response to a real pulse, so a tone's amplitude is twice its
    # one-sided component.
    if source_waveform is None:
        win = np.hanning(nt)
        return (2.0 * dtft_at(snapshots, times, frequency, window=win)
                / np.sum(win))
    s_t = np.asarray(source_waveform, dtype=float)
    if s_t.shape != (nt,):
        raise ConfigurationError(
            f"{who}: source_waveform has shape {s_t.shape}; it must be the "
            f"source pulse sampled at the {nt} output times.")
    S_at_f0 = dtft_at(s_t, times, frequency)
    if S_at_f0 == 0:
        raise ConfigurationError(
            f"{who}: the source spectrum is zero at {frequency} Hz; cannot "
            "deconvolve (check the source waveform / frequency).")
    return dtft_at(snapshots, times, frequency) / S_at_f0


def _require_ascending_k(k, who: str) -> None:
    """Refuse a wavenumber grid that is not strictly increasing. The
    transform's step ``dk = (k[-1] - k[0]) / (n - 1)`` and the taper's
    grid span read the grid as ascending (fieldsco.m:107 takes the same
    step); a descending grid would flip the field's sign and turn the
    alias guards off, silently."""
    k = np.asarray(k, dtype=float)
    if k.size > 1 and not np.all(np.diff(k) > 0):
        raise ConfigurationError(
            f"{who}: the wavenumber grid k must be strictly increasing "
            f"(rad/m); got k[0] = {k[0]:g}, k[-1] = {k[-1]:g}.",
            remediation="A grid built from ascending phase speeds is "
                        "descending in k: reverse k and the spectrum's "
                        "wavenumber axis together (k[::-1], G[..., ::-1]).")


def wavenumber_taper(k: np.ndarray, frequency: float,
                     c_low: Optional[float], c_high: Optional[float]) -> np.ndarray:
    """Return a window that tapers a spectrum outside a phase-speed band.

    Hanning roll-offs at the band's edges and ones inside; all ones when both
    edges are None.

    Parameters
    ----------
    k : array_like
        Wavenumber grid, rad/m, strictly increasing.
    frequency : float
        Frequency, Hz.
    c_low : float or None
        Lowest phase speed kept, m/s; None leaves that edge untapered.
    c_high : float or None
        Highest phase speed kept, m/s; None leaves that edge untapered.

    Returns
    -------
    ndarray
        The window, the shape of ``k``.

    Raises
    ------
    ConfigurationError
        Without a code: a grid not strictly increasing, ``c_low`` above
        ``c_high``, a band that misses the grid.

    See Also
    --------
    hankel_transform : The transform the window precedes.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import wavenumber_taper
    >>> k = np.linspace(0.3, 0.5, 101)
    >>> wavenumber_taper(k, 100.0, 1300.0, 2000.0).shape
    (101,)
    """
    Nk = len(k)
    win = np.ones(Nk, dtype=float)
    if Nk == 0:
        return win
    _require_ascending_k(k, "phase-speed taper")

    omega = 2.0 * np.pi * frequency
    k_left = omega / c_high if (c_high is not None and c_high > 0) else None
    k_right = omega / c_low if (c_low is not None and c_low > 0) else None

    # The pass band is [ω/c_high, ω/c_low]; the grid spans phase speeds
    # [ω/k[-1], ω/k[0]]. A band that misses the grid entirely would taper
    # every sample to zero (and the roll-off construction below would build
    # a window longer than the grid).
    c_grid_lo = omega / float(k[-1])
    c_grid_hi = omega / float(k[0])
    if k_left is not None and k_right is not None and k_left > k_right:
        raise ConfigurationError(
            f"phase-speed taper: c_low ({c_low:g} m/s) exceeds c_high "
            f"({c_high:g} m/s); the pass band [ω/c_high, ω/c_low] is empty."
        )
    if (k_left is not None and k_left > k[-1]) or \
            (k_right is not None and k_right < k[0]):
        raise ConfigurationError(
            f"phase-speed taper: the requested band "
            f"(c_low={c_low!r}, c_high={c_high!r} m/s) has no overlap with the "
            f"file's phase-speed grid [{c_grid_lo:.1f}, {c_grid_hi:.1f}] m/s "
            f"at {frequency:g} Hz — the taper would zero the entire spectrum. "
            f"Widen or drop c_low/c_high — via Scooter's taper= if that is "
            f"how they were set, or directly if this transform was called "
            f"by hand. SPARC has no taper setting; a SPARC .grn reaches this "
            f"path only through GreensFunction.snapshot_to_field."
        )
    if Nk < 4:
        return win

    # np.hanning includes the window's zero endpoints where MATLAB's
    # hanning() drops them, so each roll-off differs from fieldsco.m's by a
    # one-sample shift of the taper — sub-0.1% of the pass band.
    if k_left is not None and k_left > k[0]:
        n = 2 * round((k_left - k[0]) / (k[-1] - k[0]) * Nk) + 1
        han = np.hanning(n)
        n_half = (n - 1) // 2
        win[:n_half] *= han[:n_half]

    if k_right is not None and k_right < k[-1]:
        n = 2 * round((k[-1] - k_right) / (k[-1] - k[0]) * Nk) + 1
        han = np.hanning(n)
        n_half = (n - 1) // 2
        win[-n_half:] *= han[-n_half:]

    return win


def _zero_range_mask(ranges: np.ndarray) -> np.ndarray:
    """Ranges at which the point-source ``1/√r`` spreading factor is singular.

    Mirrors the ``abs( Rr ) < realmin`` test of ``fieldsco.m:69``.
    """
    return np.abs(np.asarray(ranges, dtype=float)) < np.finfo(float).tiny


def _warn_zero_ranges(ranges: np.ndarray, source_type: str,
                      context: str = '') -> None:
    """Warn once per transform that ``r = 0`` cells come back as no-data.

    ``skip_file_prefixes`` pins the warning on the first frame outside the
    uacpy package — the caller's own code — whatever chain of model/reader
    frames sits in between. ``context`` names the producing ``.grn`` (its
    title line) in the message.
    """
    if source_type != 'point':
        return
    n_zero = int(np.count_nonzero(_zero_range_mask(ranges)))
    if n_zero:
        origin = f" (grn title {context!r})" if context else ""
        warnings.warn(
            f"Green's-function transform: {n_zero} receiver range(s) at "
            f"r = 0{origin}: the "
            "point-source Hankel transform carries a 1/sqrt(r) "
            "cylindrical-spreading factor that is singular there, so those "
            "cells are returned as NaN (no data). Move the receiver off the "
            "source axis (e.g. r = 1 m) to get a field value.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)


#: Relative to the largest ``|k|``: how far a wavenumber grid may sit off
#: the line ``k[0] + i*dk`` and still be transformed as uniform. SPARC builds
#: its grid in single precision (``Scooter/sparc.f90:123-124``), so its
#: values carry ~1e-7·|k| of rounding; a grid uniform in phase speed instead
#: departs from a line by orders of magnitude more.
_K_GRID_RTOL = 1e-6


def hankel_transform(
    G_src: np.ndarray,
    k: np.ndarray,
    ranges: np.ndarray,
    *,
    contour_attenuation: float,
    source_type: str = 'point',
    spectrum: str = 'positive',
) -> np.ndarray:
    """Return the complex pressure at ``ranges`` of a wavenumber spectrum at one frequency.

    A direct trapezoidal DFT over the uniform grid, not an FFT, for three
    source geometries.

    Parameters
    ----------
    G_src : array_like
        The spectrum, one row per receiver depth, shape ``(n_depths, n_k)``,
        complex.
    k : array_like
        Wavenumber grid, rad/m, uniform and strictly increasing, shape
        ``(n_k,)``.
    ranges : array_like
        Output ranges, m, shape ``(n_ranges,)``, at most ``10/dk``.
    contour_attenuation : float
        Imaginary offset of the contour the spectrum was evaluated on, 1/m;
        ``gf.contour_attenuation(f)`` for a ``.grn`` file.
    source_type : {'point', 'line', 'scaled'}, optional
        Cylindrical point source, Cartesian line source, or point source with
        the cylindrical spreading removed. Default is ``'point'``.
    spectrum : {'positive', 'negative', 'both'}, optional
        The branch of the spectrum integrated, or both summed. Default is
        ``'positive'``.

    Returns
    -------
    ndarray
        Complex pressure, shape ``(n_depths, n_ranges)``; NaN at ``r = 0`` for
        a point source.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``source_type`` or ``spectrum``, a grid not
        strictly increasing or not uniform, a range past ``10/dk``.

    Warns
    -----
    NumericsWarning
        A range at or past the alias period: folded energy is in the field.
    ValidityWarning
        A range at 0 m for a point source, returned as NaN.

    See Also
    --------
    alias_period : The period the answer wraps at.
    wavenumber_taper : A window for the spectrum's edges.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import hankel_transform
    >>> k = np.linspace(0.1, 1.0, 64)
    >>> p = hankel_transform(np.ones((2, 64)), k, np.array([10.0, 20.0]),
    ...                      contour_attenuation=0.0)
    >>> p.shape
    (2, 2)
    """
    out = _hankel_sum(G_src, k, ranges,
                      contour_attenuation=contour_attenuation,
                      source_type=source_type, spectrum=spectrum)
    _warn_zero_ranges(ranges, source_type)
    return out


def _hankel_sum(G_src, k, ranges, *, contour_attenuation, source_type,
                spectrum) -> np.ndarray:
    """:func:`hankel_transform` without its r = 0 notice, for a caller that
    gives that notice once itself with its own context: the
    ``GreensFunction`` methods transform one slab at a time and name the
    ``.grn`` in the notice."""
    who = "hankel_transform"
    if source_type not in ('point', 'line', 'scaled'):
        raise ConfigurationError(
            f"{who}: source_type must be 'point', 'line', or 'scaled', "
            f"got {source_type!r}.")
    if spectrum not in ('positive', 'negative', 'both'):
        raise ConfigurationError(
            f"{who}: spectrum must be 'positive', 'negative', or 'both', "
            f"got {spectrum!r}.")

    k = np.asarray(k, dtype=float)
    # The mean step, as fieldsco.m:107 takes it ((k(end) - k(1))/(Nk - 1));
    # the trapezoidal weight dk is one number, so a grid off the line
    # k(1) + i*dk is refused rather than weighted by its first step.
    dk = float((k[-1] - k[0]) / (len(k) - 1)) if len(k) > 1 else 1.0
    off_line = (np.max(np.abs(k - (k[0] + dk * np.arange(len(k)))))
                if len(k) > 2 else 0.0)
    if off_line > _K_GRID_RTOL * float(np.max(np.abs(k))):
        raise ConfigurationError(
            f"{who}: k is not uniformly spaced: it departs from the line "
            f"k[0] + i*dk (dk = {dk:.6g} 1/m, the mean step) by up to "
            f"{off_line:.3g} 1/m, and the transform weights every sample by "
            f"one step dk.",
            remediation="Resample the spectrum onto a uniform wavenumber "
                        "grid (np.interp onto np.linspace(k[0], k[-1], n)) "
                        "before transforming it.")
    # A uniform grid running the other way passes the line test above with
    # a negative dk; the step and the guards below read it as ascending.
    _require_ascending_k(k, who)
    # fieldsco.m:109-111's own guard: the uniform-dk DFT is periodic in range
    # with period 2*pi/dk, and beyond ~10/dk the wrapped tail is amplified
    # exponentially by the exp(+contour_attenuation*r) stabilisation compensation (+70 dB
    # measured one alias period out) — refuse rather than return garbage.
    r_max = float(np.max(np.abs(ranges))) if np.size(ranges) else 0.0
    # 10/dk, not 2*pi/dk: fieldsco's threshold is about 1.6 alias
    # periods, looser than ranges_fit_alias_period's, because the
    # exponential stabilisation compensation is what actually makes
    # the wrapped tail unusable rather than the wrap itself.
    if r_max * dk > 10.0:
        raise ConfigurationError(
            f"{who}: max range {r_max:g} m x wavenumber step "
            f"dk = {dk:g} 1/m = {r_max * dk:.3g} > 10 — the range axis "
            f"extends {r_max * dk / (2.0 * np.pi):.3g} alias periods "
            f"(2*pi/dk = {alias_period(dk):g} m) out, past fieldsco's 10/dk "
            f"limit (fieldsco.m:109-111 stops here too).",
            remediation="Increase the spectral RMax (rmax_factor on "
                        "Scooter/SPARC) so dk shrinks, or shorten the "
                        "receiver ranges.")
    # Between 2*pi/dk and 10/dk the transform runs, as fieldsco's does, but
    # every range past the alias period carries folded energy.
    if r_max * dk >= 2.0 * np.pi:
        warnings.warn(
            f"{who}: max range {r_max:g} m is at or past the alias period "
            f"2*pi/dk = {alias_period(dk):g} m; the field there includes "
            f"energy folded in from beyond it, which cannot be separated "
            f"afterwards (ranges_fit_alias_period(dk, rmax) is False). "
            f"Refine dk (a longer spectral RMax) or shorten the ranges.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    ck = k + 1j * contour_attenuation
    abs_r = np.abs(ranges)
    # Carry the kernel at the .grn's own precision. ``G`` is written complex64
    # (``scooter.f90`` declares ``Green`` COMPLEX), so promoting it to
    # complex128 adds no information to the data and doubles the largest array
    # in the transform; measured on stress cases spanning the deepest
    # cancellation, the two paths agree to within 0.03 dB. The PHASE is a
    # different matter: ``k*r`` reaches ~1e5 rad here, so ``phase`` and the
    # exponential are evaluated in double and only the RESULT is cast down.
    # That result is not unit-modulus -- it carries ``exp(contour_attenuation*r)``, ~2.2 at
    # the far receiver here -- but it is bounded, so the cast costs relative
    # precision only.
    dt = G_src.dtype if G_src.dtype == np.complex64 else np.complex128

    # The three branches are those of the Acoustics Toolbox's MATLAB
    # transform: 'line', 'point' and 'scaled' are its 'X', 'R' and 'S'
    # (Matlab/Scooter/fieldsco.m:121-138); its exact-Bessel 'H'
    # (Matlab/Scooter/fieldsco.m:139) has no counterpart here.
    if source_type == 'line':
        # Line source: no √k weighting, no phase shift, 1/√(2π).
        factor1 = np.ones_like(ck)
        factor2 = dk / np.sqrt(2.0 * np.pi) * np.ones_like(abs_r)
        phase = np.outer(ck, abs_r)
    else:
        # Point source: phase factor exp(±i(kr - π/4)) and √k weighting.
        # 'point' adds 1/√(2πr) cylindrical spreading; 'scaled' omits it.
        factor1 = np.sqrt(ck)
        if source_type == 'point':
            # 1/√r diverges at r=0. ``fieldsco.m:69`` moves a zero range to
            # 1 m; uacpy reports no-data instead, so a cell is never labelled
            # with a range the field was not evaluated at. Kraken's modal sum
            # skips the same division (``EvaluateMod.f90:71-73``), leaving a
            # bare mode sum there — masking keeps the two models' grids
            # comparable cell by cell.
            with np.errstate(divide='ignore'):
                factor2 = dk / np.sqrt(2.0 * np.pi * abs_r)
            factor2 = np.where(_zero_range_mask(abs_r), np.nan, factor2)
        else:
            factor2 = dk / np.sqrt(2.0 * np.pi) * np.ones_like(abs_r)
        phase = np.outer(ck, abs_r)
        phase -= np.pi / 4.0

    G_scaled = G_src * factor1.astype(dt, copy=False)[np.newaxis, :]

    # Build ONE kernel, in place. ``phase`` is (nk, nr) complex128 -- 1.7 GiB on
    # a 40 kHz near-field deck -- so each temporary the chain would allocate
    # costs as much again; ``out=phase`` and the in-place operators keep the
    # double-precision array plus its cast-down copy, and nothing else.
    # ``phase`` is complex because the contour offset ``contour_attenuation`` is its
    # imaginary part, and every branch stays complex: cos of a complex
    # argument carries the exp(contour_attenuation*r) stabilisation, exactly as
    # exp(-i.phase) + exp(+i.phase) does.
    if spectrum == 'both':
        np.cos(phase, out=phase)
        phase *= 2.0
    else:
        phase *= -1j if spectrum == 'positive' else 1j
        np.exp(phase, out=phase)
    X = phase.astype(dt, copy=False)
    del phase

    # Negate the PRODUCT, not the kernel: unary minus binds tighter than ``@``,
    # so ``-G_scaled @ X`` would copy the whole (nrd, nk) array to flip a sign
    # where ``-(G_scaled @ X)`` flips the much smaller (nrd, nr) result.
    Y = -(G_scaled @ X)

    return Y * factor2[np.newaxis, :]


def alias_period(delta_k: float) -> float:
    """Return the range (m) at which a wavenumber-integration result wraps.

    The transform is a sum over a uniform wavenumber grid, so its range answer
    is periodic: energy from beyond the period lands back inside it.

    Parameters
    ----------
    delta_k : float
        Wavenumber step of the spectrum, rad/m, finite and non-negative.

    Returns
    -------
    float
        The alias period, m; ``inf`` for a step of 0.

    Raises
    ------
    ConfigurationError
        Without a code: a step not finite or negative.

    See Also
    --------
    ranges_fit_alias_period : Whether the ranges wanted fit inside it.

    Examples
    --------
    >>> from uacpy.acoustics import alias_period
    >>> round(alias_period(0.01), 2)
    628.32
    """
    dk = float(delta_k)
    if not np.isfinite(dk):
        raise ConfigurationError(
            f"alias_period: delta_k must be finite (rad/m); got "
            f"{delta_k!r}.")
    if dk < 0.0:
        raise ConfigurationError(
            f"alias_period: delta_k must be non-negative (rad/m); got "
            f"{dk:g}.")
    return float('inf') if dk == 0.0 else 2.0 * np.pi / dk


def ranges_fit_alias_period(delta_k: float, rmax: float) -> bool:
    """Return whether the farthest range wanted lies inside the alias period.

    Necessary, not sufficient: a grid that passes can still be too coarse.

    Parameters
    ----------
    delta_k : float
        Wavenumber step of the spectrum, rad/m.
    rmax : float
        Farthest receiver range, m, finite and non-negative.

    Returns
    -------
    bool
        True when ``rmax`` is below the alias period.

    Raises
    ------
    ConfigurationError
        Without a code: ``rmax`` negative or not finite, the refusals of
        :func:`alias_period`.

    See Also
    --------
    alias_period : The period.
    wavenumber_sampling : The window and the verdict together.

    Examples
    --------
    >>> from uacpy.acoustics import ranges_fit_alias_period
    >>> ranges_fit_alias_period(0.001, 5000.0)
    True
    """
    r = float(rmax)
    if not np.isfinite(r) or r < 0.0:
        raise ConfigurationError(
            f"ranges_fit_alias_period: rmax must be a non-negative, finite "
            f"range in metres; got {rmax!r}.")
    return r < alias_period(delta_k)


@dataclass(frozen=True, eq=False)
class WavenumberSampling(ExportRecord):
    """The wavenumber axis a Hankel transform samples, what :func:`wavenumber_sampling` returns.

    Parameters
    ----------
    frequency : float
        Frequency, Hz.
    c_low : float
        Lowest phase speed of the window, m/s.
    c_high : float
        Highest phase speed of the window, m/s.
    delta_k : float
        Wavenumber step, rad/m.
    k_min : float
        Smallest wavenumber sampled, ``omega/c_high``, rad/m.
    k_max : float
        Largest wavenumber sampled, ``omega/c_low``, rad/m.
    alias_period : float
        The alias period, m.
    rmax : float, optional
        Farthest receiver range tested, m. Default is None.
    fits : bool, optional
        Whether ``rmax`` lies inside the alias period. Default is None: no
        ``rmax``.
    water_sound_speed : float, optional
        Water sound speed marked on the axis, m/s. Default is None.
    seabed_sound_speed : float, optional
        Seabed sound speed marked on the axis, m/s. Default is None.
    water_wavenumber : float, optional
        ``omega`` over the water speed, rad/m. Default is None.
    seabed_wavenumber : float, optional
        ``omega`` over the seabed speed, rad/m; with the water's, the trapped
        band when the seabed is faster. Default is None.

    See Also
    --------
    wavenumber_sampling : Builds it.

    Examples
    --------
    >>> from uacpy.acoustics import wavenumber_sampling
    >>> s = wavenumber_sampling(100.0, c_low=1400.0, c_high=1e4, delta_k=0.001)
    >>> round(s.k_max, 4), s.fits
    (0.4488, None)
    """

    frequency: float
    c_low: float
    c_high: float
    delta_k: float
    k_min: float
    k_max: float
    alias_period: float
    rmax: Optional[float] = None
    fits: Optional[bool] = None
    water_sound_speed: Optional[float] = None
    seabed_sound_speed: Optional[float] = None
    water_wavenumber: Optional[float] = None
    seabed_wavenumber: Optional[float] = None

    _REPR_UNITS = {'frequency': 'Hz', 'c_low': 'm/s', 'c_high': 'm/s',
                   'delta_k': 'rad/m', 'k_min': 'rad/m', 'k_max': 'rad/m',
                   'alias_period': 'm', 'rmax': 'm',
                   'water_sound_speed': 'm/s', 'seabed_sound_speed': 'm/s',
                   'water_wavenumber': 'rad/m', 'seabed_wavenumber': 'rad/m'}

    #: The plotter that draws this record (``.plot()``).
    _plotter = 'plot_wavenumber_sampling'

    def plot(self, **kwargs):
        """Draw the sampled wavenumber axis.

        Parameters
        ----------
        **kwargs
            Passed to :func:`uacpy.plot.plot_wavenumber_sampling`.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            Its axes.
        """
        return plotter('plot_wavenumber_sampling')(self, **kwargs)


def wavenumber_sampling(frequency: float, *, c_low: float, c_high: float,
                        delta_k: float, rmax: Optional[float] = None,
                        water_sound_speed: Optional[float] = None,
                        seabed_sound_speed: Optional[float] = None
                        ) -> WavenumberSampling:
    """Return the wavenumber window and step a Hankel transform samples, and whether the ranges fit.

    The window decides which physics is carried, the step the alias period.

    Parameters
    ----------
    frequency : float
        Frequency, Hz, positive and finite.
    c_low : float
        Lowest phase speed, m/s, which sets the largest wavenumber.
    c_high : float
        Highest phase speed, m/s, above ``c_low``, which sets the smallest.
    delta_k : float
        Wavenumber step of the transform, rad/m.
    rmax : float, optional
        Farthest receiver range, m, tested against the alias period. Default
        is None: no verdict.
    water_sound_speed : float, optional
        Water sound speed, m/s, marked on the axis. Default is None.
    seabed_sound_speed : float, optional
        Seabed sound speed, m/s, marked on the axis. Default is None.

    Returns
    -------
    WavenumberSampling
        The window, the alias period and the verdict.

    Raises
    ------
    ConfigurationError
        Without a code: a value not positive and finite, ``c_high`` not above
        ``c_low``.

    See Also
    --------
    ranges_fit_alias_period : The verdict alone.
    uacpy.plot.plot_wavenumber_sampling : Draws the result.

    Examples
    --------
    >>> from uacpy.acoustics import wavenumber_sampling
    >>> s = wavenumber_sampling(100.0, c_low=1400.0, c_high=1e4, delta_k=0.001,
    ...                         rmax=5000.0)
    >>> s.fits, round(s.alias_period, 1)
    (True, 6283.2)
    """
    who = 'wavenumber_sampling'
    optional = (('rmax', rmax), ('water_sound_speed', water_sound_speed),
                ('seabed_sound_speed', seabed_sound_speed))
    for name, value in (('frequency', frequency), ('c_low', c_low),
                        ('c_high', c_high), ('delta_k', delta_k),
                        *((n, v) for n, v in optional if v is not None)):
        if not np.isfinite(value) or value <= 0:
            raise ConfigurationError(
                f"{who}: {name} must be positive and finite, got {value!r}.")
    if c_high <= c_low:
        raise ConfigurationError(
            f"{who}: c_high ({c_high:g}) must exceed c_low ({c_low:g}) -- "
            f"they bracket a phase-speed window.")
    omega = 2.0 * np.pi * float(frequency)
    return WavenumberSampling(
        frequency=float(frequency), c_low=float(c_low), c_high=float(c_high),
        delta_k=float(delta_k), k_min=omega / float(c_high),
        k_max=omega / float(c_low), alias_period=alias_period(delta_k),
        rmax=None if rmax is None else float(rmax),
        fits=None if rmax is None else ranges_fit_alias_period(delta_k, rmax),
        water_sound_speed=(None if water_sound_speed is None
                           else float(water_sound_speed)),
        seabed_sound_speed=(None if seabed_sound_speed is None
                            else float(seabed_sound_speed)),
        water_wavenumber=(None if water_sound_speed is None
                          else omega / float(water_sound_speed)),
        seabed_wavenumber=(None if seabed_sound_speed is None
                           else omega / float(seabed_sound_speed)))
