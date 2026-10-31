"""The gather transforms: a whole gather of traces into another domain.

:func:`fk_transform` with its exact inverse :func:`inverse_fk`, and
:func:`taup_transform` and :func:`radon_transform` with their adjoints
:func:`adjoint_taup` and :func:`adjoint_radon`. Every one takes the receiver
spacing ``dx``, which is what separates them from the single-channel
estimators.
"""

from __future__ import annotations

import warnings
from collections import namedtuple
import numpy as np
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.acoustic_signal._results import PlottedResult
from uacpy.core._validate import (
    _MAX_CHANNELS_GUESSED, require_finite_signal,
    require_positive_finite_scalar, require_real_signal, require_whole_count,
    whole_number_or_none,
)
from uacpy.acoustic_signal._windows import (_default_noverlap, _fk_tapers,
                                           _spectral_window)


# ──────────────────────────────────────────────────────────────────────
# Gather transforms
#
# A whole panel into another domain and back:
# f-k, tau-p and Radon. Each takes the receiver spacing ``dx``, which is what
# separates them from the single-channel estimators.
# ──────────────────────────────────────────────────────────────────────

#: The Radon moveout families. The linear one, ``t = tau + p*x``, is the
#: slant stack :func:`taup_transform` computes (with :func:`adjoint_taup`).
_RADON_KINDS = ("parabolic", "hyperbolic")


_RadonFields = namedtuple("RadonResult", "moveout taus panel")


class RadonResult(PlottedResult, _RadonFields):
    """Radon panel over ``moveout`` and intercept ``taus``, carrying the
    moveout family it was scanned in as ``kind`` and the forward call's
    geometry.

    The tuple is the measurement, so ``moveout, taus, panel = ...``
    keeps working; :meth:`plot` is the one obvious way to draw it. ``kind``
    is ``'parabolic'`` (curvature, s/m²) or ``'hyperbolic'`` (velocity,
    m/s): it says what ``moveout`` measures, so it is an attribute rather
    than a fourth tuple element, as ``FKResult.scaling`` is. ``sample_rate``
    (Hz), ``dx`` (m), ``nx`` (traces) and ``x0`` (m) are the gather's, which
    :func:`adjoint_radon` reads back, so the result goes back whole; a
    filtered panel keeps them through ``result._replace(panel=filtered)``.
    """

    _attrs = ("kind", "sample_rate", "dx", "nx", "x0")
    _plotter = "plot_radon"

    def __new__(cls, moveout, taus, panel, *, kind, sample_rate, dx, nx,
                x0=0.0):
        _require_radon_kind(kind, "RadonResult")
        self = super().__new__(cls, moveout, taus, panel)
        self.kind = kind
        self.sample_rate = float(sample_rate)
        self.dx = float(dx)
        self.nx = int(nx)
        self.x0 = float(x0)
        return self

    def _field_units(self):
        moveout = {"parabolic": "s/m²", "hyperbolic": "m/s"}[self.kind]
        return {"moveout": moveout, "taus": "s", "panel": None}


class TauPResult(PlottedResult,
                 namedtuple("TauPResult", "slownesses taus panel")):
    """Tau-p panel over ``slownesses`` and intercept ``taus``, carrying the
    forward call's geometry.

    The tuple is the measurement, so ``slownesses, taus, panel = ...``
    keeps working; :meth:`plot` is the one obvious way to draw it.
    ``sample_rate`` (Hz), ``dx`` (m), ``nx`` (traces) and ``x0`` (m) are the
    gather's, which :func:`adjoint_taup` reads back, so the result goes back
    whole; a filtered panel keeps them through
    ``result._replace(panel=filtered)``.
    """

    _attrs = ("sample_rate", "dx", "nx", "x0")
    _plotter = "plot_taup"
    _plot_fields = ("slownesses", "taus", "panel")

    def __new__(cls, slownesses, taus, panel, *, sample_rate, dx, nx,
                x0=0.0):
        self = super().__new__(cls, slownesses, taus, panel)
        self.sample_rate = float(sample_rate)
        self.dx = float(dx)
        self.nx = int(nx)
        self.x0 = float(x0)
        return self

    def _field_units(self):
        return {"slownesses": "s/m", "taus": "s", "panel": None}


#: What :attr:`FKResult.scaling` may hold: ``'density'`` for the
#: calibrated panel of ``fk_transform(..., scaling='density')`` (x² per
#: Hz·rad/m, two-sided in f and k, ``ΣP·Δf·Δk = ⟨x²⟩``) and ``'raw'`` for
#: the raw ``|FK|²`` of the windowed, zero-padded FFT, which carries no
#: physical unit.
FK_SCALINGS = ("density", "raw")


_FKFields = namedtuple("FKResult", "frequencies wavenumbers power spectrum")


class FKResult(PlottedResult, _FKFields):
    """The ``(frequencies, wavenumbers, power, spectrum)`` 4-tuple of
    :func:`fk_transform`, carrying the panel's ``scaling`` as an attribute.

    Unpacking stays four-wide (``f, k, power, spectrum = fk_transform(...)``),
    and :func:`inverse_fk` takes the result whole and inverts its
    ``spectrum`` (a masked one through ``result._replace(spectrum=masked)``).
    ``scaling`` is one
    of :data:`FK_SCALINGS` and tells :func:`~uacpy.plot.plot_fk`
    which unit the panel is in, so it is not a fifth tuple element: a fifth
    element would change every unpack site for one flag the plotter reads.
    ``complex_input`` is ``True`` when the forward gather was complex, so
    that :func:`inverse_fk` gives a complex gather back complex and a real
    one real (the real part of the inverse FFT).
    """

    _attrs = ("scaling", "complex_input")
    _plotter = "plot_fk"

    def __new__(cls, frequencies, wavenumbers, power, spectrum, *, scaling,
                complex_input=False):
        if scaling not in FK_SCALINGS:
            raise ConfigurationError(
                f"FKResult: scaling must be one of {FK_SCALINGS}; got "
                f"{scaling!r}.")
        self = super().__new__(cls, frequencies, wavenumbers, power, spectrum)
        self.scaling = scaling
        self.complex_input = bool(complex_input)
        return self

    def _field_units(self):
        # 'density' is the calibrated panel of scaling='density' (x² per
        # Hz·rad/m); 'raw' is the raw |FK|², calibrated to no unit.
        power = "Pa²/(Hz·rad/m)" if self.scaling == "density" else None
        return {"frequencies": "Hz", "wavenumbers": "rad/m",
                "power": power, "spectrum": None}


def _warn_spatial_aliasing(D, freqs, dx, slownesses, who):
    """Warn when the requested slowness range outruns the trace spacing.

    A slant stack reads the moveout only at the sensors, so between adjacent
    traces it sees the phase ``2*pi*f*p*dx`` modulo a turn. Past half a turn
    the stack can no longer tell ``p`` from ``p -/+ 1/(f*dx)``: measured on a
    900 Hz plane wave at ``p = +4e-4`` s/m with ``dx = 2`` m, the panel peaks
    at ``-1.550e-4`` against ``-1.556e-4`` predicted — the right event, the
    wrong slowness, and the wrong direction of travel. The bound
    ``|p| <= 1/(2*f*dx)`` is the trace-spacing criterion
    ``dx <= V_min/(2*f_max)`` Milkereit, Mooney & Kohler (1985), *Geophys.
    J. R. astr. Soc.* 82, 81-103, p. 82, give for the tau-p decomposition
    (after Stoffa et al. 1981); judging it on the 99 %-energy frequency
    rather than on ``f_max`` is uacpy guidance.

    Nothing recovers it. The wavenumber was undersampled by the array before
    the transform ran, which is why there is no spatial zero-padding knob
    here: padding a sum over sensors with zero traces adds zero terms to that
    sum and is a bit-exact no-op (unlike :func:`fk_transform`, whose spatial
    FFT length sets the wavenumber grid and so does interpolate it). The
    remedies are all upstream of the panel — a narrower slowness range, a
    low-passed gather, or a finer ``dx``.

    The bound is taken against the frequency below which 99% of the record's
    energy lies, not the Nyquist rate, so a narrowband gather is judged on the
    band it occupies. The quantile is deliberately generous: window leakage
    already lifts it (a clean 200 Hz tone reads 218.8 Hz, 9% high), which
    makes the guard fire slightly early rather than slightly late, and at
    ``p_max``'s 1e-3 default a 200 Hz tone still passes quietly.
    """
    p_max = float(np.max(np.abs(slownesses))) if slownesses.size else 0.0
    if p_max <= 0.0 or dx <= 0.0:
        return
    power = (np.abs(D) ** 2).sum(axis=1)
    total = power.sum()
    if not np.isfinite(total) or total <= 0.0:
        return              # a silent gather aliases nothing
    # The 99 % energy quantile (uacpy guidance, see the docstring).
    f_edge = float(freqs[np.searchsorted(np.cumsum(power) / total, 0.99)])
    if f_edge <= 0.0:
        return              # all energy at DC: every slowness is unaliased
    p_alias = 1.0 / (2.0 * f_edge * dx)
    if p_max <= p_alias:
        return
    # The three remedies are quoted rounded, and a reader types the quoted
    # number back. Round each one the SAFE way — down for a ceiling on |p| and
    # on dx, down for the low-pass corner — so that following the message
    # literally clears the guard instead of tripping it again on the third
    # significant figure.

    def _floor_sig(v, n=3):
        if not np.isfinite(v) or v <= 0.0:
            return v
        scale = 10.0 ** (np.floor(np.log10(v)) - (n - 1))
        return float(np.floor(v / scale) * scale)

    p_safe = _floor_sig(p_alias)
    f_safe = _floor_sig(1.0 / (2.0 * p_max * dx))
    dx_safe = _floor_sig(1.0 / (2.0 * f_edge * p_max))
    warnings.warn(
        f"{who}: the slowness axis reaches |p| = {p_max:.2e} s/m, but "
        f"with dx = {dx:g} m and 99% of the record's energy below "
        f"{f_edge:.0f} Hz the stack aliases beyond |p| = {p_safe:.3g} s/m — "
        f"an event steeper than that is indistinguishable from p -/+ "
        f"1/(f*dx) and can surface at the wrong slowness, or the wrong sign. "
        f"Cap the slowness range at {p_safe:.3g} s/m, low-pass the gather "
        f"below {f_safe:.3g} Hz, or sample the array at "
        f"dx = {dx_safe:.3g} m or finer. Zero-padding cannot help: the "
        f"wavenumber was undersampled before the transform ran.",
        NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
    )


def _fk_nfft(nfft, nt, nx):
    """Resolve the zero-padded f-k transform shape ``(NT, NX) >= (nt, nx)``."""
    if nfft is None:
        return nt, nx
    shape = (nfft, nfft) if np.isscalar(nfft) else tuple(nfft)
    if len(shape) != 2:
        raise ConfigurationError(
            "fk_transform: nfft must be an int or (n_time, n_space)"
            f"; got {len(shape)} entries.")
    NT, NX = (whole_number_or_none(n) for n in shape)
    if NT is None or NX is None:
        raise ConfigurationError(
            "fk_transform: nfft must be a whole number of samples, or a "
            f"(n_time, n_space) pair of them; got {nfft!r}.")
    if NT < nt or NX < nx:
        raise ConfigurationError(
            f"fk_transform: nfft {(NT, NX)} must be >= data shape {(nt, nx)} "
            "(zero-pad only, no truncation)")
    return NT, NX


def _require_forward_result(who, result, cls, transform, field):
    """The forward result an inverse takes whole, or a refusal saying how to
    hand it a filtered panel: the result carries the geometry the inverse
    needs, which a bare array does not."""
    if not isinstance(result, cls):
        raise ConfigurationError(
            f"{who}: takes the {cls.__name__} {transform} returned, which "
            f"carries the geometry the inverse needs; got "
            f"{type(result).__name__}.",
            remediation=f"Pass the {transform} result whole; for a filtered "
                        f"{field}, result._replace({field}=filtered).")


def _require_panel_rows(who, panel, axis, axis_name):
    """The panel as a float 2-D array with one row per value of its
    parameter axis (a ``_replace`` that changed one and not the other is
    refused)."""
    panel = np.asarray(panel, dtype=float)
    axis = np.atleast_1d(np.asarray(axis, dtype=float))
    if panel.ndim != 2 or panel.shape[0] != axis.size:
        raise ConfigurationError(
            f"{who}: the panel (shape {panel.shape}) must be 2-D with one "
            f"row per {axis_name} value ({axis.size}).")
    return panel, axis


def _flip_wavenumber_axis(F):
    """Negate the spatial-frequency convention of an unshifted 2-D DFT.

    numpy's ``fft2`` carries ``exp(-i2π(ft + νx))``, which puts a wave
    travelling towards +x on ``ω = -c·k``. Reversing the (unshifted) spatial
    axis re-indexes column ``ν`` to hold ``-ν``, so the wave lands on
    ``ω = +c·k`` — the package-wide ``k = ω/c`` convention that
    :func:`taup_transform` already uses. The map is
    its own inverse, so :func:`inverse_fk` applies the same reversal.
    """
    return np.roll(F[:, ::-1], 1, axis=1)


def _moveout_times(kind, taus, x, m):
    """Moveout time ``t(tau, x; m)`` for the requested Radon kind."""
    if kind == "parabolic":
        return taus + m * x ** 2
    return np.sqrt(taus ** 2 + (x / m) ** 2)


def _require_radon_kind(kind, who):
    """Refuse a ``kind`` that is not a Radon moveout family, sending the
    linear one to the slant stack."""
    if kind == "linear":
        raise ConfigurationError(
            f"{who}: the linear moveout t = tau + p*x is the slant stack, "
            f"which taup_transform / adjoint_taup compute.",
            remediation="Call taup_transform(data, sample_rate, dx, "
                        "slownesses) (adjoint_taup to go back), or pass "
                        "kind='parabolic' or 'hyperbolic'.")
    if kind not in _RADON_KINDS:
        raise ConfigurationError(
            f"{who}: kind must be one of {_RADON_KINDS}; got {kind!r}.")


def _gather_time_first(d, axis, who):
    """The 2-D gather ``d`` as ``(nt, nx)``. ``axis`` is its time axis:
    ``None`` reads axis 0 and warns when the shape looks like ``(nx, nt)``
    (:func:`_warn_if_gather_reads_transposed`); an integer is taken as
    given."""
    if axis is None:
        _warn_if_gather_reads_transposed(*d.shape, who)
        return d
    try:
        return np.moveaxis(d, int(axis), 0)
    except (np.exceptions.AxisError, TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"{who}: axis={axis!r} is not an axis of the 2-D gather shaped "
            f"{d.shape}; pass 0 for (nt, nx) or 1 for (nx, nt).") from exc


def _warn_if_gather_reads_transposed(nt, nx, who):
    """Warn when an ``(nt, nx)`` gather looks like ``(nx, nt)``: a few dozen
    time samples against more traces is a (space, time) array, and every
    transform here would read its traces as time and its samples as space.
    "A few dozen" is the channel-count bound the estimators' layout guards
    apply to a ``(n_samples, n_channels)`` record,
    :data:`~uacpy.core._validate._MAX_CHANNELS_GUESSED`."""
    if nt < nx and nt <= _MAX_CHANNELS_GUESSED:
        warnings.warn(
            f"{who}: data is shaped ({nt}, {nx}), read as {nt} time samples "
            f"of {nx} traces, which looks like a (traces, time) array. Pass "
            f"data.T if the first axis is space.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)


def radon_transform(data, sample_rate, dx, *, moveout, kind, x0=0.0,
                    axis=None):
    """Forward Radon transform of a ``(nt, nx)`` gather along a curved
    moveout family.

    Sums the data along moveout curves ``t = t(tau, x)``:

    * ``parabolic``   ``t = tau + q*x**2``     (``moveout`` = curvature q, s/m^2)
    * ``hyperbolic``  ``t = sqrt(tau^2+(x/v)^2)`` (``moveout`` = velocity v, m/s)

    Hyperbolic: the velocity stack of Thorson & Claerbout (1985),
    *Geophysics* 50, 2727-2741 (their operator L^T; Thorson 1984, SEP-39,
    eq. 1.1, with ``x`` the offset). Parabolic: the moveout ``t = tau + q*x^2``
    of Hampson (1986), *J. Can. Soc. Expl. Geophys.* 22, 44-55, eq. 10
    (``x`` the offset; usually applied after an NMO correction, which is the
    caller's step here). Discrete forms: Yilmaz (2001), *Seismic Data
    Analysis*, SEG, §6.4 eq. 6-10a and 6-18a, whose parabolic ``q`` over
    half-offset is 4x this one. Each trace is read along the curve by linear
    interpolation in time, with no ``dx`` weight on the sum.

    The linear family ``t = tau + p*x`` is the slant stack
    :func:`taup_transform` computes.

    Parameters
    ----------
    data : ndarray
        Gather, shape ``(nt, nx)`` (time down columns, offset across rows),
        or ``(nx, nt)`` with ``axis=1``.
    sample_rate : float
        Temporal sample rate (Hz).
    dx : float
        Sensor spacing (m).
    moveout : array
        Moveout parameters to scan (units per ``kind`` above).
    kind : {'parabolic', 'hyperbolic'}
        Moveout family.
    x0 : float
        Reference offset (m) subtracted from sensor positions.
    axis : int, optional
        The time axis of ``data``. ``None`` (default) is axis 0, with a
        warning when the shape looks like ``(nx, nt)``; an integer is taken
        as given.

    Returns
    -------
    RadonResult
        Namedtuple ``(moveout, taus, panel)``: the scanned moveout axis, the
        intercept-time axis (s), and the Radon panel ``(len(moveout), nt)``.
    """
    d = require_real_signal(
        data, "radon_transform", ndim=2, shape_hint=" (nt, nx)",
        why="; a complex gather's imaginary part is what a real-valued "
            "stack would discard.",
        remediation="Stack the real and imaginary parts separately "
                    "(the transform is linear), or use fk_transform, "
                    "which accepts complex data.")
    _require_radon_kind(kind, "radon_transform")
    d = _gather_time_first(d, axis, "radon_transform")
    nt, nx = d.shape
    sample_rate = require_positive_finite_scalar(
        sample_rate, "radon_transform", "sample_rate", " Hz")
    dx = require_positive_finite_scalar(dx, "radon_transform", "dx", " m")
    x = np.arange(nx) * dx - float(x0)
    moveout = np.atleast_1d(np.asarray(moveout, dtype=float))
    if kind == "hyperbolic" and np.any(moveout <= 0):
        raise ConfigurationError(
            "radon_transform: hyperbolic moveout is a velocity (m/s) and the "
            "moveout curve sqrt(tau^2 + (x/v)^2) divides by it, so every "
            f"value must be > 0; got min {moveout.min()}.")
    taus = np.arange(nt) / float(sample_rate)
    R = np.zeros((moveout.size, nt))
    for i, m in enumerate(moveout):
        for ix in range(nx):
            tt = _moveout_times(kind, taus, x[ix], m)
            R[i] += np.interp(tt, taus, d[:, ix], left=0.0, right=0.0)
    return RadonResult(moveout, taus, R, kind=kind, sample_rate=sample_rate,
                       dx=dx, nx=nx, x0=x0)


def adjoint_radon(R):
    """Adjoint (back-projection) Radon transform: ``(n_moveout, nt) -> (nt, nx)``.

    Spreads each Radon sample back along its moveout curve. This is the matched
    adjoint L of Thorson & Claerbout (1985), *Geophysics* 50, 2727-2741, not a
    least-squares inverse, so a forward-then-adjoint round trip comes back
    filtered, not exact: Yilmaz (2001) §6.4 eq. (6-10b)/(6-18b) "are not exact
    inverses" of the forward sums; the inverse needs a rho-type filter
    (Yilmaz eq. 6-11b; Claerbout 1985, *Imaging the Earth's Interior*, §3.5),
    so no scalar restores the amplitudes. The least-squares inverse
    ``(L^T L + beta I)^-1 L^T`` (Hampson 1986 eq. 9/16; Yilmaz eq. 6-16) is not
    computed. It is the exact transpose of
    :func:`radon_transform` for every ``kind`` — ``<L x, y> == <x, A y>`` to
    machine precision — which is what an iterative least-squares (sparse Radon)
    solver needs.

    Parameters
    ----------
    R : RadonResult
        What :func:`radon_transform` returned, whole: its ``panel`` is spread
        back over the ``nx`` traces of its ``kind``, ``sample_rate``, ``dx``
        and ``x0``. A filtered panel goes back as
        ``R._replace(panel=filtered)``.
    """
    _require_forward_result("adjoint_radon", R, RadonResult,
                            "radon_transform", "panel")
    kind, nx, x0 = R.kind, R.nx, R.x0
    sample_rate, dx = R.sample_rate, R.dx
    R, moveout = _require_panel_rows("adjoint_radon", R.panel, R.moveout,
                                     "moveout")
    nt = R.shape[1]
    if kind == "hyperbolic" and np.any(moveout <= 0):
        raise ConfigurationError(
            "adjoint_radon: hyperbolic moveout is a velocity (m/s) and the "
            "moveout curve sqrt(tau^2 + (x/v)^2) divides by it, so every "
            f"value must be > 0; got min {moveout.min()}.")
    fs = float(sample_rate)
    taus = np.arange(nt) / fs
    x = np.arange(int(nx)) * float(dx) - float(x0)
    out = np.zeros((nt, int(nx)))
    for i, m in enumerate(moveout):
        for ix in range(int(nx)):
            # Scatter: each Radon sample is split between the two grid samples
            # straddling t(tau, x) with the same weights the forward
            # `np.interp` gives them, which is the transpose of that
            # interpolation. Gathering instead — reading the curve back with
            # `np.interp(taus, tt, ...)` — only coincides with the transpose
            # when the moveout is a pure time shift (parabolic); a
            # hyperbolic curve compresses near tau=0 and the gather returns
            # early samples at a fraction of their forward weight.
            idx = _moveout_times(kind, taus, x[ix], m) * fs
            inside = (idx >= 0.0) & (idx <= nt - 1)
            j = np.floor(idx[inside]).astype(int)
            w = idx[inside] - j
            r = R[i][inside]
            out[:, ix] += np.bincount(j, weights=(1.0 - w) * r,
                                      minlength=nt)[:nt]
            out[:, ix] += np.bincount(j + 1, weights=w * r,
                                      minlength=nt + 1)[:nt]
    return out


#: Slownesses on the axis :func:`taup_transform` builds when ``n_slownesses``
#: is unset (uacpy guidance).
_TAUP_N_SLOWNESS = 201

#: Largest slowness (s/m) of that axis when ``p_max`` is unset: everything
#: with an apparent velocity above 1000 m/s, which spans the water column and
#: most sediments (uacpy guidance).
_TAUP_P_MAX = 1.0 / 1000.0


def taup_transform(data, sample_rate, dx, *, slownesses=None,
                   n_slownesses=None, p_max=None, x0=0.0, window="boxcar",
                   nfft=None, axis=None):
    """Forward linear tau-p (slant stack), frequency-domain.

    Returns a :class:`TauPResult` namedtuple ``(slownesses, taus, panel)``:
    slowness axis (s/m), intercept-time axis (s), and the panel ``(n_slownesses,
    NT)``.

    ``x0`` is the reference offset (m) subtracted from the sensor positions,
    as in :func:`radon_transform`: the moveout curve is
    ``t = tau + p*(x - x0)``. This is the linear Radon transform (slant
    stack); :func:`radon_transform` scans the curved families.

    The slant stack ``u(p, tau) = sum_x d(x, tau + p*(x - x0))`` (Claerbout
    1985, *Imaging the Earth's Interior*, §5.2 eq. 6; Yilmaz 2001, *Seismic
    Data Analysis*, §6.3 eq. 6-4b; the vespagram of Thomas, ch. 92 §3.2 in
    Havelock et al. (eds.), *Handbook of Signal Processing in Acoustics*,
    2008, without its 1/M), the tau-p plane-wave decomposition of Stoffa et
    al. (1981), *Geophysics* 46, 255-267. The sum carries no ``dx`` weight,
    and it is computed per frequency as Beylkin's fast discrete Radon
    transform on a periodic record (*IEEE Trans. ASSP* 35, 162-172, 1987,
    §II and §IV), which is where the circularity below comes from.

    Built from FFT products, the transform is **circular in tau**: each trace
    is read at ``(tau + p*(x - x0)) mod (NT/fs)``, ``NT`` being the time-FFT
    length, and shifted by a spectral phase ramp (band-limited, exact for any
    moveout, whole-sample or not). An intercept ``t0 - p*(x - x0)`` outside
    the ``[0, NT/fs)`` window (either sign) therefore stacks at full
    amplitude at that intercept **modulo** ``NT/fs``; ``nfft`` (below) adds a
    guard band against it.

    ``window`` is a temporal :func:`scipy.signal.get_window` spec (name or
    ``(name, *params)`` tuple) applied down each trace before the time FFT to
    curb leakage; the default ``'boxcar'`` (which ``None`` also selects) is
    no taper. ``nfft`` zero-pads the time FFT to
    ``NT >= nt`` samples; ``None`` keeps ``nt``. The ``tau`` spacing is
    ``1/fs`` either way — zero-padding does not refine it, it **lengthens**
    the tau axis into a guard band: an intercept up to ``(NT - nt)/fs`` s
    outside the record lands in the padded ``[nt/fs, NT/fs)`` rows instead of
    aliasing in among the physical taus.

    Parameters
    ----------
    data : ndarray
        Gather ``(nt, nx)``, or ``(nx, nt)`` with ``axis=1``.
    sample_rate : float
        Temporal sample rate (Hz).
    dx : float
        Sensor spacing (m).
    slownesses : array_like, optional
        The slowness axis (s/m); ``None`` builds one from ``n_slownesses`` and
        ``p_max``. Given, the axis is not built, so a given ``n_slownesses``
        or ``p_max`` gets a ``FallbackWarning``.
    n_slownesses : int, optional
        Slownesses of the built axis. Unset, 201 (uacpy guidance).
    p_max : float, optional
        Largest slowness (s/m) of the built axis. Unset, 1e-3 s/m, every
        apparent velocity above 1000 m/s (uacpy guidance).
    x0 : float, optional
        Reference offset (m). Default 0.
    window : str or tuple, optional
        Temporal taper (see above). Default ``'boxcar'``, no taper, which
        ``None`` also selects.
    nfft : int, optional
        Time-FFT length (see above); ``None`` keeps ``nt``.
    axis : int, optional
        The time axis of ``data``, as on :func:`radon_transform`.

    The spatial axis has no such knob, and deliberately so
    -----------------------------------------------------
    The slowness axis is yours to set outright — ``slownesses`` takes any
    array, uniform or not, and ``n_slownesses``/``p_max`` build one for you — so
    resolution in ``p`` is never limited by a transform length the way
    :func:`fk_transform`'s wavenumber axis is. There is correspondingly no
    spatial ``nfft``: this transform SUMS over sensors rather than
    transforming across them, so appending zero traces adds zero terms to that
    sum and changes nothing, bit for bit. (In ``fk_transform`` the spatial FFT
    length sets the wavenumber grid ``dk = 2*pi/(NX*dx)``, which is why the
    knob is real there and meaningless here.)

    What the array spacing DOES limit is aliasing. Between adjacent traces the
    stack sees ``2*pi*f*p*dx`` modulo a turn, so past ``|p| = 1/(2*f*dx)`` it
    cannot separate ``p`` from ``p -/+ 1/(f*dx)``: a 900 Hz plane wave at
    ``p = +4e-4`` s/m on a ``dx = 2`` m array surfaces at ``-1.55e-4`` — the
    wrong slowness AND the wrong direction of travel. A warning fires when the
    requested range crosses that bound, judged against the frequency holding
    99% of the record's energy rather than the Nyquist rate so a narrowband
    gather is measured on the band it actually occupies. Heed it upstream: no
    padding recovers a wavenumber the array never sampled.
    """
    d = require_real_signal(
        data, "taup_transform", ndim=2, shape_hint=" (nt, nx)",
        why="; a complex gather's imaginary part is what a real-valued "
            "stack would discard.",
        remediation="Stack the real and imaginary parts separately "
                    "(the transform is linear), or use fk_transform, "
                    "which accepts complex data.")
    d = _gather_time_first(d, axis, "taup_transform")
    nt, nx = d.shape
    fs = require_positive_finite_scalar(sample_rate, "taup_transform",
                                        "sample_rate", " Hz")
    dx = require_positive_finite_scalar(dx, "taup_transform", "dx", " m")
    NT = nt if nfft is None else whole_number_or_none(nfft)
    if NT is None:
        raise ConfigurationError(
            f"taup_transform: nfft must be a whole number of samples; got "
            f"{nfft!r}.")
    if NT < nt:
        raise ConfigurationError(
            f"taup_transform: nfft ({NT}) must be >= nt ({nt}) (zero-pad only)")
    d = d * _spectral_window("boxcar" if window is None else window,
                             nt)[:, None]
    x = np.arange(nx) * dx - float(x0)
    if slownesses is None:
        p_max = _TAUP_P_MAX if p_max is None else p_max
        n_p = (_TAUP_N_SLOWNESS if n_slownesses is None
               else require_whole_count(n_slownesses, "taup_transform",
                                        "n_slownesses", "slownesses"))
        slownesses = np.linspace(-p_max, p_max, n_p)
    else:
        unused = [f"{name}={value!r}" for name, value in (
            ("n_slownesses", n_slownesses), ("p_max", p_max)) if value is not None]
        if unused:
            warnings.warn(
                f"taup_transform: slownesses= is the axis itself, so "
                f"{' and '.join(unused)}, which build an axis, "
                f"{'is' if len(unused) == 1 else 'are'} not used.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    slownesses = np.atleast_1d(np.asarray(slownesses, dtype=float))
    D = np.fft.rfft(d, n=NT, axis=0)
    freqs = np.fft.rfftfreq(NT, 1.0 / fs)                # Hz
    omega = 2.0 * np.pi * freqs                          # rad/s
    _warn_spatial_aliasing(D, freqs, dx, slownesses, "taup_transform")
    taup = np.empty((slownesses.size, NT))
    for i, p in enumerate(slownesses):
        # Sign: numpy's forward transform carries exp(-j*omega*t), so a
        # +exp(j*omega*p*x) factor advances trace x by p*x. Summing over x is
        # then u(tau, p) = sum_x d(tau + p*x, x), the linear moveout curve.
        phase = np.exp(1j * omega[:, None] * (p * x)[None, :])
        taup[i] = np.fft.irfft(np.sum(D * phase, axis=1), n=NT)
    return TauPResult(slownesses, np.arange(NT) / fs, taup, sample_rate=fs,
                      dx=dx, nx=nx, x0=x0)


def adjoint_taup(taup):
    """Adjoint slant stack ``(n_slownesses, nt) -> (nt, nx)``.

    The back-projection ``d(t, x) = sum_p u(t - p*x, p)`` (Yilmaz 2001,
    *Seismic Data Analysis*, §6.3 eq. 6-5b; Beylkin 1987, *IEEE Trans. ASSP*
    35, eq. 1.6), the adjoint of :func:`taup_transform`, not its inverse: a
    forward-then-adjoint round trip returns the gather filtered by a gain of
    about ``1/(|f|*dx*dp)`` on a uniform slowness axis of step ``dp``
    (Beylkin eq. 1.2-1.3, ``R* K R = I``, with the ``dx`` and ``dp`` weights
    these sums do not carry), so no scalar restores its amplitudes. The rho
    filter ``|f|``, times ``dx*dp``, applied to each panel trace's spectrum
    before the back-projection restores them (Claerbout 1985, *Imaging the
    Earth's Interior*, §5.2 eq. 15); it is not applied here.

    Parameters
    ----------
    taup : TauPResult
        What :func:`taup_transform` returned, whole: its ``panel`` is spread
        back along each of its ``slownesses`` over the ``nx`` traces of its
        ``sample_rate``, ``dx`` and ``x0``. A filtered panel goes back as
        ``taup._replace(panel=filtered)``.
    """
    _require_forward_result("adjoint_taup", taup, TauPResult,
                            "taup_transform", "panel")
    sample_rate, dx, nx, x0 = taup.sample_rate, taup.dx, taup.nx, taup.x0
    u, slownesses = _require_panel_rows("adjoint_taup", taup.panel,
                                        taup.slownesses, "slowness")
    nt = u.shape[1]
    x = np.arange(int(nx)) * float(dx) - float(x0)
    U = np.fft.rfft(u, axis=1)
    omega = 2.0 * np.pi * np.fft.rfftfreq(nt, 1.0 / float(sample_rate))
    D = np.zeros((omega.size, int(nx)), dtype=complex)
    for i, p in enumerate(slownesses):
        # Conjugate phase of the forward transform (the adjoint): each slowness
        # is spread back along its own moveout, delayed by p*x.
        D += U[i][:, None] * np.exp(-1j * omega[:, None] * (p * x)[None, :])
    return np.fft.irfft(D, n=nt, axis=0)


def inverse_fk(FK):
    """Inverse f-k transform: the complex (fftshifted) spectrum of an
    :class:`FKResult` -> the gather, real for a real forward gather and
    complex for a complex one.

    Pass what :func:`fk_transform` returned (single-segment), whole; a
    filtered or muted spectrum goes back as ``FK._replace(spectrum=masked)``,
    in the ``fftshift``ed layout :func:`fk_transform` produces.

    The output has the **spectrum's** shape ``(NT, NX)`` — the zero-padded
    ``nfft`` shape when the forward transform was padded, with the original
    ``(nt, nx)`` gather in its top-left corner followed by the padding.
    The forward ``window`` taper is **not** undone: a windowed forward
    transform inverts to the *tapered* gather, and recovering the original
    data requires dividing the tapers back out (undefined where they are
    zero). For an exact round trip run ``fk_transform`` with its default
    ``window='boxcar'``.

    Parameters
    ----------
    FK : FKResult
        What :func:`fk_transform` returned; its ``spectrum`` is inverted.
    """
    _require_forward_result("inverse_fk", FK, FKResult, "fk_transform",
                            "spectrum")
    if FK.spectrum is None:
        raise ConfigurationError(
            "inverse_fk: spectrum is None — an f-k panel averaged over more "
            "than one segment has no phase and cannot be inverted. Re-run "
            "fk_transform with nperseg=None for an invertible spectrum.")
    fk = np.asarray(FK.spectrum)
    if fk.ndim != 2:
        raise ConfigurationError(
            "inverse_fk: FK must be 2-D (nt, nx)"
            f"; got shape {fk.shape}.")
    gather = np.fft.ifft2(
        _flip_wavenumber_axis(np.fft.ifftshift(fk, axes=(0, 1))))
    # A real gather keeps the real part: a mask that breaks the panel's
    # conjugate symmetry leaves an imaginary residue a real record has not.
    return gather if FK.complex_input else np.real(gather)


def fk_transform(data, sample_rate, dx, *, nperseg=None, noverlap=None,
                 window="boxcar", nfft=None, scaling='density', axis=None):
    """Frequency-wavenumber transform with optional Welch time-averaging.

    Returns an :class:`FKResult` namedtuple ``(frequencies, wavenumbers, power,
    spectrum)``. ``frequencies`` are in Hz; ``wavenumbers`` is the **angular**
    wavenumber ``k = 2π·ν`` in **rad/m** (the package-wide ``k = ω/c``
    convention), so a wave travelling towards +x at speed ``c`` sits on the
    line ``ω = +c·k`` — the same sign as the apparent slowness ``p = +1/c``
    that :func:`taup_transform` reports for it.
    The spatial axis is therefore the negative of raw ``np.fft.fft2``
    indexing, whose ``exp(-i2πνx)`` kernel would place that wave on
    ``ω = -c·k``; directional f-k muting must use this sign. The kernel
    ``exp(-iωt + ikx)`` is the 2-D Fourier transform of Yilmaz (2001),
    *Seismic Data Analysis*, SEG, App. A eq. A-40 and §1.2, and the FK
    analysis of Thomas, ch. 92 §3.3 in Havelock et al. (eds.), *Handbook of
    Signal Processing in Acoustics* (2008); :func:`inverse_fk` is its
    inverse, eq. A-41.
    ``power`` is the real ``|FK|^2`` panel (fftshifted); under the default
    ``scaling='density'`` it is a PSD density per ``Hz·rad/m`` with
    ``ΣP·Δf·Δk = ⟨x²⟩``, and the result's ``scaling`` attribute reads
    ``'density'`` — the wavenumber-frequency spectral density of Blake,
    *Mechanics of Flow-Induced Sound and Vibration*, vol. 1, §2.7.2 eq. 2.132,
    per Hz rather than per rad/s; with ``scaling='raw'`` it is the raw squared magnitude of
    the windowed, zero-padded FFT, which grows with the record size and
    carries no physical unit, and ``scaling`` reads ``'raw'``.
    :func:`~uacpy.plot.plot_fk` labels the panel from that attribute. Whenever the
    settings yield a single segment (``nperseg=None``, i.e. the whole record, or
    an ``nperseg``/``noverlap`` pair that fits only one block) ``spectrum`` is
    that segment's complex (fftshifted) panel for :func:`inverse_fk`. With
    several segments the time axis is split into overlapping blocks, ``|FK|^2``
    is averaged across them (variance ~1/N, standard deviation ~1/sqrt(N); a
    single-snapshot f-k panel is
    an inconsistent estimator), and ``spectrum`` is ``None`` — an averaged power
    panel has no single phase and is not invertible.

    Parameters
    ----------
    data : ndarray
        Gather ``(nt, nx)``, or ``(nx, nt)`` with ``axis=1``.
    sample_rate : float
        Temporal sample rate (Hz).
    dx : float
        Sensor spacing (m).
    nperseg : int, optional
        Time-segment length for Welch averaging. ``None`` (default) uses the
        whole record (one segment, invertible).
    noverlap : int, optional
        Overlap between segments (samples). Defaults, when ``nperseg`` is
        set, to the time taper's own overlap (the first entry of a
        ``[time_spec, space_spec]`` list), as on :func:`welch` (half a
        segment for a rectangular or Hann window, 78 % for flat-top); ``0``
        otherwise. Must satisfy ``0 <= noverlap < nperseg``. A given one on
        a record that holds a single segment (``nperseg=None`` always does)
        is not used, and a ``FallbackWarning`` says so.
    window : str, tuple or list, optional
        A :func:`scipy.signal.get_window` spec applied to both axes, or a
        ``[time_spec, space_spec]`` list. Default ``'boxcar'``, no taper,
        which ``None`` also selects (on either axis of a list).
    nfft : int or (int, int), optional
        Zero-padded transform shape ``(n_time, n_space)``; ``None`` keeps
        the segment's.
    scaling : {'density', 'raw'}, optional
        The panel's unit (see above). Default ``'density'``.
    axis : int, optional
        The time axis of ``data``, as on :func:`radon_transform`.
    """
    if scaling not in FK_SCALINGS:
        raise ConfigurationError(
            f"fk_transform: scaling must be one of {FK_SCALINGS}; got "
            f"{scaling!r}.")
    # Complex gathers are accepted (the 2-D FFT takes them); a NaN or Inf
    # would spread through every cell of the panel.
    d = require_finite_signal(data, "fk_transform")
    if d.ndim != 2:
        raise ConfigurationError(
            "fk_transform: data must be 2-D (nt, nx)"
            f"; got shape {d.shape}.")
    d = _gather_time_first(d, axis, "fk_transform")
    nt, nx = d.shape
    fs = require_positive_finite_scalar(
        sample_rate, "fk_transform", "sample_rate", " Hz")
    dx = require_positive_finite_scalar(dx, "fk_transform", "dx", " m")
    seg = nt if nperseg is None else whole_number_or_none(nperseg)
    if seg is None or seg > nt or seg < 1:
        raise ConfigurationError(
            f"fk_transform: nperseg must be a whole number of samples in "
            f"[1, nt={nt}]; got {nperseg!r}.")
    wt, wx = _fk_tapers(window, seg, nx)
    # The segments split the time axis, so the time taper sets the overlap.
    time_window = window[0] if isinstance(window, list) else window
    if noverlap is None:
        ov = 0 if nperseg is None else _default_noverlap(time_window, seg)
    else:
        ov = whole_number_or_none(noverlap)
    if ov is None or not (0 <= ov < seg):
        raise ConfigurationError(
            f"fk_transform: noverlap must be a whole number of samples in "
            f"[0, nperseg={seg}); got {noverlap!r}.")
    NF, NX = _fk_nfft(nfft, seg, nx)

    # Whole-segment starts only (trailing samples that don't fill a segment are
    # dropped, as in scipy's Welch); each block is therefore exactly `seg` long.
    starts = range(0, nt - seg + 1, seg - ov)
    power = np.zeros((NF, NX))
    last_spectrum = None
    n_seg = 0
    for s0 in starts:
        block = d[s0:s0 + seg]
        bw = block * wt[:, None] * wx[None, :]
        FKc = np.fft.fftshift(
            _flip_wavenumber_axis(np.fft.fft2(bw, s=(NF, NX))), axes=(0, 1))
        last_spectrum = FKc
        FKp = np.abs(FKc) ** 2
        if scaling == 'density':
            s2 = float(np.sum(wt ** 2) * np.sum(wx ** 2))
            # Density per (Hz · rad/m): the extra 2π converts the per-bin spatial
            # width to rad/m so that ΣP·Δf·Δk = ⟨x²⟩ still holds with k in rad/m.
            FKp = FKp * (float(dx) / (fs * s2 * 2.0 * np.pi))
        power += FKp
        n_seg += 1
    power /= n_seg
    if noverlap is not None and n_seg == 1:
        warnings.warn(
            f"fk_transform: noverlap={noverlap!r} is not used: the record "
            f"holds one {seg}-sample segment"
            + (" (nperseg=None takes the whole record)" if nperseg is None
               else f" of nperseg={nperseg}")
            + ", so there is no overlap between segments to set.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)

    freqs = np.fft.fftshift(np.fft.fftfreq(NF, d=1.0 / fs))
    # Angular wavenumber k = 2π·ν in rad/m (ν = fftfreq is cycles/m), matching
    # the package-wide convention k = ω/c used by the models: a wave of speed c
    # lies on the line ω = c·k (i.e. f = c·k/2π — the acoustic "sound cone").
    # The axis needs no negation here because `_flip_wavenumber_axis` already
    # re-indexed the panel columns onto it.
    wavenumbers = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(NX, d=dx))
    spectrum = last_spectrum if n_seg == 1 else None
    return FKResult(freqs, wavenumbers, power, spectrum, scaling=scaling,
                    complex_input=np.iscomplexobj(d))
