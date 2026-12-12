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
    normalize_axis, require_positive_finite_scalar, require_real_signal,
    require_whole_count, whole_number_or_none,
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
    """Radon panel over ``moveout`` and intercept ``taus``, with its family and geometry.

    Unpacks as ``moveout, taus, panel``; ``plot()`` draws it. ``kind`` says
    what ``moveout`` measures; the geometry lets :func:`adjoint_radon` take
    it whole.

    Parameters
    ----------
    moveout : ndarray
        Moveout axis: curvature, s/m², or velocity, m/s.
    taus : ndarray
        Intercept-time axis, s.
    panel : ndarray
        The panel ``(len(moveout), nt)``.
    kind : {'parabolic', 'hyperbolic'}
        The moveout family.
    sample_rate : float
        The gather's sample rate, Hz.
    dx : float
        The gather's sensor spacing, m.
    nx : int
        The gather's trace count.
    x0 : float, optional
        The reference offset, m. Default is 0.0.

    See Also
    --------
    radon_transform : Builds it.
    adjoint_radon : Spreads it back over the gather.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> R = sig.radon_transform(gather, 1000.0, 2.0,
    ...                         moveout=[1500.0, 2000.0], kind='hyperbolic')
    >>> R.kind, R.nx, R.panel.shape
    ('hyperbolic', 8, (2, 32))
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
    """Tau-p panel over ``slownesses`` and intercept ``taus``, with the forward geometry.

    Unpacks as ``slownesses, taus, panel``; ``plot()`` draws it. The
    geometry attributes let :func:`adjoint_taup` take it whole.

    Parameters
    ----------
    slownesses : ndarray
        Slowness axis, s/m.
    taus : ndarray
        Intercept-time axis, s.
    panel : ndarray
        The panel ``(n_slownesses, NT)``.
    sample_rate : float
        The gather's sample rate, Hz.
    dx : float
        The gather's sensor spacing, m.
    nx : int
        The gather's trace count.
    x0 : float, optional
        The reference offset, m. Default is 0.0.

    See Also
    --------
    taup_transform : Builds it.
    adjoint_taup : Spreads it back over the gather.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> taup = sig.taup_transform(gather, 1000.0, 2.0,
    ...                           slownesses=np.linspace(-1e-3, 1e-3, 5))
    >>> taup.nx, taup.taus.shape
    (8, (32,))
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
    """The ``(frequencies, wavenumbers, power, spectrum)`` tuple of :func:`fk_transform`.

    Unpacks four-wide; ``scaling`` and ``complex_input`` are attributes, read
    by ``uacpy.plot.plot_fk`` and :func:`inverse_fk`.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis, Hz, fftshifted.
    wavenumbers : ndarray
        Angular wavenumber axis, rad/m, fftshifted.
    power : ndarray
        Real ``|FK|**2`` panel ``(n_freq, n_k)``.
    spectrum : ndarray or None
        Complex panel of a single segment, None for an averaged one.
    scaling : {'density', 'raw'}
        The unit of ``power``.
    complex_input : bool, optional
        The forward gather was complex, so :func:`inverse_fk` returns it
        complex. Default is False.

    See Also
    --------
    fk_transform : Builds it.
    inverse_fk : Inverts its ``spectrum``.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> f, k, power, spectrum = sig.fk_transform(gather, 1000.0, 2.0)
    >>> f.shape, k.shape
    ((32,), (8,))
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
    (:func:`_warn_if_gather_reads_transposed`); a whole number is taken as
    given (:func:`~uacpy.core._validate.normalize_axis`)."""
    if axis is None:
        _warn_if_gather_reads_transposed(*d.shape, who)
        return d
    return np.moveaxis(d, normalize_axis(d, axis, who), 0)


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
    """Return the forward Radon transform of a gather along a curved moveout family.

    Sums each trace along ``t = tau + q*x**2`` (``'parabolic'``) or
    ``t = sqrt(tau**2 + (x/v)**2)`` (``'hyperbolic'``), read by linear
    interpolation in time, with no ``dx`` weight.

    Parameters
    ----------
    data : array_like
        Real gather ``(nt, nx)``, or ``(nx, nt)`` with ``axis=1``.
    sample_rate : float
        Temporal sample rate, Hz, positive and finite.
    dx : float
        Sensor spacing, m, positive and finite.
    moveout : array_like
        Moveout values to scan: curvature ``q``, s/m², or velocity ``v``, m/s,
        above 0.
    kind : {'parabolic', 'hyperbolic'}
        Moveout family; the linear one is :func:`taup_transform`.
    x0 : float, optional
        Reference offset subtracted from the sensor positions, m. Default is 0.0.
    axis : int, optional
        Time axis of ``data``. Default is None: axis 0, with a
        ``NumericsWarning`` when the shape looks like ``(nx, nt)``.

    Returns
    -------
    RadonResult
        ``(moveout, taus, panel)``: the moveout axis, intercept times (s), and
        the panel ``(len(moveout), nt)``.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a
        code: an unknown ``kind`` (``'linear'`` points to :func:`taup_transform`),
        a hyperbolic velocity not above 0.

    Warns
    -----
    NumericsWarning
        ``data`` shaped like ``(traces, time)`` while ``axis`` is unset.

    See Also
    --------
    adjoint_radon : Its transpose.
    taup_transform : The linear moveout family.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> R = sig.radon_transform(gather, 1000.0, 2.0,
    ...                         moveout=np.linspace(0.0, 1e-4, 3), kind='parabolic')
    >>> R.panel.shape, R.kind
    ((3, 32), 'parabolic')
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
    """Return the adjoint (back-projection) Radon transform, ``(n_moveout, nt) -> (nt, nx)``.

    Spreads each sample back along its moveout curve: the exact transpose of
    :func:`radon_transform` for each ``kind``, not its inverse.

    Parameters
    ----------
    R : RadonResult
        What :func:`radon_transform` returned, whole; a filtered panel goes
        back as ``R._replace(panel=filtered)``.

    Returns
    -------
    ndarray
        The gather ``(nt, nx)``, filtered rather than restored.

    Raises
    ------
    ConfigurationError
        Without a code: not a :class:`RadonResult`, a panel not one row per
        moveout value, a hyperbolic velocity not above 0.

    See Also
    --------
    radon_transform : The forward transform.
    adjoint_taup : The same for the linear family.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> R = sig.radon_transform(gather, 1000.0, 2.0,
    ...                         moveout=np.linspace(0.0, 1e-4, 3), kind='parabolic')
    >>> sig.adjoint_radon(R).shape
    (32, 8)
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
    """Return the linear tau-p transform (slant stack) of a gather, computed per frequency.

    ``u(p, tau) = sum_x d(x, tau + p*(x - x0))``, with no ``dx`` weight;
    circular in ``tau`` over the time-FFT length ``NT/fs``.

    Parameters
    ----------
    data : array_like
        Real gather ``(nt, nx)``, or ``(nx, nt)`` with ``axis=1``.
    sample_rate : float
        Temporal sample rate, Hz, positive and finite.
    dx : float
        Sensor spacing, m, positive and finite.
    slownesses : array_like, optional
        Slowness axis, s/m, any spacing. Default is None: built from
        ``n_slownesses`` and ``p_max``.
    n_slownesses : int, optional
        Points of the built axis, whole. Default is None: 201.
    p_max : float, optional
        Largest slowness of the built axis, s/m. Default is None: 1e-3, every
        apparent speed above 1000 m/s.
    x0 : float, optional
        Reference offset subtracted from the sensor positions, m. Default is 0.0.
    window : str or tuple, optional
        Temporal ``scipy.signal.get_window`` taper down each trace; None is
        ``'boxcar'``. Default is ``'boxcar'``.
    nfft : int, optional
        Time-FFT length ``NT >= nt``; the extra rows are a guard band against
        wrap-around, not a finer ``tau``. Default is None: ``nt``.
    axis : int, optional
        Time axis of ``data``. Default is None: axis 0, with a
        ``NumericsWarning`` when the shape looks like ``(nx, nt)``.

    Returns
    -------
    TauPResult
        ``(slownesses, taus, panel)``: s/m, s, and the panel
        ``(n_slownesses, NT)``.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``count.not_whole``,
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: an ``nfft`` not whole or below ``nt``.

    Warns
    -----
    FallbackWarning
        ``n_slownesses`` or ``p_max`` given with ``slownesses``, and not used.
    NumericsWarning
        The slowness axis passes ``1/(2*f*dx)`` at the frequency below which
        99 % of the energy lies, so the stack aliases; ``data`` shaped like
        ``(traces, time)`` while ``axis`` is unset.

    See Also
    --------
    adjoint_taup : Its adjoint.
    radon_transform : The curved moveout families.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> taup = sig.taup_transform(gather, 1000.0, 2.0,
    ...                           slownesses=np.linspace(-1e-3, 1e-3, 5))
    >>> taup.panel.shape
    (5, 32)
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
    """Return the adjoint slant stack, ``(n_slownesses, nt) -> (nt, nx)``.

    ``d(t, x) = sum_p u(t - p*x, p)``, the adjoint of :func:`taup_transform`,
    not its inverse: the rho filter is not applied.

    Parameters
    ----------
    taup : TauPResult
        What :func:`taup_transform` returned, whole; a filtered panel goes back
        as ``taup._replace(panel=filtered)``.

    Returns
    -------
    ndarray
        The gather ``(nt, nx)``, filtered by about ``1/(|f|*dx*dp)``.

    Raises
    ------
    ConfigurationError
        Without a code: not a :class:`TauPResult`, a panel not one row per
        slowness.

    See Also
    --------
    taup_transform : The forward slant stack.
    adjoint_radon : The same for the curved families.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> taup = sig.taup_transform(gather, 1000.0, 2.0,
    ...                           slownesses=np.linspace(-1e-3, 1e-3, 5))
    >>> sig.adjoint_taup(taup).shape
    (32, 8)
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
    """Return the gather of an :class:`FKResult`'s complex spectrum.

    Real for a real forward gather, complex for a complex one. A muted
    spectrum goes back as ``FK._replace(spectrum=masked)``, fftshifted. The
    forward window is not undone.

    Parameters
    ----------
    FK : FKResult
        What :func:`fk_transform` returned from a single segment, whole.

    Returns
    -------
    ndarray
        The gather, the spectrum's shape: with ``nfft``, the original data in
        its top-left corner, then the padding.

    Raises
    ------
    ConfigurationError
        Without a code: not an :class:`FKResult`, a ``spectrum`` of None (an
        averaged panel), a spectrum not 2-D.

    See Also
    --------
    fk_transform : The forward transform.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> back = sig.inverse_fk(sig.fk_transform(gather, 1000.0, 2.0))
    >>> bool(np.allclose(back, gather))
    True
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
    """Return the frequency-wavenumber transform of a gather, optionally Welch-averaged.

    ``wavenumbers`` is the angular ``k = 2*pi*nu``, rad/m, signed so a wave
    towards +x at speed ``c`` lies on ``omega = +c*k``: the negative of raw
    ``np.fft.fft2`` indexing.

    Parameters
    ----------
    data : array_like
        Gather ``(nt, nx)``, or ``(nx, nt)`` with ``axis=1``; real or complex.
    sample_rate : float
        Temporal sample rate, Hz, positive and finite.
    dx : float
        Sensor spacing, m, positive and finite.
    nperseg : int, optional
        Time-segment length for Welch averaging, 1 to ``nt``. Default is None:
        the whole record, one invertible segment.
    noverlap : int, optional
        Segment overlap, samples, ``0 <= noverlap < nperseg``. Default is None:
        the time taper's own overlap, as on :func:`welch`, when ``nperseg`` is set.
    window : str, tuple or list, optional
        A ``scipy.signal.get_window`` spec for both axes, or a
        ``[time_spec, space_spec]`` list; None is ``'boxcar'``. Default is
        ``'boxcar'``.
    nfft : int or (int, int), optional
        Zero-padded shape ``(n_time, n_space)``, no smaller than the segment.
        Default is None: the segment's shape.
    scaling : {'density', 'raw'}, optional
        ``'density'``, a PSD per Hz per rad/m with ``sum(P)*df*dk = <x**2>``;
        ``'raw'``, the squared FFT magnitude. Default is ``'density'``.
    axis : int, optional
        Time axis of ``data``. Default is None: axis 0, with a
        ``NumericsWarning`` when the shape looks like ``(nx, nt)``.

    Returns
    -------
    FKResult
        ``(frequencies, wavenumbers, power, spectrum)``, fftshifted; Hz,
        rad/m, the real ``|FK|**2`` panel, and the complex panel, None when
        several segments were averaged.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: an unknown ``scaling``, ``data`` not 2-D,
        ``nperseg`` or ``noverlap`` out of range, an ``nfft`` not whole or
        smaller than the data, a ``window`` list not of two entries.

    Warns
    -----
    FallbackWarning
        ``noverlap`` given on a record holding one segment, and not used.
    NumericsWarning
        ``data`` shaped like ``(traces, time)`` while ``axis`` is unset.

    See Also
    --------
    inverse_fk : Back to the gather.
    uacpy.plot.plot_fk : Draws the panel in its ``scaling``.

    Notes
    -----
    One segment is not a consistent estimate: averaging N segments with
    ``nperseg`` cuts its variance about as 1/N, at the cost of the phase.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> gather = np.random.default_rng(0).standard_normal((32, 8))
    >>> fk = sig.fk_transform(gather, 1000.0, 2.0)
    >>> fk.power.shape, fk.scaling
    ((32, 8), 'density')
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
