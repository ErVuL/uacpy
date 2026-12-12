"""Time-resolved views of a signal: when its content occurs.

:func:`spectrogram`, :func:`stft` / :func:`inverse_stft`, :func:`cwt` /
:func:`inverse_cwt`,
:func:`wigner_ville`, the analytic signal and its :func:`envelope` and
:func:`instantaneous_frequency`, and the cepstra (:func:`cepstrum`,
:func:`complex_cepstrum` / :func:`inverse_complex_cepstrum`).
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections import namedtuple
from typing import Optional
import numpy as np
import scipy.signal as _sig
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
)
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.acoustics import power_to_dB
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import (
    normalize_axis, require_at_most_nyquist, require_finite_signal,
    require_positive_finite_scalar, require_real_signal,
)
from uacpy.acoustic_signal._results import POWER_UNITS, PlottedResult
from functools import lru_cache
from scipy.integrate import cumulative_trapezoid
from scipy.signal import hilbert
from scipy.special import gamma
from uacpy.acoustic_signal.spectral import (
    _require_bin_scaling, _time_axis_last, _warn_two_sided,
)
from uacpy.acoustic_signal._windows import _welch_noverlap, _welch_nperseg


# ──────────────────────────────────────────────────────────────────────
# Time-resolved views
#
# What the record contains as a function of
# time as well as frequency: Hilbert, spectrogram, wavelet, Wigner-Ville,
# cepstrum.
# ──────────────────────────────────────────────────────────────────────


class WignerVilleResult(PlottedResult,
                        namedtuple("WignerVilleResult", "frequencies times distribution")):
    """Wigner-Ville distribution over ``frequencies`` and ``times``.

    Unpacks as ``frequencies, times, distribution``; ``plot()`` draws it.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis, Hz.
    times : ndarray
        Time axis, s.
    distribution : ndarray
        Real ``(NF, n)``.

    See Also
    --------
    wigner_ville : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> f, t, d = sig.wigner_ville(x[:256], fs)
    >>> f.shape, t.shape
    ((256,), (256,))
    """

    __slots__ = ()

    _plotter = "plot_wigner_ville"
    _plot_fields = ("frequencies", "times", "distribution")

    def _field_units(self):
        return {"frequencies": "Hz", "times": "s", "distribution": None}


class CWTResult(PlottedResult,
                namedtuple("CWTResult", "frequencies times coefficients")):
    """Continuous wavelet transform: ``frequencies``, sample ``times``, ``coefficients``.

    Unpacks three-wide; the forward settings ride on attributes, so
    :func:`inverse_cwt` takes it whole. ``plot()`` draws it.

    Parameters
    ----------
    frequencies : ndarray
        Analysis frequencies, Hz.
    times : ndarray
        Sample times, s.
    coefficients : ndarray
        Complex ``(..., n_frequencies, n_times)``.
    sample_rate : float
        The forward sample rate, Hz.
    wavelet : {'morlet', 'paul', 'dog'}
        The analysing wavelet.
    w0 : float, optional
        The Morlet frequency, None for the others. Default is None.
    order : int, optional
        The Paul or DOG order, None for Morlet. Default is None.

    See Also
    --------
    cwt : Builds it.
    inverse_cwt : Inverts it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> W = sig.cwt(x, fs, wavelet='dog')
    >>> W.wavelet, W.order, W.w0
    ('dog', 2, None)
    """

    _attrs = ("sample_rate", "wavelet", "w0", "order")
    _plotter = "plot_cwt"

    def __new__(cls, frequencies, times, coefficients, *, sample_rate,
                wavelet, w0=None, order=None):
        self = super().__new__(cls, frequencies, times, coefficients)
        self.sample_rate = float(sample_rate)
        self.wavelet = str(wavelet)
        self.w0 = None if w0 is None else float(w0)
        self.order = None if order is None else int(order)
        return self

    def _field_units(self):
        return {"frequencies": "Hz", "times": "s", "coefficients": None}

    def _declared_dims(self):
        # Channel axes lead, so a channel axis as long as the frequency or
        # time axis is not read as either.
        ndim = np.ndim(self.coefficients)
        return {"coefficients":
                tuple(f"coefficients_dim{i}" for i in range(ndim - 2))
                + ("frequencies", "times")}


#: Unit of the STFT coefficients, per scaling: they carry the square root of
#: the scaling's factor.
_STFT_UNITS = {"density": "Pa/√Hz", "spectrum": "Pa"}


class SpectrogramResult(PlottedResult,
                        namedtuple("SpectrogramResult",
                                   "frequencies times power")):
    """Spectrogram: ``frequencies``, ``times`` and the ``power`` panel.

    Unpacks as ``frequencies, times, power``; ``plot()`` draws it, and
    ``scaling`` says what the panel holds.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis, Hz.
    times : ndarray
        Segment centres, s.
    power : ndarray
        The panel ``(..., frequency, time)``.
    scaling : {'density', 'spectrum'}, optional
        Pa²/Hz or Pa². Default is ``'density'``.

    See Also
    --------
    spectrogram : Builds it.
    uacpy.plot.plot_spectrogram : Draws it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> S = sig.spectrogram(x, fs, nperseg=100)
    >>> S.scaling, S.level_dB().shape
    ('density', (51, 19))
    """

    _attrs = ("scaling",)
    _plotter = "plot_spectrogram"
    _plot_fields = ("frequencies", "times", "power")
    _plot_defaults = ("scaling",)

    def __new__(cls, frequencies, times, power, scaling="density"):
        self = super().__new__(cls, frequencies, times, power)
        self.scaling = str(scaling)
        return self

    def level_dB(self, ref=REFERENCE_PRESSURE_WATER):
        """Return the panel in dB re ``ref``, the levels ``plot()`` draws.

        dB re ``ref**2``/Hz under ``'density'``, dB re ``ref**2`` under ``'spectrum'``.

        Parameters
        ----------
        ref : float, optional
            Reference pressure, Pa. Default is 1e-06.

        Returns
        -------
        numpy.ndarray
            The levels, the shape of ``power``.
        """
        return power_to_dB(self.power, ref)

    def _field_units(self):
        return {"frequencies": "Hz", "times": "s",
                "power": POWER_UNITS[self.scaling]}


class STFTResult(PlottedResult,
                 namedtuple("STFTResult", "frequencies times coefficients")):
    """Short-time Fourier transform: ``frequencies``, ``times`` and complex ``coefficients``.

    Unpacks three-wide; the segmentation rides on attributes, so
    :func:`inverse_stft` takes it whole. ``plot()`` draws ``|coefficients|**2``.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis, Hz.
    times : ndarray
        Segment centres, s.
    coefficients : ndarray
        Complex panel, one column per segment, Pa/√Hz or Pa.
    scaling : {'density', 'spectrum'}, optional
        The coefficients' unit. Default is ``'density'``.
    sample_rate : float, optional
        The forward sample rate, Hz. Default is None: not invertible.
    window : str, tuple or array_like, optional
        The forward window, as given. Default is None.
    nperseg : int, optional
        The resolved segment length. Default is None.
    noverlap : int, optional
        The resolved overlap. Default is None.
    nfft : int, optional
        The resolved FFT length. Default is None.
    detrend : str, callable or bool, optional
        The forward detrend, False for none. Default is None.

    See Also
    --------
    stft : Builds it.
    inverse_stft : Inverts it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> Z = sig.stft(x, fs, nperseg=100, detrend=False)
    >>> Z.nperseg, Z.detrend
    (100, False)
    """

    _attrs = ("scaling", "sample_rate", "window", "nperseg", "noverlap",
              "nfft", "detrend")
    _plotter = "plot_spectrogram"
    _plot_fields = ("frequencies", "times", "coefficients")
    _plot_defaults = ("scaling", "mode")

    #: The panel kind :func:`~uacpy.plot.plot_spectrogram` draws: complex
    #: coefficients, drawn as their square.
    mode = "complex"

    def __new__(cls, frequencies, times, coefficients, scaling="density", *,
                sample_rate=None, window=None, nperseg=None, noverlap=None,
                nfft=None, detrend=None):
        self = super().__new__(cls, frequencies, times, coefficients)
        self.scaling = str(scaling)
        self.sample_rate = None if sample_rate is None else float(sample_rate)
        self.window = window
        self.nperseg = None if nperseg is None else int(nperseg)
        self.noverlap = None if noverlap is None else int(noverlap)
        self.nfft = None if nfft is None else int(nfft)
        self.detrend = detrend
        return self

    def _field_units(self):
        return {"frequencies": "Hz", "times": "s",
                "coefficients": _STFT_UNITS[self.scaling]}


def _real_record(data, axis, who, why):
    """``(x, axis)``: ``data`` as a real ``float`` array with a time axis,
    and that axis as a non-negative index. Every other axis is a channel."""
    arr = np.asarray(data)
    if arr.ndim == 0:
        raise ConfigurationError(
            f"{who}: data must have a time axis; got a scalar.")
    x = require_real_signal(arr, who, ndim=arr.ndim, why=why)
    return x, normalize_axis(x, axis, who)


def analytic_signal(data, *, axis=-1):
    """Return the analytic signal ``data + j*Hilbert(data)`` of a real signal.

    Parameters
    ----------
    data : array_like
        Real signal, time along ``axis``; every other axis is a channel.
    axis : int, optional
        The time axis. Default is -1.

    Returns
    -------
    ndarray
        Complex, the shape of ``data``.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``,
        ``signal.empty``, ``signal.not_finite``; without a code: a scalar.

    See Also
    --------
    envelope : Its magnitude.
    instantaneous_frequency : Its phase rate.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> sig.analytic_signal(x).dtype
    dtype('complex128')
    """
    return _analytic_signal(data, "analytic_signal", axis)


def _analytic_signal(data, who, axis=-1):
    """:func:`analytic_signal`, its refusals naming ``who`` — the public
    function the caller used."""
    xr, axis = _real_record(
        data, axis, who,
        why="; the analytic/Hilbert representation is only defined for a "
            "real signal.")
    return hilbert(xr, axis=axis)


def envelope(data, *, axis=-1):
    """Return the instantaneous amplitude ``|analytic_signal(data)|``.

    Parameters
    ----------
    data : array_like
        Real signal, time along ``axis``; every other axis is a channel.
    axis : int, optional
        The time axis. Default is -1.

    Returns
    -------
    ndarray
        The envelope, the shape of ``data``.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``,
        ``signal.empty``, ``signal.not_finite``; without a code: a scalar.

    See Also
    --------
    analytic_signal : The complex signal.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> round(float(sig.envelope(x)[500]), 3)
    1.0
    """
    return np.abs(_analytic_signal(data, "envelope", axis))


def instantaneous_frequency(data, sample_rate: float, *, axis=-1):
    """Return the instantaneous frequency (Hz) from the analytic-signal phase.

    Centred differences of the unwrapped phase, time-aligned with ``data``.

    Parameters
    ----------
    data : array_like
        Real signal, time along ``axis``; every other axis is a channel.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    axis : int, optional
        The time axis. Default is -1.

    Returns
    -------
    ndarray
        Frequency, Hz, the shape of ``data``.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``,
        ``signal.empty``, ``signal.not_finite``, ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: a scalar.

    See Also
    --------
    analytic_signal : The complex signal.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> round(float(sig.instantaneous_frequency(x, fs)[500]), 1)
    100.0
    """
    fs = require_positive_finite_scalar(
        sample_rate, "instantaneous_frequency", "sample_rate", " Hz")
    z = _analytic_signal(data, "instantaneous_frequency", axis)
    axis = normalize_axis(z, axis, "instantaneous_frequency")
    phase = np.unwrap(np.angle(z), axis=axis)
    return np.gradient(phase, axis=axis) / (2.0 * np.pi) * fs


def _smoothing_window(spec, name):
    """Centered, odd-length smoothing window from a ``None`` / int / array spec.

    ``None`` -> no smoothing. An int ``L`` -> a symmetric Hann window of
    length ``L``. A 1-D array is used verbatim. An even length, int or
    array, is refused: an even window has no centre sample to put the peak
    on. Returns ``(w, half)`` with ``w`` of length ``2*half+1`` centered at
    index ``half`` (so ``w[half+k]`` weights offset ``k``); ``(None, 0)`` for
    no smoothing.
    """
    if spec is None:
        return None, 0
    if np.isscalar(spec):
        L = int(spec)
        if L < 1:
            raise ConfigurationError(
                f"wigner_ville: {name} length must be >= 1; got {L}.")
        size = L
    else:
        w = np.asarray(spec, dtype=float)
        if w.ndim != 1 or w.size < 1:
            raise ConfigurationError(
                f"wigner_ville: {name} must be a 1-D window; "
                f"got shape {w.shape}.")
        size = w.size
    if size % 2 == 0:
        # The transform's .real relies on acc(-tau) = conj(acc(tau)), which
        # a window holds only with its peak on a centre sample: trimming an
        # even symmetric window (hann(6)[:-1]) puts the peak off-centre
        # (measured up to 59 % error at L = 4), and any other odd window made
        # from it would be a window the caller did not pass.
        raise ConfigurationError(
            f"wigner_ville: {name} is {size} samples long, an even length; "
            f"the smoothing window must have an odd length, centred on its "
            f"middle sample.",
            remediation=f"Pass a window of {size - 1} or {size + 1} samples"
                        + ("." if np.isscalar(spec)
                           else ", e.g. np.delete(w, w.size // 2) to drop "
                                "one of its two middle samples."))
    if np.isscalar(spec):
        w = _sig.get_window("hann", size, fftbins=False).astype(float)
    return w, w.size // 2


# Cap on a time-frequency surface, in bytes, checked before it is allocated:
# 1 GiB, the ceiling ``detect._MAX_AMBIGUITY_CELLS`` sets for its surface.
_MAX_SURFACE_BYTES = 1 << 30

# The (NF, n) float64 Wigner-Ville distribution under that cap: 2**27 cells.
_MAX_WIGNER_CELLS = _MAX_SURFACE_BYTES // 8


# Largest fraction of a complex signal's energy ``wigner_ville`` accepts at
# negative frequencies (-30 dB; uacpy guidance); more would draw visible
# ridges at fs/2 - f.
_WIGNER_NEGATIVE_ENERGY_MAX = 1e-3


def wigner_ville(data, sample_rate: float, *, analytic: Optional[bool] = None,
                 lag_smoothing=None, time_smoothing=None, nfft=None):
    """Return the discrete (smoothed-pseudo-) Wigner-Ville distribution of a 1-D signal.

    Real, on ``[0, fs/2)`` at ``k*fs/(2*NF)`` and periodic in frequency with
    period ``fs/2``: alias-free for content in ``[0, fs/2)`` only. Not
    invertible.

    Parameters
    ----------
    data : array_like
        1-D signal, real, or complex with under 0.1 % of its energy at negative
        frequencies.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    analytic : bool, optional
        Use the analytic signal of real input; not read for complex input.
        Default is None: True.
    lag_smoothing : int or array_like, optional
        Lag window ``h(tau)``, odd length (an int is a Hann of that length): the
        pseudo-WVD. Default is None: full lag.
    time_smoothing : int or array_like, optional
        Time window ``g``, odd length: the smoothed pseudo-WVD. Default is
        None: none.
    nfft : int, optional
        Zero-padded lag FFT length, at least ``n``. Default is None: ``n``.

    Returns
    -------
    WignerVilleResult
        ``(frequencies, times, distribution)``: Hz, s, real ``(NF, n)``.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: data not 1-D, ``nfft`` below ``n``, past
        2**27 cells, too much negative-frequency energy, a smoothing window
        even, empty or not 1-D.

    Warns
    -----
    FallbackWarning
        ``analytic`` given with complex data, and not used.

    See Also
    --------
    spectrogram : The cross-term-free, coarser panel.

    Notes
    -----
    For complex baseband in ``(-fs/4, fs/4)``, shift it up by ``fs/4``
    (``z * np.exp(2j * np.pi * (fs / 4) * t)``) and subtract ``fs/4`` from
    the frequencies.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> V = sig.wigner_ville(x[:256], fs)
    >>> V.distribution.shape
    (256, 256)
    """
    xc = np.asarray(data)
    if xc.ndim != 1:
        raise ConfigurationError(
            f"wigner_ville: data must be 1-D; got shape {xc.shape}.")
    require_finite_signal(xc, "wigner_ville")
    if np.iscomplexobj(xc):
        # Negative-frequency energy fraction, measured twice and the smaller
        # kept: a real -f component shows in both. The rectangular DFT reads
        # an analytic signal's exact zero there but leaks an off-bin +f tone
        # into it (0.4 % for 100 Hz in 256 samples at 1 kHz); the Hann-
        # windowed DFT suppresses that leakage.
        bins = np.fft.fftfreq(xc.size)
        # The Nyquist bin (-0.5 for an even length) is both +fs/2 and -fs/2.
        neg = (bins < 0.0) & (bins > -0.5)
        fractions = []
        for taper in (np.ones(xc.size), np.hanning(xc.size)):
            spectrum = np.abs(np.fft.fft(xc * taper)) ** 2
            fractions.append(float(spectrum[neg].sum())
                             / max(float(spectrum.sum()), np.finfo(float).tiny))
        fraction = min(fractions)
        if fraction > _WIGNER_NEGATIVE_ENERGY_MAX:
            raise ConfigurationError(
                f"wigner_ville: {100.0 * fraction:.3g} % of the "
                f"complex signal's energy is at negative frequencies; the "
                f"discrete Wigner-Ville distribution is periodic in "
                f"frequency with period fs/2, so content at -f would be "
                f"drawn at fs/2 - f on the returned [0, fs/2) axis.",
                remediation="Shift a complex baseband signal whose band "
                            "sits in (-fs/4, fs/4) up by fs/4 (z * "
                            "exp(2j*pi*(fs/4)*t)) and subtract fs/4 from "
                            "the returned frequencies, or pass the real "
                            "signal and let analytic=True form the "
                            "analytic signal.")
        if analytic is not None:
            warnings.warn(
                f"wigner_ville: analytic={analytic!r} chooses how a REAL "
                f"record is formed, and data is already complex, so analytic "
                f"is not used.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        z = xc
    elif analytic is None or analytic:
        z = analytic_signal(xc)
    else:
        z = xc.astype(complex)
    n = z.size
    fs = require_positive_finite_scalar(sample_rate, "wigner_ville",
                                        "sample_rate", " Hz")
    NF = n if nfft is None else int(nfft)
    if NF < n:
        raise ConfigurationError(
            f"wigner_ville: nfft ({NF}) must be >= n ({n}) (zero-pad only)")
    hv, Lh = _smoothing_window(lag_smoothing, "lag_smoothing")
    gv, Lg = _smoothing_window(time_smoothing, "time_smoothing")
    lag_cap = n - 1 if hv is None else Lh
    cells = NF * n
    if cells > _MAX_WIGNER_CELLS:
        raise ConfigurationError(
            f"wigner_ville: the distribution would be {NF} x {n} = {cells} "
            f"float64 cells ({cells * 8 / 2 ** 30:.2f} GiB), past the "
            f"{_MAX_WIGNER_CELLS} cell cap "
            f"({_MAX_WIGNER_CELLS * 8 / 2 ** 30:.2f} GiB). Shorten or "
            f"decimate the record, or pass a smaller nfft; lag_smoothing "
            f"bounds the lags, not the surface.")
    W = np.zeros((NF, n))
    for ti in range(n):
        taumax = min(ti, n - 1 - ti, lag_cap)
        taus = np.arange(-taumax, taumax + 1)
        if gv is None:
            acc = z[ti + taus] * np.conj(z[ti - taus])
        else:
            # All lags at once over the full time-smoothing support
            # m in [-Lg, Lg]. Per lag tau the valid support is |m| <= mmax
            # with mmax = min(Lg, ti - |tau|, n - 1 - ti - |tau|) (both
            # z[ti+tau+m] and z[ti-tau+m] in range); out-of-support terms
            # are masked to zero, indices clipped so the masked positions
            # never index out of bounds.
            ms = np.arange(-Lg, Lg + 1)
            mmax = np.minimum(Lg, np.minimum(ti - np.abs(taus),
                                             n - 1 - ti - np.abs(taus)))
            valid = np.abs(ms)[None, :] <= mmax[:, None]
            ip = np.clip(ti + taus[:, None] + ms[None, :], 0, n - 1)
            im = np.clip(ti - taus[:, None] + ms[None, :], 0, n - 1)
            gw = gv[Lg + ms]
            prod = np.where(valid, gw[None, :] * z[ip] * np.conj(z[im]), 0.0)
            wsum = np.where(valid, gw[None, :], 0.0).sum(axis=1)
            acc = prod.sum(axis=1) / wsum
        if hv is not None:
            acc = acc * hv[Lh + taus]
        kernel = np.zeros(NF, dtype=complex)
        # Lag axis in FFT order: lag 0 at index 0, negative lags wrapped to the
        # top of the buffer, zeros in the unfilled middle (the zero-padding).
        kernel[(taus + NF) % NF] = acc
        # acc(-tau) = conj(acc(tau)) — a symmetric smoothing window preserves
        # that — so the transform is real and `.real` drops only rounding
        # error, not signal. An asymmetric `lag_smoothing` array breaks the
        # symmetry and the discarded imaginary part is then meaningful.
        W[:, ti] = np.real(np.fft.fft(kernel))
    f = np.arange(NF) * fs / (2.0 * NF)
    t = np.arange(n) / fs
    return WignerVilleResult(f, t, W)


#: The Morlet central (non-dimensional) frequency :func:`cwt` and
#: :func:`inverse_cwt` take when ``w0`` is unset: Torrence & Compo (1998),
#: Eq. 1, "here taken to be 6 to satisfy the admissibility condition".
_MORLET_W0 = 6.0


def _wavelet_settings(wavelet, w0, order, who):
    """``(w0, order)`` as the transform reads them: unset, ``w0`` is
    :data:`_MORLET_W0` and ``order`` 4 for ``'paul'``, 2 for ``'dog'``. The
    Morlet wavelet reads ``w0`` alone and Paul / DOG read ``order`` alone,
    so a given setting the chosen wavelet does not read gets a
    FallbackWarning naming it, and the transform runs as if it were unset."""
    if wavelet == "morlet" and order is not None:
        warnings.warn(
            f"{who}: wavelet='morlet' does not read order= (got {order!r}); "
            f"the Morlet wavelet is set by w0 alone.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        order = None
    if wavelet in ("paul", "dog") and w0 is not None:
        warnings.warn(
            f"{who}: wavelet={wavelet!r} does not read w0= (got {w0!r}); its "
            f"shape is set by order alone.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        w0 = None
    return (_MORLET_W0 if w0 is None else w0,
            (4 if wavelet == "paul" else 2) if order is None else order)


def _wavelet_fourier(wavelet, s, omega, w0, order):
    """Fourier-domain daughter wavelet ``psi_hat(s*omega)`` and the Fourier
    frequency<->scale factor ``f = factor*fs/s`` (Torrence & Compo 1998, Table 1).
    ``omega`` is in rad/sample."""
    so = s * omega
    pos = omega > 0.0
    if wavelet == "morlet":
        psi = (np.pi ** -0.25) * np.exp(-0.5 * (so - w0) ** 2) * pos
        factor = (w0 + np.sqrt(2.0 + w0 ** 2)) / (4.0 * np.pi)
    elif wavelet == "paul":
        m = order
        norm = 2.0 ** m / np.sqrt(m * math.factorial(2 * m - 1))
        psi = np.zeros(omega.shape, dtype=complex)
        psi[pos] = norm * (so[pos] ** m) * np.exp(-so[pos])
        factor = (2.0 * m + 1.0) / (4.0 * np.pi)
    elif wavelet == "dog":
        m = order
        norm = -(1j ** m) / np.sqrt(gamma(m + 0.5))
        psi = norm * (so ** m) * np.exp(-0.5 * so ** 2)  # real wavelet: all omega
        factor = np.sqrt(m + 0.5) / (2.0 * np.pi)
    else:
        raise ConfigurationError(
            f"cwt: unknown wavelet {wavelet!r}; choose 'morlet', 'paul', or 'dog'"
        )
    return psi, factor


@lru_cache(maxsize=None)
def _reconstruction_constants(wavelet, w0, order):
    """``(C_delta, psi0(0))`` for the Torrence & Compo (1998) eq.-11 inverse.

    ``psi0(0)``, the wavelet at zero lag, is ``(2*pi)**-0.5 * int psihat0(w) dw``.
    ``C_delta`` is the delta-function calibration of T&C eq. 13-14 taken in the
    continuous-scale limit: for a unit impulse, ``Re{W(s)}/sqrt(s)`` collapses to
    ``psi0(0)*R(pi*s)/s``, where ``R(a)`` is the fraction of the wavelet's
    spectral mass inside the discrete band ``|w| <= pi`` rad/sample. The
    calibration is therefore a one-dimensional quadrature over scale, and it is
    a property of the wavelet alone — not of the scale set the caller analysed
    with, so a band-limited scale set still reconstructs only its own band.

    Against T&C's Table 2 (whose caption calls those factors "empirically
    derived"): ``psi0(0)`` agrees to every tabulated digit for Morlet ``w0=6``,
    Paul ``m=4`` and DOG ``m=2``/``m=6``; ``C_delta`` agrees to 0.3 % for
    Morlet and Paul but differs by ~2 % for the DOG pair (0.776/1.132/3.541/
    1.966 tabulated against 0.778/1.133/3.616/1.929 here). Extends the table to
    any admissible ``w0`` / ``order``.
    """
    u_max = 60.0 + w0 + 6.0 * order
    u = np.linspace(-u_max, u_max, 100001)
    psi_hat, factor = _wavelet_fourier(wavelet, 1.0, u, w0, order)
    mass = cumulative_trapezoid(np.real(psi_hat), u, initial=0.0)
    total = mass[-1] - mass[0]
    psi0_zero = total / np.sqrt(2.0 * np.pi)
    if abs(psi0_zero) < 1e-9:
        raise ConfigurationError(
            f"inverse_cwt: the {wavelet!r} wavelet of order {order} is an odd "
            "function, so psi0(0) = 0 and the Torrence & Compo eq.-11 "
            "reconstruction is undefined for it. Use an even order.")
    dj = 0.02
    s_min = 2.0 * factor / 256.0            # well below the Nyquist-cut scale
    n_scale = int(np.log2(2.0e6 / s_min) / dj) + 1
    scales = s_min * 2.0 ** (np.arange(n_scale) * dj)
    a = np.minimum(np.pi * scales, u_max)
    in_band = (np.interp(a, u, mass) - np.interp(-a, u, mass)) / total
    return float(np.sum(in_band / scales) * dj), float(psi0_zero)


def cwt(data, sample_rate, *, frequencies=None, wavelet="morlet", w0=None,
        order=None, n_frequencies=64, axis=-1):
    """Return the continuous wavelet transform of a real signal, by FFT.

    Linear in time, logarithmic in frequency; the record is treated as
    periodic, so each end wraps round to the other.

    Parameters
    ----------
    data : array_like
        Real signal, time along ``axis``; every other axis is a channel.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    frequencies : array_like, optional
        Analysis frequencies, Hz, positive, under Nyquist. Default is None:
        ``n_frequencies`` log-spaced from ``4*fs/N`` to ``fs/2``.
    wavelet : {'morlet', 'paul', 'dog'}, optional
        Complex Morlet (frequency resolution), complex Paul (time resolution),
        real derivative of Gaussian. Default is ``'morlet'``.
    w0 : float, optional
        Morlet non-dimensional frequency. Default is None: 6.
    order : int, optional
        Paul or DOG order (``'dog'`` 2 is the Ricker). Default is None: 4 for
        ``'paul'``, 2 for ``'dog'``.
    n_frequencies : int, optional
        Frequencies of the default axis. Default is 64.
    axis : int, optional
        The time axis. Default is -1.

    Returns
    -------
    CWTResult
        ``(frequencies, times, coefficients)``: Hz; s from the first sample;
        complex ``(..., n_frequencies, n_samples)``. ``abs`` is the scalogram.

    Raises
    ------
    ConfigurationError
        ``frequency.above_nyquist``, ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``,
        ``signal.empty``, ``signal.not_finite``, ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: a
        frequency not above 0, an unknown wavelet, a scalogram past 1 GiB, a
        record too short for the default axis.

    Warns
    -----
    FallbackWarning
        ``w0`` given to ``'paul'`` or ``'dog'``, ``order`` to ``'morlet'``.

    See Also
    --------
    inverse_cwt : Back to the signal.
    spectrogram : The fixed-resolution panel.

    Notes
    -----
    Treat about one wavelet width at each end as border, or zero-pad the
    record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> W = sig.cwt(x, fs)
    >>> W.coefficients.shape, W.w0
    ((64, 1000), 6.0)
    """
    xr, axis = _real_record(data, axis, "cwt",
                            why="; the transform analyses a real signal.")
    xr = np.moveaxis(xr, axis, -1)
    fs = require_positive_finite_scalar(sample_rate, "cwt", "sample_rate",
                                        " Hz")
    w0, order = _wavelet_settings(wavelet, w0, order, "cwt")
    n = xr.shape[-1]
    channels = xr.shape[:-1]
    if frequencies is None:
        f_lo = 4.0 * fs / n  # lowest default frequency = 4 cycles per record
        if f_lo >= fs / 2.0:
            raise ConfigurationError(
                f"cwt: signal too short (n={n}) for the default frequency "
                f"range — the lowest analysis frequency {f_lo:.1f} Hz already "
                f"exceeds Nyquist {fs / 2.0:.1f} Hz. Pass an explicit "
                "`frequencies=` below Nyquist, or use a longer signal.")
        frequencies = np.geomspace(f_lo, fs / 2.0, int(n_frequencies))
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if np.any(frequencies <= 0):
        bad = frequencies <= 0
        raise ConfigurationError(
            f"cwt: frequencies must be > 0; got {int(bad.sum())} value(s) "
            f"<= 0, first at index {int(np.argmax(bad))} "
            f"({frequencies[bad][0]:g} Hz)")
    require_at_most_nyquist(frequencies, fs, "cwt", "analysis frequencies",
                            "the sampled wavelet aliases and the coefficients "
                            "are numerical residue, not band content")
    # The scalogram is one complex128 row per frequency, as long as the
    # record, per channel.
    n_channels = int(np.prod(channels))
    nbytes = 16 * frequencies.size * n * n_channels
    if nbytes > _MAX_SURFACE_BYTES:
        per = "" if n_channels == 1 else f" x {n_channels} channels"
        raise ConfigurationError(
            f"cwt: the scalogram would be {frequencies.size} x {n} complex "
            f"cells{per} ({nbytes / 2 ** 30:.2f} GiB), past the "
            f"{_MAX_SURFACE_BYTES / 2 ** 30:.2f} GiB cap. Decimate or shorten "
            f"the record, or pass fewer n_frequencies / frequencies.")
    omega = 2.0 * np.pi * np.fft.fftfreq(n)  # rad/sample
    Xf = np.fft.fft(xr, axis=-1)
    # One scale gives the factor; scales follow from f = factor*fs/s.
    _, factor = _wavelet_fourier(wavelet, 1.0, omega, w0, order)
    scales = factor * fs / frequencies  # scale in samples
    W = np.empty(channels + (frequencies.size, n), dtype=complex)
    for i, s in enumerate(scales):
        psi_hat, _ = _wavelet_fourier(wavelet, s, omega, w0, order)
        # Torrence & Compo eq. 6 normalisation sqrt(2*pi*s/dt), with dt = 1
        # because `omega` is rad/sample: equal energy at every scale.
        psi_hat = np.sqrt(2.0 * np.pi * s) * psi_hat
        W[..., i, :] = np.fft.ifft(Xf * np.conj(psi_hat), axis=-1)
    morlet = wavelet == "morlet"
    return CWTResult(frequencies, np.arange(n) / fs, W, sample_rate=fs,
                     wavelet=wavelet, w0=w0 if morlet else None,
                     order=None if morlet else order)


def inverse_cwt(W):
    """Return the signal of a :class:`CWTResult` (Torrence & Compo 1998, eq. 11).

    Constants are derived for the wavelet and order in use; only the band the
    scales span comes back, and the sum assumes scales uniform in log2.

    Parameters
    ----------
    W : CWTResult
        What :func:`cwt` returned, whole; filtered coefficients go back as
        ``W._replace(coefficients=filtered)``.

    Returns
    -------
    ndarray
        The signal, one per channel: channel axes, then time.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: not a :class:`CWTResult`, coefficients not
        ``(..., n_frequencies, n_time)``, an unknown wavelet, an odd ``'dog'``
        order (``psi0(0) = 0``).

    Warns
    -----
    NumericsWarning
        A scale grid not uniform in log2, or a single scale.
    FallbackWarning
        A ``w0`` or ``order`` the wavelet does not read.

    See Also
    --------
    cwt : The forward transform.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> sig.inverse_cwt(sig.cwt(x, fs)).shape
    (1000,)
    """
    if not isinstance(W, CWTResult):
        raise ConfigurationError(
            f"inverse_cwt: takes the CWTResult cwt returned, which carries "
            f"the sample rate and wavelet the inverse needs; got "
            f"{type(W).__name__}.",
            remediation="Pass the cwt result whole; for filtered "
                        "coefficients, result._replace(coefficients="
                        "filtered).")
    Wc = np.asarray(W.coefficients)
    frequencies = np.atleast_1d(np.asarray(W.frequencies, dtype=float))
    if Wc.ndim < 2 or Wc.shape[-2] != frequencies.size:
        raise ConfigurationError(
            "inverse_cwt: coefficients must be (..., n_frequencies, n_time) "
            f"matching frequencies; got coefficients shape {Wc.shape} and "
            f"{frequencies.size} frequencies.")
    wavelet = W.wavelet
    w0, order = _wavelet_settings(wavelet, W.w0, W.order, "inverse_cwt")
    fs = require_positive_finite_scalar(W.sample_rate, "inverse_cwt",
                                        "sample_rate", " Hz")
    _, factor = _wavelet_fourier(wavelet, 1.0, np.array([1.0]), w0, order)
    scales = factor * fs / frequencies
    if scales.size > 1:
        dlog = np.abs(np.diff(np.log2(scales)))
        dj = float(np.mean(dlog))
        # Eq. 11 is a quadrature over log2-uniform scales with spacing dj; on
        # a non-uniform grid a single mean dj misweights every scale and the
        # amplitude comes out wrong.
        if float(np.std(dlog)) > 0.01 * dj:
            warnings.warn(
                "inverse_cwt: the scale grid implied by `frequencies` is not "
                "uniform in log2 (std(diff(log2(scales))) = "
                f"{float(np.std(dlog)):.3g} vs mean {dj:.3g}), but the "
                "Torrence & Compo eq.-11 sum assumes log2-uniform scale "
                "spacing dj — the reconstruction amplitude will be biased. "
                "Use log-spaced frequencies (cwt's default grid).",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    else:
        dj = 1.0
        warnings.warn(
            "inverse_cwt: a single scale cannot calibrate the log2 scale "
            "spacing dj the Torrence & Compo eq.-11 sum assumes (dj is taken "
            "as 1.0), so the reconstruction amplitude is arbitrary. Analyse "
            "with several log-spaced frequencies.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    c_delta, psi0_zero = _reconstruction_constants(wavelet, float(w0), int(order))
    return (np.sum(np.real(Wc) / np.sqrt(scales)[:, None], axis=-2)
            * dj / (c_delta * psi0_zero))


def _apply_lifter(c, lifter):
    """Quefrency-domain liftering of a real cepstrum ``c`` (length ``NF``).

    ``lifter`` is an int cutoff or a 1-D weight array. A positive int ``L``
    short-passes (keeps ``|quefrency| <= L`` -> spectral envelope); a negative
    int long-passes (zeros ``|quefrency| <= |L|`` -> excitation / echo). An
    array multiplies the cepstrum element-wise (symmetric weighting is on you).
    """
    nf = c.shape[-1]
    if np.isscalar(lifter):
        L = int(lifter)
        w = np.zeros(nf)
        keep = abs(L)
        w[:keep + 1] = 1.0
        if keep:
            # Negative quefrencies live at the top of the buffer. max(1, ...)
            # is what makes an over-long cutoff (keep >= nf) keep everything:
            # a bare nf - keep would go negative and w[-2:] would set two
            # elements instead of the whole tail.
            w[max(1, nf - keep):] = 1.0
        if L < 0:
            w = 1.0 - w
        return c * w
    w = np.asarray(lifter, dtype=float)
    if w.shape != (nf,):
        raise ConfigurationError(
            f"cepstrum: lifter array {w.shape} must be one weight per "
            f"quefrency, ({nf},).")
    return c * w


class Cepstrum(PlottedResult,
               namedtuple("Cepstrum", "quefrencies cepstrum")):
    """A real cepstrum and its quefrency axis.

    Unpacks as ``quefrencies, c``; ``sample_rate`` is an attribute, kept
    through pickling and copying, not part of equality.

    Parameters
    ----------
    quefrencies : ndarray
        ``arange(n) / sample_rate``, s, or ``arange(n)``, samples.
    cepstrum : ndarray
        The cepstrum; channel axes first, quefrency last.
    sample_rate : float, optional
        The record's sample rate, Hz. Default is None: quefrencies in samples.

    See Also
    --------
    cepstrum : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> quefrencies, c = sig.cepstrum(x, fs)
    >>> c.shape
    (1000,)
    """

    _attrs = ("sample_rate",)
    _plotter = "plot_cepstrum"

    def __new__(cls, quefrencies, cepstrum, *, sample_rate=None):
        self = super().__new__(cls, quefrencies, cepstrum)
        self.sample_rate = sample_rate
        return self

    def _field_units(self):
        return {"quefrencies": "samples" if self.sample_rate is None else "s",
                "cepstrum": ""}

    def _declared_dims(self):
        ndim = np.ndim(self.cepstrum)
        return {"cepstrum": tuple(f"cepstrum_dim{i}" for i in range(ndim - 1))
                + ("quefrencies",)}


def cepstrum(data, sample_rate=None, *, window="boxcar", nfft=None,
             lifter=None, axis=-1):
    """Return the real cepstrum ``irfft(log|rfft(data)|)``.

    Discards phase, so not invertible; :func:`complex_cepstrum` is.

    Parameters
    ----------
    data : array_like
        Real signal, time along ``axis``; every other axis is a channel.
    sample_rate : float, optional
        Sample rate, Hz; the quefrencies are then in s. Default is None:
        quefrencies in samples.
    window : str or tuple, optional
        ``scipy.signal.get_window`` taper before the FFT; None is ``'boxcar'``.
        Default is ``'boxcar'``.
    nfft : int, optional
        Zero-padded FFT length, at least the record length. Default is None:
        the record length.
    lifter : int or array_like, optional
        A positive ``L`` keeps ``|q| <= L`` samples, a negative one zeros them;
        an array weights each quefrency. Default is None: no liftering.
    axis : int, optional
        The time axis. Default is -1.

    Returns
    -------
    Cepstrum
        ``(quefrencies, cepstrum)``, length ``nfft``; channel axes first,
        quefrency last.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``,
        ``signal.empty``, ``signal.not_finite``, ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: a scalar, ``nfft`` below the record
        length, a lifter array not one weight per quefrency.

    See Also
    --------
    complex_cepstrum : The invertible, phase-keeping form.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> c = sig.cepstrum(x, fs)
    >>> c.quefrencies.shape, float(c.quefrencies[1])
    ((1000,), 0.001)
    """
    xr, axis = _real_record(
        data, axis, "cepstrum",
        why="; the real cepstrum irfft(log|rfft(x)|) is defined for a real "
            "signal. For a complex spectrum use complex_cepstrum.")
    xr = np.moveaxis(xr, axis, -1)
    n = xr.shape[-1]
    NF = n if nfft is None else int(nfft)
    if NF < n:
        raise ConfigurationError(
            f"cepstrum: nfft ({NF}) must be >= the record length ({n}) "
            f"(zero-pad only)")
    if window is None:
        window = "boxcar"
    xr = xr * _sig.get_window(window, n, fftbins=True).astype(float)
    spectrum = np.abs(np.fft.rfft(xr, n=NF, axis=-1))
    spectrum = np.maximum(spectrum, np.finfo(float).tiny)
    c = np.fft.irfft(np.log(spectrum), n=NF, axis=-1)
    if lifter is not None:
        c = _apply_lifter(c, lifter)
    if sample_rate is None:
        return Cepstrum(np.arange(NF, dtype=float), c)
    rate = require_positive_finite_scalar(sample_rate, "cepstrum",
                                          "sample_rate", " Hz")
    return Cepstrum(np.arange(NF) / rate, c, sample_rate=rate)


class ComplexCepstrum(PlottedResult,
                      namedtuple("ComplexCepstrum", "cepstrum delay")):
    """A complex cepstrum and the linear-phase ``delay`` its unwrapping removed.

    Unpacks as ``cepstrum, delay``; ``plot()`` draws it.

    Parameters
    ----------
    cepstrum : ndarray
        Complex cepstrum; channel axes first, quefrency last.
    delay : int or ndarray
        Linear-phase samples removed, one per channel.
    sample_rate : float, optional
        The record's sample rate, Hz. Default is None: quefrencies in samples.

    See Also
    --------
    complex_cepstrum : Builds it.
    inverse_complex_cepstrum : Inverts it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> cc = sig.complex_cepstrum(x[:256])
    >>> cc.cepstrum.dtype, cc.quefrencies.shape
    (dtype('complex128'), (256,))
    """

    _attrs = ("sample_rate",)
    _plotter = "plot_cepstrum"
    _plot_fields = ("cepstrum",)
    _plot_defaults = ("sample_rate",)

    def __new__(cls, cepstrum, delay, *, sample_rate=None):
        self = super().__new__(cls, cepstrum, delay)
        self.sample_rate = sample_rate
        return self

    @property
    def quefrencies(self):
        """The quefrency of each cepstrum entry, s with ``sample_rate``, else samples.
        """
        n = np.shape(self.cepstrum)[-1]
        return (np.arange(n, dtype=float) if self.sample_rate is None
                else np.arange(n) / float(self.sample_rate))

    def _field_units(self):
        return {"cepstrum": "", "delay": "samples"}

    def _declared_dims(self):
        ndim = np.ndim(self.cepstrum)
        channels = tuple(f"cepstrum_dim{i}" for i in range(ndim - 1))
        dims = {"cepstrum": channels + ("quefrencies",)}
        if ndim > 1:
            dims["delay"] = channels
        return dims

    def _axis_coords(self):
        return {"quefrencies": (
            self.quefrencies,
            "samples" if self.sample_rate is None else "s")}


def complex_cepstrum(data, sample_rate=None, *, axis=-1):
    """Return the complex cepstrum with its linear-phase (rotation) term removed.

    Kept complex, which makes it reversible by :func:`inverse_complex_cepstrum`;
    ``delay`` moves with the signal but is not its onset.

    Parameters
    ----------
    data : array_like
        Real signal, time along ``axis``; every other axis is a channel.
    sample_rate : float, optional
        Sample rate, Hz, for quefrencies in s. Default is None: in samples.
    axis : int, optional
        The time axis. Default is -1.

    Returns
    -------
    ComplexCepstrum
        ``(cepstrum, delay)``: channel axes first, quefrency last; ``delay``,
        whole samples, one per channel.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.not_an_array``,
        ``signal.empty``, ``signal.not_finite``, ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: a scalar.

    See Also
    --------
    inverse_complex_cepstrum : Back to the signal.
    cepstrum : The real, phase-free form.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> cc = sig.complex_cepstrum(x[:256])
    >>> bool(np.allclose(sig.inverse_complex_cepstrum(cc), x[:256]))
    True
    """
    xr, axis = _real_record(
        data, axis, "complex_cepstrum",
        why="; the homomorphic cepstrum is defined for a real signal.")
    xr = np.moveaxis(xr, axis, -1)
    spectrum = np.fft.fft(xr, axis=-1)
    n = xr.shape[-1]
    mag = np.maximum(np.abs(spectrum), np.finfo(float).tiny)
    phase = np.unwrap(np.angle(spectrum), axis=-1)
    # Remove the linear-phase term: round the end-to-end ramp to a whole
    # number of samples and subtract it, so the residual phase carries only
    # the echo structure.
    # A delay of d samples is the phase ramp -2*pi*d*k/n, so the ramp's
    # coefficient is -d: negate it, and ``delay`` is the delay in samples
    # (positive for a late signal), as the docstring says.
    delay = (-np.round(phase[..., n // 2] * n / (2.0 * np.pi * (n // 2)))
             .astype(int) if n > 1 else np.zeros(xr.shape[:-1], dtype=int))
    phase = phase + 2.0 * np.pi * delay[..., None] * np.arange(n) / n
    log_spectrum = np.log(mag) + 1j * phase
    if sample_rate is not None:
        sample_rate = require_positive_finite_scalar(
            sample_rate, "complex_cepstrum", "sample_rate", " Hz")
    return ComplexCepstrum(np.fft.ifft(log_spectrum, axis=-1),
                           int(delay) if delay.ndim == 0 else delay,
                           sample_rate=sample_rate)


def inverse_complex_cepstrum(cepstrum):
    """Return the real signal of a :class:`ComplexCepstrum`, ``real(ifft(exp(fft(c))))``.

    ``delay`` restores the linear phase the forward transform removed.

    Parameters
    ----------
    cepstrum : ComplexCepstrum
        What :func:`complex_cepstrum` returned, both fields.

    Returns
    -------
    ndarray
        The signal, one per channel, time last.

    Raises
    ------
    ConfigurationError
        Without a code: not a :class:`ComplexCepstrum`, a ``delay`` not one
        whole number per channel.

    See Also
    --------
    complex_cepstrum : The forward transform.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> sig.inverse_complex_cepstrum(sig.complex_cepstrum(x[:256])).shape
    (256,)
    """
    if not isinstance(cepstrum, ComplexCepstrum):
        raise ConfigurationError(
            "inverse_complex_cepstrum: cepstrum must be the ComplexCepstrum "
            "namedtuple returned by complex_cepstrum — its delay field "
            "restores the linear-phase term the forward transform removed, "
            "and a bare cepstrum array carries no delay. Pass the "
            "complex_cepstrum result unchanged, or "
            "ComplexCepstrum(cepstrum=your_array, delay=your_delay). "
            f"Got {type(cepstrum).__name__}.")
    cr = np.asarray(cepstrum.cepstrum, dtype=complex)
    delay = np.asarray(cepstrum.delay)
    if cr.ndim < 1 or delay.shape != cr.shape[:-1] or (
            delay.dtype.kind not in "iu"
            and not np.all(delay == np.round(delay))):
        raise ConfigurationError(
            f"inverse_complex_cepstrum: delay must hold one whole number of "
            f"samples per channel of the cepstrum, shape {cr.shape[:-1]}; "
            f"got {delay.shape}.",
            remediation="Pass the complex_cepstrum result unchanged.")
    n = cr.shape[-1]
    log_spectrum = np.fft.fft(cr, axis=-1)
    # Restore the linear-phase term complex_cepstrum took out.
    log_spectrum = (log_spectrum - 1j * 2.0 * np.pi
                    * delay.astype(float)[..., None] * np.arange(n) / n)
    return np.real(np.fft.ifft(np.exp(log_spectrum), axis=-1))


#: The segment taper :func:`spectrogram` and :func:`stft` take when
#: ``window`` is ``None``: hann under both scalings (see :func:`spectrogram`).
_SHORT_TIME_WINDOW = "hann"


def _short_time_panel(data, sample_rate, *, window, nperseg, noverlap, nfft,
                      detrend, scaling, mode, axis, who):
    """``(f, t, panel, segmentation)``: :func:`scipy.signal.spectrogram` in
    ``mode`` (``'psd'`` or ``'complex'``), after the checks
    :func:`spectrogram` and :func:`stft` share, with the resolved
    segmentation an :class:`STFTResult` records; refusals name ``who``."""
    data = _time_axis_last(data, axis, who)
    data = require_finite_signal(data, who)
    _warn_two_sided(who, data)
    sample_rate = require_positive_finite_scalar(
        sample_rate, who, "sample_rate", " Hz")
    if window is None:
        window = _SHORT_TIME_WINDOW
    _require_bin_scaling(scaling, who)
    # scipy rejects these untyped.
    if nperseg is not None and (
            isinstance(nperseg, bool)
            or not isinstance(nperseg, numbers.Integral) or nperseg < 1):
        raise ConfigurationError(
            f"{who}: nperseg must be an integer number of samples of "
            f"at least 1, or None for the default; got {nperseg!r}.")
    nperseg = _welch_nperseg(nperseg, window, np.shape(data)[-1], who)
    noverlap = _welch_noverlap(noverlap, window, nperseg, who)
    f, t, panel = _sig.spectrogram(data, sample_rate, window=window,
                                   nperseg=nperseg, noverlap=noverlap,
                                   nfft=nfft, detrend=detrend,
                                   scaling=scaling, mode=mode)
    # scipy detrends nothing for a falsy ``detrend`` (``None`` among them,
    # which the result also uses for "not recorded"), so the record states
    # that as False, the spelling :func:`inverse_stft` reads.
    segmentation = dict(sample_rate=sample_rate, window=window,
                        nperseg=nperseg, noverlap=int(noverlap),
                        nfft=nperseg if nfft is None else int(nfft),
                        detrend=detrend if detrend else False)
    return f, t, panel, segmentation


def spectrogram(data, sample_rate, *, window=_SHORT_TIME_WINDOW,
                nperseg=None, noverlap=None, nfft=None,
                detrend="constant", scaling="density", axis=None):
    """Return the short-time power spectral density of a record.

    Pa²/Hz under ``'density'``, Pa² per bin under ``'spectrum'``; Hann under
    both. The complex transform is :func:`stft`'s.

    Parameters
    ----------
    data : array_like
        Pressure record, Pa, time along ``axis``.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    window : str, tuple or array_like, optional
        Segment taper: a ``scipy.signal.get_window`` spec or an array; None is
        ``'hann'``, ``'boxcar'`` no taper. Default is ``'hann'``.
    nperseg : int, optional
        Segment length, samples, at least 1 and no longer than the record.
        Default is None: 8192, the record if shorter, an array window's length.
    noverlap : int, optional
        Segment overlap, 0 to ``nperseg - 1``. Default is None: the window's
        overlap, half a segment for Hann.
    nfft : int, optional
        Zero-padded FFT length. Default is None: ``nperseg``.
    detrend : str, callable or bool, optional
        Per-segment detrend: ``'constant'`` (the mean), ``'linear'``, a
        callable, or False (pulses, model series). Default is ``'constant'``.
    scaling : {'density', 'spectrum'}, optional
        Pa²/Hz or Pa² per bin. Default is ``'density'``.
    axis : int, optional
        Time axis of a multichannel ``data``; a 2-D ``(n_samples, n_channels)``
        array is refused without ``axis=0``. Default is None: the last axis.

    Returns
    -------
    SpectrogramResult
        ``(frequencies, times, power)``: Hz; segment centres, s, from the
        first sample; ``power`` ``(..., frequency, time)``.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code:
        ``nperseg`` not a whole count or longer than the record, an array
        window longer or of another length, ``noverlap`` out of range, an
        unknown ``scaling``.

    Warns
    -----
    ValidityWarning
        Complex input: the spectrum is two-sided, on an unsorted axis
        ``0 .. fs/2, -fs/2 .. 0``.

    See Also
    --------
    stft : The complex short-time transform.
    uacpy.acoustic_signal.constant_q_spectrogram : Logarithmic frequency resolution.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> S = sig.spectrogram(x, fs, nperseg=100)
    >>> S.power.shape, float(S.frequencies[np.argmax(S.power[:, 0])])
    ((51, 19), 100.0)
    """
    f, t, Sxx, _ = _short_time_panel(
        data, sample_rate, window=window, nperseg=nperseg, noverlap=noverlap,
        nfft=nfft, detrend=detrend, scaling=scaling, mode="psd", axis=axis,
        who="spectrogram")
    return SpectrogramResult(f, t, Sxx, scaling=scaling)


def stft(data, sample_rate, *, window=_SHORT_TIME_WINDOW,
         nperseg=None, noverlap=None, nfft=None,
         detrend="constant", scaling="density", axis=None):
    """Return the short-time Fourier transform on :func:`spectrogram`'s segments.

    Scaled by the root of the scaling's factor, with no one-sided doubling:
    ``|coefficients|**2`` is half :func:`spectrogram`'s ``power`` off DC and
    Nyquist. The result records its segmentation for :func:`inverse_stft`.

    Parameters
    ----------
    data : array_like
        Pressure record, Pa, time along ``axis``.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    window : str, tuple or array_like, optional
        Segment taper: a ``scipy.signal.get_window`` spec or an array; None is
        ``'hann'``, ``'boxcar'`` no taper. Default is ``'hann'``.
    nperseg : int, optional
        Segment length, samples, at least 1 and no longer than the record.
        Default is None: 8192, the record if shorter, an array window's length.
    noverlap : int, optional
        Segment overlap, 0 to ``nperseg - 1``. Default is None: the window's
        overlap, half a segment for Hann.
    nfft : int, optional
        Zero-padded FFT length. Default is None: ``nperseg``.
    detrend : str, callable or bool, optional
        Per-segment detrend: ``'constant'`` (the mean), ``'linear'``, a
        callable, or False (pulses, model series). Default is ``'constant'``.
    scaling : {'density', 'spectrum'}, optional
        Pa²/Hz or Pa² per bin. Default is ``'density'``.
    axis : int, optional
        Time axis of a multichannel ``data``; a 2-D ``(n_samples, n_channels)``
        array is refused without ``axis=0``. Default is None: the last axis.

    Returns
    -------
    STFTResult
        ``(frequencies, times, coefficients)``, complex coefficients in Pa/√Hz
        (``'density'``) or Pa (``'spectrum'``), ``(..., frequency, time)``.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code:
        ``nperseg`` not a whole count or longer than the record, an array
        window longer or of another length, ``noverlap`` out of range, an
        unknown ``scaling``.

    Warns
    -----
    ValidityWarning
        Complex input: the spectrum is two-sided, on an unsorted axis
        ``0 .. fs/2, -fs/2 .. 0``.

    See Also
    --------
    inverse_stft : Back to the record.
    spectrogram : The power panel.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> Z = sig.stft(x, fs, nperseg=100, detrend=False)
    >>> Z.coefficients.shape, Z.noverlap
    ((51, 19), 50)
    """
    f, t, Z, segmentation = _short_time_panel(
        data, sample_rate, window=window, nperseg=nperseg, noverlap=noverlap,
        nfft=nfft, detrend=detrend, scaling=scaling, mode="complex",
        axis=axis, who="stft")
    return STFTResult(f, t, Z, scaling=scaling, **segmentation)


def inverse_stft(S):
    """Return the record an :class:`STFTResult` came from, over its segments' span.

    Overlap-add with the window divided by the summed squared window: exact
    to rounding on unedited coefficients, least squares on edited ones.

    Parameters
    ----------
    S : STFTResult
        What :func:`stft` returned from ``detrend=False``, whole; edited
        coefficients go back as ``S._replace(coefficients=edited)``.

    Returns
    -------
    ndarray
        ``(n_segments - 1)*H + nperseg`` samples from time 0, ``H`` the hop,
        channel axes first; NaN where no window weights a sample (the first,
        under periodic Hann). Real for a real record.

    Raises
    ------
    ConfigurationError
        Without a code: not an :class:`STFTResult`, one without its
        segmentation, a forward ``detrend`` other than False, coefficients not
        matching ``frequencies``.

    See Also
    --------
    stft : The forward transform.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(1000) / fs)
    >>> back = sig.inverse_stft(sig.stft(x, fs, nperseg=100, detrend=False))
    >>> back.shape, bool(np.allclose(back[1:], x[1:]))
    ((1000,), True)
    """
    who = "inverse_stft"
    if not isinstance(S, STFTResult):
        raise ConfigurationError(
            f"{who}: takes the STFTResult stft returned, which carries the "
            f"segmentation the inverse needs; got {type(S).__name__}.",
            remediation="Pass the stft result whole; for edited "
                        "coefficients, result._replace(coefficients=edited).")
    if S.nperseg is None or S.sample_rate is None or S.window is None:
        raise ConfigurationError(
            f"{who}: this STFTResult records no segmentation (sample_rate, "
            f"window, nperseg, noverlap, nfft), so the segments cannot be "
            f"placed back on a time axis.",
            remediation="Pass the result stft(..., detrend=False) returned, "
                        "whole.")
    if S.detrend is not False:
        raise ConfigurationError(
            f"{who}: the forward transform ran with detrend={S.detrend!r}, "
            f"which removed part of each segment (its mean for 'constant'), "
            f"so the coefficients do not hold the whole record.",
            remediation="Compute the transform with stft(..., "
                        "detrend=False).")
    nperseg, noverlap, nfft = S.nperseg, S.noverlap, S.nfft
    Z = np.asarray(S.coefficients)
    frequencies = np.atleast_1d(np.asarray(S.frequencies, dtype=float))
    if Z.ndim < 2 or Z.shape[-2] != frequencies.size:
        raise ConfigurationError(
            f"{who}: coefficients must be (..., n_frequencies, n_times) "
            f"matching frequencies; got coefficients shape {Z.shape} and "
            f"{frequencies.size} frequencies.")
    window = (np.asarray(S.window, dtype=float)
              if not isinstance(S.window, (str, tuple))
              else _sig.get_window(S.window, nperseg))
    # The factor scipy's spectrogram multiplies the complex transform by:
    # the square root of the density or spectrum normalisation.
    if S.scaling == "density":
        factor = np.sqrt(1.0 / (S.sample_rate * np.sum(window ** 2)))
    else:
        factor = np.sqrt(1.0 / np.sum(window) ** 2)
    # A real record has one-sided coefficients (no negative frequency).
    if np.any(frequencies < 0):
        segments = np.fft.ifft(Z / factor, n=nfft, axis=-2)
    else:
        segments = np.fft.irfft(Z / factor, n=nfft, axis=-2)
    segments = segments[..., :nperseg, :]
    hop = nperseg - noverlap
    n_segments = Z.shape[-1]
    n_out = (n_segments - 1) * hop + nperseg
    weighted = np.zeros(Z.shape[:-2] + (n_out,), dtype=segments.dtype)
    weight = np.zeros(n_out)
    for m in range(n_segments):
        weighted[..., m * hop: m * hop + nperseg] += window * segments[..., m]
        weight[m * hop: m * hop + nperseg] += window ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight > 0, weighted / weight, np.nan)
