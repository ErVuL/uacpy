"""A spectrum evaluated at the frequencies asked for.

:func:`tone_phasor` returns the amplitude and phase of ONE tone in a
record, and :func:`waveform_spectrum_at` a whole spectrum at arbitrary
frequencies. Both evaluate the transform **at** the frequency rather than
sampling the nearest DFT bin, which is what makes them exact off the
record's own grid.
"""

from __future__ import annotations

import warnings
from typing import Optional
import numpy as np
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core._validate import (
    normalize_axis, require_finite_signal, require_positive_finite_scalar,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.acoustic_signal._windows import _taper
from uacpy.core._fourier import _BLOCK_ELEMENTS, dtft_at


# ──────────────────────────────────────────────────────────────────────
# One tone, and a spectrum where you ask for it
#
# The phasor of a single tone in a record, and a whole spectrum
# evaluated AT the frequencies asked for rather than at DFT bins.
# ──────────────────────────────────────────────────────────────────────


#: The window :func:`tone_phasor` takes when ``window`` is ``None``.
_TONE_WINDOW = 'hann'

#: How far ``|ρ|`` may sit below 1 and still count as 1: the image coincides
#: with the tone (0 Hz, or Nyquist on a uniform grid) and only the in-phase
#: part is observable. A rounding margin (uacpy guidance): ``|ρ| = 1`` holds
#: exactly there in exact arithmetic, and a floating-point sum of ``N`` unit
#: phasors lands within a few ULP of it.
_COINCIDENT_IMAGE_TOL = 1e-9


def tone_phasor(data, times, frequency, *, window: str = _TONE_WINDOW,
                axis: int = -1):
    """Complex amplitude of one tone in a record: the windowed least-squares fit of ``Re(A e^(2 pi i f t))``.

    Evaluated at ``frequency``, not at the nearest DFT bin; a real record's
    negative-frequency image is solved out.

    Parameters
    ----------
    data : array_like
        The record, real or complex; ``axis`` is time.
    times : array_like
        Time of each sample, s, one per sample along ``axis``.
    frequency : float
        The tone, Hz; may be negative for a complex record.
    window : {'hann', 'hamming', 'blackman', 'tukey', 'boxcar'}, optional
        Weights of the fit; None is ``'hann'``, ``'boxcar'`` unweighted.
        Default is ``'hann'``.
    axis : int, optional
        Time axis. Default is -1.

    Returns
    -------
    ndarray or complex
        The phasor, ``axis`` removed.

    Raises
    ------
    ConfigurationError
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``; without a code: ``data`` without a time axis, ``times`` not
        one per sample, a non-finite ``frequency``, an unknown window, a span
        too short for it.

    Warns
    -----
    NumericsWarning
        A real tone at 0 Hz or the Nyquist frequency (in-phase part only), or
        a span too narrow to taper.

    See Also
    --------
    waveform_spectrum_at : A waveform's spectrum at any frequencies.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> t = np.arange(1000) / 1000.0
    >>> A = sig.tone_phasor(np.cos(2 * np.pi * 50.0 * t + 0.3), t, 50.0)
    >>> round(float(abs(A)), 6), round(float(np.angle(A)), 6)
    (1.0, 0.3)
    """
    return _tone_phasor(data, times, frequency, window=window, axis=axis)


def _tone_phasor(data, times, frequency, *, window: str = _TONE_WINDOW,
                axis: int = -1, who: str = "tone_phasor",
                steady_tone: bool = True):
    """:func:`tone_phasor` reporting its refusals and notices as ``who``.

    ``steady_tone=False`` returns the windowed transform ``g·X/Σw``
    (``g = 2`` for a real record) without solving for a negative-frequency
    image, for a caller whose record is not a steady tone — a transient
    whose DTFT is taken for a convolution-theorem ratio has no image to
    solve for."""
    data = np.asarray(data)
    t = np.asarray(times, dtype=float).ravel()
    if data.ndim == 0:
        raise ConfigurationError(f"{who}: data must have a time axis.")
    axis = normalize_axis(data, axis, who)
    if t.size != data.shape[axis]:
        raise ConfigurationError(
            f"{who}: times has {t.size} samples but axis {axis} of data has "
            f"{data.shape[axis]}.")
    frequency = float(frequency)
    if not np.isfinite(frequency):
        raise ConfigurationError(
            f"{who}: frequency must be finite (Hz); got {frequency!r}.")
    # A window other than the default is the caller's own choice, refused
    # rather than replaced on a span too short to taper.
    win = _taper(_TONE_WINDOW if window is None else window, t.size, who=who,
                 given=window not in (None, _TONE_WINDOW))
    weight = np.sum(win)
    # The one DTFT kernel (core/_fourier), at the frequency itself.
    transform = dtft_at(data, t, frequency, window=win, axis=axis) / weight
    if np.iscomplexobj(data):
        return transform
    estimate = 2.0 * transform
    if not steady_tone:
        return estimate
    rho = complex(dtft_at(win, t, 2.0 * frequency) / weight)
    if abs(rho) > 1.0 - _COINCIDENT_IMAGE_TOL:
        warnings.warn(
            f"{who}: at {frequency:g} Hz a real tone's negative-frequency "
            f"image coincides with it (0 Hz, or Nyquist on a uniform grid), "
            f"so only its in-phase part is observable; the phasor returned "
            f"is that part, with no quadrature part.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return estimate / 2.0
    return (estimate - np.conj(estimate) * rho) / (1.0 - abs(rho) ** 2)


def _chirp_step(freqs: np.ndarray, n: int, sample_rate: float) -> Optional[float]:
    """The step of a uniform ascending ``freqs``, or ``None`` if it has none.

    "Uniform enough" is not a matter of taste here. The chirp-z transform walks
    the contour ``f[0] + k*df``, so what has to hold is that the walk LANDS on
    the frequencies asked for: a landing error of ``eps`` Hz costs at most
    ``2*pi*eps*n/sample_rate`` radians of phase in the DTFT below, which the bound here
    holds under 1e-9 rad — two decades inside the transform's own agreement
    with the dense sum. Fewer than 2 in-band frequencies has no step to find
    (and the dense sum is one row there anyway).
    """
    m = freqs.size
    if m < 2:
        return None
    df = float(freqs[-1] - freqs[0]) / (m - 1)
    if not (df > 0.0):
        return None
    drift = float(np.max(np.abs(freqs[0] + df * np.arange(m) - freqs)))
    return df if drift * max(n, 1) <= 1e-10 * sample_rate else None


def waveform_spectrum_at(
    waveform: np.ndarray, sample_rate: float, frequencies: np.ndarray,
) -> np.ndarray:
    """Spectrum ``S(f) = (1/fs) sum w[n] exp(-2 pi i f n/fs)`` of a sampled waveform, at any frequencies.

    Equals ``rfft(w)/fs`` on the waveform's own bins and stays exact off
    them; zero outside ``[-fs/2, fs/2]``.

    Parameters
    ----------
    waveform : array_like
        The waveform, real or complex, 1-D, non-empty, finite.
    sample_rate : float
        Sample rate, Hz.
    frequencies : array_like
        Frequencies to evaluate at, Hz, finite.

    Returns
    -------
    ndarray
        Complex ``S(f)``, one per frequency.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite`` (``waveform``), ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``); without a code:
        a waveform not 1-D, non-finite ``frequencies``.

    See Also
    --------
    tone_phasor : One tone's phasor in a record.
    synthesize_time_series : Uses it for the source spectrum.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> S = sig.waveform_spectrum_at(np.array([1.0, 0.0, 0.0, 0.0]), 1000.0,
    ...                              np.array([0.0, 100.0]))
    >>> np.round(np.abs(S), 6).tolist()
    [0.001, 0.001]
    """
    who = "waveform_spectrum_at"
    fs = require_positive_finite_scalar(sample_rate, who, "sample_rate",
                                        " Hz")
    wf = require_finite_signal(waveform, who, "waveform")
    if wf.ndim > 1:
        raise ConfigurationError(
            f"{who}: waveform must be 1-D; got shape {wf.shape}. Flattening "
            f"it would evaluate the spectrum of {wf.size} samples end to end "
            f"as one waveform. Pick the channel or trace you meant, e.g. "
            f"waveform[0].")
    wf = np.atleast_1d(wf)
    wf = wf.astype(np.complex128 if np.iscomplexobj(wf) else np.float64)
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    if not np.all(np.isfinite(frequencies)):
        raise ConfigurationError(
            f"{who}: frequencies must be finite (Hz); got "
            f"{int(np.count_nonzero(~np.isfinite(frequencies)))} non-finite "
            f"value(s).")
    n = wf.size

    out = np.zeros(frequencies.size, dtype=np.complex128)
    in_band = np.abs(frequencies) <= 0.5 * fs
    if not np.any(in_band):
        return out

    sel = np.flatnonzero(in_band)
    df = _chirp_step(frequencies[sel], n, fs)
    if df is not None:
        # A uniform ascending run of frequencies is a chirp-z contour: with
        # z_k = a*w**-k, a = exp(2i*pi*f[0]/fs) and w = exp(-2i*pi*df/fs),
        # czt's sum_n x[n]*z_k**-n IS the sum below, evaluated by FFT
        # convolution in O((n+m) log(n+m)) rather than the O(n*m) of the
        # outer product — 2281 ms to 49 ms for 120000 frequencies against a
        # 512-sample waveform. Imported here, like the taper windows: scipy
        # is not needed to hold a Field, only to synthesise from one.
        from scipy.signal import czt
        out[sel] = czt(wf, m=sel.size,
                       w=np.exp(-2j * np.pi * df / fs),
                       a=np.exp(2j * np.pi * frequencies[sel[0]] / fs))
        return out / fs

    # No such contour — and the contract above is ARBITRARY frequencies, which a
    # caller does use (a bare in-band/out-of-band pair, say). Evaluate the
    # sum directly, chunked over frequency so the phase matrix stays bounded
    # regardless of waveform length x grid size (_BLOCK_ELEMENTS per
    # block).
    idx = np.arange(n, dtype=np.float64)
    step = max(1, int(_BLOCK_ELEMENTS // max(n, 1)))
    for a in range(0, sel.size, step):
        blk = sel[a:a + step]
        phase = np.exp(-2j * np.pi * np.outer(frequencies[blk], idx) / fs)
        out[blk] = phase @ wf
    return out / fs
