"""Signals to transmit or to test with: chirps, pulses, coded sequences
and noise realisations.

One question — *give me a signal* — answered three ways: parametric waveforms
(:func:`lfm_chirp`, :func:`tone_burst`, :func:`ricker_wavelet`, …), coded
sequences (:func:`m_sequence`, :func:`bpsk_modulate`), and noise built to a target
spectrum (:func:`synthesize_noise_from_psd`, :func:`make_bandlimited_noise`). Every one is
a pure function returning arrays; pass ``rng=`` for a reproducible draw.
"""

from typing import Optional, Tuple, Literal
import numpy as np
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.acoustics.levels import _integrate_psd
from uacpy.core._validate import (
    require_below_nyquist, require_finite, require_generator,
    require_positive_finite_scalar, require_real_scalar,
)
import math
import numbers
import warnings

from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.acoustic_signal._windows import _taper

#: s — the silent lead-in :func:`make_mseq_probe` puts before the
#: first m-sequence period: ``lead_time = 0.2`` in the Acoustics Toolbox's
#: ``Matlab/waveforms/makemseq.m`` (vendored), which it is translated from.
MSEQ_PROBE_LEAD_TIME = 0.2

#: :func:`synthesize_noise_from_psd`'s default IFFT chunk (uacpy guidance):
#: 2**16 samples, 1.4 s at 48 kHz.
NOISE_SYNTH_DEFAULT_NFFT = 2 ** 16

#: Relative slack under which a target's top frequency counts as ON Nyquist:
#: an endpoint built in floating point misses it by rounding
#: (``np.logspace(1, np.log10(24000), 500)[-1]`` is 24000.00000000002).
_ON_NYQUIST_RTOL = 1e-12


# ──────────────────────────────────────────────────────────────────────
# Parametric waveforms
#
# Deterministic pulses and sweeps: chirps,
# tone bursts, Ricker, Gaussian, N-wave, the SPARC pulse library.
# ──────────────────────────────────────────────────────────────────────

def sparc_pulse(
    times: np.ndarray,
    frequency: float,
    pulse_type: Literal["P", "R", "A", "S", "H", "N", "M", "G", "T", "C", "E"],
) -> Tuple[np.ndarray, str]:
    """
    Compute source time series for various pulse shapes.

    Based on the original SPARC (1988) pulse library. Generates analytical
    pulse shapes commonly used in underwater acoustics.

    Parameters
    ----------
    times : ndarray
        Time vector (can be scalar or array)
    frequency : float
        The pulse's characteristic frequency ``F`` (Hz); the shapes are
        written in ``omega = 2*pi*F``
    pulse_type : str
        Single letter code indicating pulse type (upper or lower case; a
        longer string is refused, so ``'sinc'`` is not read as ``'S'``, the
        single sine). Each entry gives AT's own
        **spectral** label — the frequency of the spectral peak and the band
        occupied — then the time interval the code gates the pulse to:
        - 'P': Pseudo gaussian; peak at 0, band [0, 3F]; t in (0, 1/F]
        - 'R': Ricker wavelet; peak at F, band [0, 2F]; t > 0
        - 'A': Approximate Ricker wavelet; peak at F, band [0, 2.5F];
          t in (0, 1.55/F]
        - 'S': Single sine; peak at F, band [0, inf) with nulls at nF;
          t in (0, 1/F]
        - 'H': Hanning weighted four sine; peak at F, first null near 1.5F;
          t in (0, 4/F]
        - 'N': N-wave; peak at F, band [0, 4F] ([0, 3F] also OK); t in (0, 1/F]
        - 'M': Miracle wave; peak at 0, band [0, inf); t > 0
        - 'G': Gaussian; peak at 0, band [0, inf); t > 0
        - 'T': Tone burst / gated sinewave; peak at F, band [0, inf);
          t in (0, 0.4 s]
        - 'C': Sinc function; uniform spectrum [0, F]; every t != 0
        - 'E': One-sided exponential (AT gives no label); t > 0

    Returns
    -------
    s : ndarray
        Time series (same shape as t)
    pulse_title : str
        Descriptive name of the pulse

    Notes
    -----
    If forming a Hilbert transform, evaluate pulses at negative time to
    avoid artifacts.

    Most pulses have finite support (zero outside a time interval), making
    them suitable for transient analysis.

    Examples
    --------
    >>> # Generate a Ricker wavelet at 100 Hz
    >>> times = np.linspace(-0.1, 0.1, 1000)
    >>> s, title = sparc_pulse(times, 100.0, 'R')
    >>> print(title)
    Ricker wavelet

    >>> # Generate pseudo-Gaussian pulse
    >>> s_gauss, _ = sparc_pulse(times, 100.0, 'P')

    References
    ----------
    Transcribed from the shipped SPARC pulse library,
    ``Acoustics-Toolbox/Matlab/waveforms/cans.m`` (mbp's port of the 1988 SPARC
    Fortran). The Fortran copy ``Acoustics-Toolbox/tslib/cans.f90:24-93``
    carries identical coefficients but has no ``'E'`` case. Every coefficient
    here is that source's, including the ``omega*T - 5`` Ricker centring and
    the ``0.48829 / 0.14128 / 0.01168`` approximate-Ricker window. The
    "peak / band" labels above are AT's own (``cans.f90:26-88``) and are
    spectral, not time intervals: ``cans.f90:47`` labels the single sine
    "support [0, infinity], nulls at nF" while gating it to ``t <= 1/F``.

    Both AT copies gate every pulse to ``T > 0``; the sinc here is evaluated at
    negative time too, so it is the full two-sided sinc.
    """
    F = require_positive_finite_scalar(frequency, "sparc_pulse", "frequency",
                                       " Hz")
    omega = 2.0 * np.pi * F
    times = np.asarray(times, dtype=float)
    s = np.zeros(times.shape)

    # AT selects the pulse on ONE character (cans.f90:15 ``Pulse*1``), so a
    # word is refused rather than keyed on its first letter: 'sinc' would
    # read as 'S', the single sine.
    if not isinstance(pulse_type, str) or len(pulse_type) != 1:
        raise ConfigurationError(
            f"sparc_pulse: pulse_type must be a single-letter code naming "
            f"the pulse (one of P, R, A, S, H, N, M, G, T, C, E); got "
            f"{pulse_type!r}.",
            remediation="Pass the letter: 'C' is the sinc, 'S' the single "
                        "sine, 'R' the Ricker wavelet, 'G' the Gaussian (see "
                        "the docstring for every code).")
    pulse_key = pulse_type.upper()

    if pulse_key == "P":  # Pseudo gaussian
        ii = (times > 0) & (times <= 1 / F)
        T = times[ii]
        s[ii] = 0.75 - np.cos(omega * T) + 0.25 * np.cos(2.0 * omega * T)
        pulse_title = "Pseudo gaussian"

    elif pulse_key == "R":  # Ricker wavelet
        ii = times > 0
        T = times[ii]
        U = omega * T - 5.0
        s[ii] = 0.5 * (0.25 * U * U - 0.5) * np.sqrt(np.pi) * np.exp(-0.25 * U * U)
        pulse_title = "Ricker wavelet"

    elif pulse_key == "A":  # Approximate Ricker wavelet
        # (TC/2pi)^2 times the second derivative of a 4-term Blackman-Harris
        # window over [0, TC]: 0.48829/0.14128/0.01168 are that window's
        # a1/a2/a3 (a0 = 0.35875 differentiates away) and the 1/4/9 are the n^2
        # from differentiating cos(2*pi*n*T/TC) twice. The true Ricker is the
        # second derivative of a Gaussian; this is its compact-support analogue.
        TC = 1.55 / F
        ii = (times > 0) & (times <= TC)
        T = times[ii]
        s[ii] = (
            +0.48829 * np.cos(2.0 * np.pi * T / TC)
            - 0.14128 * 4 * np.cos(4.0 * np.pi * T / TC)
            + 0.01168 * 9 * np.cos(6.0 * np.pi * T / TC)
        )
        pulse_title = "Approximate Ricker wavelet"

    elif pulse_key == "S":  # Single sine
        ii = (times > 0) & (times <= 1 / F)
        T = times[ii]
        s[ii] = np.sin(omega * T)
        pulse_title = "Single sine"

    elif pulse_key == "H":  # Hanning weighted four sine
        ii = (times > 0) & (times <= 4 / F)
        T = times[ii]
        s[ii] = 0.5 * np.sin(omega * T) * (1 - np.cos(omega * T / 4.0))
        pulse_title = "Hanning weighted four sine"

    elif pulse_key == "N":  # N-wave
        ii = (times > 0) & (times <= 1 / F)
        T = times[ii]
        s[ii] = np.sin(omega * T) - 0.5 * np.sin(2.0 * omega * T)
        pulse_title = "N-wave"

    elif pulse_key == "M":  # Miracle wave
        ii = times > 0
        T = times[ii]
        A = 1.0 / (6.0 * F)
        T0 = 6.0 * A
        TS = (T - T0) / A
        s[ii] = 1.0 / (1.0 + TS * TS)
        pulse_title = "Miracle wave"

    elif pulse_key == "G":  # Gaussian
        ii = times > 0
        T = times[ii]
        NSIG = 3
        A = 1.0 / F / (2.0 * NSIG)
        T0 = NSIG * A
        s[ii] = np.exp(-(((T - T0) / A) ** 2))
        pulse_title = "Gaussian"

    elif pulse_key == "T":  # Tone burst
        ii = (times > 0) & (times <= 0.4)
        T = times[ii]
        s[ii] = np.sin(omega * T)
        pulse_title = "Tone"

    elif pulse_key == "C":  # Sinc
        ii = times != 0  # Avoid division by zero
        T = times[ii]
        s[ii] = np.sin(omega * T) / (omega * T)
        s[times == 0] = 1.0  # Limit as t->0
        pulse_title = "Sinc"

    elif pulse_key == "E":  # One-sided exponential
        ii = times > 0
        T = times[ii]
        s[ii] = np.exp(-omega * T)
        pulse_title = "One-sided exponential"

    else:
        raise ConfigurationError(
            f"Unknown pulse type: '{pulse_type}'. "
            "Valid types: P, R, A, S, H, N, M, G, T, C, E."
        )

    return s, pulse_title


def ricker_wavelet(times: np.ndarray, frequency: float,
                   delay: Optional[float] = None) -> np.ndarray:
    """
    Generate a Ricker wavelet (Mexican hat wavelet).

    The Ricker wavelet is the second derivative of a Gaussian and is
    commonly used in seismic and acoustic applications. Uses the AT
    ``Ricker.m`` centring ``u = 2πFt − 8``; SPARC's internal Ricker
    (``cans.f90``, documented in ``models/sparc/_pulse.py``) centres at
    ``ωT − 5`` — the two "Ricker" pulses are offset in time.

    ``delay`` overrides that fixed centring and places the wavelet's centre at
    a time you choose, which is what a gather needs: one pulse per trace at a
    moveout-dependent time. It broadcasts against ``times``, so a whole gather
    is one call. Omitting it keeps AT's centring exactly, and
    ``delay=4/(pi*frequency)`` reproduces that same wavelet to within
    floating-point round-off (~1e-15 of the lobe amplitude: the two
    dimensionless-time expressions are algebraically equal but not
    bit-identical).

    Parameters
    ----------
    times : ndarray
        Time vector
    frequency : float
        Nominal source frequency in Hz
    delay : float or ndarray, optional
        Centre the wavelet here instead of at AT's ``4/(pi*frequency)``.
        Broadcast against ``times``. Note that AT's offset exists to make
        truncation at ``times = 0`` free (``s(0)`` is 3e-6 of the lobe
        amplitude); a delay smaller than that truncates the leading flank,
        which is the caller's call to make.

    Returns
    -------
    s : ndarray
        Ricker wavelet time series

    Notes
    -----
    ``Ricker.m``'s label "peak at F, support [0, 2F]" is spectral, as AT's
    labels are throughout the family (``cans.f90:47`` labels the one-period
    single sine "support [0, infinity], nulls at nF"): the amplitude spectrum
    peaks at ``frequency`` and is ~14 dB down by twice it.

    Substituting ``tau = times - 4/(pi*frequency)`` turns the expression into
    ``0.25*sqrt(pi) * (2*pi^2*f^2*tau^2 - 1) * exp(-pi^2*f^2*tau^2)``, i.e. the
    standard Ricker parameterised by *peak* frequency, scaled by
    ``0.25*sqrt(pi)`` and **negated** — the central lobe at
    ``times = 4/(pi*frequency)`` is a trough of -0.443, not a peak. The ``-8``
    offset places that centre far enough from the origin that truncating at
    ``times = 0`` costs nothing: ``s(0)`` is 3e-6 of the lobe amplitude, against
    2e-2 for SPARC's ``omega*T - 5`` centring.

    Examples
    --------
    >>> times = np.linspace(0, 0.1, 1000)
    >>> s = ricker_wavelet(times, 50.0)

    References
    ----------
    Original MATLAB code: Ricker.m
    """
    frequency = require_positive_finite_scalar(frequency, "ricker_wavelet",
                                               "frequency", " Hz")
    times = np.asarray(times, dtype=float)
    if delay is None:
        u = 2 * np.pi * frequency * times - 8  # Dimensionless time
    else:
        centre = np.asarray(delay, dtype=float)
        if not np.isfinite(centre).all():
            raise ConfigurationError(
                "ricker_wavelet: delay must be finite.",
                remediation="A non-finite centre puts the whole wavelet at "
                            "NaN. Omit delay for the Acoustics-Toolbox "
                            "centring at 4/(pi*frequency).")
        # Same dimensionless time, centred where the caller asked: at
        # delay = 4/(pi*frequency) this is identical to the branch above.
        u = 2 * np.pi * frequency * (times - centre)
    s = 0.5 * (0.25 * u**2 - 0.5) * np.sqrt(np.pi) * np.exp(-0.25 * u**2)
    return s


def gaussian_pulse(times: np.ndarray, delay: float,
                   half_width: float) -> np.ndarray:
    """
    Generate a Gaussian pulse.

    Parameters
    ----------
    times : ndarray
        Vector of sample times
    delay : float
        Time of the pulse peak location; a finite number (a NaN or an
        infinite delay is refused).
    half_width : float
        Half-width of the pulse at 1/e of its peak: the pulse falls to
        ``exp(-1)`` at ``delay ± half_width``. A Gaussian of standard
        deviation σ has ``half_width = σ·√2``.

    Returns
    -------
    y : ndarray
        Gaussian pulse

    Notes
    -----
    The pulse has form: exp(-((t - delay) / half_width)^2)

    Time, delay, and half_width should all be in the same units (e.g., seconds).

    Examples
    --------
    >>> times = np.linspace(0, 1, 1000)
    >>> pulse = gaussian_pulse(times, delay=0.5, half_width=0.1)

    References
    ----------
    Original MATLAB code by mbp, 2001
    """
    half_width = require_positive_finite_scalar(half_width, "gaussian_pulse",
                                                "half_width", " s")
    delay = require_real_scalar(delay, "gaussian_pulse: delay", hint="s")
    require_finite(delay, "gaussian_pulse: delay", hint="s")
    times = np.asarray(times, dtype=float)
    y = np.exp(-(((times - delay) / half_width) ** 2))
    return y


def lfm_chirp(
    freq_start: float, freq_end: float, duration: float, *, sample_rate: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a Linear Frequency Modulated (LFM) pulse (chirp).

    Creates a signal that sweeps linearly from freq_start to freq_end over ``duration``.

    Parameters
    ----------
    freq_start : float
        Sweep start frequency in Hz, ``>= 0``
    freq_end : float
        Sweep end frequency in Hz, ``>= 0`` (may be below ``freq_start`` for a
        downsweep)
    duration : float
        Duration of time-series in seconds
    sample_rate : float
        Samples per second (Hz)

    Returns
    -------
    time : ndarray
        Time vector
    s : ndarray
        LFM signal

    Notes
    -----
    The signal is the conventional linear sweep ``s(t) = sin(2π φ(t))``
    with quadratic phase ``φ(t) = freq_start·t + (freq_end - freq_start)·t² / (2·T)``;
    the instantaneous frequency ``dφ/dt = freq_start + (freq_end - freq_start)·t / T``
    therefore ramps linearly from ``freq_start`` at ``t = 0`` to ``freq_end`` at
    ``t = T``. This is a standard chirp used in sonar and radar
    applications.

    ``freq_start == freq_end`` is accepted and yields a constant-frequency tone (the
    sweep rate is simply zero); ``duration`` and ``sample_rate`` must be
    positive and long enough for at least one sample, and the sweep must stay
    below the Nyquist frequency ``sample_rate/2``, otherwise a
    :class:`~uacpy.core.exceptions.ConfigurationError` is raised.

    Examples
    --------
    >>> # Generate 1-second chirp from 100 to 1000 Hz
    >>> t, s = lfm_chirp(100, 1000, 1.0, sample_rate=10000)

    >>> # Can also use scipy.signal.chirp for similar functionality
    >>> from scipy.signal import chirp
    >>> t = np.linspace(0, 1, 10000)
    >>> s_scipy = chirp(t, 100, 1, 1000)

    References
    ----------
    Original MATLAB code: lfm.m
    """
    duration = require_positive_finite_scalar(duration, "lfm_chirp",
                                              "duration", " s")
    sample_rate = require_positive_finite_scalar(sample_rate, "lfm_chirp",
                                                 "sample_rate", " Hz")
    # >= 0 rather than > 0: freq_start == freq_end == 0 is a DC "sweep", degenerate but
    # harmless. A negative bound is not — the sweep crosses DC and folds about
    # it, returning a waveform whose instantaneous frequency never matches what
    # was asked for. hfm_chirp and tone_burst already refuse it via
    # require_positive_finite_scalar; written as the negated condition so NaN
    # is refused here too.
    for _name, _value in (("freq_start", freq_start), ("freq_end", freq_end)):
        if not (_value >= 0.0):
            raise ConfigurationError(
                f"lfm_chirp: {_name} must be a finite frequency >= 0 Hz; got "
                f"{_value}. A negative bound folds the sweep about DC.")
    f_top = max(freq_start, freq_end)
    require_below_nyquist(f_top, sample_rate, "lfm_chirp",
                          "the top of the sweep",
                          "the sampled waveform aliases")
    T = duration  # local alias for the sweep-duration symbol in the phase law
    N = int(round(T * sample_rate))  # so dt == 1/sample_rate exactly
    if N <= 0:
        raise ConfigurationError(
            "lfm_chirp: duration * sample_rate must cover at least one sample; "
            f"got duration={duration}, sample_rate={sample_rate}.")
    time = np.arange(N) / sample_rate

    # Time-averaged frequency over [0, t]; 2*pi*f_avg*t is the chirp phase
    # (instantaneous frequency is freq_start + (freq_end-freq_start)*t/T, twice the slope).
    f_avg = freq_start + (freq_end - freq_start) * time / (2 * T)
    s = np.sin(2.0 * np.pi * f_avg * time)

    return time, s


def tone_burst(
    frequency: float, n_cycles: int, *, sample_rate: float,
    window: Optional[str] = 'hann',
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a tone burst (windowed sinusoid).

    Parameters
    ----------
    frequency : float
        Tone frequency in Hz
    n_cycles : int
        Number of cycles
    sample_rate : float
        Sample rate in Hz
    window : str, optional
        The window across the burst: ``'hann'`` (the default, which ``None``
        also selects), ``'hamming'``, ``'blackman'``, ``'tukey'``, or
        ``'boxcar'`` for a rectangular gate.

    Returns
    -------
    time : ndarray
        Time vector
    s : ndarray
        Tone burst signal

    Notes
    -----
    All parameters must be positive, the tone below the Nyquist frequency
    ``sample_rate/2``, and the burst long enough for at least one sample
    (``round(n_cycles / frequency * sample_rate) >= 1``), otherwise a
    :class:`~uacpy.core.exceptions.ConfigurationError` is raised.

    Examples
    --------
    >>> # Generate 5-cycle 1000 Hz tone burst
    >>> t, s = tone_burst(1000.0, 5, sample_rate=48000)

    >>> # Without windowing
    >>> t, s_rect = tone_burst(1000.0, 5, sample_rate=48000, window='boxcar')
    """

    # ``T`` is the requested burst duration in seconds; the sample count
    # ``N`` is the *nearest* integer that keeps ``n_cycles`` faithful at
    # the given ``sample_rate``. ``time`` is built as
    # ``np.arange(N) / sample_rate`` so ``dt == 1 / sample_rate`` exactly.
    frequency = require_positive_finite_scalar(frequency, "tone_burst",
                                               "frequency", " Hz")
    n_cycles = require_positive_finite_scalar(n_cycles, "tone_burst",
                                              "n_cycles", " cycles")
    sample_rate = require_positive_finite_scalar(sample_rate, "tone_burst",
                                                 "sample_rate", " Hz")
    require_below_nyquist(frequency, sample_rate, "tone_burst", "frequency",
                          "the sampled tone aliases")
    T = n_cycles / frequency
    N = int(round(T * sample_rate))
    if N <= 0:
        raise ConfigurationError(
            "tone_burst: n_cycles / frequency * sample_rate must cover at "
            f"least one sample; got frequency={frequency}, "
            f"n_cycles={n_cycles}, sample_rate={sample_rate}.")
    time = np.arange(N) / float(sample_rate)

    s = np.sin(2 * np.pi * frequency * time)

    # A window other than the default is the caller's own choice, refused
    # rather than replaced on a burst too short to taper.
    s = s * _taper('hann' if window is None else window, N, who='tone_burst',
                   given=window not in (None, 'hann'))

    return time, s


def hfm_chirp(
    freq_start: float, freq_end: float, duration: float, *, sample_rate: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a Hyperbolic Frequency Modulated (HFM) pulse.

    Also known as Linear Period Modulation (LPM). The instantaneous
    frequency varies hyperbolically with time.

    Parameters
    ----------
    freq_start : float
        Frequency at the start of the sweep in Hz
    freq_end : float
        Frequency at the end of the sweep in Hz; below ``freq_start`` the
        sweep runs down
    duration : float
        Duration in seconds
    sample_rate : float
        Sample rate in Hz

    Returns
    -------
    time : ndarray
        Time vector
    s : ndarray
        HFM signal

    Notes
    -----
    HFM chirps have constant period change rate rather than constant
    frequency change rate (like LFM). This makes them more Doppler-tolerant.

    ``freq_start`` and ``freq_end`` must both be positive and distinct (the phase law
    divides by ``freq_start - freq_end`` and by ``freq_start``), and the sweep must stay below
    the Nyquist frequency ``sample_rate/2``; ``freq_start > freq_end`` is accepted
    and gives a down-sweep. Degenerate parameters raise
    :class:`~uacpy.core.exceptions.ConfigurationError`.

    The phase is: φ(t) = (2π/b) * log(1 + b*t/P1)
    where b = (freq_start - freq_end)/(freq_start*freq_end*T) and P1 = 1/freq_start

    Sign convention: ``b`` here is the slope of the period, ``Period(t) =
    1/freq_start + b*t``, running from ``1/freq_start`` at ``t = 0`` to ``1/freq_end`` at
    ``t = T`` — so ``b`` is **negative** for an up-sweep. Abraham,
    *Underwater Acoustic Signal Processing*, §8.3.6 defines the opposite sign,
    ``b_A = (f1 - f0)/(f0*f1*Tp)`` with ``φ = -(2π/b_A)·log(1 - b_A*f0*t)``.
    The two sign flips cancel identically, so this is Abraham's pulse, not a
    down-sweep: do not "fix" either sign in isolation.

    Examples
    --------
    >>> t, s = hfm_chirp(1000, 5000, 0.1, sample_rate=48000)

    References
    ----------
    Original MATLAB: ``third_party/Acoustics-Toolbox/Matlab/waveforms/hfm.m``
    """
    freq_start = require_positive_finite_scalar(freq_start, "hfm_chirp", "freq_start", " Hz")
    freq_end = require_positive_finite_scalar(freq_end, "hfm_chirp", "freq_end", " Hz")
    duration = require_positive_finite_scalar(duration, "hfm_chirp",
                                              "duration", " s")
    sample_rate = require_positive_finite_scalar(sample_rate, "hfm_chirp",
                                                 "sample_rate", " Hz")
    if freq_start == freq_end:
        raise ConfigurationError(
            "hfm_chirp: freq_start and freq_end must differ (the hyperbolic phase law "
            f"divides by freq_start - freq_end); got freq_start == freq_end == {freq_start}. For a "
            "constant-frequency signal use tone_burst or lfm_chirp with "
            "freq_start == freq_end.")
    f_top = max(freq_start, freq_end)
    require_below_nyquist(f_top, sample_rate, "hfm_chirp",
                          "the top of the sweep",
                          "the sampled waveform aliases")
    T = duration  # local alias for the sweep-duration symbol in the phase law
    N = int(round(T * sample_rate))  # so dt == 1/sample_rate exactly
    if N <= 0:
        raise ConfigurationError(
            "hfm_chirp: duration * sample_rate must cover at least one sample; "
            f"got duration={duration}, sample_rate={sample_rate}.")
    time = np.arange(N) / sample_rate

    # b < 0 for an up-sweep; see the sign convention in the docstring.
    b = (freq_start - freq_end) / (freq_start * freq_end * T)
    P1 = 1 / freq_start
    s = np.sin((2 * np.pi / b) * np.log(1 + b * time / P1))

    return time, s


def nwave(times: np.ndarray, frequency: float) -> np.ndarray:
    """
    Generate an N-wave pulse.

    An N-wave is a characteristic waveform shape consisting of a sin wave
    minus half of its second harmonic, creating an N-shaped pulse.

    Parameters
    ----------
    times : ndarray
        Time vector
    frequency : float
        Nominal source frequency in Hz

    Returns
    -------
    s : ndarray
        N-wave signal, zero outside [0, 1/frequency]

    Notes
    -----
    The N-wave formula:
        s(t) = sin(ωt) - 0.5*sin(2ωt)  for 0 ≤ t ≤ 1/F
        s(t) = 0                         otherwise

    ``Nwave.m``'s own label "peak at F, support [0, 4F], [0,3F] also OK" is
    spectral (see :func:`ricker_wavelet`): the spectrum peaks near ``frequency``
    and is essentially spent by 3-4 times it. The *time* extent is the gate
    below, ``[0, 1/frequency]``.

    Translated from ``third_party/Acoustics-Toolbox/Matlab/waveforms/Nwave.m``

    Examples
    --------
    >>> # Generate 100 Hz N-wave
    >>> t = np.linspace(-0.01, 0.02, 1000)
    >>> s = nwave(t, 100.0)
    >>> print(f"Non-zero samples: {np.sum(s != 0)}")
    Non-zero samples: 332
    """
    frequency = require_positive_finite_scalar(frequency, "nwave",
                                               "frequency", " Hz")
    times = np.asarray(times, dtype=float)
    omega = 2 * np.pi * frequency
    s = np.sin(omega * times) - 0.5 * np.sin(2 * omega * times)

    # Zero outside [0, 1/frequency]. np.where rather than mask assignment: a
    # scalar `times` makes `s` 0-d, which does not support item assignment, and
    # ricker_wavelet/sparc_pulse both take scalars.
    return np.where((times > 1 / frequency) | (times < 0), 0.0, s)


# ──────────────────────────────────────────────────────────────────────
# Coded sequences
#
# M-sequences, BPSK modulation and the
# m-sequence channel probe.
# ──────────────────────────────────────────────────────────────────────

#: Relative tolerance within which ``sample_rate / chip_rate`` counts as
#: a whole number of samples per chip: a chip rate computed as
#: ``sample_rate / m`` divides back to within a few ULP of ``m``, not onto it.
_WHOLE_CHIP_RTOL = 1e-9


def _samples_per_chip(sample_rate: float, chip_rate: float):
    """The whole number of samples in one chip, ``round(sample_rate /
    chip_rate)``, or ``None`` when the ratio is not within
    ``_WHOLE_CHIP_RTOL`` of a whole number."""
    ratio = sample_rate / chip_rate
    m = round(ratio)
    return m if m >= 1 and abs(ratio - m) <= _WHOLE_CHIP_RTOL * m else None


def bpsk_modulate(
    chips: np.ndarray, fc: float, *, sample_rate: float, chip_rate: float
) -> np.ndarray:
    """
    Encode binary sequence as Binary Phase Shift Keying (BPSK) signal.

    Parameters
    ----------
    chips : ndarray
        Binary source sequence (+1/-1 values)
    fc : float
        Carrier frequency in Hz
    sample_rate : float
        Sample frequency in Hz
    chip_rate : float
        Chip rate (symbols per second)

    Returns
    -------
    s : ndarray
        BPSK modulated signal

    Notes
    -----
    Each binary symbol (chip) is represented by a sinusoid of length
    samples_per_chip. The phase is 0 for +1, π for -1.

    One chip-length carrier is built once and replicated, so the carrier phase
    **restarts at zero in every chip** (as in the ``bpsk.m`` original). The
    result is phase-continuous across chip boundaries only when ``fc`` is an
    integer multiple of ``chip_rate``; otherwise each boundary carries a
    phase step that widens the transmitted spectrum.

    Chip values outside {-1, +1} (a 0-valued chip emits silence — on-off
    keying, not BPSK) and a carrier at or above ``sample_rate/2`` raise
    :class:`~uacpy.core.exceptions.ConfigurationError`.

    Examples
    --------
    >>> # Binary sequence
    >>> bits = np.array([1, -1, 1, 1, -1, 1])
    >>>
    >>> # BPSK modulation
    >>> fc = 12000  # 12 kHz carrier
    >>> sample_rate = 48000  # 48 kHz sample rate
    >>> chip_rate = 3000  # 3k chips/sec
    >>> s = bpsk_modulate(bits, fc, sample_rate=sample_rate,
    ...                   chip_rate=chip_rate)

    References
    ----------
    Original MATLAB code by Michael B. Porter, April 2000
    """
    sample_rate = require_positive_finite_scalar(
        sample_rate, "bpsk_modulate", "sample_rate", " Hz")
    chip_rate = require_positive_finite_scalar(
        chip_rate, "bpsk_modulate", "chip_rate", " chips/s")
    samples_per_chip = _samples_per_chip(sample_rate, chip_rate)

    if samples_per_chip is None:
        raise ConfigurationError(
            "bpsk_modulate: samples_per_chip must be an integer; got "
            f"sample_rate/chip_rate = {sample_rate:g}/{chip_rate:g} "
            f"= {sample_rate / chip_rate:g}.")

    require_below_nyquist(fc, sample_rate, "bpsk_modulate", "fc",
                          "the sampled carrier aliases")

    chips = np.asarray(chips)
    invalid = chips[~np.isin(chips, (-1, 1))]
    if invalid.size:
        raise ConfigurationError(
            f"bpsk_modulate: chips must contain only +1/-1 chips; got "
            f"{np.unique(invalid)[:5]}. A 0-valued chip emits silence, "
            f"turning BPSK into on-off keying — map bits first with "
            f"s = 1 - 2*bits.")

    deltat = 1 / sample_rate
    t_chip = np.arange(samples_per_chip) * deltat
    sinwave = np.sin(2 * np.pi * fc * t_chip)

    # Outer product: each column is one chip, so a column-major (Fortran-order)
    # flatten concatenates the chips in sequence order.
    s_matrix = np.outer(sinwave, chips)
    s = s_matrix.flatten(order="F")

    return s


# Feedback coefficients of primitive polynomials, one per register length:
# the table of Acoustics-Toolbox ``Matlab/waveforms/mseq.m`` (Michael B.
# Porter, April 2000), which credits Proakis, *Digital Communications*,
# p. 433. Entry ``c[j] = 1`` feeds register stage ``j`` back, so a sequence
# obeys ``a[n + m] = XOR_j c[j] a[n + j]``, i.e. feedback tap positions
# ``m - j`` in the ``a[n] = XOR_t a[n - t]`` form ``m_sequence`` takes.
_MSEQ_FEEDBACK = {
    2: [1, 1],
    3: [1, 0, 1],
    4: [1, 0, 0, 1],
    5: [1, 0, 0, 1, 0],
    6: [1, 0, 0, 0, 0, 1],
    7: [1, 0, 0, 0, 0, 0, 1],
    8: [1, 0, 0, 0, 1, 1, 1, 0],
    9: [1, 0, 0, 0, 0, 1, 0, 0, 0],
    10: [1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    11: [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    12: [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1],
    13: [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1],
    14: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    15: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
}


def m_sequence(n_register: int, taps=None) -> np.ndarray:
    """
    Maximal-length sequence (m-sequence) of ``2**n_register - 1`` chips ±1.

    M-sequences are pseudorandom binary sequences with a two-valued periodic
    autocorrelation, used as coded sonar probes and as spreading codes.

    Parameters
    ----------
    n_register : int
        Number of shift-register stages ``n``; the sequence has ``2**n - 1``
        chips. With ``taps=None``, ``2 <= n <= 15``.
    taps : sequence of int, optional
        1-based feedback tap positions of the register, the recursion
        ``a[k] = XOR over t in taps of a[k - t]`` — e.g. ``[5, 2]`` for
        ``x**5 + x**3 + 1``. It must include ``n_register`` and describe a
        primitive polynomial; a tap set whose period falls short of
        ``2**n - 1`` is refused. ``None`` takes the primitive polynomial of
        the Acoustics-Toolbox ``mseq.m`` table for that length.

    Returns
    -------
    ndarray
        ``2**n_register - 1`` chips of ±1 (float).

    Notes
    -----
    The register starts from the one seed every call uses — ``a[0] = 1``,
    ``a[1..n-1] = 0`` — and the chips are ``a[1..2**n - 1]``, so the same
    ``(n_register, taps)`` always gives the same sequence, and a spread and a
    despread built from one call pair line up. The resulting sequence has:

    - Length N = 2^n - 1
    - Two-valued periodic autocorrelation (N at zero lag, -1 at every other
      lag) — ideal for matched filtering
    - Balanced to within one symbol: 2^(n-1) chips of -1 and 2^(n-1)-1 of +1,
      so the sequence sums to -1 rather than 0

    Chips use the standard BPSK mapping ``s = 1 - 2*bit`` (bit 0 → +1,
    bit 1 → -1). The MATLAB ``mseq.m`` maps the opposite way
    (``s(s == 0) = -1``, i.e. bit 1 → +1), so this sequence is the negative of
    ``mseq.m``'s — the autocorrelation is unaffected.

    Examples
    --------
    >>> s = m_sequence(5)
    >>> print(f"Length: {len(s)} (should be 2^5-1 = 31)")
    Length: 31 (should be 2^5-1 = 31)
    >>> code = m_sequence(5, [5, 2])      # the same polynomial, explicit taps
    """
    try:
        n = int(n_register)
    except (TypeError, ValueError):
        n = None
    if n is None or n != n_register or n < 2:
        raise ConfigurationError(
            f"m_sequence: n_register must be an integer >= 2; got "
            f"{n_register!r}.")
    if taps is None:
        if n > 15:
            raise ConfigurationError(
                f"m_sequence: the preset table covers n_register 2..15; got "
                f"{n_register!r}. Pass taps= for a longer register.")
        tap_list = [n - j for j, c in enumerate(_MSEQ_FEEDBACK[n]) if c]
    else:
        tap_list = [int(t) for t in taps]
        if not tap_list or any(t < 1 or t > n for t in tap_list):
            raise ConfigurationError(
                f"m_sequence: taps must be 1-based positions in 1..{n}; "
                f"got {taps!r}.")
        if len(set(tap_list)) != len(tap_list):
            raise ConfigurationError(
                f"m_sequence: repeated tap position in {taps!r}; a tap XORed "
                "with itself cancels, leaving the register with no feedback.")
    length = (1 << n) - 1
    bits = np.zeros(length + 1, dtype=np.int8)
    bits[0] = 1
    for k in range(n, length + 1):
        fb = 0
        for t in tap_list:
            fb ^= bits[k - t]
        bits[k] = fb
    # The state (a[k-n+1..k]) returns to the seed state after one period
    # only for a primitive polynomial. A non-primitive one cycles through a
    # subset of the states: the output still has the right length and
    # alphabet, and nothing looks wrong until a correlation is far off.
    ext = np.concatenate([bits, np.zeros(n, dtype=np.int8)])
    for k in range(length + 1, length + 1 + n):
        fb = 0
        for t in tap_list:
            fb ^= ext[k - t]
        ext[k] = fb
    windows = np.lib.stride_tricks.sliding_window_view(ext[1:], n)
    recur = np.flatnonzero(np.all(windows == ext[:n], axis=1))
    period = int(recur[0]) + 1 if recur.size else None
    if period != length:
        raise ConfigurationError(
            f"m_sequence: taps {taps!r} on a {n}-stage register give a "
            f"period of {period if period is not None else '>' + str(length)}, "
            f"not the maximal {length} — the feedback polynomial is not "
            f"primitive, so the output is not an m-sequence and its off-peak "
            f"autocorrelation is far above 1.",
            remediation="Pass taps=None for the preset primitive polynomial "
                        "(n_register <= 15), or a known primitive tap set "
                        "(e.g. [5,2], [5,3], [6,1], [6,5], [7,6]).")
    # Standard BPSK mapping: bit 0 -> +1, bit 1 -> -1.
    return 1.0 - 2.0 * bits[1:].astype(float)


def make_mseq_probe(freq_min: float, freq_max: float, duration: float, *,
                    sample_rate: float) -> np.ndarray:
    """
    Generate an m-sequence probe signal with BPSK modulation.

    Creates a repeated m-sequence probe with a leader, suitable for
    channel sounding experiments.

    Parameters
    ----------
    freq_min : float
        Minimum frequency in Hz
    freq_max : float
        Maximum frequency in Hz
    duration : float
        Total duration in seconds, positional as on :func:`lfm_chirp`
    sample_rate : float
        Sampling rate in Hz

    Returns
    -------
    probe : ndarray
        BPSK-modulated m-sequence probe signal

    Notes
    -----
    The probe consists of:

    1. Leader (0.2 s of zeros)
    2. Repeated m-sequence (``m_sequence(10)``, length 1023)
    3. BPSK modulation at center frequency fc = (freq_min + freq_max) / 2
    4. Zero-padding to duration

    Chip rate is (freq_max - freq_min) / 2: a rectangular chip of duration ``T_chip``
    has a sinc spectrum whose first nulls sit at ``+/- 1/T_chip``, so a chip
    rate of half the requested width fills ``[freq_min, freq_max]`` between those
    nulls. Output is normalized to 0.95 of full scale and is exactly
    ``round(duration * sample_rate)`` samples long.

    Raises :class:`~uacpy.core.exceptions.ConfigurationError` if ``duration`` is
    too short to hold the leader plus one full m-sequence period — a partial
    period would lose the two-valued autocorrelation the probe exists for, so
    increase ``duration`` or widen ``freq_max - freq_min`` to raise the chip rate.

    Translated from OALIB makemseq.m by mbp (vendored as
    ``third_party/Acoustics-Toolbox/Matlab/waveforms/makemseq.m``).

    Examples
    --------
    >>> # Generate 10-second probe, 1-2 kHz
    >>> probe = make_mseq_probe(1000, 2000, 10.0, sample_rate=10000)
    >>> print(f"Probe length: {len(probe)} samples")
    Probe length: 100000 samples
    """
    lead_time = MSEQ_PROBE_LEAD_TIME
    sample_rate = require_positive_finite_scalar(
        sample_rate, "make_mseq_probe", "sample_rate", " Hz")
    duration = require_positive_finite_scalar(
        duration, "make_mseq_probe", "duration", " s")
    if not (np.isfinite(freq_min) and np.isfinite(freq_max) and 0 <= freq_min < freq_max):
        raise ConfigurationError(
            f"make_mseq_probe: require 0 <= freq_min < freq_max (Hz); got "
            f"freq_min={freq_min!r}, freq_max={freq_max!r}.")

    # M-sequence parameters
    fc = 0.5 * (freq_min + freq_max)  # center frequency
    chip_rate = 0.5 * (freq_max - freq_min)

    # The BPSK main lobe spans fc +/- chip_rate, i.e. exactly
    # [freq_min, freq_max], so its upper edge fc + chip_rate = freq_max must sit
    # below Nyquist.
    if fc + chip_rate >= sample_rate / 2:
        raise ConfigurationError(
            f"make_mseq_probe: the carrier (freq_min + freq_max)/2 = {fc:g} Hz plus "
            f"the chip-rate bandwidth (freq_max - freq_min)/2 = {chip_rate:g} Hz "
            f"reaches {fc + chip_rate:g} Hz (= freq_max), at or above the "
            f"Nyquist frequency sample_rate/2 = {sample_rate / 2:g} Hz, so "
            f"the sampled probe aliases.")
    # A chip is a whole number of samples (as in bpsk.m), so the band width
    # 2*chip_rate has to be 2*sample_rate/m for a whole m.
    m = _samples_per_chip(sample_rate, chip_rate)
    if m is None:
        samples_per_chip = sample_rate / chip_rate
        narrower = 2 * sample_rate / math.ceil(samples_per_chip)
        wider = 2 * sample_rate / math.floor(samples_per_chip)
        raise ConfigurationError(
            f"make_mseq_probe: the band width freq_max - freq_min = "
            f"{freq_max - freq_min:g} Hz sets a chip rate of {chip_rate:g} "
            f"chips/s, which is {samples_per_chip:g} samples per chip at "
            f"sample_rate = {sample_rate:g} Hz; a chip must be a whole number "
            f"of samples.",
            remediation=f"Choose freq_max - freq_min = 2*sample_rate/m for a whole m; "
                        f"the nearest widths at this rate are {narrower:g} Hz "
                        f"and {wider:g} Hz.")
    # The chip rate of that whole m, which a width given as 2*sample_rate/m
    # reaches only to within rounding.
    chip_rate = sample_rate / m

    # Generate base m-sequence (order 10 → length 1023)
    s_m = m_sequence(10)
    s = bpsk_modulate(s_m, fc, sample_rate=sample_rate, chip_rate=chip_rate)

    # Whole m-sequence periods that fit after the leader, counted in samples so
    # the probe lands at exactly target_n. Counting the leader is what keeps the
    # probe inside duration; a period is never truncated, since a partial
    # m-sequence loses the two-valued autocorrelation the probe exists for.
    leader = np.zeros(int(lead_time * sample_rate))
    target_n = int(round(duration * sample_rate))
    Nreps = (target_n - leader.size) // len(s)
    if Nreps < 1:
        raise ConfigurationError(
            f"make_mseq_probe: duration={duration:g} s is too short for the "
            f"{lead_time:g} s leader plus one m-sequence period "
            f"({len(s) / sample_rate:.3f} s at chip rate {chip_rate:g} chips/s). "
            f"Increase duration, or widen (freq_max - freq_min) to raise the chip rate."
        )
    probe = np.tile(s, Nreps)
    probe_max = np.max(np.abs(probe))
    if probe_max > 0:
        probe = np.concatenate([leader, 0.95 * probe / probe_max])
    else:
        probe = np.concatenate([leader, probe])

    # Zero-fill to the exact total duration (leader + Nreps periods <= target_n).
    if probe.size < target_n:
        probe = np.concatenate([probe, np.zeros(target_n - probe.size)])

    return probe


# ──────────────────────────────────────────────────────────────────────
# Noise synthesis
#
# A realisation matching a target spectrum, and band-limited noise.
# ──────────────────────────────────────────────────────────────────────

def synthesize_noise_from_psd(psd, frequencies, duration=1, *,
                              nfft=NOISE_SYNTH_DEFAULT_NFFT, sample_rate=None, method='linear',
                              rng=None):
    """
    Spectral Synthesis of Random Processes.

    Generate a time-domain noise realisation whose one-sided PSD matches a
    user-supplied target ``psd(frequencies)``. The target is resampled onto the
    FFT-native frequency grid ``f_k = k * sample_rate / nfft`` before synthesis,
    so ``frequencies`` may be uniform, log-spaced, or coarse (e.g. Wenz curves).

    Parameters
    ----------
    psd : array_like
        One-sided power spectral density in U²/Hz, ``U`` the unit of the
        output signal (Pa²/Hz for a pressure). Length ≥ 2, finite and
        non-negative.
    frequencies : array_like
        Frequency array in Hz, strictly increasing. Need not be uniform.
    duration : float
        Duration of the generated signal in seconds. Default 1 (uacpy
        guidance).
    nfft : int, optional
        IFFT chunk size, used as given: any even integer of at least 4
        (the frequency resolution of the synthesis is ``sample_rate/nfft``).
        Default 65536 (uacpy guidance). An odd length is refused: the
        synthesis holds the last one-sided bin real as the Nyquist bin,
        which only an even length has.
    sample_rate : float, optional
        Output sample rate in Hz. Unset, ``2*frequencies[-1]``, the lowest
        rate that holds the whole target (uacpy guidance), its top point on
        Nyquist. Target power above
        ``sample_rate/2`` cannot be synthesised: it is dropped with a warning
        naming the fraction of band power lost, and a target lying entirely
        above it raises.
    method : {'linear', 'log', 'pchip', 'nearest'}, optional
        How to resample ``psd(frequencies)`` onto the FFT-native grid. ``'log'``
        interpolates ``log10(psd)`` vs ``log10(f)`` — recommended for
        broadband PSDs spanning many decades. Frequencies outside
        ``[frequencies[0], frequencies[-1]]`` are set to zero.
    rng : numpy.random.Generator, optional
        Random generator for the spectral draw. Pass a seeded generator for a
        reproducible realisation.

    Returns
    -------
    t : ndarray
        Time array in seconds, ``arange(n) / sample_rate`` — with the default
        rate, ``sample_rate = 2*frequencies[-1]``.
    x : ndarray
        Generated signal array of ``n = round(duration*sample_rate)``
        samples.

    Examples
    --------
    >>> import numpy as np
    >>> f = np.logspace(0, 4, 64)
    >>> psd = 1e-6 / (1 + (f / 100) ** 2)
    >>> t, x = synthesize_noise_from_psd(psd, f, duration=10,
    ...                                  sample_rate=40_000, method='log')
    """
    psd = np.asarray(psd, dtype=float)
    frequencies = np.asarray(frequencies, dtype=float)
    if psd.ndim != 1 or frequencies.shape != psd.shape:
        raise ConfigurationError(
            f"synthesize_noise_from_psd: psd and frequencies must be 1-D arrays of equal length; "
            f"got psd.shape={psd.shape} and frequencies.shape={frequencies.shape}."
        )
    if psd.size < 2:
        raise ConfigurationError(
            f"synthesize_noise_from_psd: psd must have at least 2 points (got {psd.size})"
        )
    bad = ~np.isfinite(psd) | (psd < 0.0)
    if np.any(bad):
        raise ConfigurationError(
            f"synthesize_noise_from_psd: psd is a power spectral density, "
            f"finite and non-negative; got {int(np.count_nonzero(bad))} "
            f"value(s) that are not, first {float(psd[np.argmax(bad)])!r} at "
            f"{frequencies[np.argmax(bad)]:g} Hz.")
    if not np.all(np.diff(frequencies) > 0):
        raise ConfigurationError(
            "synthesize_noise_from_psd: frequencies must be strictly increasing; got "
            f"{int(np.count_nonzero(np.diff(frequencies) <= 0))} non-increasing "
            f"step(s), first at index {int(np.argmax(np.diff(frequencies) <= 0))}.")

    if sample_rate is None:
        sample_rate = 2 * frequencies[-1]
    sample_rate = require_positive_finite_scalar(
        sample_rate, "synthesize_noise_from_psd", "sample_rate", " Hz")
    # The synthesis grid stops at sample_rate/2, so target power above it
    # cannot be drawn: all of it is a refusal, part of it a warning naming
    # the fraction lost. The target's power is its bin sum (integrate_psd's)
    # over the band the synthesis draws, from its first sample to its last:
    # unset, sample_rate puts that last sample on Nyquist and drops nothing.
    # The part lost is the band from sample_rate/2 (above the first sample,
    # or the refusal below) to the last sample.
    nyquist = sample_rate / 2.0
    if frequencies[0] >= nyquist:
        raise ConfigurationError(
            f"synthesize_noise_from_psd: frequencies spans {frequencies[0]:g}-{frequencies[-1]:g} Hz, "
            f"entirely at or above the Nyquist frequency sample_rate/2 = "
            f"{nyquist:g} Hz, so the realisation would be all zeros.",
            remediation=f"Raise sample_rate above {2 * frequencies[-1]:g} Hz, or leave "
                        f"it unset (2*frequencies[-1]).")
    if frequencies[-1] > nyquist * (1.0 + _ON_NYQUIST_RTOL):
        who = "synthesize_noise_from_psd"
        total = _integrate_psd(psd, frequencies, frequencies[0],
                               frequencies[-1], -1, who=who)
        dropped = _integrate_psd(psd, frequencies, nyquist, frequencies[-1],
                                 -1, who=who)
        if dropped > 0:
            warnings.warn(
                f"synthesize_noise_from_psd: frequencies reaches {frequencies[-1]:g} Hz, above "
                f"the Nyquist frequency sample_rate/2 = {nyquist:g} Hz; the "
                f"target power above it ({100 * dropped / total:.3g} % of the "
                f"band power) is dropped from the realisation. Raise "
                f"sample_rate above {2 * frequencies[-1]:g} Hz to keep the whole band.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    if nfft is None:
        nfft = NOISE_SYNTH_DEFAULT_NFFT
    if (isinstance(nfft, bool) or not isinstance(nfft, numbers.Integral)
            or nfft < 4 or nfft % 2):
        raise ConfigurationError(
            f"synthesize_noise_from_psd: nfft must be an even integer of at "
            f"least 4; got {nfft!r}. The synthesis holds the last one-sided "
            f"bin real as the Nyquist bin, which only an even length has, "
            f"and needs one interior bin.")
    nfft = int(nfft)

    # Interior bins of the one-sided grid: an even nfft has nfft//2 + 1 rfft
    # bins, of which DC and Nyquist must be real for a real signal. Drawing a
    # complex value there would be wrong, so both are pinned to zero below and
    # only the N = nfft//2 - 1 interior bins are synthesised.
    N = nfft // 2 - 1
    dF = sample_rate / nfft
    f_grid = np.arange(1, N + 1) * dF
    Pxx_grid = _resample_psd(psd, frequencies, f_grid, method)
    # Per-bin variance of each complex draw below. The band power of a
    # one-sided PSD is psd*dF, split evenly between +f and -f of the real
    # signal, and w = (vi + i*vq)*sqrt(v) carries E|w|^2 = 2v — hence v =
    # psd*dF/4. Synthesising a flat PSD and re-estimating it round-trips to
    # within 0.3 %.
    v = Pxx_grid * dF / 4

    chunk_size = nfft
    overlap_size = chunk_size // 4
    samples_needed = int(round(duration * sample_rate))
    if samples_needed < 1:
        raise ConfigurationError(
            "synthesize_noise_from_psd: duration * sample_rate must cover at "
            f"least one sample; got duration={duration}, "
            f"sample_rate={sample_rate}.")
    num_chunks = int(np.ceil(samples_needed / (chunk_size - overlap_size)))

    x_total = np.zeros(samples_needed)
    t_total = np.arange(samples_needed) / sample_rate
    rng = require_generator(rng, "synthesize_noise_from_psd")

    for i in range(num_chunks):
        vi = rng.standard_normal(N)
        vq = rng.standard_normal(N)
        w = (vi + 1j * vq) * np.sqrt(v)
        spectrum = np.concatenate(([0.0], w, [0.0]))   # DC, interior, Nyquist
        # numpy's irfft carries a 1/nfft; the *chunk_size undoes it, giving
        # the unnormalised inverse DFT the v = psd*dF/4 calibration assumes.
        chunk = np.fft.irfft(spectrum, chunk_size) * chunk_size

        # Sine/cosine crossfade rather than linear: the fade-in sin(pi/2 * u)
        # and fade-out cos(pi/2 * u) are power-complementary (sin^2 + cos^2 =
        # 1), so summing two independent chunks over the overlap reproduces the
        # target variance. A linear fade would dip to half power mid-overlap.
        fade = np.ones(chunk_size)
        if i > 0:
            fade[:overlap_size] = np.sin(
                np.pi / 2 * np.linspace(0, 1, overlap_size))
        if i < num_chunks - 1:
            fade[-overlap_size:] = np.sin(
                np.pi / 2 * np.linspace(1, 0, overlap_size))
        chunk = chunk * fade

        start_idx = i * (chunk_size - overlap_size)
        end_idx = start_idx + chunk_size
        if end_idx > samples_needed:
            chunk = chunk[: samples_needed - start_idx]
            end_idx = samples_needed

        x_total[start_idx:end_idx] += chunk[: end_idx - start_idx]

    return t_total, x_total


def _resample_psd(Pxx, Fxx, f_target, method):
    """Resample a one-sided PSD onto ``f_target``; out-of-range bins → 0."""
    if method == 'linear':
        return np.interp(f_target, Fxx, Pxx, left=0.0, right=0.0)

    in_range = (f_target >= Fxx[0]) & (f_target <= Fxx[-1])
    out = np.zeros_like(f_target)

    if method == 'log':
        if Fxx[0] <= 0 or np.any(Pxx <= 0):
            raise ConfigurationError(
                "synthesize_noise_from_psd: method='log' requires strictly "
                f"positive Pxx and Fxx; got Fxx[0]={Fxx[0]:g} and "
                f"{int(np.count_nonzero(Pxx <= 0))} non-positive Pxx value(s) "
                f"(minimum {Pxx.min():g})"
            )
        out[in_range] = 10.0 ** np.interp(
            np.log10(f_target[in_range]),
            np.log10(Fxx), np.log10(Pxx))
        return out

    if method == 'pchip':
        from scipy.interpolate import PchipInterpolator
        out[in_range] = PchipInterpolator(
            Fxx, Pxx, extrapolate=False)(f_target[in_range])
        # On a non-negative psd PCHIP still returns values about 1e-16 of
        # the peak below zero in floating point (measured: a last sample of
        # 0 read back as -8.9e-16); the synthesis takes their square root.
        return np.maximum(np.where(np.isnan(out), 0.0, out), 0.0)

    if method == 'nearest':
        from scipy.interpolate import interp1d
        out[in_range] = interp1d(
            Fxx, Pxx, kind='nearest',
            bounds_error=False, fill_value=0.0)(f_target[in_range])
        return out

    raise ConfigurationError(
        f"synthesize_noise_from_psd: unknown method={method!r}; "
        "valid: 'linear', 'log', 'pchip', 'nearest'."
    )


def _bandpass_design(fc: float, bandwidth: float, sample_rate: float, *,
                     who: str):
    """4th-order Butterworth bandpass, as second-order sections, for
    ``fc +/- bandwidth/2``. ``who`` names the public function in the
    refusal message.

    ``scipy.signal.butter`` requires only ``0 < Wn < 1``, so that is the sole
    constraint applied. A band whose edges fall outside the sample rate is
    refused rather than moved: substituting a different band silently returns
    noise centred somewhere the caller did not ask for, while
    ``_noise_equivalent_bandwidth`` scales the level from the *same* substituted
    design — so the result is internally consistent and nothing downstream
    notices.
    """
    from scipy.signal import butter
    nyquist = sample_rate / 2.0
    flow = fc - bandwidth / 2.0
    fhigh = fc + bandwidth / 2.0
    if not (0.0 < flow < fhigh < nyquist):
        raise ConfigurationError(
            f"{who}: band {flow:g}-{fhigh:g} Hz (fc={fc:g}, bandwidth={bandwidth:g}) "
            f"is not realisable at sample_rate={sample_rate:g} Hz; it must sit "
            f"strictly inside 0-{nyquist:g} Hz.",
            remediation="Raise sample_rate, or move fc / narrow bandwidth so "
                        "the whole band fits below Nyquist.",
        )
    # Second-order sections, not transfer-function coefficients: a narrow band
    # at a high sample rate sits at a normalised frequency of order 1e-3, where
    # the (b, a) form loses so much precision that the response collapses. The
    # sections keep that band stable where it was asked; a normalised-frequency
    # clamp would avoid the unstable region only by silently moving the band.
    return butter(4, [flow / nyquist, fhigh / nyquist], btype='band',
                  output='sos')


def _noise_equivalent_bandwidth(sos, sample_rate: float, fc: float,
                                bandwidth: float, n_freq: int = 8192):
    """One-sided noise-equivalent bandwidth (Hz) of ``sosfiltfilt(sos, ...)``.

    ``sosfiltfilt`` applies the cascade twice, so the power response is ``|H|**4``
    and the equivalent rectangular bandwidth is ``∫|H|**4 df / max|H|**4``. This
    is what a unit-RMS band-limited realisation actually spreads its power over
    — narrower than the nominal -3 dB ``bandwidth``.

    The integration grid is centred on ``fc ± bandwidth/2`` rather than spread
    over the whole ``[0, Nyquist]``: a uniform grid of ``n_freq`` points over
    the full band gives a spacing of ``sample_rate / (2 n_freq)`` (5.9 Hz at
    96 kHz), so a narrow band is sampled by a handful of points and the
    quadrature error is unbounded — once the passband falls between two grid
    points the integral collapses to a single grid step. Measured at
    ``sample_rate=96 kHz``: +5.14 dB at ``bandwidth=2`` Hz, +1.16 dB at 5 Hz,
    -1.45 dB at 10 Hz, and (because the error is set by where the band happens
    to land between grid points) +3.65 dB at 5 Hz for ``fc=12002.9`` Hz where
    the same band at ``fc=12000`` Hz reads +1.16 dB. Ten bandwidths out the
    double-pass 4th-order Butterworth is below 1e-18 of its peak, so nothing
    outside the focused window contributes; a band wide enough for the
    whole-band grid gets the same value from both grids to < 1e-13
    relative.
    """
    from scipy.signal import sosfreqz
    nyquist = float(sample_rate) / 2.0
    # Ten bandwidths of skirt on each side, clipped to the real axis: for a
    # wide band this is the full [0, Nyquist].
    worN = np.linspace(max(0.0, fc - bandwidth / 2.0 - 10.0 * bandwidth),
                       min(nyquist, fc + bandwidth / 2.0 + 10.0 * bandwidth),
                       int(n_freq))
    f, h = sosfreqz(sos, worN=worN, fs=float(sample_rate))
    p = np.abs(h) ** 4
    return float(np.trapezoid(p, f) / p.max())


def make_bandlimited_noise(
    fc: float,
    bandwidth: float,
    duration: float,
    *,
    sample_rate: float,
    psd_level_dB: Optional[float] = None,
    ref: float = REFERENCE_PRESSURE_WATER,
    n_channels: int = 1,
    rng=None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate band-limited Gaussian noise, unit-RMS or at an absolute level.

    Parameters
    ----------
    fc : float
        Center frequency in Hz
    bandwidth : float
        Bandwidth in Hz
    duration : float
        Duration in seconds
    sample_rate : float
        Sample rate in Hz
    psd_level_dB : float, optional
        In-band one-sided power spectral density, in dB re ``ref**2``/Hz
        (dB re 1 µPa²/Hz at the default ``ref``). ``None`` returns unit-RMS
        noise instead.
    ref : float, optional
        Reference pressure (Pa) that ``psd_level_dB`` is stated against;
        1 µPa by default, the underwater convention.
    n_channels : int, optional
        Number of independent realisations. ``1`` returns a 1-D record;
        more returns ``(n_samples, n_channels)`` — the layout
        :func:`uacpy.io.read_wav` returns — with zero expected
        cross-correlation between columns, which is what array-gain and
        beamforming checks need.
    rng : numpy.random.Generator, optional
        Random generator for the white-noise draw. Pass a seeded generator for
        a reproducible realisation.

    Returns
    -------
    time : ndarray
        Sample times (s), ``np.arange(N)/sample_rate``.
    noise : ndarray
        ``round(duration*sample_rate)`` samples (the same count
        ``lfm_chirp``, ``hfm_chirp`` and ``tone_burst`` return for the same
        duration): unit RMS per channel when ``psd_level_dB`` is ``None``,
        otherwise pressure in **Pa** whose in-band density is
        ``psd_level_dB``.

    Notes
    -----
    White Gaussian noise is passed through a zero-phase (forward-backward,
    ``sosfiltfilt``) 4th-order Butterworth bandpass whose single-pass -3 dB
    edges are ``fc ± bandwidth/2`` (the filter type and order are uacpy
    guidance), then scaled to unit RMS. The double pass
    squares the power response, so ``fc ± bandwidth/2`` are the -6 dB points
    of the result and its noise-equivalent bandwidth is about 0.90 ×
    ``bandwidth`` (0.898 at ``fc=10`` kHz, ``bandwidth=2`` kHz,
    ``sample_rate=48`` kHz).

    With ``psd_level_dB`` the unit-RMS record is scaled by
    ``ref * sqrt(NEB * 10**(psd_level_dB/10))``, with NEB that
    noise-equivalent bandwidth rather than the nominal ``bandwidth`` — a
    level computed from ``bandwidth`` would sit about 0.5 dB off. Measured:
    ``psd_level_dB=60`` at ``fc=10`` kHz, ``bandwidth=4`` kHz, 48 kHz, 4 s
    reads 59.995 dB re 1 µPa²/Hz on a Welch estimate over the middle of the
    band.

    Placing a received signal at a source level is a separate multiply,
    not a job of this function: a record ``x`` computed for a 0 dB source
    (pressure re 1 m) becomes pressure in Pa at source level ``SL`` (dB re
    1 µPa² m²) as ``x * REFERENCE_PRESSURE_WATER * 10**(SL/20)``, and the
    noise adds to that. For noise set RELATIVE to a signal's own power, use
    :func:`uacpy.comms.awgn`; for an arbitrary spectrum at an absolute
    level, :func:`synthesize_noise_from_psd`.

    Examples
    --------
    >>> t, noise = make_bandlimited_noise(10000.0, 5000.0, 1.0, sample_rate=48000.0)
    >>> print(f"Generated {len(noise)} samples")
    Generated 48000 samples

    Received chirp plus noise at 60 dB re 1 µPa²/Hz, both in Pa:

    >>> rng = np.random.default_rng(0)
    >>> _, rx = lfm_chirp(8000.0, 12000.0, 1.0, sample_rate=48000.0)
    >>> _, n = make_bandlimited_noise(10000.0, 4000.0, 1.0, sample_rate=48000.0,
    ...                               psd_level_dB=60.0, rng=rng)
    >>> noisy = rx * 1e-6 * 10 ** (150.0 / 20) + n
    """
    sample_rate = require_positive_finite_scalar(
        sample_rate, "make_bandlimited_noise", "sample_rate", " Hz")
    duration = require_positive_finite_scalar(
        duration, "make_bandlimited_noise", "duration", " s")
    n_samples = int(round(duration * sample_rate))
    channels = int(n_channels)
    if channels != n_channels or channels < 1:
        raise ConfigurationError(
            f"make_bandlimited_noise: n_channels must be a positive integer; "
            f"got {n_channels!r}.")
    if psd_level_dB is None:
        scale = 1.0
    else:
        if not np.isfinite(psd_level_dB):
            raise ConfigurationError(
                f"make_bandlimited_noise: psd_level_dB must be finite; got "
                f"{psd_level_dB!r}.")
        ref = require_positive_finite_scalar(
            ref, "make_bandlimited_noise", "ref", " Pa")
        neb = _noise_equivalent_bandwidth(
            _bandpass_design(fc, bandwidth, sample_rate,
                             who="make_bandlimited_noise"),
            sample_rate, fc, bandwidth)
        scale = ref * np.sqrt(neb * 10.0 ** (psd_level_dB / 10.0))
    rng = require_generator(rng, "make_bandlimited_noise")
    # One independent unit-RMS draw per channel, in column order, so a
    # seeded multichannel record is reproducible column by column.
    draws = [_bandlimited_noise_samples(
        fc, bandwidth, n_samples, sample_rate, rng=rng,
        who="make_bandlimited_noise") for _ in range(channels)]
    time = draws[0][0]
    if channels == 1:
        return time, draws[0][1] * scale
    return time, np.column_stack([d[1] for d in draws]) * scale


def _bandlimited_noise_samples(fc, bandwidth, n_samples, sample_rate, *,
                               rng=None, who):
    """``(time, noise)`` of exactly ``n_samples`` band-limited unit-RMS samples.

    The sample count is the argument rather than a duration because
    ``int(duration*sample_rate)`` is one short of ``round(duration*sample_rate)``
    for 4-7 % of record lengths at every rate that is not a power of two
    (``int((n/fs)*fs) == n - 1``), and a caller adding this noise to a record
    of its own then hits a raw numpy broadcast error.
    """
    from scipy.signal import sosfiltfilt
    sos = _bandpass_design(fc, bandwidth, sample_rate, who=who)
    # sosfiltfilt pads by 3*(2*n_sections+1) - 1 and refuses a shorter signal
    # with a bare ValueError naming only `padlen`.
    padlen = 3 * (2 * len(sos) + 1) - 1
    if n_samples <= padlen:
        raise ConfigurationError(
            f"{who}: {n_samples} sample(s) is too short for the "
            f"zero-phase bandpass, which pads by {padlen} samples on each "
            f"end; it needs more than {padlen}. Lengthen the record or "
            f"raise the sample rate.")
    time = np.arange(n_samples) / sample_rate
    rng = require_generator(rng, who)
    noise = rng.standard_normal(n_samples)
    filtered_noise = sosfiltfilt(sos, noise)

    # Normalise to unit RMS so callers can scale by the target RMS
    # directly (make_bandlimited_noise uses RMS = √(NEB · 10^(PSD_dB/10)) for
    # a target one-sided PSD level). Filtfilt's double-pass + Butterworth rolloff make the
    # post-filter variance filter-shape-dependent; unit-RMS removes that.
    rms = float(np.std(filtered_noise))
    if rms > 0:
        filtered_noise = filtered_noise / rms

    return time, filtered_noise
