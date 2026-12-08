"""The channel a transmission crosses: additive noise at a given Eb/N0,
static and fading multipath, and the baseband tap set a propagation result
hands this package (:class:`ChannelTaps`, from
:meth:`uacpy.core.results.Arrivals.channel_taps`)."""

from __future__ import annotations

from collections import namedtuple
import warnings

import numpy as np

from uacpy.acoustic_signal._results import ResultTuple
from uacpy.acoustic_signal.channel import (
    apply_impulse_response, impulse_response,
)
from uacpy.comms.phy import rc_pulse, rrc_pulse
from uacpy.core._validate import (
    real_array_or_none, require_generator, require_positive_finite_scalar,
    require_whole_count, whole_number_or_none)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._plotting import plotter
from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning, ValidityWarning,
)


class ChannelTaps(ResultTuple, namedtuple(
        'ChannelTaps',
        'taps delays symbol_rate fc sps first_arrival')):
    """Discrete-time baseband channel, as :func:`pulse_shaped_taps` returns it.

    ``taps[k]`` multiplies the sample ``k`` after the first arrival's. On the
    export protocol, the taps on the ``delays`` axis.

    Parameters
    ----------
    taps : ndarray
        The tap gains, complex.
    delays : ndarray
        Each tap's time from the first arrival's centre, s; negative on the
        pulse's leading skirt.
    symbol_rate : float
        The symbol rate the taps were built for, Hz.
    fc : float or None
        Carrier frequency, Hz; None for amplitudes already at baseband.
    sps : int
        Samples per symbol the taps are spaced at.
    first_arrival : float
        Absolute travel time the delays are re-referenced from, s.

    See Also
    --------
    uacpy.Arrivals.channel_taps : Builds it from arrivals.
    apply_channel : Takes it, or its ``.taps``.
    uacpy.plot.plot_channel : Draws it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> ch = comms.pulse_shaped_taps([1.0], [0.0], 1000.0)
    >>> ch.taps.size, ch.fc, ch.first_arrival
    (9, None, 0.0)
    """

    __slots__ = ()

    def __new__(cls, taps, delays, symbol_rate, fc, sps,
                first_arrival):
        # The scalars as Python numbers, so a record read back from a
        # file (0-d arrays) is the record that was written.
        return super().__new__(
            cls, np.asarray(taps), np.asarray(delays, dtype=float),
            float(symbol_rate), None if fc is None else float(fc), int(sps),
            float(first_arrival))

    def _field_units(self):
        return {'taps': None, 'delays': 's', 'symbol_rate': 'Hz',
                'fc': 'Hz', 'sps': '', 'first_arrival': 's'}

    def _axes(self):
        # Each tap sits at its delay, so the delays are the one axis.
        return {name: (('delays',) if value.ndim == 1 else ())
                for name, value in self._arrays().items()}

    def plot(self, **kwargs):
        """Draw these taps on their delay axis with ``uacpy.plot.plot_channel``.

        Parameters
        ----------
        **kwargs
            Passed to the plotter.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            Its axes.
        """
        return plotter('plot_channel')(self, **kwargs)


# Retained DFT bins below which a band-limited tap process has too few degrees
# of freedom for its envelope to be Rayleigh (uacpy guidance; no source states
# a count).
_MIN_DOPPLER_BINS = 8


def awgn(signal, snr_dB, *, reference_power=None, rng=None):
    """Add white Gaussian noise for a target SNR over the whole sampled band.

    The SNR is referred to the mean power of ``signal`` unless
    ``reference_power`` names another.

    Parameters
    ----------
    signal : array_like
        Clean signal, real or complex; a complex one gets ``n0/2`` in each
        quadrature.
    snr_dB : float
        Signal power over the total noise power, dB, the noise white over
        ``[-fs/2, fs/2]`` (complex) or ``[0, fs/2]`` (real); ``inf`` adds none.
    reference_power : float, optional
        The power the SNR refers to, in ``signal`` units squared. Default is
        None: the mean power of ``signal``.
    rng : numpy.random.Generator, optional
        The noise draw; pass a seeded generator for a reproducible result.
        Default is None: an unseeded generator.

    Returns
    -------
    ndarray
        ``signal`` plus noise, same shape and dtype class.

    Raises
    ------
    ConfigurationError
        ``rng.not_a_generator``; ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``reference_power``); without a
        code: a NaN or ``-inf`` ``snr_dB``.

    Warns
    -----
    ValidityWarning
        A zero-power signal and no ``reference_power``: returned unchanged.

    See Also
    --------
    ebn0_to_snr_dB : The ``snr_dB`` that realises an Eb/N0.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> x = comms.awgn(np.ones(1000), 10.0, rng=np.random.default_rng(0))
    >>> x.shape, x.dtype
    ((1000,), dtype('float64'))
    """
    x = np.asarray(signal)
    rng = require_generator(rng, "awgn")
    if np.isnan(float(snr_dB)) or float(snr_dB) == -np.inf:
        raise ConfigurationError(
            f"awgn: snr_dB={snr_dB!r} would make every output sample NaN or "
            f"infinite; pass a number of dB (+inf for no noise).")
    if reference_power is None:
        p = np.mean(np.abs(x) ** 2)
        if p == 0:
            warnings.warn(
                "awgn: the signal has zero power, so the noise power that "
                "realises the requested SNR is zero and the signal is "
                "returned unchanged.",
                ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    else:
        p = require_positive_finite_scalar(reference_power, "awgn",
                                           "reference_power", "")
    n0 = p / (10.0 ** (float(snr_dB) / 10.0))
    if np.iscomplexobj(x):
        # n0 is the *total* noise power, split n0/2 into each quadrature so
        # E|noise|^2 = n0 and the requested SNR means the same thing for a
        # complex-baseband and a real-passband signal.
        noise = np.sqrt(n0 / 2) * (rng.standard_normal(x.shape)
                                   + 1j * rng.standard_normal(x.shape))
    else:
        noise = np.sqrt(n0) * rng.standard_normal(x.shape)
    return x + noise


def _snr_per_ebn0(who, bits_per_symbol, symbol_rate, sample_rate,
                  code_rate, real):
    """``SNR / (Eb/N0)`` as a linear ratio, with every argument validated."""
    for name, value in (("bits_per_symbol", bits_per_symbol),
                        ("symbol_rate", symbol_rate),
                        ("sample_rate", sample_rate)):
        require_positive_finite_scalar(value, who, name)
    r = float(code_rate)
    if not 0.0 < r <= 1.0:
        raise ConfigurationError(
            f"{who}: code_rate is information bits per channel bit, in "
            f"(0, 1]; got {code_rate!r}.")
    # Noise power over the sampled band is N0 * B: B = sample_rate for a
    # complex signal ([-fs/2, fs/2]) and sample_rate/2 for a real one
    # ([0, fs/2]), the band awgn spreads its noise over. Signal power is
    # Eb * bits_per_symbol * code_rate * symbol_rate.
    band = float(sample_rate) / 2.0 if real else float(sample_rate)
    return float(bits_per_symbol) * r * float(symbol_rate) / band


def ebn0_to_snr_dB(ebn0_dB, *, bits_per_symbol, symbol_rate, sample_rate,
                   code_rate=1.0, real=False):
    """The :func:`awgn` ``snr_dB`` that realises an information-bit Eb/N0.

    ``SNR = Eb/N0 * bits_per_symbol * code_rate * symbol_rate / B``, with
    ``B = sample_rate`` (complex) or ``sample_rate / 2`` (real).

    Parameters
    ----------
    ebn0_dB : float or array_like
        Energy per information bit over the one-sided noise density, dB.
    bits_per_symbol : float
        Channel bits per symbol (``Modulator.bits_per_symbol``; 1 for binary
        FSK).
    symbol_rate : float
        Symbols per second, Bd.
    sample_rate : float
        Sample rate of the signal :func:`awgn` is applied to, Hz.
    code_rate : float, optional
        Information bits per channel bit, in ``(0, 1]`` (``ConvCode.rate``).
        Default is 1.0, uncoded.
    real : bool, optional
        True for a real passband signal, False for complex baseband. Default
        is False.

    Returns
    -------
    float or ndarray
        ``snr_dB`` for :func:`awgn`.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``bits_per_symbol``, ``symbol_rate``, ``sample_rate``);
        without a code: a ``code_rate`` outside ``(0, 1]``.

    See Also
    --------
    snr_to_ebn0_dB : The inverse.
    awgn : Takes the result.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> snr = comms.ebn0_to_snr_dB(10.0, bits_per_symbol=2,
    ...                            symbol_rate=1000.0, sample_rate=8000.0)
    >>> round(float(snr), 2)
    3.98
    """
    g = _snr_per_ebn0("ebn0_to_snr_dB", bits_per_symbol, symbol_rate,
                      sample_rate, code_rate, real)
    out = np.asarray(ebn0_dB, dtype=float) + 10.0 * np.log10(g)
    return float(out) if out.ndim == 0 else out


def snr_to_ebn0_dB(snr_dB, *, bits_per_symbol, symbol_rate, sample_rate,
                   code_rate=1.0, real=False):
    """The information-bit Eb/N0 an :func:`awgn` ``snr_dB`` amounts to, dB.

    The inverse of :func:`ebn0_to_snr_dB`, with its arguments.

    Parameters
    ----------
    snr_dB : float or array_like
        The :func:`awgn` SNR over the sampled band, dB.
    bits_per_symbol : float
        Channel bits per symbol (``Modulator.bits_per_symbol``; 1 for binary
        FSK).
    symbol_rate : float
        Symbols per second, Bd.
    sample_rate : float
        Sample rate of the signal :func:`awgn` is applied to, Hz.
    code_rate : float, optional
        Information bits per channel bit, in ``(0, 1]`` (``ConvCode.rate``).
        Default is 1.0, uncoded.
    real : bool, optional
        True for a real passband signal, False for complex baseband. Default
        is False.

    Returns
    -------
    float or ndarray
        Eb/N0, dB.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``bits_per_symbol``, ``symbol_rate``, ``sample_rate``);
        without a code: a ``code_rate`` outside ``(0, 1]``.

    See Also
    --------
    ebn0_to_snr_dB : The forward conversion.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> ebn0 = comms.snr_to_ebn0_dB(4.0, bits_per_symbol=2,
    ...                             symbol_rate=1000.0, sample_rate=8000.0)
    >>> round(float(ebn0), 2)
    10.02
    """
    g = _snr_per_ebn0("snr_to_ebn0_dB", bits_per_symbol, symbol_rate,
                      sample_rate, code_rate, real)
    out = np.asarray(snr_dB, dtype=float) - 10.0 * np.log10(g)
    return float(out) if out.ndim == 0 else out


def pulse_shaped_taps(amplitudes, delays, symbol_rate, *, pulse='rc',
                      rolloff=0.25, sps=1, span=8):
    """Symbol-rate taps from sparse arrivals, each laid down as the modem's pulse.

    ``h[k] = sum_i g_i p(k T - tau_i)``, ``p`` a raised cosine or root raised
    cosine and ``T = 1/symbol_rate``.

    Parameters
    ----------
    amplitudes : array_like
        Complex path amplitudes, carrying per-path phase.
    delays : array_like
        Path delays, s, finite, >= 0 and used as given.
    symbol_rate : float
        Symbol rate, Bd.
    pulse : {'rc', 'rrc'}, optional
        Raised cosine at unit peak, or root raised cosine at unit energy over
        its span. Default is ``'rc'``.
    rolloff : float, optional
        Excess bandwidth of the pulse, in ``[0, 1]``. Default is 0.25.
    sps : int, optional
        Samples per symbol of the grid; 1 is symbol-rate. Default is 1.
    span : int, optional
        Pulse length in symbols; the grid opens ``span/2`` symbols before 0.
        Default is 8.

    Returns
    -------
    ChannelTaps
        The taps on their delay axis, starting at ``-span/(2*symbol_rate)``,
        with ``fc=None`` and ``first_arrival=0.0``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``symbol_rate``); ``count.not_whole`` (``span``, ``sps``); without a
        code: amplitudes and delays of two lengths, no arrivals, a negative or
        non-finite delay, a ``pulse`` not ``'rc'`` or ``'rrc'``, a
        ``rolloff`` outside ``[0, 1]``.

    See Also
    --------
    multipath_channel : Nearest-sample taps.
    uacpy.Arrivals.channel_taps : The same taps from a Bellhop arrival list.
    simulate_link : Runs a link through them.

    Examples
    --------
    >>> from uacpy import comms
    >>> ch = comms.pulse_shaped_taps([1.0, 0.5j], [0.0, 0.0025], 1000.0)
    >>> ch.taps.size, float(ch.delays[0]), ch.sps
    (12, -0.004, 1)
    """
    return _pulse_shaped_taps(
        amplitudes,
        delays,
        symbol_rate,
        pulse=pulse,
        rolloff=rolloff,
        sps=sps,
        span=span)


def _pulse_shaped_taps(amplitudes, delays, symbol_rate, *, pulse='rc',
                      rolloff=0.25, sps=1, span=8,
                      who: str = "pulse_shaped_taps"):
    """:func:`pulse_shaped_taps` reporting its refusals as ``who``."""
    amplitudes = np.asarray(amplitudes)
    rel = np.asarray(delays, dtype=float).ravel()
    if amplitudes.size != rel.size:
        raise ConfigurationError(
            f"{who}: amplitudes and delays must have the same length; got "
            f"{amplitudes.size} and {rel.size}.")
    if pulse not in ('rc', 'rrc'):
        raise ConfigurationError(
            f"{who}: pulse must be 'rc' or 'rrc'; got {pulse!r}.")
    symbol_rate = require_positive_finite_scalar(
        symbol_rate, who, "symbol_rate", " Bd")
    span = require_whole_count(span, who, 'span', 'symbol(s)')
    sps = require_whole_count(sps, who, 'sps', 'sample(s) per symbol')
    if rel.size == 0:
        raise ConfigurationError(
            f"{who}: no arrivals; a channel no path reaches has no taps.")
    if not np.all(np.isfinite(rel)):
        raise ConfigurationError(
            f"{who}: delays must be finite; an arrival with a non-finite "
            f"delay has no place on the tap grid.")
    if np.any(rel < 0.0):
        # The grid opens span/2 symbols before 0, so an earlier path would
        # lose the leading part of its pulse, or all of it.
        raise ConfigurationError(
            f"{who}: delays reaches {rel.min():g} s, before 0; the tap "
            f"grid starts {span / (2.0 * symbol_rate):g} s (span/2 symbols) "
            f"before 0 and would cut that path's pulse. Pass delays from the "
            f"earliest arrival: delays - min(delays).")
    fs = symbol_rate * sps
    half = span * sps / 2.0
    # The 1e-9 keeps an arrival a rounding error past a sample instant
    # from adding an empty tap.
    n_taps = int(np.ceil(rel.max() * fs - 1e-9)) + span * sps + 1
    times = (np.arange(n_taps) - half) / fs
    if pulse == 'rc':
        shape, norm = rc_pulse, 1.0     # unit peak: Nyquist samples
    else:
        grid = (np.arange(span * sps + 1) - half) / sps
        shape = rrc_pulse
        norm = float(np.sqrt(np.sum(rrc_pulse(grid, rolloff) ** 2)))
    taps = np.zeros(n_taps, dtype=complex)
    for gain, tau in zip(amplitudes, rel):
        arg = (times - tau) * symbol_rate
        g = shape(arg, rolloff)
        # The pulse ends at +-span/2 inclusive, as rrc_filter's grid does;
        # the 1e-9 keeps rounding from dropping an end tap.
        g[np.abs(arg) > span / 2.0 + 1e-9] = 0.0
        taps += gain * g / norm
    return ChannelTaps(taps=taps, delays=times, symbol_rate=symbol_rate,
                       fc=None, sps=sps, first_arrival=0.0)


def multipath_channel(amplitudes, delays, *, sample_rate, fractional=False):
    """Static FIR tap vector from sparse arrivals ``(amplitudes, delays)``.

    :func:`uacpy.acoustic_signal.impulse_response` returning the complex taps
    alone, by default each delay rounded to the nearest sample.

    Parameters
    ----------
    amplitudes : array_like
        Path amplitudes, complex to carry a phase.
    delays : array_like
        Path delays, s, >= 0.
    sample_rate : float
        Sample rate of the taps, Hz.
    fractional : bool, optional
        Place a delay between samples with a fractional-delay kernel. Default
        is False.

    Returns
    -------
    ndarray of complex
        The taps, just past the latest arrival.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``); without a code: amplitudes and delays of
        two lengths, a negative or non-finite delay, a response above
        ``2**26`` taps.

    Warns
    -----
    NumericsWarning
        A fractional arrival whose kernel an end cuts.

    See Also
    --------
    pulse_shaped_taps : Taps through a modulation pulse.
    uacpy.Arrivals.channel_taps : Taps from a Bellhop arrival list.
    apply_channel : Plays a signal through the taps.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> h = comms.multipath_channel([1.0, 0.5j], [0.0, 0.003],
    ...                             sample_rate=1000.0)
    >>> np.abs(h).round(2).tolist()
    [1.0, 0.0, 0.0, 0.5]
    """
    _, h = impulse_response(amplitudes, delays, sample_rate=sample_rate, fractional=fractional)
    return h.astype(complex)


def apply_channel(signal, h):
    """Convolve a signal with a static channel ``h``; the full convolution.

    FFT overlap-add, by :func:`uacpy.acoustic_signal.apply_impulse_response`.

    Parameters
    ----------
    signal : array_like
        The transmitted samples, 1-D and finite.
    h : array_like or ChannelTaps
        The taps, at least one; of a :class:`ChannelTaps`, its ``.taps``.

    Returns
    -------
    ndarray
        ``len(signal) + len(h) - 1`` samples.

    Raises
    ------
    ConfigurationError
        Without a code: an empty ``h``, a ``signal`` not a non-empty 1-D
        array of finite numbers.

    See Also
    --------
    multipath_channel : Builds ``h``.
    apply_fading_channel : A time-varying channel.
    uacpy.acoustic_signal.apply_impulse_response_blocks : For a signal too long to hold.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.apply_channel([1.0, 2.0], [1.0, 0.5]).tolist()
    [1.0, 2.5, 1.0]
    """
    taps = _channel_array(h)
    if taps.size == 0:
        raise ConfigurationError(
            "apply_channel: empty channel h (0 taps); pass at least one tap "
            "— h=[1.0] is the identity channel.")
    samples = np.asarray(signal)
    if (samples.ndim != 1 or samples.size == 0
            or samples.dtype.kind not in 'biufc'
            or not np.all(np.isfinite(samples))):
        raise ConfigurationError(
            f"apply_channel: signal must be a non-empty 1-D array of finite "
            f"numbers; got shape {samples.shape}, dtype {samples.dtype}.")
    _, received = apply_impulse_response(taps, source_waveform=samples,
                                         sample_rate=1.0)
    return received


def fading_taps(n_taps, n_samples, doppler_shift_max, *, sample_rate, rician_k=0.0,
                rng=None):
    """Time-varying complex tap gains, Rayleigh or Rician, of shape ``(n_taps, n_samples)``.

    Each tap a band-limited complex-Gaussian process with a flat Doppler
    spectrum over ``±doppler_shift_max``, unit average power over the ensemble.

    Parameters
    ----------
    n_taps : int
        Number of taps, one row each.
    n_samples : int
        Block length in samples, one column each; the Doppler resolution is
        ``sample_rate/n_samples``.
    doppler_shift_max : float
        Maximum Doppler shift, Hz, >= 0; 0 holds each tap constant.
    sample_rate : float
        Sample rate, Hz.
    rician_k : float, optional
        Rice K-factor, line-of-sight over diffuse power, linear. Default is
        0.0, Rayleigh.
    rng : numpy.random.Generator, optional
        The tap draw; pass a seeded generator for a reproducible result.
        Default is None: an unseeded generator.

    Returns
    -------
    ndarray of complex
        The tap gains, ``(n_taps, n_samples)``.

    Raises
    ------
    ConfigurationError
        ``rng.not_a_generator``; ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``);
        ``count.not_whole`` (``n_taps``); without a code: an ``n_samples``
        not a whole number >= 1, a negative or non-finite
        ``doppler_shift_max``, a negative or non-finite ``rician_k``.

    Warns
    -----
    NumericsWarning
        The Doppler band spans fewer than 8 DFT bins.

    See Also
    --------
    apply_fading_channel : Applies the gains.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> H = comms.fading_taps(2, 4096, 2.0, sample_rate=1000.0,
    ...                       rng=np.random.default_rng(0))
    >>> H.shape
    (2, 4096)
    """
    rng = require_generator(rng, "fading_taps")
    fs = require_positive_finite_scalar(sample_rate, "fading_taps",
                                        "sample_rate", " Hz")
    n_taps = require_whole_count(n_taps, "fading_taps", 'n_taps', 'tap(s)')
    n = whole_number_or_none(n_samples)
    if n is None or n < 1:
        raise ConfigurationError(
            f"fading_taps: n_samples must be a whole number of samples, at "
            f"least 1 (it sets the Doppler resolution sample_rate/"
            f"n_samples); got {n_samples!r}.")
    # Written as the negation of the admissible condition so NaN is refused
    # too: `doppler_shift_max < 0` is False for NaN, and `|f| <= nan` is all-False,
    # which would make every tap NaN. `isfinite` is the other half —
    # `|f| <= inf` is all-True, which disables the Doppler low-pass entirely
    # and returns unfiltered white noise that looks like a plausible fading
    # process.
    if not (np.isfinite(doppler_shift_max) and doppler_shift_max >= 0):
        raise ConfigurationError(
            f"fading_taps: doppler_shift_max must be >= 0 Hz and finite; got "
            f"{doppler_shift_max!r} (0 is the static limit — a constant complex gain "
            f"per tap).")
    # Negated so NaN fails too: `rician_k > 0` below is False for NaN and for
    # a negative K, which would hand back pure Rayleigh in silence.
    if not (np.isfinite(rician_k) and rician_k >= 0):
        raise ConfigurationError(
            f"fading_taps: rician_k must be >= 0 and finite (a linear power "
            f"ratio; 0 is Rayleigh); got {rician_k!r}.")
    # White complex Gaussian per tap, low-pass filtered to the Doppler
    # bandwidth. doppler_shift_max = 0 keeps the DC bin alone, so each tap is one
    # complex-Gaussian draw held constant over the block.
    H = (rng.standard_normal((n_taps, n)) + 1j * rng.standard_normal((n_taps, n)))
    f = np.fft.fftfreq(n, d=1.0 / fs)
    mask = (np.abs(f) <= float(doppler_shift_max)).astype(float)
    n_bins = int(mask.sum())
    H = np.fft.ifft(np.fft.fft(H, axis=1) * mask[None, :], axis=1)
    if doppler_shift_max > 0 and n_bins < _MIN_DOPPLER_BINS:
        warnings.warn(
            f"fading_taps: doppler_shift_max={float(doppler_shift_max):g} spans {n_bins} DFT "
            f"bin(s) at sample_rate/n_samples={fs / n:g} Hz resolution, so the "
            f"tap process is drawn from fewer than {_MIN_DOPPLER_BINS} degrees "
            f"of freedom and its envelope statistics are not Rayleigh. Lengthen "
            f"n_samples to at least {int(np.ceil(_MIN_DOPPLER_BINS * fs / (2.0 * float(doppler_shift_max))))} "
            f"samples, or raise doppler_shift_max.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    # Normalise by the filter's analytic gain, not per realisation: dividing each
    # tap by its own RMS pins |H| to a constant when few bins survive, which is a
    # unit-modulus phase, not a fading process.
    H /= np.sqrt(2.0 * n_bins / n)
    if rician_k > 0:
        k = float(rician_k)
        H = np.sqrt(k / (k + 1)) + np.sqrt(1 / (k + 1)) * H
    return H


def apply_fading_channel(signal, taps, delays_samples):
    """Apply a time-varying channel: ``y[n] = sum_i taps[i, n-d_i] * x[n-d_i]``.

    Each gain is read at the input time of the sample it delays, so
    ``taps[i, m]`` multiplies ``x[m]``.

    Parameters
    ----------
    signal : array_like
        The transmitted samples.
    taps : ndarray
        ``(n_taps, >= len(signal))`` tap gains, as :func:`fading_taps` makes.
    delays_samples : array_like of int
        Each tap's delay, a whole number of samples >= 0, one per tap.

    Returns
    -------
    ndarray of complex
        ``len(signal) + max(delays_samples)`` samples.

    Raises
    ------
    ConfigurationError
        Without a code: delays not whole numbers or one per row of
        ``taps``, a negative delay, ``taps`` shorter than ``signal``.

    See Also
    --------
    fading_taps : The gains.
    apply_channel : A static channel.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> y = comms.apply_fading_channel(np.ones(3), np.ones((2, 3)), [0, 2])
    >>> y.real.tolist()
    [1.0, 1.0, 2.0, 1.0, 1.0]
    """
    x = np.asarray(signal, dtype=complex)
    n = x.size
    given = real_array_or_none(delays_samples)
    if (given is None or given.ndim != 1 or given.size == 0
            or not np.all(np.isfinite(given))
            or np.any(given != np.round(given))):
        raise ConfigurationError(
            f"apply_fading_channel: delays_samples must be a 1-D list of "
            f"whole numbers of samples, one per tap; got {delays_samples!r}.",
            remediation="Round each delay to the sample you mean (a "
                        "fractional delay is a different channel: "
                        "acoustic_signal.impulse_response places one).")
    d = given.astype(int)
    taps = np.asarray(taps, dtype=complex)
    if taps.shape[0] != d.size:
        raise ConfigurationError(
            f"apply_fading_channel: taps rows must match delays — taps has "
            f"{taps.shape[0]} rows for {d.size} delays. fading_taps("
            f"n_taps={d.size}, ...) sizes them to match.")
    if taps.shape[1] < n:
        raise ConfigurationError(
            f"apply_fading_channel: taps shorter than signal — taps carries "
            f"{taps.shape[1]} columns for a {n}-sample signal. Call "
            f"fading_taps(..., n_samples={n}) to cover it.")
    if d.size and d.min() < 0:
        # y[di:di+n] indexes from the END for a negative di, so a negative
        # delay either raises a bare broadcast ValueError or — when
        # di < -n <= -len(y) — quietly places the echo near the tail of y
        # (delays [10, -8] on a 6-sample input put it at samples 8-13).
        raise ConfigurationError(
            f"apply_fading_channel: delays_samples must be >= 0; got "
            f"{d.min()}. A tap cannot arrive before the signal.")
    y = np.zeros(n + int(d.max()), dtype=complex)
    for i, di in enumerate(d):
        y[di:di + n] += taps[i, :n] * x
    return y


def _channel_array(h):
    """The tap vector of a channel given as taps or as a
    :class:`ChannelTaps`.

    A ``ChannelTaps`` is its ``.taps``: tap 0 sits at ``delays[0]``, on the
    transmit pulse's leading skirt, so every channel consumer here treats the
    taps as the causal channel from that tap on, exactly as it treats the
    bare ``.taps``. Only :func:`uacpy.comms.simulate_link`, which reads the
    received symbols at fixed positions, reads ``delays`` too, to start at
    the zero-delay tap.
    """
    return np.asarray(h.taps if isinstance(h, ChannelTaps) else h)
