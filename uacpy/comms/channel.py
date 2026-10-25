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
    real_array_or_none, real_scalar_or_none, require_generator,
    require_positive_finite_scalar, whole_number_or_none)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._plotting import plotter
from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning, ValidityWarning,
)


class ChannelTaps(ResultTuple, namedtuple(
        'ChannelTaps',
        'taps delays symbol_rate fc sps first_arrival')):
    """Discrete-time baseband channel, as :meth:`Arrivals.channel_taps` and
    :func:`pulse_shaped_taps` return it.

    ``taps[k]`` multiplies the baseband sample ``k`` samples after the one
    the first arrival delivers; ``delays[k]`` is that tap's time relative
    to the first arrival's centre (negative for the leading skirt of a
    pulse), ``symbol_rate`` and ``fc`` are the rate and carrier frequency
    the taps were built for (``fc`` is ``None`` for taps built from
    amplitudes already at baseband, which no carrier rotated), ``sps``
    the samples per symbol they are spaced at, and ``first_arrival`` the
    absolute travel time the delays were re-referenced from.
    ``comms.apply_channel`` and ``comms.simulate_link`` take the whole tuple
    or its ``.taps``.

    The taps come before their ``delays`` here, where the package's
    ``(axis, values)`` pairs put the axis first (``(t, y)`` from
    :func:`~uacpy.acoustic_signal.simulate_arrival_reception`,
    ``(frequencies, response)`` from
    :func:`~uacpy.acoustic_signal.channel_response`): read this
    record's fields by name (``ch.taps``, ``ch.delays``) rather than by
    position.

    On the export protocol: ``to_dict`` / ``from_dict``, and
    ``to_xarray`` / ``to_netcdf`` with the taps on the ``delays`` axis.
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
        """Draw these taps through :func:`uacpy.plot.plot_channel`.

        The plotter takes this whole carrier, so it reads the delay axis,
        which is :attr:`delays` and not ``arange(n)/fs`` — the grid starts
        on the transmit pulse's leading skirt, ahead of the first arrival.
        ``kwargs`` reach the plotter. Returns ``(fig, ax)``.

        The frequency response is its own result,
        ``uacpy.acoustic_signal.channel_response(taps)`` (at the taps' rate,
        ``symbol_rate * sps`` Hz), whose ``.plot()`` draws ``|H(f)|``.
        """
        return plotter('plot_channel')(self, **kwargs)


# Retained DFT bins below which a band-limited tap process has too few degrees
# of freedom for its envelope to be Rayleigh (uacpy guidance; no source states
# a count).
_MIN_DOPPLER_BINS = 8


def awgn(signal, snr_dB, *, reference_power=None, rng=None):
    """Add complex (or real) AWGN for a target SNR (dB) over the sampled band.

    The SNR is referred to the mean power of ``signal`` unless
    ``reference_power`` names another. A zero-power signal with no
    ``reference_power`` is returned unchanged with a ValidityWarning: the
    SNR target scales the noise power off the signal power, so zero signal
    power means zero noise power at any ``snr_dB``.

    Parameters
    ----------
    signal : array_like
        Clean signal, real or complex. A complex signal is given ``n0/2`` in
        each quadrature, so ``snr_dB`` means the same thing for a
        complex-baseband and a real-passband input.
    snr_dB : float
        Target signal-to-noise ratio in dB: the mean power of ``signal``
        over the total noise power, which is white over the whole sampled
        band — ``[-fs/2, fs/2]`` for a complex signal, ``[0, fs/2]`` for a
        real one. For an oversampled signal occupying a bandwidth ``B``,
        the SNR inside ``B`` is higher by ``10*log10(fs/B)`` (complex, ``B``
        two-sided) or ``10*log10(fs/(2*B))`` (real): a complex RRC baseband
        at ``sps=8``, ``rolloff=0.25`` (``B = 1.25`` x symbol rate) reads
        8.06 dB above ``snr_dB`` in-band (measured 8.07 dB). At one sample
        per symbol, as :func:`simulate_link` runs, the sampled band is the
        symbol-rate band and the two coincide. ``+inf`` adds no noise; NaN
        and ``-inf`` are refused (every output sample would be NaN or
        infinite).
    reference_power : float, optional
        The signal power the SNR is referred to, in the unit of
        ``signal``² (Pa² for a pressure record): the noise power is
        ``reference_power / 10**(snr_dB/10)``. Unset, the mean power of
        ``signal``. Set it when the array holds more than the signal the
        SNR describes — a beacon inside a longer record, or with its echoes
        added — to the power of that signal alone, e.g.
        ``np.mean(np.abs(clean)**2)``.
    rng : numpy.random.Generator, optional
        Random generator for the noise realisation. Pass a seeded generator
        for a reproducible result.

    Returns
    -------
    ndarray
        ``signal`` plus the noise realisation, same shape and dtype class.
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
    """The :func:`awgn` ``snr_dB`` that realises an information-bit ``Eb/N0``.

    ``awgn`` spreads its noise over the whole sampled band, ``[-fs/2, fs/2]``
    for a complex signal and ``[0, fs/2]`` for a real one, so the SNR it
    takes depends on how many samples each symbol spans::

        SNR = Eb/N0 * bits_per_symbol * code_rate * symbol_rate / B

    with ``B = sample_rate`` (complex) or ``sample_rate / 2`` (real). At one
    complex sample per symbol this is ``Es/N0 = k R Eb/N0``, the conversion
    :func:`simulate_link` makes.

    Parameters
    ----------
    ebn0_dB : float or array_like
        Energy per information bit over the one-sided noise density, in dB.
    bits_per_symbol : float
        Channel bits per symbol (``Modulator.bits_per_symbol``; 1 for binary
        FSK).
    symbol_rate : float
        Symbols per second (Bd).
    sample_rate : float
        Sample rate of the signal ``awgn`` is applied to, in Hz.
    code_rate : float, optional
        Information bits per channel bit, in ``(0, 1]`` (``ConvCode.rate``).
        Defaults to ``1.0``, uncoded.
    real : bool, optional
        ``True`` for a real (passband) signal, ``False`` for complex
        baseband. Defaults to ``False``.

    Returns
    -------
    float or ndarray
        ``snr_dB`` to pass to :func:`awgn`.
    """
    g = _snr_per_ebn0("ebn0_to_snr_dB", bits_per_symbol, symbol_rate,
                      sample_rate, code_rate, real)
    out = np.asarray(ebn0_dB, dtype=float) + 10.0 * np.log10(g)
    return float(out) if out.ndim == 0 else out


def snr_to_ebn0_dB(snr_dB, *, bits_per_symbol, symbol_rate, sample_rate,
                   code_rate=1.0, real=False):
    """Inverse of :func:`ebn0_to_snr_dB`: the information-bit ``Eb/N0`` in dB
    that an :func:`awgn` ``snr_dB`` over the sampled band amounts to. The
    arguments are :func:`ebn0_to_snr_dB`'s.

    Parameters
    ----------
    snr_dB : float or array_like
        The :func:`awgn` SNR over the sampled band, in dB.
    bits_per_symbol : float
        Channel bits per symbol.
    symbol_rate : float
        Symbols per second (Bd).
    sample_rate : float
        Sample rate of the signal (Hz).
    code_rate : float, optional
        Information bits per channel bit, in ``(0, 1]``. Default 1.0.
    real : bool, optional
        ``True`` for a real (passband) signal. Default False.
    """
    g = _snr_per_ebn0("snr_to_ebn0_dB", bits_per_symbol, symbol_rate,
                      sample_rate, code_rate, real)
    out = np.asarray(snr_dB, dtype=float) - 10.0 * np.log10(g)
    return float(out) if out.ndim == 0 else out


def pulse_shaped_taps(amplitudes, delays, symbol_rate, *, pulse='rc',
                      rolloff=0.25, sps=1, span=8):
    """Symbol-rate tap vector from sparse arrivals ``(amplitudes, delays)``,
    through a pulse shape.

    Where :func:`multipath_channel` lays each arrival on the nearest
    sample of a tap-delay line, this lays each one down as the pulse the
    modem actually transmits::

        h[k] = sum_i g_i * p(k*T - tau_i)

    with ``p`` a raised-cosine or root-raised-cosine. It is the right
    placement when the taps will be used as a **symbol-rate** channel for
    an equalizer, because what such an equalizer sees is the combined
    response of the transmit filter, the channel and the receive filter —
    not the channel alone. ``impulse_response``'s windowed-sinc
    fractional-delay kernel is a different, and for this purpose wrong,
    placement: it interpolates a bandlimited sample, it does not apply a
    modulation pulse.

    Parameters
    ----------
    amplitudes : array_like
        Complex path amplitudes, carrying per-path phase.
    delays : array_like
        Path delays (s), finite and non-negative, measured from the origin
        the tap grid is built around. They are used as given: subtract the
        first arrival yourself if the taps should start there. A negative
        delay is refused, since the grid opens only ``span/2`` symbols
        before 0 and would cut that path's pulse; so is an empty list.
    symbol_rate : float
        Symbol rate (Bd). ``T = 1/symbol_rate``.
    pulse : {'rc', 'rrc'}
        Raised cosine (normalised to unit peak, so it samples at Nyquist
        instants) or root raised cosine (normalised to unit energy over
        its own span, matching what a matched filter pair expects).
    rolloff : float
        Excess bandwidth of the pulse, in ``[0, 1]``.
    sps : int
        Samples per symbol of the returned grid. ``1`` is symbol-rate.
    span : int
        Pulse length in symbols. The grid is offset by ``span/2`` symbols
        so the pulse's own centre lands on its arrival.

    Returns
    -------
    ChannelTaps
        The taps (``.taps``) on their delay axis (``.delays``, starting at
        ``-span/(2*symbol_rate)`` by construction), with the ``symbol_rate``
        and ``sps`` they are spaced at, ``fc=None`` (the amplitudes are
        already baseband) and ``first_arrival=0.0`` (the delays are used
        as given) — the type :meth:`Arrivals.channel_taps` returns, which
        :func:`simulate_link` and :func:`uacpy.plot.plot_channel` read.
    """
    return _pulse_shaped_taps(
        amplitudes,
        delays,
        symbol_rate,
        pulse=pulse,
        rolloff=rolloff,
        sps=sps,
        span=span)


def _whole_count(value, who: str, name: str, unit: str) -> int:
    """``value`` as an ``int`` when it is a whole number >= 1 (an integer,
    or a float with no fraction), else a ``ConfigurationError`` naming
    ``who`` and ``name`` — ``int()`` would truncate 2.5 to 2 in silence."""
    number = whole_number_or_none(value)
    if number is None or number < 1:
        raise ConfigurationError(
            f"{who}: {name} must be a whole number of {unit}, at least 1; "
            f"got {value!r}.")
    return number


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
    span = _whole_count(span, who, 'span', 'symbol(s)')
    sps = _whole_count(sps, who, 'sps', 'sample(s) per symbol')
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

    Adapter over :func:`uacpy.acoustic_signal.impulse_response` — same
    arguments, returning only the complex tap vector that :func:`apply_channel`
    and the equalizers consume. ``amplitudes`` may be complex (carry per-path
    phase). A tap-delay line is an integer-tap FIR, hence ``fractional=False``
    by default.

    For a channel that comes from a propagation model rather than from
    hand-typed numbers, :meth:`uacpy.core.results.Arrivals.channel_taps`
    does the carrier rotation and the pulse for you: it returns the
    baseband taps of a Bellhop ``ARRIVALS`` result at a symbol rate, and
    with ``pulse='nearest'`` it is this function, tap for tap, called on
    the rotated gains ``a_i exp(i phi_i) exp(-2 pi i f_c tau_i)`` and the
    delays re-referenced to the earliest one. ``a_i exp(i phi_i)`` is the
    received complex amplitude at the carrier ``fc`` (absorption scaled to
    it) — ``received_amplitudes`` when ``fc`` is the traced frequency.

    Parameters
    ----------
    amplitudes : array_like
        Path amplitudes, complex to carry a phase.
    delays : array_like
        Path delays (s).
    sample_rate : float
        Sample rate of the tap vector (Hz).
    fractional : bool, optional
        Place a delay between samples with a fractional-delay kernel instead
        of the nearest tap. Default False.
    """
    _, h = impulse_response(amplitudes, delays, sample_rate=sample_rate, fractional=fractional)
    return h.astype(complex)


def apply_channel(signal, h):
    """Convolve a signal with a static channel ``h`` (returns full convolution).

    ``h`` is a tap vector or a
    :class:`ChannelTaps`, whose ``.taps`` are
    used: tap 0 is its ``delays[0]``, on the pulse's leading skirt, so the
    first arrival reaches the output ``-delays[0]*symbol_rate*sps``
    samples in.

    The convolution is :func:`uacpy.acoustic_signal.apply_impulse_response`'s:
    FFT overlap-add, the direct sum below 19 taps, so a long recording
    through a long channel costs ``O(N log M)`` rather than ``N·M``. For a
    signal too long to hold, pass it in blocks to
    :func:`uacpy.acoustic_signal.apply_impulse_response_blocks`.

    Parameters
    ----------
    signal : array_like
        The transmitted samples.
    h : array_like or ChannelTaps
        The channel taps, at least one.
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
    """Time-varying complex tap gains ``H`` of shape ``(n_taps, n_samples)``.

    Each tap is a band-limited complex-Gaussian process (max Doppler
    ``doppler_shift_max``, its Doppler spectrum flat over ``±doppler_shift_max``: uacpy
    guidance) — Rayleigh fading; ``rician_k > 0`` adds a
    line-of-sight
    component with the given Rice K-factor (linear). Unit average power over
    the ensemble, not per realisation. ``doppler_shift_max = 0`` is the static limit:
    only the DC bin survives, so each tap is a single complex-Gaussian draw
    held constant over the block; a negative ``doppler_shift_max`` raises
    :class:`~uacpy.core.exceptions.ConfigurationError`.

    The Doppler band is resolved to ``sample_rate/n_samples``, so it spans
    ``2·doppler_shift_max·n_samples/sample_rate`` DFT bins. That bin count is the
    process's degrees of freedom: below 8 (uacpy guidance) the block is too
    short to realise the requested spread and the envelope is not Rayleigh,
    which warns.

    Parameters
    ----------
    n_taps : int
        Number of channel taps, one row of ``H`` each.
    n_samples : int
        Block length in samples, one column of ``H`` each. It also sets the
        Doppler resolution, ``sample_rate/n_samples``.
    doppler_shift_max : float
        Maximum Doppler shift in Hz — the half-width of the flat Doppler
        band. ``0`` is the static limit; negative raises
        :class:`~uacpy.core.exceptions.ConfigurationError`.
    sample_rate : float
        Sample rate in Hz.
    rician_k : float, optional
        Rice K-factor, linear (not dB), as the ratio of line-of-sight power
        to diffuse power. Defaults to ``0.0``, which is pure Rayleigh.
    rng : numpy.random.Generator, optional
        Random generator for the tap draw. Pass a seeded generator for a
        reproducible result.

    Returns
    -------
    ndarray
        Complex tap gains of shape ``(n_taps, n_samples)``.
    """
    rng = require_generator(rng, "fading_taps")
    fs = require_positive_finite_scalar(sample_rate, "fading_taps",
                                        "sample_rate", " Hz")
    n_taps = _whole_count(n_taps, "fading_taps", 'n_taps', 'tap(s)')
    n = real_scalar_or_none(n_samples)
    if n is None or not np.isfinite(n) or n != int(n) or n < 1:
        raise ConfigurationError(
            f"fading_taps: n_samples must be a whole number of samples, at "
            f"least 1 (it sets the Doppler resolution sample_rate/"
            f"n_samples); got {n_samples!r}.")
    n = int(n)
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

    Each tap's gain is sampled at the **input** time of the sample it delays
    (``taps[i, m]`` multiplies ``x[m]``), which is why ``taps`` only needs
    ``len(signal)`` columns. The textbook tap-delay line samples the gain at
    the output time instead (``taps[i, n]·x[n-d_i]``); the two differ only
    by a shift of ``d_i`` samples in each tap's gain history. For taps from
    :func:`fading_taps` — independent, stationary processes — a shifted
    history is a draw of the same process, so the two forms have the same
    statistics whatever the Doppler and delay spreads; for gains given as a
    deterministic history, the shift is the difference.

    ``taps`` is ``(n_taps, >=len(signal))``; ``delays_samples`` the integer tap
    delays. Returns ``y`` of length ``len(signal) + max(delay)``.

    Parameters
    ----------
    signal : array_like
        The transmitted samples.
    taps : ndarray
        ``(n_taps, >= len(signal))`` time-varying tap gains
        (:func:`fading_taps`).
    delays_samples : array_like of int
        Each tap's delay in samples, a whole number >= 0, one per tap (a
        fractional or missing delay is refused, not truncated).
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
