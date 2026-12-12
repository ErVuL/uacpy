"""The objects that drive a whole chain: the single-carrier
:class:`Transmitter` / :class:`CommsReceiver` pair and the OFDM
:class:`OFDMTransmitter` / :class:`OFDMReceiver` pair, with the receiver's
diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import warnings

import numpy as np

from uacpy.comms.coding import ConvCode, _encoded, _require_code
from uacpy.comms.constellations import Modulator, slicer
from uacpy.comms.equalize import DFE, _require_equalizer, complex_gain
from uacpy.comms.ofdm import (
    _SCHMIDL_COX_THRESHOLD, _schmidl_cox_backoff, equalize_subcarriers,
    estimate_channel, ofdm_demodulate, ofdm_symbol, remove_cfo,
    schmidl_cox_metric, schmidl_cox_preamble, schmidl_cox_sync,
)
from uacpy.comms.phy import (
    downconvert, pulse_shape, rrc_matched_filter, upconvert,
)
from uacpy.comms.sync import (
    PREAMBLE_THRESHOLD, _doppler_scan_stretch, _preamble_sample_start,
    _symbol_sync, compensate_doppler, detect_preamble,
    estimate_doppler_scale, symbol_sync,
)
from uacpy.core._export import ExportRecord
from uacpy.core._validate import require_whole_count
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._repr import SettingsRepr
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
)


def _require_passband_fits(sample_rate, fc, sps, rolloff, where):
    """Raise unless the RRC band sits clear of DC and of Nyquist at ``fc``.

    The occupied bandwidth is ``Rs·(1+rolloff)`` for symbol rate
    ``Rs = sample_rate/sps``. Synchronous demodulation needs the whole band
    above DC and its image at ``-2·fc`` clear of it, so ``fc`` has to keep
    half a bandwidth from both edges; ``fc < sample_rate/2`` alone lets a
    sideband fold back onto the signal.
    """
    fs = float(sample_rate)
    bw = fs * (1.0 + float(rolloff)) / float(sps)
    lo, hi = bw / 2.0, fs / 2.0 - bw / 2.0
    if lo >= hi:
        raise ConfigurationError(
            f"{where}: the RRC band (Rs*(1+rolloff) = {bw:g} Hz) does not fit "
            f"below Nyquist ({fs / 2:g} Hz) at any carrier.",
            remediation="Raise sample_rate, raise sps, or lower rolloff.")
    if not lo < float(fc) < hi:
        raise ConfigurationError(
            f"{where}: fc ({float(fc):g} Hz) must lie in ({lo:g}, {hi:g}) Hz so "
            f"the RRC band (Rs*(1+rolloff) = {bw:g} Hz) and its image at -2*fc "
            f"do not fold onto the signal.",
            remediation=f"Use a carrier inside ({lo:g}, {hi:g}) Hz, or change "
                        f"sample_rate/sps/rolloff to narrow the band.")


# The seeds are the contract between the two ends of a link: a receiver
# regenerates the preamble / pilot from the same seed and correlates against
# exactly these symbols.
_PREAMBLE_SEED = 0xC0FFEE

#: Symbols in the seeded preamble a Transmitter / CommsReceiver pair
#: shares when ``preamble`` is not given (uacpy guidance).
DEFAULT_PREAMBLE_SYMBOLS = 64


_PILOT_SEED = 0xACE0FDA


# The pilot is constant-modulus whatever the data constellation: the LS
# estimate on subcarrier k divides by pilot[k], so its noise grows as
# 1/|pilot[k]|^2, and a pilot drawn from 16/64/256-QAM would put
# 2.66/3.98/5.99 dB more noise into the estimate on average.
_PILOT_SCHEME = "qpsk"


def _preamble_symbols(preamble, modulation):
    """The preamble a :class:`Transmitter` / :class:`CommsReceiver` pair
    shares: ``preamble`` as given when it is a symbol array, else that many
    (default 64) seeded symbols of ``modulation``."""
    if preamble is None or np.isscalar(preamble):
        n = (DEFAULT_PREAMBLE_SYMBOLS if preamble is None
             else int(np.asarray(preamble).item()))
        return _seeded_symbols(n, modulation, _PREAMBLE_SEED)
    return np.asarray(preamble, dtype=complex)


def _seeded_symbols(n_symbols, scheme, seed):
    """``n_symbols`` pseudo-random ``scheme`` symbols from a fixed seed: the
    default preamble (good autocorrelation) or the known pilot loaded on every
    OFDM subcarrier for channel estimation."""
    rng = np.random.default_rng(seed)
    mod = Modulator(scheme)
    return mod.modulate(rng.integers(0, 2, n_symbols * mod.bits_per_symbol))


class Transmitter(SettingsRepr):
    """Map information bits to symbols ``[preamble | payload]``, or to real passband.

    Parameters
    ----------
    modulation : str
        Constellation name, as :class:`Modulator` takes it.
    code : ConvCode, optional
        Code applied before modulation. Default is None.
    preamble : array_like or int, optional
        Leading symbols for sync and training, or a count of seeded ones.
        Default is None: 64 seeded symbols.

    Raises
    ------
    ConfigurationError
        ``code.not_a_code`` (text, a class, or no ``encode``); without a
        code: an unknown ``modulation``.

    See Also
    --------
    CommsReceiver : The matching receiver.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = np.random.default_rng(0).integers(0, 2, 256)
    >>> comms.Transmitter('qpsk').transmit(bits).size
    192
    """

    def __init__(self, modulation: str, code: Optional[ConvCode] = None,
                 preamble=None):
        self.modulation = modulation
        self.modulator = Modulator(modulation)
        _require_code(code, "Transmitter", uses=('encode',))
        self.code = code
        self.preamble = _preamble_symbols(preamble, modulation)

    def transmit(self, bits):
        """Information bits to complex symbols ``[preamble | payload]``.

        Parameters
        ----------
        bits : array_like of int
            Information bits, 0/1.

        Returns
        -------
        ndarray of complex
            The symbols.

        Raises
        ------
        ConfigurationError
            Without a code: bits not 0/1, the code's refusals.
        """
        b = _encoded(self.code, bits)
        sym = self.modulator.modulate(b)
        return np.concatenate([self.preamble, sym])

    def to_passband(self, symbols, *, sample_rate, fc, sps=8, rolloff=0.25,
                    span=8):
        """Pulse-shape and up-convert symbols to a real passband signal at ``fc``.

        Parameters
        ----------
        symbols : array_like
            The symbols.
        sample_rate : float
            Sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        sps : int, optional
            Samples per symbol; uacpy guidance. Default is 8.
        rolloff : float, optional
            Root-raised-cosine roll-off, in ``[0, 1]``; uacpy guidance. Default is
            0.25.
        span : int, optional
            Pulse length in symbols; uacpy guidance. Default is 8.

        Returns
        -------
        ndarray
            The real passband samples.

        Raises
        ------
        ConfigurationError
            Without a code: a band ``sample_rate*(1 + rolloff)/sps`` that
            fits at no carrier, an ``fc`` that puts it or its image across 0 or
            ``sample_rate/2``, an ``sps`` not whole, a ``rolloff`` outside
            ``[0, 1]``, a ``span`` below 1.
        """
        _require_passband_fits(sample_rate, fc, sps, rolloff, 'to_passband')
        return upconvert(pulse_shape(symbols, sps, rolloff, span), sample_rate, fc)

    def transmit_passband(self, bits, *, sample_rate, fc, sps=8, rolloff=0.25,
                          span=8):
        """Information bits straight to real passband samples.

        :meth:`transmit`, then :meth:`to_passband`.

        Parameters
        ----------
        bits : array_like of int
            Information bits, 0/1.
        sample_rate : float
            Sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        sps : int, optional
            Samples per symbol; uacpy guidance. Default is 8.
        rolloff : float, optional
            Root-raised-cosine roll-off, in ``[0, 1]``; uacpy guidance. Default is
            0.25.
        span : int, optional
            Pulse length in symbols; uacpy guidance. Default is 8.

        Returns
        -------
        ndarray
            The real passband samples.

        Raises
        ------
        ConfigurationError
            Without a code: a band ``sample_rate*(1 + rolloff)/sps`` that
            fits at no carrier, an ``fc`` that puts it or its image across 0 or
            ``sample_rate/2``, an ``sps`` not whole, a ``rolloff`` outside
            ``[0, 1]``, a ``span`` below 1, bits not 0/1.
        """
        return self.to_passband(self.transmit(bits), sample_rate=sample_rate,
                                fc=fc, sps=sps, rolloff=rolloff, span=span)


@dataclass(frozen=True, eq=False)
class ReceiverDiagnostics(ExportRecord):
    """What a receiver computed on the way to its bits.

    Returned by the ``receive`` methods with ``return_diagnostics=True``; a
    record on the export protocol, its arrays read-only views.

    Parameters
    ----------
    bits : ndarray
        The decoded information bits.
    symbols : ndarray
        The equalised payload symbols demodulated.
    mse : ndarray or None
        Squared error per symbol: the DFE's over the frame, None without an
        equalizer; for OFDM, ``|y - d|**2`` to the nearest point.
    sync_metric : ndarray
        The frame-sync metric searched: matched-filter, or Schmidl & Cox.
    start : int or None
        The detected frame start in that record; None when none was found.
    channel_estimate : ndarray or None, optional
        OFDM: the pilot estimate per subcarrier the payload was equalised by.
        Default is None.

    See Also
    --------
    CommsReceiver.receive : Returns it.
    OFDMReceiver.receive : Returns it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = np.random.default_rng(0).integers(0, 2, 256)
    >>> tx, rx = comms.Transmitter('qpsk'), comms.CommsReceiver('qpsk')
    >>> d = rx.receive(tx.transmit(bits), return_diagnostics=True)
    >>> d.start, bool(np.array_equal(d.bits, bits))
    (0, True)
    """
    bits: np.ndarray
    symbols: np.ndarray
    mse: Optional[np.ndarray]
    sync_metric: np.ndarray
    start: Optional[int]
    channel_estimate: Optional[np.ndarray] = None

    _ARRAY_FIELDS = ('bits', 'symbols', 'mse', 'sync_metric',
                     'channel_estimate')


class CommsReceiver(SettingsRepr):
    """Recover information bits from symbols or real passband samples.

    The parameters mirror :class:`Transmitter`'s; ``preamble`` must match it.

    Parameters
    ----------
    modulation : str
        Constellation name, as :class:`Modulator` takes it.
    code : ConvCode, optional
        The transmitter's code. Default is None.
    equalizer : DFE, optional
        Equalizer trained on the preamble, its PLL tracking carrier phase.
        Default is None: one complex gain from the preamble.
    preamble : array_like or int, optional
        The transmitter's preamble, or its count. Default is None: 64 seeded
        symbols.

    Raises
    ------
    ConfigurationError
        ``code.not_a_code`` (text, a class, or no ``decode``),
        ``equalizer.not_an_equalizer`` (no ``output_delay`` or ``equalize``
        to run); without a code: an unknown ``modulation``.

    Warns
    -----
    NumericsWarning
        An LMS equalizer and a preamble shorter than ``20*(n_ff + n_fb)``.

    See Also
    --------
    Transmitter : The matching transmitter.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = np.random.default_rng(0).integers(0, 2, 256)
    >>> tx, rx = comms.Transmitter('16qam'), comms.CommsReceiver('16qam')
    >>> x = tx.transmit_passband(bits, sample_rate=48000.0, fc=12000.0)
    >>> bool(np.array_equal(rx.receive_passband(x, 48000.0, 12000.0)[:256], bits))
    True
    """

    def __init__(self, modulation: str, code: Optional[ConvCode] = None,
                 equalizer: Optional[DFE] = None, preamble=None):
        self.modulation = modulation
        self.modulator = Modulator(modulation)
        _require_code(code, "CommsReceiver", uses=('decode',))
        _require_equalizer(equalizer, "CommsReceiver")
        self.code = code
        self.equalizer = equalizer
        self.preamble = _preamble_symbols(preamble, modulation)
        if equalizer is not None and getattr(equalizer, 'forget', None) is None:
            # LMS converges in ~20 N symbols against RLS's ~2 N (Istepanian &
            # Stojanovic); a preamble shorter than that leaves the taps
            # half-trained when the payload starts — measured, 16-QAM at
            # step 0.01 with 64 training symbols decoded at BER 0.22 from a
            # 0.8 rad carrier offset, while 256 symbols or RLS gave 0.
            n_taps = int(getattr(equalizer, 'n_ff', 0)) + int(getattr(equalizer, 'n_fb', 0))
            needed = 20 * n_taps
            if self.preamble.size < needed:
                warnings.warn(
                    f"CommsReceiver: the equalizer adapts by LMS, which needs "
                    f"about 20 x {n_taps} = {needed} training symbols to "
                    f"converge, and the preamble has {self.preamble.size}. "
                    f"Higher-order constellations may decode wrongly after a "
                    f"carrier-phase offset. Pass preamble={needed} or more, or "
                    f"DFE(forget=0.99...) for RLS, which converges in ~2 N.",
                    NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)

    def from_passband(self, samples, sample_rate, fc, sps=8, rolloff=0.25, span=8,
                      loop_bw=0.005):
        """Down-convert, matched-filter and timing-recover to symbol-rate samples.

        The timing loop starts once, on the earliest preamble alignment that
        scores as a detection.

        Parameters
        ----------
        samples : array_like
            Real passband samples.
        sample_rate : float
            Sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        sps : int, optional
            Samples per symbol; uacpy guidance. Default is 8.
        rolloff : float, optional
            Root-raised-cosine roll-off, in ``[0, 1]``; uacpy guidance. Default is
            0.25.
        span : int, optional
            Pulse length in symbols; uacpy guidance. Default is 8.
        loop_bw : float, optional
            Timing-loop bandwidth, as :func:`symbol_sync` takes it. Default is
            0.005.

        Returns
        -------
        ndarray of complex
            The symbol-rate samples.

        Raises
        ------
        ConfigurationError
            ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``loop_bw``); without a code: a band ``sample_rate*(1 + rolloff)/sps`` that
            fits at no carrier, an ``fc`` that puts it or its image across 0 or
            ``sample_rate/2``, an ``sps`` not whole, a ``rolloff`` outside
            ``[0, 1]``, a ``span`` below 1, an
            ``sps`` below 2.
        """
        _require_passband_fits(sample_rate, fc, sps, rolloff, 'from_passband')
        bb = downconvert(np.asarray(samples, dtype=float), sample_rate, fc)
        mf = rrc_matched_filter(bb, sps, rolloff, span)
        first = span * sps
        frame = _preamble_sample_start(mf, self.preamble, sps)
        if frame is None:
            return symbol_sync(mf, sps, loop_bw=loop_bw, start=first)
        # The loop pulls in from half a symbol over several hundred symbols
        # (symbol_sync Notes), longer than the default preamble, so it is
        # started on the frame rather than left to find it.
        tracked = symbol_sync(mf, sps, loop_bw=loop_bw, start=frame)
        if frame <= first:
            return tracked
        ahead = _symbol_sync(mf, sps, loop_bw, 1.0, first, frame)
        return np.concatenate([ahead, tracked])

    def receive(self, symbols, threshold=PREAMBLE_THRESHOLD, *,
                return_diagnostics=False):
        """Decode symbols ``[preamble | payload]`` to information bits.

        Detects the preamble, trains the equalizer on it or divides by its
        complex gain, then demodulates and decodes the payload.

        Parameters
        ----------
        symbols : array_like
            Received symbols.
        threshold : float, optional
            Lowest matched-filter metric taken as the preamble, as
            :func:`detect_preamble` takes it. Default is 0.5.
        return_diagnostics : bool, optional
            Return a :class:`ReceiverDiagnostics` instead of the bits. Default is
            False.

        Returns
        -------
        ndarray of int or ReceiverDiagnostics
            The information bits.

        Raises
        ------
        ConfigurationError
            Without a code: a preamble longer than ``symbols``, the equalizer's
            and the code's refusals.

        Warns
        -----
        FallbackWarning
            No preamble detected: decoded from sample 0, not frame-aligned.
        """
        sym = np.asarray(symbols, dtype=complex).ravel()
        start = 0
        mse = None
        k, metric = detect_preamble(sym, self.preamble, threshold=threshold)
        if k is not None:
            start = k
        else:
            warnings.warn(
                f"CommsReceiver.receive: preamble not detected (best metric "
                f"{float(np.max(metric)):.3f} < threshold {float(threshold):.3f}); "
                f"decoding from sample 0. The returned bits are not frame-aligned "
                f"and carry no indication of that.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        sym = sym[start:]
        pre = self.preamble
        if self.equalizer is not None:
            delay = self.equalizer.output_delay
            ref = np.concatenate([np.zeros(delay, dtype=complex), pre])
            # The equalizer's output lags its input by `delay` symbols, so the
            # last `delay` payload symbols come out only once `delay` more
            # inputs have gone in: the zeros appended here are those inputs.
            padded = np.concatenate([sym, np.zeros(delay, dtype=complex)])
            eq, mse = self.equalizer.equalize(padded, self.modulator.constellation,
                                              train=ref)
            payload = eq[delay + pre.size: delay + sym.size]
        else:
            # A passband record delayed by a fraction of a sample arrives
            # with tens of degrees of carrier phase, and any gain moves the
            # QAM decision rings: measured, QPSK decoded at BER 0.50 and
            # 16-QAM at 0.44 with the preamble detected and no warning. The
            # preamble is known, so its least-squares complex gain is one
            # vdot away.
            gain = complex_gain(pre, sym[:pre.size])
            payload = sym[pre.size:]
            if gain and np.isfinite(gain):
                payload = payload / gain
        bits = self.modulator.demodulate(payload)
        if self.code is not None:
            bits = self.code.decode(bits)
        if return_diagnostics:
            return ReceiverDiagnostics(bits=bits, symbols=payload, mse=mse,
                                       sync_metric=metric, start=k)
        return bits

    def receive_passband(self, samples, sample_rate, fc, sps=8, rolloff=0.25, span=8,
                         loop_bw=0.005, threshold=PREAMBLE_THRESHOLD, *,
                         return_diagnostics=False):
        """Real passband samples straight to information bits.

        :meth:`from_passband`, then :meth:`receive`.

        Parameters
        ----------
        samples : array_like
            Real passband samples.
        sample_rate : float
            Sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        sps : int, optional
            Samples per symbol; uacpy guidance. Default is 8.
        rolloff : float, optional
            Root-raised-cosine roll-off, in ``[0, 1]``; uacpy guidance. Default is
            0.25.
        span : int, optional
            Pulse length in symbols; uacpy guidance. Default is 8.
        loop_bw : float, optional
            Timing-loop bandwidth. Default is 0.005.
        threshold : float, optional
            Lowest metric taken as the preamble. Default is 0.5.
        return_diagnostics : bool, optional
            Return a :class:`ReceiverDiagnostics` instead of the bits. Default is
            False.

        Returns
        -------
        ndarray of int or ReceiverDiagnostics
            The information bits.

        Raises
        ------
        ConfigurationError
            :meth:`from_passband`'s and :meth:`receive`'s.

        Warns
        -----
        FallbackWarning
            No preamble detected: decoded from sample 0, not frame-aligned.
        """
        syms = self.from_passband(samples, sample_rate, fc, sps, rolloff, span, loop_bw)
        return self.receive(syms, threshold=threshold,
                            return_diagnostics=return_diagnostics)


class OFDMTransmitter(SettingsRepr):
    """OFDM transmitter: code, constellation, Schmidl & Cox preamble, pilot, cyclic prefix.

    A frame is ``[preamble | pilot | data blocks | zero guard block]``, each a
    cyclic-prefixed OFDM block.

    Parameters
    ----------
    modulation : str
        Subcarrier constellation, as :class:`Modulator` takes it.
    n_subcarriers : int, optional
        FFT size, even; uacpy guidance. Default is 256.
    cp_len : int, optional
        Cyclic-prefix length, in ``0..n_subcarriers``; uacpy guidance. Default
        is 32.
    code : ConvCode, optional
        Code applied before mapping. Default is None.

    Raises
    ------
    ConfigurationError
        ``code.not_a_code`` (text, a class, or no ``encode``); without a
        code: an unknown ``modulation``, an ``n_subcarriers`` below 1 or odd,
        a ``cp_len`` outside ``0..n_subcarriers``.

    See Also
    --------
    OFDMReceiver : The matching receiver.
    ofdm_ber_sweep : Measures the pair.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = np.random.default_rng(0).integers(0, 2, 256)
    >>> comms.OFDMTransmitter('qpsk', 64, 16).transmit(bits).size
    400
    """

    def __init__(self, modulation: str, n_subcarriers: int = 256,
                 cp_len: int = 32, code: Optional[ConvCode] = None):
        self.modulation = modulation
        self.modulator = Modulator(modulation)
        self.n_subcarriers = int(n_subcarriers)
        self.cp_len = int(cp_len)
        _require_code(code, "OFDMTransmitter", uses=('encode',))
        self.code = code
        self.preamble = schmidl_cox_preamble(self.n_subcarriers, self.cp_len)
        self.pilot_values = _seeded_symbols(self.n_subcarriers, _PILOT_SCHEME,
                                          _PILOT_SEED)

    def transmit(self, bits):
        """Information bits to a baseband OFDM frame.

        Parameters
        ----------
        bits : array_like of int
            Information bits, 0/1.

        Returns
        -------
        ndarray of complex
            The frame's samples.

        Raises
        ------
        ConfigurationError
            Without a code: bits not 0/1, the code's refusals.
        """
        b = _encoded(self.code, bits)
        sym = self.modulator.modulate(b)
        nsc = self.n_subcarriers
        if sym.size % nsc:
            sym = np.concatenate([sym, np.zeros(nsc - sym.size % nsc, dtype=complex)])
        data = [ofdm_symbol(sym[i:i + nsc], nsc, self.cp_len)
                for i in range(0, sym.size, nsc)]
        pilot = ofdm_symbol(self.pilot_values, nsc, self.cp_len)
        guard = np.zeros(nsc + self.cp_len, dtype=complex)   # protects the last block
        return np.concatenate([self.preamble, pilot] + data + [guard])

    def to_passband(self, baseband, *, sample_rate, fc, oversample=4):
        """Interpolate a baseband OFDM frame by ``oversample`` and up-convert it to ``fc``.

        The band ``sample_rate/oversample`` wide around ``fc`` leaves an image gap
        the receiver's decimation filter rejects.

        Parameters
        ----------
        baseband : array_like
            The baseband frame.
        sample_rate : float
            Passband sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        oversample : int, optional
            Passband samples per baseband sample. Default is 4.

        Returns
        -------
        ndarray
            The real passband samples.

        Raises
        ------
        ConfigurationError
            ``count.not_whole`` (``oversample``); ``value.not_finite`` (a NaN
            ``sample_rate``); without a code: a band
            ``fc ± sample_rate/(2*oversample)`` outside ``(0, sample_rate/2)``.
        """
        from scipy.signal import resample_poly
        factor = require_whole_count(
            oversample, "OFDMTransmitter.to_passband", "oversample",
            "passband samples per baseband sample")
        if fc - sample_rate / (2 * factor) <= 0 or fc + sample_rate / (2 * factor) >= sample_rate / 2:
            raise ConfigurationError(
                "OFDMTransmitter.to_passband: OFDM band fc +/- "
                "sample_rate/(2*oversample) "
                "must lie in (0, sample_rate/2); got fc="
                f"{float(fc):g} Hz, sample_rate={float(sample_rate):g} Hz, "
                f"oversample={factor} — band "
                f"{fc - sample_rate / (2 * factor):g}-"
                f"{fc + sample_rate / (2 * factor):g} Hz against Nyquist "
                f"{sample_rate / 2:g} Hz.")
        up = resample_poly(baseband, factor, 1)
        return upconvert(up, sample_rate, fc)

    def transmit_passband(self, bits, *, sample_rate, fc, oversample=4):
        """Information bits straight to real passband samples.

        :meth:`transmit`, then :meth:`to_passband`.

        Parameters
        ----------
        bits : array_like of int
            Information bits, 0/1.
        sample_rate : float
            Passband sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        oversample : int, optional
            Passband samples per baseband sample. Default is 4.

        Returns
        -------
        ndarray
            The real passband samples.

        Raises
        ------
        ConfigurationError
            :meth:`transmit`'s and :meth:`to_passband`'s.
        """
        return self.to_passband(self.transmit(bits), sample_rate=sample_rate,
                                fc=fc, oversample=oversample)


class OFDMReceiver(SettingsRepr):
    """OFDM receiver: Doppler resampling, Schmidl & Cox sync, pilot estimate, equalization.

    The parameters mirror :class:`OFDMTransmitter`'s.

    Parameters
    ----------
    modulation : str
        Subcarrier constellation, as :class:`Modulator` takes it.
    n_subcarriers : int, optional
        FFT size, even; uacpy guidance. Default is 256.
    cp_len : int, optional
        Cyclic-prefix length, in ``0..n_subcarriers``; uacpy guidance. Default
        is 32.
    code : ConvCode, optional
        The transmitter's code. Default is None.
    snr_linear : float, optional
        SNR at the equalizer input, a linear power ratio, selecting MMSE.
        Default is None: zero-forcing.

    Raises
    ------
    ConfigurationError
        ``code.not_a_code`` (text, a class, or no ``decode``); without a
        code: an unknown ``modulation``, an ``n_subcarriers`` below 1 or odd,
        a ``cp_len`` outside ``0..n_subcarriers``.

    See Also
    --------
    OFDMTransmitter : The matching transmitter.
    schmidl_cox_sync : The frame sync.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = np.random.default_rng(0).integers(0, 2, 256)
    >>> tx = comms.OFDMTransmitter('qpsk', 64, 16)
    >>> rx = comms.OFDMReceiver('qpsk', 64, 16)
    >>> x = tx.transmit_passband(bits, sample_rate=48000.0, fc=12000.0)
    >>> bool(np.array_equal(rx.receive_passband(x, 48000.0, 12000.0)[:256], bits))
    True
    """

    def __init__(self, modulation: str, n_subcarriers: int = 256,
                 cp_len: int = 32, code: Optional[ConvCode] = None,
                 snr_linear=None):
        self.modulation = modulation
        self.modulator = Modulator(modulation)
        self.n_subcarriers = int(n_subcarriers)
        self.cp_len = int(cp_len)
        _require_code(code, "OFDMReceiver", uses=('decode',))
        self.code = code
        self.snr_linear = snr_linear
        self.preamble = schmidl_cox_preamble(self.n_subcarriers, self.cp_len)
        self.pilot_values = _seeded_symbols(self.n_subcarriers, _PILOT_SCHEME,
                                          _PILOT_SEED)

    def payload_symbol_count(self, n_bits):
        """Data symbols :class:`OFDMTransmitter` fills for ``n_bits`` information bits.

        Before the transmitter's padding to a whole block and its guard block.

        Parameters
        ----------
        n_bits : int
            Information bits, >= 0.

        Returns
        -------
        int
            The data symbol count, for :meth:`receive`'s ``n_symbols``.

        Raises
        ------
        ConfigurationError
            Without a code: a negative ``n_bits``.
        """
        n = int(n_bits)
        if n < 0:
            raise ConfigurationError(
                f"OFDMReceiver.payload_symbol_count: n_bits must be >= 0; "
                f"got {n_bits!r}.")
        if self.code is not None:
            n = (n + self.code.constraint_length - 1) * len(self.code.polys)
            d = self.code.interleave_depth
            if d:
                n = -(-n // (d * d)) * d * d
        return -(-n // self.modulator.bits_per_symbol)

    def receive(self, baseband, threshold=_SCHMIDL_COX_THRESHOLD, *,
                return_diagnostics=False, n_symbols=None):
        """Baseband OFDM frame to information bits: sync, CFO, pilot estimate, equalize.

        Every whole block after the pilot is decoded, the guard block included, so
        the bits run past the payload: slice them.

        Parameters
        ----------
        baseband : array_like
            The baseband frame.
        threshold : float, optional
            Lowest Schmidl & Cox plateau taken as the preamble, in ``(0, 1]``.
            Default is 0.5.
        return_diagnostics : bool, optional
            Return a :class:`ReceiverDiagnostics` instead of the bits. Default is
            False.
        n_symbols : int, optional
            Data symbols the diagnostics keep, from :meth:`payload_symbol_count`.
            Default is None: every decoded block.

        Returns
        -------
        ndarray of int or ReceiverDiagnostics
            The information bits.

        Raises
        ------
        ConfigurationError
            Without a code: a ``threshold`` outside ``(0, 1]``, a
            frame shorter than three blocks, an ``n_symbols`` outside the data
            symbols decoded.

        Warns
        -----
        FallbackWarning
            No preamble found: decoded from sample 0 with no CFO correction.
        """
        nsc, cp = self.n_subcarriers, self.cp_len
        blk = nsc + cp
        x = np.asarray(baseband, dtype=complex).ravel()
        start, cfo = schmidl_cox_sync(x, nsc, threshold=threshold)
        detected = start
        if start is None:
            warnings.warn(
                f"OFDMReceiver.receive: Schmidl-Cox timing metric never reached "
                f"the {float(threshold):g} plateau threshold, so no preamble was "
                f"found; decoding from sample 0 with cfo=0. The returned bits "
                f"are not frame-aligned and carry no indication of that.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
            start = 0
        else:
            # The sync returns its start _schmidl_cox_backoff samples ahead
            # of the frame boundary, a multipath margin every FFT window
            # spends from the cyclic prefix; past half the prefix the margin
            # would reach into the previous block (nsc 256 with cp 4, or
            # nsc 1024 with cp 16, lost bits on a noise-free channel), so it
            # is held to half.
            start += max(0, _schmidl_cox_backoff(nsc) - cp // 2)
        x = remove_cfo(x[start:], cfo)
        nblocks = x.size // blk
        if nblocks < 3:
            raise ConfigurationError(
                "OFDMReceiver: frame too short (need preamble+pilot+data); "
                f"got {nblocks} block(s) of {blk} samples from {x.size} "
                f"samples, need >= 3.")

        h = estimate_channel(x[blk:2 * blk], self.pilot_values, nsc, cp)
        c = self.modulator.constellation
        data = []
        # Every whole block after the pilot, CP stripped and transformed;
        # equalised here (channel=None) by the pilot estimate h rather than
        # by a channel the caller describes.
        spectra = ofdm_demodulate(x[2 * blk:], nsc, cp, channel=None)
        for d in spectra.reshape(-1, nsc):
            d = equalize_subcarriers(d, h, self.snr_linear)
            # decision-directed common-phase-error correction (residual CFO drift)
            dec = slicer(d, c)
            d *= np.exp(-1j * np.angle(np.vdot(dec, d)))
            data.append(d)
        syms = np.concatenate(data) if data else np.array([], dtype=complex)
        bits = self.modulator.demodulate(syms)
        if self.code is not None:
            bits = self.code.decode(bits)
        if return_diagnostics:
            if n_symbols is not None:
                n_keep = int(n_symbols)
                if not 0 <= n_keep <= syms.size:
                    raise ConfigurationError(
                        f"OFDMReceiver.receive: n_symbols={n_symbols!r} must "
                        f"lie in 0..{syms.size}, the data symbols decoded "
                        f"from this frame.")
                syms = syms[:n_keep]
            return ReceiverDiagnostics(
                bits=bits, symbols=syms, mse=np.abs(syms - slicer(syms, c)) ** 2,
                sync_metric=schmidl_cox_metric(np.asarray(baseband, dtype=complex)
                                               .ravel(), nsc),
                start=detected, channel_estimate=h)
        return bits

    def from_passband(self, samples, sample_rate, fc, oversample=4, doppler_scale=None,
                      scales=None):
        """Remove the Doppler scale by resampling, down-convert and decimate to baseband.

        The residual CFO is left for :meth:`receive`.

        Parameters
        ----------
        samples : array_like
            Real passband samples.
        sample_rate : float
            Sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        oversample : int, optional
            Passband samples per baseband sample. Default is 4.
        doppler_scale : float, optional
            The scale ``a = v/c`` to remove. Default is None: estimated from the
            preamble.
        scales : array_like, optional
            Candidate scales for the estimate, refused with ``doppler_scale``.
            Default is None: :func:`estimate_doppler_scale`'s grid.

        Returns
        -------
        ndarray of complex
            The baseband frame.

        Raises
        ------
        ConfigurationError
            ``count.not_whole`` (``oversample``); ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``);
            ``frequency.above_nyquist`` (``fc``); without a code:
            ``doppler_scale`` and ``scales`` both
            given, ``estimate_doppler_scale``'s refusals, a ``doppler_scale`` of
            magnitude above 0.1.
        """
        from scipy.signal import resample_poly
        if doppler_scale is not None and scales is not None:
            raise ConfigurationError(
                f"OFDMReceiver.from_passband: doppler_scale={doppler_scale!r} "
                f"states the Doppler scale, and scales= is the grid an "
                f"estimate of it searches; with the scale given nothing is "
                f"estimated.",
                remediation="Pass doppler_scale= to compensate a known scale, "
                            "or scales= to estimate it over that grid, not "
                            "both.")
        factor = require_whole_count(
            oversample, "OFDMReceiver.from_passband", "oversample",
            "passband samples per baseband sample")
        pb = np.asarray(samples, dtype=float)
        if doppler_scale is None:
            probe = upconvert(resample_poly(self.preamble, factor, 1), sample_rate, fc)
            # The default scan reads the stretch around the probe, not the
            # whole capture; an explicit ``scales`` grid is scanned as given.
            doppler_scale, _, _ = estimate_doppler_scale(
                pb if scales is not None else _doppler_scan_stretch(pb, probe),
                probe, scales)
        if abs(doppler_scale) > 1e-9:
            # doppler_scale is a = v/c; compensate_doppler(pb, a) removes it.
            pb = np.real(compensate_doppler(pb, doppler_scale))
        bb = downconvert(pb, sample_rate, fc)
        return resample_poly(bb, 1, factor)          # LPF + decimate removes 2*fc image

    def receive_passband(self, samples, sample_rate, fc, oversample=4, doppler_scale=None,
                         scales=None, threshold=_SCHMIDL_COX_THRESHOLD, *,
                         return_diagnostics=False, n_symbols=None):
        """Real passband samples straight to information bits.

        :meth:`from_passband`, then :meth:`receive`; the diagnostics refer to the
        baseband frame.

        Parameters
        ----------
        samples : array_like
            Real passband samples.
        sample_rate : float
            Sample rate, Hz.
        fc : float
            Carrier frequency, Hz.
        oversample : int, optional
            Passband samples per baseband sample. Default is 4.
        doppler_scale : float, optional
            The scale ``a = v/c`` to remove. Default is None: estimated.
        scales : array_like, optional
            Candidate scales for the estimate. Default is None: the default grid.
        threshold : float, optional
            Lowest Schmidl & Cox plateau taken as the preamble. Default is 0.5.
        return_diagnostics : bool, optional
            Return a :class:`ReceiverDiagnostics` instead of the bits. Default is
            False.
        n_symbols : int, optional
            Data symbols the diagnostics keep. Default is None: every block.

        Returns
        -------
        ndarray of int or ReceiverDiagnostics
            The information bits.

        Raises
        ------
        ConfigurationError
            :meth:`from_passband`'s and :meth:`receive`'s.

        Warns
        -----
        FallbackWarning
            No preamble found: decoded from sample 0 with no CFO correction.
        """
        return self.receive(self.from_passband(samples, sample_rate, fc, oversample,
                                               doppler_scale, scales),
                            threshold=threshold,
                            return_diagnostics=return_diagnostics,
                            n_symbols=n_symbols)
