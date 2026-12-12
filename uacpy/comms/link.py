"""What a link achieves, end to end: one simulated run over a channel
(:func:`simulate_link`, returning a :class:`LinkResult`) and a bit-error-rate
sweep over Eb/N0 (:func:`ber_sweep`, returning a :class:`BerCurve`)."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from uacpy.acoustic_signal._results import PlottedResult

from uacpy.comms.channel import (
    ChannelTaps, apply_channel, awgn, ebn0_to_snr_dB,
)
from uacpy.comms.constellations import SCHEMES, Modulator
from uacpy.comms.coding import _encoded, _require_code
from uacpy.comms.equalize import _require_equalizer, complex_gain
from uacpy.comms.metrics import bit_error_rate, evm
from uacpy.core._export import ExportRecord
from uacpy.core._validate import require_generator
from uacpy.core.exceptions import ConfigurationError


@dataclass(frozen=True, eq=False)
class LinkResult(ExportRecord):
    """Outcome of one :func:`simulate_link` run.

    A frozen record: ``to_dict`` / ``from_dict``, ``to_xarray`` / ``to_netcdf``
    with the fields as JSON; the arrays are read-only views.

    Parameters
    ----------
    ber : float
        Bit error rate, of the information bits when coded.
    evm : float
        Rms error-vector magnitude of the decided symbols, a fraction.
    scheme : str
        The scheme.
    ebn0_dB : float
        The Eb/N0, dB.
    tx_symbols : ndarray
        The symbols sent.
    rx_symbols : ndarray
        The symbols handed to the slicer.
    mse : ndarray or None, optional
        The equalizer's squared error per symbol. Default is None: no
        equalizer.

    See Also
    --------
    simulate_link : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> r = comms.simulate_link('bpsk', 10.0, 1000, rng=np.random.default_rng(0))
    >>> r.scheme, r.mse is None
    ('bpsk', True)
    """

    ber: float
    evm: float
    scheme: str
    ebn0_dB: float
    tx_symbols: np.ndarray
    rx_symbols: np.ndarray
    mse: np.ndarray | None = None

    _ARRAY_FIELDS = ('tx_symbols', 'rx_symbols', 'mse')

    def __eq__(self, other):
        """Field-wise equality, with the symbol arrays compared element-wise.

        Hand-written because ``tx_symbols`` / ``rx_symbols`` / ``mse`` are
        ndarrays: the generated ``__eq__`` compares the field tuples, which
        puts an array inside a ``bool()`` and raises "The truth value of an
        array with more than one element is ambiguous".
        """
        if not isinstance(other, LinkResult):
            return NotImplemented
        if (self.ber, self.evm, self.scheme, self.ebn0_dB) != (
                other.ber, other.evm, other.scheme, other.ebn0_dB):
            return False
        if (self.mse is None) != (other.mse is None):
            return False
        if self.mse is not None and not np.array_equal(np.asarray(self.mse),
                                                       np.asarray(other.mse)):
            return False
        return (np.array_equal(np.asarray(self.tx_symbols),
                               np.asarray(other.tx_symbols))
                and np.array_equal(np.asarray(self.rx_symbols),
                                   np.asarray(other.rx_symbols)))


def _require_link_scheme(scheme, who):
    """Refuse a scheme the single-carrier link harness cannot run, naming
    the harness's schemes and the OFDM pair for a multicarrier link."""
    if not isinstance(scheme, str) or scheme.lower() not in SCHEMES:
        raise ConfigurationError(
            f"{who}: unknown scheme {scheme!r}; this harness runs the "
            f"single-carrier constellations {sorted(SCHEMES)}.",
            remediation="For OFDM, run OFDMTransmitter / OFDMReceiver (or "
                        "ofdm_modulate / ofdm_demodulate) over the channel "
                        "instead.")


def simulate_link(scheme, ebn0_dB, n_bits=20000, *, channel=None,
                  equalizer=None, code=None, n_train=400, rng=None):
    """Simulate one single-carrier link at one Eb/N0, symbol-spaced.

    Random bits, optional code, unit-energy symbols, optional channel, AWGN at
    ``k * code_rate * Eb/N0`` per symbol, optional equalizer, decisions, BER.

    Parameters
    ----------
    scheme : str
        A single-carrier scheme of ``SCHEMES``: ``'bpsk'``, ``'qpsk'``,
        ``'16qam'`` and the rest.
    ebn0_dB : float
        Information-bit Eb/N0, dB.
    n_bits : int, optional
        Information bits to send. Default is 20000.
    channel : array_like or ChannelTaps, optional
        Static symbol-spaced FIR channel convolved with the symbols; a
        :class:`ChannelTaps` at ``sps=1``. Default is None: AWGN only.
    equalizer : DFE, optional
        Equalizer trained on the first ``n_train`` symbols. Default is None:
        with a channel, divide by the gain fitted on them; else slice.
    code : ConvCode, optional
        Code around the modem; the BER is then of the information bits.
        Default is None.
    n_train : int, optional
        Training symbols, for the equalizer or the gain fit. Default is 400.
    rng : numpy.random.Generator, optional
        The bits and the noise; pass a seeded generator for a reproducible
        result. Default is None: an unseeded generator.

    Returns
    -------
    LinkResult
        BER, EVM, the symbols sent and decided, and the equalizer's learning
        curve.

    Raises
    ------
    ConfigurationError
        ``rng.not_a_generator``, ``equalizer.not_an_equalizer`` (no
        ``output_delay`` or ``equalize`` to run), ``code.not_a_code`` (text,
        a class, or no ``encode`` or ``decode``); without a code: a scheme
        not of ``SCHEMES``, a :class:`ChannelTaps` not at ``sps=1``, a tuple
        of arrays as ``channel``, an empty ``channel``, the ``equalizer``'s
        and the ``code``'s refusals.

    See Also
    --------
    ber_sweep : Over several Eb/N0.
    uacpy.Arrivals.channel_taps : A channel from Bellhop arrivals.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> r = comms.simulate_link('qpsk', 8.0, rng=np.random.default_rng(0))
    >>> r.tx_symbols.size, r.ber < 1e-3
    (10000, True)
    """
    _require_link_scheme(scheme, "simulate_link")
    rng = require_generator(rng, "simulate_link")
    _require_equalizer(equalizer, "simulate_link")
    _require_code(code, "simulate_link")
    if isinstance(channel, ChannelTaps):
        if int(channel.sps) != 1:
            raise ConfigurationError(
                f"simulate_link: channel= is a ChannelTaps at sps="
                f"{channel.sps}, but this harness convolves SYMBOLS, one "
                f"sample per symbol. Rebuild it with "
                f"Arrivals.channel_taps(symbol_rate, fc=..., sps=1).")
        # The taps start on the pulse's leading skirt, `lead` symbols before
        # the zero-delay tap: that is the offset symbol j reaches the output
        # at, read here because only the ChannelTaps carries delays.
        lead = int(round(-float(channel.delays[0]) * channel.symbol_rate))
        channel = channel.taps
    elif (isinstance(channel, tuple)
          and any(np.ndim(part) > 0 for part in channel)):
        raise ConfigurationError(
            f"simulate_link: channel= is a tuple of {len(channel)} arrays — "
            f"a (times, taps) pair, say — not one FIR channel.",
            remediation="Pass the taps alone, or a ChannelTaps "
                        "(comms.pulse_shaped_taps, or "
                        "Arrivals.channel_taps(symbol_rate, fc=..., sps=1)).")
    else:
        lead = 0
    mod = Modulator(scheme)
    k = mod.bits_per_symbol
    info = rng.integers(0, 2, int(n_bits))
    bits = _encoded(code, info)
    tx = mod.modulate(bits)

    delay = 0 if equalizer is None else equalizer.output_delay
    if channel is not None:
        rx = apply_channel(tx, channel)[lead:]
    else:
        rx = tx.copy()
    rx = rx[: tx.size + delay]
    if rx.size < tx.size + delay:
        rx = np.concatenate([rx, np.zeros(tx.size + delay - rx.size, dtype=complex)])

    # One sample per symbol, complex: the sampled band is the symbol-rate
    # band. A coded frame carries R information bits per transmitted bit, so
    # the code rate enters the conversion.
    rate = float(getattr(code, 'rate', 1.0) or 1.0) if code is not None else 1.0
    snr_dB = ebn0_to_snr_dB(ebn0_dB, bits_per_symbol=k, symbol_rate=1.0,
                            sample_rate=1.0, code_rate=rate)
    rx = awgn(rx, snr_dB, rng=rng)

    mse = None
    if equalizer is not None:
        ref = np.concatenate([np.zeros(delay, dtype=complex), tx])
        eq, mse = equalizer.equalize(rx, mod.constellation, train=ref[: n_train + delay])
        rx_sym = eq[delay: delay + tx.size]
    else:
        rx_sym = rx[: tx.size]
        if channel is not None:
            n_fit = min(int(n_train), tx.size)
            gain = complex_gain(tx[:n_fit], rx_sym[:n_fit])
            if gain and np.isfinite(gain):
                rx_sym = rx_sym / gain

    rx_bits = mod.demodulate(rx_sym)[: bits.size]
    if code is not None:
        rx_bits = code.decode(rx_bits)[: info.size]
        ber = bit_error_rate(reference=info, received=rx_bits)
    else:
        ber = bit_error_rate(reference=bits, received=rx_bits)
    return LinkResult(
        ber=ber,
        evm=evm(received=rx_sym, reference=tx),
        scheme=scheme,
        ebn0_dB=float(ebn0_dB),
        tx_symbols=tx,
        rx_symbols=rx_sym,
        mse=mse,
    )


class BerCurve(PlottedResult, namedtuple("BerCurve", "ebn0_dB ber")):
    """A measured bit error rate curve, as :func:`ber_sweep` returns it.

    Unpacks as ``ebn0_dB, ber``; the settings ride on attributes outside
    equality. ``plot()`` draws it with :func:`~uacpy.plot.plot_ber_curve`.

    Parameters
    ----------
    ebn0_dB : ndarray
        Information-bit Eb/N0, dB.
    ber : ndarray
        The bit error rate at each.
    scheme : str
        The scheme.
    n_bits : int
        Information bits per point; ``1/n_bits`` is the lowest rate resolved.
    channel : array_like or ChannelTaps, optional
        The link's channel. Default is None.
    equalizer : DFE, optional
        The link's equalizer. Default is None.
    code : ConvCode, optional
        The link's code. Default is None.
    n_train : int, optional
        The link's training symbols. Default is 400.

    See Also
    --------
    ber_sweep : Builds it.
    ber_theory_curve : The AWGN curve to overlay.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> c = comms.ber_sweep('qpsk', 6.0, n_bits=1000, rng=np.random.default_rng(0))
    >>> c.scheme, c.ber.size
    ('qpsk', 1)
    """

    _attrs = ("scheme", "n_bits", "channel", "equalizer", "code", "n_train")
    _plotter = "plot_ber_curve"

    def __new__(cls, ebn0_dB, ber, *, scheme, n_bits, channel=None,
                equalizer=None, code=None, n_train=400):
        self = super().__new__(cls, ebn0_dB, ber)
        self.scheme = scheme
        self.n_bits = n_bits
        self.channel = channel
        self.equalizer = equalizer
        self.code = code
        self.n_train = n_train
        return self

    def _field_units(self):
        return {"ebn0_dB": "dB", "ber": ""}


def ber_sweep(scheme, ebn0_dB, n_bits=50000, *, channel=None,
              equalizer=None, code=None, n_train=400, rng=None):
    """Measured bit error rate over a list of Eb/N0, as a :class:`BerCurve`.

    One :func:`simulate_link` per value, all drawing from one ``rng``, so the
    points are independent realisations.

    Parameters
    ----------
    scheme : str
        A single-carrier scheme of ``SCHEMES``: ``'bpsk'``, ``'qpsk'``,
        ``'16qam'`` and the rest.
    ebn0_dB : array_like
        Information-bit Eb/N0 values, dB; a scalar measures one point.
    n_bits : int, optional
        Information bits per point; the lowest BER resolved is about
        ``1/n_bits``. Default is 50000.
    channel : array_like or ChannelTaps, optional
        Static symbol-spaced FIR channel convolved with the symbols; a
        :class:`ChannelTaps` at ``sps=1``. Default is None: AWGN only.
    equalizer : DFE, optional
        Equalizer trained on the first ``n_train`` symbols. Default is None:
        with a channel, divide by the gain fitted on them; else slice.
    code : ConvCode, optional
        Code around the modem; the BER is then of the information bits.
        Default is None.
    n_train : int, optional
        Training symbols, for the equalizer or the gain fit. Default is 400.
    rng : numpy.random.Generator, optional
        Shared by every point; pass a seeded generator for a reproducible
        result. Default is None: an unseeded generator.

    Returns
    -------
    BerCurve
        ``(ebn0_dB, ber)``, one point per Eb/N0, the settings as attributes.

    Raises
    ------
    ConfigurationError
        ``rng.not_a_generator``, ``equalizer.not_an_equalizer`` (no
        ``output_delay`` or ``equalize`` to run), ``code.not_a_code`` (text,
        a class, or no ``encode`` or ``decode``); without a code: a scheme
        not of ``SCHEMES``, a :class:`ChannelTaps` not at ``sps=1``, a tuple
        of arrays as ``channel``, an empty ``channel``, the ``equalizer``'s
        and the ``code``'s refusals.

    See Also
    --------
    ber_theory_curve : The AWGN curve to compare.
    ofdm_ber_sweep : The OFDM form.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> c = comms.ber_sweep('bpsk', [0.0, 4.0], n_bits=2000,
    ...                     rng=np.random.default_rng(0))
    >>> c.ebn0_dB.tolist(), c.n_bits
    ([0.0, 4.0], 2000)
    """
    _require_link_scheme(scheme, "ber_sweep")
    rng = require_generator(rng, "ber_sweep")
    _require_equalizer(equalizer, "ber_sweep")
    _require_code(code, "ber_sweep")
    ber = np.array([
        simulate_link(scheme, e, n_bits, channel=channel, equalizer=equalizer,
                      code=code, n_train=n_train, rng=rng).ber
        for e in np.atleast_1d(ebn0_dB)
    ])
    return BerCurve(np.atleast_1d(np.asarray(ebn0_dB, dtype=float)),
                    ber, scheme=scheme, n_bits=n_bits, channel=channel,
                    equalizer=equalizer, code=code, n_train=n_train)


#: Information bits per OFDM frame :func:`ofdm_ber_sweep` sends (uacpy
#: guidance). The receiver corrects each block's common phase on its own
#: decisions, so a residual CFO error rotates the later blocks of a long frame
#: past a decision boundary: measured on QPSK at 256 subcarriers, cp 32,
#: Eb/N0 8 dB, BER 0.006-0.008 for frames of 512 and 2048 bits, 0.06 at 8192
#: and 0.20 at 32768.
_OFDM_FRAME_BITS = 2048


def _ofdm_frame_errors(tx, rx, info, ebn0_dB, channel, rng):
    """Bit errors of one OFDM frame carrying ``info``, sent by ``tx``
    through ``channel`` and AWGN at ``ebn0_dB`` and decoded by ``rx``.

    The frame is preceded by one block of silence, as a capture holds
    samples before the frame the receiver synchronises on. The noise is
    :func:`awgn` at the Eb/N0 conversion :func:`ebn0_to_snr_dB` makes, with
    each block of ``n_subcarriers + cp_len`` samples carrying
    ``n_subcarriers`` symbols — the cyclic prefix is energy spent, as
    simulate_link's symbols are. ``awgn`` scales its noise off the mean
    power of the whole record, which the silence, the preamble, the pilot
    and the zero guard block do not share with the payload, so the SNR
    passed to it is referred to the received power of the payload blocks
    (all but the last, whose unused subcarriers are zero-padded)."""
    nsc, cp = tx.n_subcarriers, tx.cp_len
    block = nsc + cp
    frame = np.concatenate([np.zeros(block, dtype=complex),
                            tx.transmit(info)])
    received = frame if channel is None else apply_channel(frame, channel)
    n_data = frame.size // block - 4        # silence, preamble, pilot, guard
    payload = received[3 * block: (3 + max(n_data - 1, 1)) * block]
    rate = float(getattr(tx.code, 'rate', 1.0) or 1.0) if tx.code else 1.0
    snr_dB = float(ebn0_to_snr_dB(
        ebn0_dB, bits_per_symbol=tx.modulator.bits_per_symbol,
        symbol_rate=nsc, sample_rate=block, code_rate=rate))
    p_payload = float(np.mean(np.abs(payload) ** 2))
    p_record = float(np.mean(np.abs(received) ** 2))
    if p_payload > 0.0 and np.isfinite(snr_dB):
        snr_dB += 10.0 * np.log10(p_record / p_payload)
    bits = rx.receive(awgn(received, snr_dB, rng=rng))
    return bit_error_rate(reference=info,
                          received=bits[: info.size]) * info.size


def ofdm_ber_sweep(tx, rx, ebn0_dB, n_bits=50000, *, channel=None,
                   frame_bits=_OFDM_FRAME_BITS, rng=None):
    """Measured bit error rate of an OFDM link over a list of Eb/N0, as a :class:`BerCurve`.

    Frames of ``frame_bits`` go through ``tx``, ``channel``, AWGN and ``rx``;
    Eb/N0 counts the cyclic prefix as energy spent.

    Parameters
    ----------
    tx : OFDMTransmitter
        The transmitter.
    rx : OFDMReceiver
        The receiver; its constellation, ``n_subcarriers``, ``cp_len`` and code
        presence must be the transmitter's.
    ebn0_dB : array_like
        Information-bit Eb/N0 values, dB.
    n_bits : int, optional
        Information bits per point. Default is 50000.
    channel : array_like or ChannelTaps, optional
        Static FIR channel at the baseband rate. Default is None: AWGN only.
    frame_bits : int, optional
        Information bits per frame; uacpy guidance. Default is 2048.
    rng : numpy.random.Generator, optional
        Shared by every point; pass a seeded generator for a reproducible
        result. Default is None: an unseeded generator.

    Returns
    -------
    BerCurve
        ``(ebn0_dB, ber)`` with ``scheme='OFDM <modulation>'``.

    Raises
    ------
    ConfigurationError
        ``rng.not_a_generator``; without a code: ``tx`` and ``rx`` that
        differ, an ``n_bits`` or ``frame_bits`` below 1, a frame the receiver
        cannot decode.

    See Also
    --------
    ber_sweep : The single-carrier form.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> tx = comms.OFDMTransmitter('qpsk', 64, 16)
    >>> rx = comms.OFDMReceiver('qpsk', 64, 16)
    >>> c = comms.ofdm_ber_sweep(tx, rx, [20.0], n_bits=512,
    ...                          rng=np.random.default_rng(0))
    >>> c.scheme, c.ber.size
    ('OFDM qpsk', 1)
    """
    who = "ofdm_ber_sweep"
    mismatch = [name for name, a, b in (
        ("modulation", tx.modulation, rx.modulation),
        ("n_subcarriers", tx.n_subcarriers, rx.n_subcarriers),
        ("cp_len", tx.cp_len, rx.cp_len),
        ("code", tx.code is None, rx.code is None)) if a != b]
    if mismatch:
        raise ConfigurationError(
            f"{who}: the transmitter and the receiver differ in "
            f"{', '.join(mismatch)}, so the receiver cannot decode the "
            f"frames.",
            remediation="Build both from the same constellation, "
                        "n_subcarriers, cp_len and code.")
    n_bits = int(n_bits)
    frame_bits = int(frame_bits)
    if n_bits < 1 or frame_bits < 1:
        raise ConfigurationError(
            f"{who}: n_bits={n_bits} and frame_bits={frame_bits} must both "
            f"be at least 1.")
    rng = require_generator(rng, who)
    sizes = [frame_bits] * (n_bits // frame_bits)
    if n_bits % frame_bits:
        sizes.append(n_bits % frame_bits)

    def point(ebn0):
        try:
            return sum(_ofdm_frame_errors(tx, rx, rng.integers(0, 2, size),
                                          ebn0, channel, rng)
                       for size in sizes) / n_bits
        except ConfigurationError as exc:
            # The receiver refuses a frame its sync placed too late to hold
            # the pilot and a data block; say at which point of the sweep.
            raise ConfigurationError(
                f"{who}: at Eb/N0 = {float(ebn0):g} dB the receiver could "
                f"not decode a frame ({str(exc).splitlines()[0]})",
                remediation="Start the sweep at a higher Eb/N0, where the "
                            "receiver's Schmidl-Cox sync holds (see "
                            "schmidl_cox_sync), or use more subcarriers."
            ) from exc

    ber = np.array([point(e) for e in np.atleast_1d(ebn0_dB)])
    return BerCurve(np.atleast_1d(np.asarray(ebn0_dB, dtype=float)), ber,
                    scheme=f"OFDM {tx.modulation}", n_bits=n_bits,
                    channel=channel, code=tx.code, n_train=None)
