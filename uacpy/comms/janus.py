"""JANUS — the NATO STANAG 4748 baseline underwater communications standard.

JANUS is the first internationally standardised digital underwater acoustic
protocol (NATO STANAG 4748, 2017): an open, deliberately simple FH-BFSK scheme
meant as an interoperability beacon between otherwise incompatible modems. This
module implements the **baseline 64-bit packet** — its field layout, CRC-8,
rate-1/2 K=9 convolutional coding, depth-13 interleaving — and the **FH-BFSK
physical layer** (frequency-hopped binary FSK with the standard tone table, the
32-chip detection preamble, optional Tukey chip windowing and wake-up tones).

The receiver mirrors the CMRE reference as a batch (post-processing) pipeline:
the recording is resampled once to a canonical rate (integer samples/chip) so any
``sample_rate`` works; the preamble is found by the Goertzel-bank chips-alignment
statistic + Greatest-Of CFAR detector (``chips_alignment`` + ``go_cfar``); and
wideband Doppler is removed by one resample at the scale a maximum-likelihood
Doppler filter bank estimates from the known preamble, jointly with the start
of the preamble (``_estimate_doppler``). The data chips are decoded on soft
decisions, each chip's two tone energies as the reference demodulator
normalises them, not on sliced bits.

Conformance
-----------
Bit-exact to STANAG 4748 / the CMRE reference implementation for: the packet
bit-allocation, the CCITT CRC-8 ``x^8+x^2+x+1``, the convolutional generators
``g1=0o657, g2=0o435`` (k=9) with 8-bit zero flush -> 144 symbols, the depth-13
interleaver, the initial band (Fc=11520 Hz, Bw=4160 Hz, FSw=160 Hz, Cd=6.25 ms),
the STANAG 4748 Table III tone frequencies, the **frequency-hop sequence** (the CMRE
``janus_hop_index`` Galois-field generator with ``alpha=2, q=13`` — universal
across bands since ``nblock = Bw/(FSw*2) = 13`` always) and the **32-chip
preamble** (``JANUS_32_CHIP_SEQUENCE = 0xAEC7CD20``, janus-c
``external:defaults.h:61``). Pass ``hop_sequence=`` only to
experiment with non-standard hop orders. **Verified interoperable** with the CMRE
janus-c 3.0.5 reference: uacpy's encoder is bit-exact to ``janus-tx`` coded-symbol
vectors, and uacpy decodes the reference implementation's emitted ``.wav`` back to
the original packet (the encoder convention — reversed-polynomial trellis,
``out[i]=conv[(i*13)%144]`` interleaver — was reverse-engineered from and checked
against the reference trellis tables).

References
----------
Potter, Alves, Green, Zappa, Nissen & McCoy (2014), *The JANUS Underwater
    Communications Standard*, IEEE UComms. NATO STANAG 4748. CMRE reference
    implementation (GPLv3, janus-c 3.0.5): packet.c / crc.c / trellis.c / convolve.c /
    interleave.c / hop_index.c / primitive.c / modulator.c (encoder); chips_alignment.c /
    go_cfar.c / doppler.c (receiver detection, CFAR and Doppler).

    That tree is not vendored here, so line citations into it carry the
    ``external:`` prefix DEV.md §10 defines and no gate can check them.
"""

from __future__ import annotations

from collections import namedtuple
import warnings
from dataclasses import dataclass, field

import numpy as np

from uacpy.acoustic_signal._results import PlottedResult, ResultTuple

from uacpy.comms.coding import (
    conv_encode, viterbi_decode, viterbi_from_branch_metrics,
)
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import windows as _sig_windows

from uacpy.core._export import CarrierExport
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core._repr import FieldsRepr
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, IOWarning, NumericsWarning,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import (real_scalar_or_none, require_below_nyquist,
                                  require_positive_finite_scalar)
from uacpy.comms.constellations import _require_binary_bits

JANUS_VERSION = 3

# Initial JANUS acoustic band: Potter et al. (2014) §II.K, "Fc = 11520 Hz,
# Bw = 4160 Hz" (STANAG 4748 sec. K).
FC_INITIAL = 11520.0        # centre frequency [Hz]
BW_INITIAL = 4160.0         # bandwidth [Hz]

# Convolutional code: rate 1/2, constraint length 9. The CMRE reference applies
# the generators (g1=0o657, g2=0o435) in reversed register bit-order, i.e. the
# reversed pair below (verified bit-exact against the reference trellis
# tables). The reversed pair is also the K=9 rate-1/2 maximum-free-distance
# code of Proakis & Salehi Table 8.3-1 (d_free = 12), an independent check on
# the bit-order convention. Fed in that order to the package's own
# ``coding.conv_encode`` / ``coding.viterbi_decode``, which take the generators
# per call, they reproduce the CMRE code exactly — so JANUS carries only its
# own interleaver, not its own codec.
_CONV_K = 9
_G_HI = 0o753               # = bit-reversed g1 (0o657)
_G_LO = 0o561               # = bit-reversed g2 (0o435)
_INTERLEAVE_DEPTH = 13
_N_INFO = 64                        # baseline packet bits
_N_CODED = 2 * (_N_INFO + (_CONV_K - 1))   # = 144 coded symbols
_PREAMBLE_CHIPS = 32
_N_SLOTS = 13                       # frequency-hop slot pairs
_N_TOTAL_CHIPS = _PREAMBLE_CHIPS + _N_CODED   # 176: 32 preamble + 144 data

WAKEUP_GAP = 0.4                   # s silence after wake-up tones (CMRE JANUS_WUT_GAP)
DEFAULT_DOPPLER_MAX_SPEED = 5.0    # m/s search half-range (CMRE, external:parameters.c:63)

#: Total tapered fraction of a chip under ``window='tukey'``: 2.5 % at each
#: end, the standard's option (Potter et al. 2014, §II.I), the ratio the CMRE
#: reference's Tukey window takes (external:defaults.h:55
#: ``JANUS_TUKEY_RATIO``). :func:`scipy.signal.windows.tukey` is that window
#: (external:utils/tukey_window.c, equal to rounding).
# The reference modulator tapers each chip differently: a Hamming half-window
# over lt/16 samples (6.25 %) at each end, from 0.08 rather than 0
# (external:modulator.c:78-90). Neither window setting is sample-identical to
# it; they differ only over the outer few percent of each chip.
_TUKEY_RATIO = 0.05
# Maximum-likelihood Doppler bank (_estimate_doppler): scales per grid, the
# coarse start-offset step and the fine offset half-width (samples).
_ML_SCALE_STEPS = 21
_ML_OFFSET_STEP = 3
_ML_FINE_OFFSETS = 3

# GO-CFAR preamble detector (CMRE chips_alignment + go_cfar, batch form). Values
# read from the janus-c reference: external:defaults.h:63,
# external:parameters.c:65, external:rx.c:301, external:rx.c:407,
# external:rx.c:413.
_CHIP_OVERSAMPLING = 4             # JANUS_PREAMBLE_CHIP_OVERSAMPLING
_CFAR_THRESHOLD = 2.5              # params->detection_threshold
_CFAR_WINDOW_CORRECTION = 0.1538   # window_correction leading factor
# 116 chips, not the C implementation's 64. Two terms set the minimum:
# janus_modulate(wakeup=True) emits 12 wake-up chips + a 0.4 s gap (64
# chips at the initial band) = 76 chips BEFORE the preamble, and the
# 32-chip alignment sum reaches forward, so the statistic ramps up — and
# the CFAR threshold can trip — as much as 31 chips BEFORE the first
# wake-up sample. The argmax window past the first crossing must therefore
# cover 76 + 31 = 107 chips (+9 margin), or the preamble peak sits beyond
# the window and the round trip fails with crc_ok=False.
_CFAR_CHANNEL_SPREAD = 116         # chips past first detection (x oversampling in C)
_CFAR_MOV_AVG_TIME = 0.150         # s training-window length floor

#: Frame samples one block of the chips-alignment frame matrix holds, so the
#: Goertzel bank runs over a long recording in bounded memory: the frames
#: overlap (a window every quarter chip), and gathering them all at once
#: copied about three times the recording.
_ALIGN_BLOCK_SAMPLES = 1 << 22


# Frequency-hop generator (CMRE reference: primitives table entry for 13 slots).
# nblock = Bw / (FSw * 2) = 13 for every JANUS band, so alpha/q are universal.
_FH_ALPHA = 2
_FH_Q = _N_SLOTS                    # = 13

# 32-chip detection/synchronisation preamble (CMRE JANUS_32_CHIP_SEQUENCE,
# external:defaults.h:61): a 31-chip m-sequence plus one trailing 0. Potter
# et al. 2014 sec. H prints a different 31-bit pattern; the janus-c value is
# the one this module follows, because it is what the reference modem emits
# and decodes.
_PREAMBLE_WORD = 0xAEC7CD20
FH_PREAMBLE_BITS = np.array(
    [(_PREAMBLE_WORD >> (31 - i)) & 1 for i in range(32)], dtype=int)


def _hop_index(idx, alpha=_FH_ALPHA, q=_FH_Q):
    """CMRE ``janus_hop_index`` (janus-c ``hop_index.c``): Galois-field FH slot for chip
    ``idx`` (0..q-1); ``q = 13, alpha = 2`` is ``primitive.c``'s table entry for 13 blocks."""
    u1 = -(-(idx + 1) // ((q - 1) * q))          # ceil((idx+1) / ((q-1)*q))
    u2 = idx // (q - 1)
    gp = (idx % (q - 1)) + 1
    b = pow(alpha, gp, q)
    return (b * (u1 + u2 * b)) % q


# Standard JANUS frequency-hop sequence (bit-exact to the CMRE reference).
FH_SEQUENCE = np.array([_hop_index(i) for i in range(256)], dtype=int)


def _crc8(bits):
    """JANUS CRC-8 (CCITT ``x^8 + x^2 + x + 1``, init 0) over a bit array -> 8 bits."""
    reg = 0
    for b in np.asarray(bits, dtype=int).ravel():
        reg ^= (int(b) & 1) << 7          # XOR data bit into the MSB, then shift
        if reg & 0x80:
            reg = ((reg << 1) ^ 0x07) & 0xFF
        else:
            reg = (reg << 1) & 0xFF
    out = [(reg >> (7 - i)) & 1 for i in range(8)]
    return np.array(out, dtype=int)


@dataclass(eq=False)
class JanusPacket(FieldsRepr, CarrierExport):
    """A baseline 64-bit JANUS packet (STANAG 4748).

    ``to_dict`` / ``from_dict`` rebuild it through the constructor;
    ``to_xarray`` / ``to_netcdf`` carry the fields as JSON.

    Parameters
    ----------
    class_id : int, optional
        Class user identifier, ``0..255``; 16 is the NATO JANUS reference.
        Default is 16.
    app_type : int, optional
        Application type, ``0..63``. Default is 0.
    app_data : ndarray, optional
        The 34-bit Application Data Block, 0/1, defined per class and type;
        34 zeros when not given.
    mobility : int, optional
        One-bit flag. Default is 0.
    schedule : int, optional
        One-bit flag. Default is 0.
    tx_rx : int, optional
        One-bit flag. Default is 1.
    forward : int, optional
        One-bit flag. Default is 0.

    See Also
    --------
    janus_transmit : A packet to a waveform.
    janus_receive : A waveform to a packet.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = comms.JanusPacket(class_id=16, app_type=1)
    >>> q, crc_ok = comms.JanusPacket.from_bits(p.to_bits())
    >>> q == p, crc_ok
    (True, True)
    """

    class_id: int = 16                 # 16 = NATO JANUS reference implementation
    app_type: int = 0                  # 0 = Emergency (per class 16)
    app_data: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=int))
    mobility: int = 0
    schedule: int = 0
    tx_rx: int = 1
    forward: int = 0

    def __eq__(self, other):
        """Field-wise equality, with ``app_data`` compared element-wise.

        Hand-written because ``app_data`` is an ndarray: the generated
        ``__eq__`` compares the field tuples, which puts an array inside a
        ``bool()`` and raises "The truth value of an array with more than one
        element is ambiguous" — so the first assertion a codec user writes,
        ``JanusPacket.from_bits(p.to_bits())[0] == p``, could not be written
        at all. Field-wise rather than ``to_bits()``-based so two packets
        differing only outside the 64 encoded bits still compare unequal.

        Defining ``__eq__`` in a class body is also what makes the class
        unhashable — Python sets ``__hash__`` to ``None`` for it — which is
        the contract wanted here, since the packet is mutable and
        ``app_data`` is an ndarray. No explicit ``__hash__ = None`` is needed;
        adding a real one would make a mutable object usable as a dict key.
        """
        if not isinstance(other, JanusPacket):
            return NotImplemented
        return (
            self.class_id == other.class_id
            and self.app_type == other.app_type
            and self.mobility == other.mobility
            and self.schedule == other.schedule
            and self.tx_rx == other.tx_rx
            and self.forward == other.forward
            and np.array_equal(np.asarray(self.app_data),
                               np.asarray(other.app_data))
        )

    def to_bits(self):
        """Encode to the 64-bit packet: 56 payload bits and an 8-bit CRC.

        Returns
        -------
        ndarray of int
            The 64 bits.

        Raises
        ------
        ConfigurationError
            Without a code: a ``class_id`` outside ``0..255``, an
            ``app_type`` outside ``0..63``, ``app_data`` not 34 bits of 0/1, a flag
            not 0/1.
        """
        if not 0 <= self.class_id < 256:
            raise ConfigurationError(
                f"JanusPacket: class_id must be 0..255; got {self.class_id!r}.")
        if not 0 <= self.app_type < 64:
            raise ConfigurationError(
                f"JanusPacket: app_type must be 0..63; got {self.app_type!r}.")
        for name in ("mobility", "schedule", "tx_rx", "forward"):
            if getattr(self, name) not in (0, 1):
                raise ConfigurationError(
                    f"JanusPacket: {name} is a one-bit flag, 0 or 1; got "
                    f"{getattr(self, name)!r}.")
        adb = np.asarray(self.app_data).ravel()
        if adb.size != 34:
            raise ConfigurationError(
                f"JanusPacket: app_data must be 34 bits; got {adb.size}.")
        if not np.all((adb == 0) | (adb == 1)):
            raise ConfigurationError(
                f"JanusPacket: app_data must hold bits, 0 or 1; got values "
                f"{sorted(set(adb.tolist()) - {0, 1})[:5]}.")
        adb = adb.astype(int)
        bits = np.concatenate([
            _int_bits(JANUS_VERSION, 4),
            [self.mobility & 1, self.schedule & 1, self.tx_rx & 1, self.forward & 1],
            _int_bits(self.class_id, 8),
            _int_bits(self.app_type, 6),
            adb,
        ]).astype(int)                                 # 56 bits
        return np.concatenate([bits, _crc8(bits)])     # 64 bits

    @classmethod
    def from_bits(cls, bits64):
        """Decode a 64-bit packet.

        Parameters
        ----------
        bits64 : array_like of int
            The 64 packet bits.

        Returns
        -------
        packet : JanusPacket
            The fields.
        crc_ok : bool
            Whether the CRC-8 over the first 56 bits matches the last 8.

        Raises
        ------
        ConfigurationError
            Without a code: not 64 bits.

        Warns
        -----
        IOWarning
            A valid CRC on a packet version other than 3.
        """
        b = np.asarray(bits64, dtype=int).ravel()
        if b.size != 64:
            raise ConfigurationError(
                f"JanusPacket.from_bits: need exactly 64 bits; got {b.size}.")
        version = _bits_int(b[0:4])
        crc_ok = np.array_equal(_crc8(b[:56]), b[56:64])
        if version != 3 and crc_ok:
            # The warning fires only when the CRC vouches for the bits: on a
            # failed decode the version field is as garbled as the rest, and
            # a version-mismatch claim would point away from the real failure
            # (crc_ok=False already reports it).
            warnings.warn(
                f"JanusPacket.from_bits: packet version {version} != 3 "
                f"(the only version this codec implements); field layout "
                f"may not match.",
                IOWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
        pkt = cls(
            class_id=_bits_int(b[8:16]),
            app_type=_bits_int(b[16:22]),
            app_data=b[22:56].copy(),
            mobility=int(b[4]), schedule=int(b[5]),
            tx_rx=int(b[6]), forward=int(b[7]),
        )
        return pkt, crc_ok


def _int_bits(value, n):
    return np.array([(int(value) >> (n - 1 - i)) & 1 for i in range(n)], dtype=int)


def _bits_int(bits):
    v = 0
    for b in np.asarray(bits, dtype=int).ravel():
        v = (v << 1) | int(b)
    return v


def _interleave_perm():
    """Depth-13 interleaver permutation over the 144 coded symbols (``out[i]=conv[perm[i]]``),
    janus-c ``interleave.c``: ``perm[i] = (perm[i-1] + q) % n`` with
    ``q = janus_interleave_q(144) = 13``."""
    return (np.arange(_N_CODED) * _INTERLEAVE_DEPTH) % _N_CODED


def janus_encode(bits64):
    """Encode the 64 baseline-packet bits to the 144 coded, interleaved channel symbols.

    Parameters
    ----------
    bits64 : array_like of int
        The 64 packet bits, 0/1.

    Returns
    -------
    ndarray of int
        144 channel symbols, 0/1.

    Raises
    ------
    ConfigurationError
        Without a code: bits not 0/1, not 64 bits.

    See Also
    --------
    janus_decode : The inverse.
    janus_modulate : Encodes and modulates.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = comms.JanusPacket(class_id=16, app_type=1).to_bits()
    >>> comms.janus_encode(bits).size
    144
    """
    b = _require_binary_bits("janus_encode", bits64)
    if b.size != 64:
        raise ConfigurationError(
            f"janus_encode: need exactly 64 packet bits; got {b.size}.")
    # The package's own rate-1/2 encoder with the reversed CMRE generators is
    # the JANUS code: ``conv_encode`` zero-flushes K-1 bits, so 64 + 8 input
    # bits give 2*72 = 144 coded symbols. Only the depth-13 interleaver below
    # is JANUS's own.
    conv = conv_encode(b, polys=(_G_HI, _G_LO), constraint_length=_CONV_K)
    return conv[_interleave_perm()]


def janus_decode(symbols144):
    """Viterbi-decode 144 channel symbols to the 64 packet bits.

    Parameters
    ----------
    symbols144 : array_like of int
        The 144 detected channel symbols, 0/1.

    Returns
    -------
    ndarray of int
        The 64 packet bits.

    Raises
    ------
    ConfigurationError
        Without a code: not 144 symbols.

    See Also
    --------
    janus_encode : The encoder.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = comms.JanusPacket(class_id=16, app_type=1).to_bits()
    >>> bool(np.array_equal(comms.janus_decode(comms.janus_encode(bits)), bits))
    True
    """
    y = np.asarray(symbols144, dtype=int).ravel()
    if y.size != _N_CODED:
        raise ConfigurationError(
            f"janus_decode: need exactly {_N_CODED} symbols; got {y.size}.")
    conv = np.empty(_N_CODED, dtype=int)
    conv[_interleave_perm()] = y                       # de-interleave
    # The package's one Viterbi decoder, given the same reversed generators the
    # encoder used. It rebuilds its branch table per call (about 3.8 ms per
    # packet), which is affordable because janus_decode runs once per packet,
    # not per candidate alignment.
    return viterbi_decode(conv, polys=(_G_HI, _G_LO), constraint_length=_CONV_K)[:_N_INFO]


def _decode_soft(soft144):
    """144 soft channel symbols -> 64 packet bits: :func:`janus_decode` for
    symbols that carry their confidence.

    ``soft144[i]`` lies in ``[-1, 1]``: its sign is the hard decision
    (positive for a 1), its magnitude how far the chip favoured that tone,
    and 0 is an erasure. The decoder minimises the correlation metric, the
    cost of a branch being minus the agreement of its coded word (as +/-1)
    with the two soft symbols of the step. That is the metric of the CMRE
    reference's Viterbi decoder, which charges a hypothesised 1 the distance
    of the soft symbol from full scale and a hypothesised 0 its distance
    from zero (external:viterbi.c:113-116), here without the reference's
    quantisation of the symbol to 8 bits (external:demodulator.c:175,
    external:rx.c:311). On symbols that are all +/-1 it selects the path
    :func:`janus_decode` does: the cost is then the Hamming distance,
    scaled and shifted.
    """
    conv = np.empty(_N_CODED)
    conv[_interleave_perm()] = soft144                 # de-interleave
    pairs = conv.reshape(-1, 2)
    n_states = 1 << (_CONV_K - 1)
    # The trellis coding.viterbi_decode builds: state s is reached from 2s
    # and 2s + 1 (mod n_states), on the input bit that is the top bit of s.
    states = np.arange(n_states)
    prev0 = (states << 1) & (n_states - 1)
    prev1 = prev0 | 1
    bit_in = states >> (_CONV_K - 2)

    def cost(prev):
        # The encoder register on the transition prev -> s, newest bit
        # first; each generator's output bit is the parity of its taps.
        register = (bit_in << (_CONV_K - 1)) | prev
        word = np.stack([np.bitwise_count(register & g) & 1
                         for g in (_G_HI, _G_LO)], axis=1)
        return -pairs @ (2.0 * word - 1.0).T

    bits = viterbi_from_branch_metrics(
        cost(prev0), cost(prev1), prev0, prev1, n_states,
        lambda state: (state >> (_CONV_K - 2)) & 1)
    return bits[:_N_INFO]


def _band_params(fc, bandwidth):
    """Return ``(freq_min, fsw)`` for a JANUS band (FSw = Bw/26)."""
    fsw = bandwidth / (2 * _N_SLOTS)            # 26 slots
    freq_min = fc - bandwidth / 2
    return freq_min, fsw


def _require_janus_band(fc, bandwidth, chip_duration, who):
    """``(fc, bandwidth, chip_duration)`` as floats, refused unless the band
    and the chip can carry a packet: ``fc`` and ``bandwidth`` finite and
    > 0, the lowest tone ``fc - bandwidth/2`` above 0 Hz, and a given
    ``chip_duration`` finite and > 0 (``None`` stays ``None``, one over the
    tone spacing). A zero or negative chip builds an empty waveform, and a
    band reaching 0 Hz has tones at no or negative frequency."""
    fc = require_positive_finite_scalar(fc, who, "fc", " Hz")
    bandwidth = require_positive_finite_scalar(bandwidth, who, "bandwidth",
                                               " Hz")
    if fc - bandwidth / 2 <= 0.0:
        raise ConfigurationError(
            f"{who}: a {bandwidth:g} Hz band centred on {fc:g} Hz starts at "
            f"{fc - bandwidth / 2:g} Hz, at or below 0 Hz, where no tone "
            f"can sit.",
            remediation=f"Narrow bandwidth below {2 * fc:g} Hz, or raise fc.")
    if chip_duration is not None:
        chip_duration = require_positive_finite_scalar(
            chip_duration, who, "chip_duration", " s")
    return fc, bandwidth, chip_duration


def _chip_bounds(n_chips, chip_duration, sample_rate):
    """Per-chip sample edges with the chip duration tracked at sub-sample precision.

    The CMRE reference places chip ``k`` at ``[round(k*cd*sample_rate), round((k+1)*cd*sample_rate))``
    rather than a fixed integer length, so chip boundaries never drift when
    ``cd*sample_rate`` is non-integer (e.g. 6.25 ms at 44.1 kHz = 275.625 samples).
    """
    return np.round(np.arange(n_chips + 1) * chip_duration * sample_rate).astype(int)


def _tone_freq(fh_index, bit, freq_min, fsw):
    """Tone frequency for a hop index + data bit (STANAG 4748 Table III, evenly spaced)."""
    return freq_min + (2 * int(fh_index) + int(bit)) * fsw


def _require_band_sampled(sample_rate, fc, bandwidth, who, consequence):
    """Refuse a ``sample_rate`` whose Nyquist frequency lies below the band
    edge ``fc + bandwidth/2``, saying what aliasing does there."""
    if sample_rate < 2 * (fc + bandwidth / 2):
        raise ConfigurationError(
            f"{who}: the band edge fc + bw/2 = {fc + bandwidth / 2:g} Hz "
            f"is above the Nyquist frequency sample_rate/2 = "
            f"{sample_rate / 2:g} Hz, so {consequence}; require "
            f"sample_rate >= {2 * (fc + bandwidth / 2):g} Hz.")


def _require_hop_sequence(hop_sequence, who):
    """Validate a hop sequence and return it as an int array.

    A JANUS band holds ``_N_SLOTS`` = 13 slot pairs, so a hop index outside
    ``0..12`` places its chip at ``freq_min + (2*fh + bit)*FSw``, outside the band
    the receiver searches — the waveform comes back the documented length and
    the tones are simply somewhere else. The modulator reads
    ``_N_TOTAL_CHIPS`` = 176 entries, so a shorter sequence indexes past its
    own end.
    """
    fh = np.asarray(hop_sequence, dtype=int)
    if fh.ndim != 1 or fh.size < _N_TOTAL_CHIPS:
        raise ConfigurationError(
            f"{who}: hop_sequence must be a 1-D sequence of at least "
            f"{_N_TOTAL_CHIPS} hop indices ({_PREAMBLE_CHIPS} preamble + "
            f"{_N_CODED} data chips); got shape {fh.shape}.")
    bad = (fh[:_N_TOTAL_CHIPS] < 0) | (fh[:_N_TOTAL_CHIPS] >= _N_SLOTS)
    if np.any(bad):
        raise ConfigurationError(
            f"{who}: hop_sequence hop indices must be in 0..{_N_SLOTS - 1} — a "
            f"JANUS band holds {_N_SLOTS} slot pairs and index k transmits at "
            f"freq_min + (2k + bit)*FSw, so a larger index puts the chip outside "
            f"the band. Got {int(np.count_nonzero(bad))} out-of-range "
            f"value(s) of {_N_TOTAL_CHIPS}, first "
            f"{int(fh[:_N_TOTAL_CHIPS][bad][0])} at index "
            f"{int(np.flatnonzero(bad)[0])}.")
    return fh


def _preamble_tones(fh, freq_min, fsw):
    """The 32 tone frequencies the preamble actually transmits, in chip order."""
    return np.array([_tone_freq(fh[k], FH_PREAMBLE_BITS[k], freq_min, fsw)
                     for k in range(_PREAMBLE_CHIPS)])


def janus_modulate(bits64, *, sample_rate, fc=FC_INITIAL, bandwidth=BW_INITIAL,
                   chip_duration=None, hop_sequence=None, window='boxcar',
                   wakeup=False):
    """The real FH-BFSK JANUS waveform of a 64-bit packet.

    ``[wake-up tones][32-chip preamble][144 data chips]``, each chip a tone set
    by the hop index and the bit; already in the acoustic band.

    Parameters
    ----------
    bits64 : array_like of int
        The 64 packet bits, 0/1.
    sample_rate : float
        Sample rate, Hz, at least ``2*(fc + bandwidth/2)``; above it with
        ``wakeup``.
    fc : float, optional
        Band centre frequency, Hz; the JANUS initial band. Default is 11520.0.
    bandwidth : float, optional
        Bandwidth, Hz; the tone spacing is ``bandwidth/26``. Default is 4160.0.
    chip_duration : float, optional
        Chip duration, s. Default is None: one over the tone spacing, 6.25 ms
        in the initial band.
    hop_sequence : array_like of int, optional
        Frequency-hop indices, each in ``0..12``, at least 176. Default is None:
        the JANUS sequence.
    window : {'boxcar', 'tukey', None}, optional
        Chip envelope: the standard's square chip, or 5 % tapered cosine;
        None means ``'boxcar'``. Default is ``'boxcar'``.
    wakeup : bool, optional
        Prepend the three wake-up tones. Default is False.

    Returns
    -------
    ndarray
        The real passband waveform.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``, ``fc``, ``bandwidth``, ``chip_duration``);
        ``frequency.above_nyquist`` (with ``wakeup``, a band edge at
        ``sample_rate/2``); without
        a code: an unknown ``window``, a band reaching 0 Hz, a band edge
        ``fc + bandwidth/2`` above ``sample_rate/2``, a ``hop_sequence`` too short
        or out of ``0..12``, bits not 0/1, not 64
        bits.

    See Also
    --------
    janus_demodulate : The receiver.
    janus_transmit : From a :class:`JanusPacket`.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = comms.JanusPacket(class_id=16, app_type=1).to_bits()
    >>> comms.janus_modulate(bits, sample_rate=48000.0).size
    52800
    """
    if window not in (None, 'boxcar', 'tukey'):
        raise ConfigurationError(
            f"janus_modulate: window must be 'boxcar' (the standard's "
            f"nominal square chips; None derives it) or 'tukey' (5 % "
            f"tapered-cosine chips); got {window!r}.")
    sample_rate = require_positive_finite_scalar(
        sample_rate, "janus_modulate", "sample_rate", " Hz")
    fc, bandwidth, chip_duration = _require_janus_band(
        fc, bandwidth, chip_duration, "janus_modulate")
    if wakeup:
        # The top wake-up tone sits ON the band edge, so the band-edge rule
        # below admits it at exactly Nyquist, where it is sampled twice a
        # cycle and carries no phase.
        require_below_nyquist(fc + bandwidth / 2, sample_rate,
                              "janus_modulate",
                              "the top wake-up tone fc + bandwidth/2",
                              "the tone is degenerate (two samples a cycle)")
    _require_band_sampled(sample_rate, fc, bandwidth, "janus_modulate",
                          "the tones alias")
    sym = janus_encode(bits64)
    freq_min, fsw = _band_params(fc, bandwidth)
    chip_duration = 1.0 / fsw if chip_duration is None else chip_duration
    fh = (FH_SEQUENCE if hop_sequence is None else
          _require_hop_sequence(hop_sequence, "janus_modulate"))
    fs = float(sample_rate)
    bounds = _chip_bounds(_N_TOTAL_CHIPS, chip_duration, fs)

    chips = []
    if wakeup:
        # Each wake-up tone lasts four BASELINE chips, 4/FSw: a dyadic chip
        # duration set through `chip_duration` stretches the preamble and the data but
        # "does not affect wake-up tones" (Potter et al. 2014, sec. G).
        n_wakeup = int(round(4 * fs / fsw))
        for wf in (fc - bandwidth / 2, fc, fc + bandwidth / 2):
            chips.append(np.cos(2 * np.pi * wf * np.arange(n_wakeup) / fs))
        chips.append(np.zeros(int(round(WAKEUP_GAP * fs))))

    # 32 preamble chips (hops fh[0:32], bits FH_PREAMBLE_BITS) + 144 data chips.
    chip_bits = np.concatenate([FH_PREAMBLE_BITS, sym])
    for k in range(_N_TOTAL_CHIPS):
        f = _tone_freq(fh[k], chip_bits[k], freq_min, fsw)
        n = bounds[k + 1] - bounds[k]
        t = np.arange(n) / fs
        win = (_sig_windows.tukey(n, _TUKEY_RATIO) if window == 'tukey'
               else 1.0)
        chips.append(np.cos(2 * np.pi * f * t) * win)
    return np.concatenate(chips)


def _chip_energy(seg, freq, sample_rate):
    """Non-coherent energy at ``freq`` over a chip segment (single-bin DFT)."""
    n = np.arange(seg.size)
    return np.abs(np.sum(seg * np.exp(-2j * np.pi * freq * n / sample_rate)))


def _canonical_fs(chip_duration, sample_rate):
    """Sample rate giving an integer, oversampling-aligned chip length.

    Returns ``(samples_per_chip, fs_c)`` with ``samples_per_chip`` a multiple of
    the chip oversampling (so column hops are integers). A recording is resampled
    to ``fs_c`` once up front; everything downstream then assumes integer chips.
    """
    m = _CHIP_OVERSAMPLING * int(round(chip_duration * sample_rate / _CHIP_OVERSAMPLING))
    return m, m / chip_duration


def _resample(x, scale):
    """Time-scale ``x`` by ``scale`` (>1 lengthens) via linear interpolation.

    Linear interpolation, not :func:`~uacpy.comms.compensate_doppler`'s FFT
    resample, for the Doppler step: the two decode as well as each other.
    Measured with :func:`_estimate_doppler` supplying ``scale``, on packets
    of the default window at 48 kHz, each exactly Doppler-shifted by
    ``a = v/1540`` and searched at ``sound_speed=1540``, -12, -9 and -6 dB
    in-band SNR, -5 to +5 m/s, 16 seeds (528 records, each decoded by both):
    336 CRC-valid and correct decodes here against 338 for the FFT resample,
    2 records decoded by this one only and 4 by the FFT only (two-sided sign
    test p = 0.69).
    """
    if scale == 1.0:
        return x
    n_new = _resampled_size(x.size, scale)
    return np.interp(np.linspace(0.0, x.size - 1, n_new), np.arange(x.size), x)


def _resampled_size(n, scale):
    """Samples :func:`_resample` turns ``n`` samples into at ``scale``."""
    return n if scale == 1.0 else max(1, int(round(n * scale)))


def _resample_stretch(x, scale, lo, hi):
    """Samples ``lo:hi`` of ``_resample(x, scale)``, equal to them bit for
    bit, interpolated from only the part of ``x`` they fall between — so a
    decoder resamples the stretch of a long recording it reads, not the
    whole recording."""
    if scale == 1.0:
        return x[lo:hi]
    n_new = _resampled_size(x.size, scale)
    lo, hi = max(0, lo), min(n_new, hi)
    if hi <= lo:
        return x[:0]
    # The positions np.linspace(0, x.size - 1, n_new) holds: k * step, and
    # the last one exactly x.size - 1.
    pos = np.arange(lo, hi) * ((x.size - 1) / max(n_new - 1, 1))
    if hi == n_new and n_new > 1:
        pos[-1] = x.size - 1
    first = int(pos[0])
    end = min(x.size, int(pos[-1]) + 2)
    return np.interp(pos, np.arange(first, end), x[first:end])


def _column_samples(chip_duration, sample_rate):
    """Samples between two columns of the chips-alignment statistic: a
    quarter chip (``_CHIP_OVERSAMPLING`` columns per chip)."""
    return int(round(chip_duration * sample_rate / _CHIP_OVERSAMPLING))


def _chips_alignment(x, sample_rate, freq_min, fsw, fh, chip_duration, max_speed,
                     sound_speed):
    """CMRE chips-alignment detection statistic (Goertzel bank, batch form).

    For every quarter-chip column, a Hamming-windowed single-bin DFT (Goertzel) is
    taken at each preamble tone over a Doppler-shrunk window; a 2-point max filter
    across columns absorbs sub-chip timing, and the magnitudes one chip apart are
    summed over the 32-chip preamble pattern. Returns ``(statistic, hop_samples)``.
    """
    chip = chip_duration * sample_rate
    hstep = _column_samples(chip_duration, sample_rate)
    tones = _preamble_tones(fh, freq_min, fsw)
    # Goertzel window length, from CMRE external:chips_alignment.c:143-144
    # (which hard-codes 1540 m/s where this reads ``sound_speed``). At
    # ``max_speed = 0`` it reduces to exactly one chip, ``cd*sample_rate``; widening the
    # Doppler search, or moving to a band with higher tones, shortens it below
    # a chip so the window still fits within one Doppler-scaled chip. The floor
    # holds it at 3/4 chip, the reference's lower bound on the DFT length.
    # The operand is the highest PASSBAND preamble tone (13 440 Hz in the
    # initial band: freq_min + 25 * fsw), because this detector runs on the
    # passband record; the reference detects on the down-converted stream
    # and feeds the same formula the highest BASEBAND slot offset (+1920 Hz,
    # external:rx.c:329-332). At 5 m/s that is 0.78 chip here against 0.96 chip
    # there (~44 Hz of tone drift over a chip against a ~800 Hz Hamming
    # main lobe), a marginal difference that every detection statistic
    # nevertheless depends on.
    gf = int(np.floor(sample_rate * (sound_speed * chip_duration)
                      / ((chip_duration * float(tones.max()) + 1) * max_speed
                         + sound_speed)))
    gf = max(gf, int(0.75 * chip))
    if x.size < gf + hstep:
        return None, hstep
    ref = np.hamming(gf)[:, None] * np.exp(
        -2j * np.pi * np.outer(np.arange(gf), tones) / sample_rate)
    # Per-column normalisation applied before the max filter and the sum, as in
    # external:chips_alignment.c:276, so ``stat`` is the mean per-chip tone
    # magnitude.
    frames = sliding_window_view(x, gf)[::hstep]
    mag = np.empty((frames.shape[0], tones.size))
    block = max(1, _ALIGN_BLOCK_SAMPLES // gf)
    for a in range(0, frames.shape[0], block):
        mag[a:a + block] = np.abs(frames[a:a + block] @ ref)
    mag /= _PREAMBLE_CHIPS
    mag = np.maximum(mag[:-1], mag[1:])                       # 2-point max filter
    nstat = mag.shape[0] - _CHIP_OVERSAMPLING * (_PREAMBLE_CHIPS - 1)
    if nstat <= 0:
        return None, hstep
    cols = (np.arange(nstat)[:, None]
            + _CHIP_OVERSAMPLING * np.arange(_PREAMBLE_CHIPS)[None, :])
    stat = mag[cols, np.arange(_PREAMBLE_CHIPS)[None, :]].sum(axis=1)
    return stat, hstep


def _cfar_window_correction(m):
    """Right-window self-contamination weight ``w`` for a training window of ``m`` cells.

    ``external:rx.c:413`` passes
    ``0.1538 * fmin((n_chips + dmod_chip_count) / (step_length // 4), 1)`` to
    ``janus_go_cfar_new``, whose ``external:go_cfar.c:327`` scales it by the
    training-window length ``hn - hg == step_length``. The weight is therefore
    proportional to ``m``: 16.0 at the initial band, not 0.1538.
    """
    return _CFAR_WINDOW_CORRECTION * m * min(_N_TOTAL_CHIPS / (m // 4), 1.0)


def _go_cfar(stat, chip_duration):
    """Greatest-Of CFAR detection on the chips-alignment statistic (CMRE go_cfar).

    Adaptive threshold from guard-separated left/right training windows.
    Returns ``(column, crossed)``: the column of the peak within one
    channel-spread past the first threshold crossing and ``True``, or, when
    nothing crosses, the argmax column and ``False`` (the fallback the
    reference does not have: it decodes only after a crossing).
    """
    if stat.size == 0:
        return None, False
    if stat.size < 2:
        return int(np.argmax(stat)), False
    mov_avg = max(_CFAR_MOV_AVG_TIME, 2 * _N_SLOTS * chip_duration)
    m = int(np.floor(_CHIP_OVERSAMPLING * mov_avg / chip_duration))      # training half (cols)
    hg = _CHIP_OVERSAMPLING                                   # half guard
    hn = m + hg
    w = _cfar_window_correction(m)
    n = stat.size
    # Reflect-pad the statistic so edge cells get a representative (not zero-biased)
    # training background, preserving CFAR's constant-false-alarm behaviour near the
    # clip boundaries; the streaming reference always has real stream context here.
    csum = np.concatenate([[0.0], np.cumsum(np.pad(stat, hn, mode="reflect"))])
    spread = _CFAR_CHANNEL_SPREAD * _CHIP_OVERSAMPLING
    # Detection floor relative to the statistic's own peak (an absolute floor
    # made crossing depend on the recording's amplitude scale: a quiet but
    # clean packet fell to the argmax fallback while a loud noise floor
    # crossed). All-zero statistic -> floor 0, nothing crosses, argmax below.
    z_floor = 1e-9 * float(np.max(stat))
    first = None
    for i in range(n):
        # The +hn offsets map stat index i onto the reflect-padded csum. In stat
        # coordinates the two training windows are [i-hn, i-hg) and [i+hg, i+hn):
        # m cells each, held off the cell under test by the hg-wide guard.
        z = stat[i]
        left = csum[(i - hg) + hn] - csum[(i - hn) + hn]
        right = csum[(i + hn) + hn] - csum[(i + hg) + hn]
        z_go = max(left, right - z * w) * _CFAR_THRESHOLD / m
        if z > z_go and z > z_floor:
            first = i
            break
    if first is None:
        return int(np.argmax(stat)), False
    return first + int(np.argmax(stat[first:min(first + spread, n)])), True


def _detect(x, sample_rate, freq_min, fsw, fh, chip_duration, max_speed,
            sound_speed):
    """``(start, statistic, crossed)``: the preamble start sample in ``x``
    (assumed already at the canonical rate), the chips-alignment statistic,
    and whether GO-CFAR crossed its threshold (``False``: the argmax
    fallback placed the start)."""
    stat, hstep = _chips_alignment(x, sample_rate, freq_min, fsw, fh,
                                   chip_duration, max_speed, sound_speed)
    if stat is None:
        return None, stat, False
    m0, crossed = _go_cfar(stat, chip_duration)
    if m0 is None:
        return None, stat, False
    coarse = m0 * hstep
    tones = _preamble_tones(fh, freq_min, fsw)
    rel = _chip_bounds(_PREAMBLE_CHIPS, chip_duration, sample_rate)
    best, start = -1.0, coarse
    for s in range(max(coarse - 2 * hstep, 0), coarse + 2 * hstep):
        if s + rel[-1] > x.size:
            break
        tot = sum(_chip_energy(x[s + rel[k]:s + rel[k + 1]], tones[k], sample_rate)
                  for k in range(_PREAMBLE_CHIPS))
        if tot > best:
            best, start = tot, s
    return start, stat, crossed


def _near_bounds(guess, n, sample_rate, chip_duration):
    """``(lo, hi)``: the stretch of an ``n``-sample record that holds what
    the detector reads about a preamble starting near sample ``guess``.

    That is the GO-CFAR training and guard windows either side
    (:func:`_go_cfar`), the 32-chip preamble, the channel spread past a first
    crossing over which the peak is taken, and a chip of margin for the
    start refinement."""
    chip = chip_duration * sample_rate
    mov_avg = max(_CFAR_MOV_AVG_TIME, 2 * _N_SLOTS * chip_duration)
    side = int(np.ceil(mov_avg * sample_rate + 2 * chip))
    ahead = int(np.ceil(max(_PREAMBLE_CHIPS, _CFAR_CHANNEL_SPREAD) * chip))
    return max(0, int(guess) - side), min(n, int(guess) + ahead + side)


def _detect_near(x, guess, sample_rate, freq_min, fsw, fh, chip_duration,
                 max_speed, sound_speed):
    """:func:`_detect` on the stretch of ``x`` around sample ``guess`` that
    :func:`_near_bounds` gives, returning the start in ``x``'s own samples
    (``None`` when not found) — so a long recording is not scanned a second
    time."""
    lo, hi = _near_bounds(guess, x.size, sample_rate, chip_duration)
    start = _detect(x[lo:hi], sample_rate, freq_min, fsw, fh, chip_duration,
                    max_speed, sound_speed)[0]
    return None if start is None else lo + start


class JanusDetection(PlottedResult,
                     namedtuple("JanusDetection", "start statistic")):
    """What :func:`janus_detect` returns: the preamble ``start`` and the statistic searched.

    Unpacks as ``start, statistic``; ``plot()`` draws the statistic against
    ``times`` with :func:`~uacpy.plot.plot_sync_metric`.

    Parameters
    ----------
    start : int or None
        Sample index of the preamble in the recording; None when it is too
        short for the detector.
    statistic : ndarray or None
        The chips-alignment statistic, one value per quarter-chip column.
    times : ndarray, optional
        Time each column's frame begins, s from the first sample. Default is
        None.
    detected : bool, optional
        Whether the GO-CFAR threshold was crossed; False when ``start`` is the
        argmax. Default is None.

    See Also
    --------
    janus_detect : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = comms.JanusPacket(class_id=16, app_type=1).to_bits()
    >>> x = comms.janus_modulate(bits, sample_rate=48000.0)
    >>> rec = np.r_[np.zeros(4800), x, np.zeros(4800)]
    >>> det = comms.janus_detect(rec, 48000.0)
    >>> det.start, det.detected
    (4800, True)
    """

    _attrs = ("times", "detected")
    _plotter = "plot_sync_metric"

    def __new__(cls, start, statistic, *, times=None, detected=None):
        self = super().__new__(cls, start, statistic)
        self.times = None if times is None else np.asarray(times, dtype=float)
        self.detected = None if detected is None else bool(detected)
        return self

    def _field_units(self):
        return {"start": "", "statistic": None}


def janus_detect(waveform, sample_rate, fc=FC_INITIAL, bandwidth=BW_INITIAL,
                 chip_duration=None, hop_sequence=None, doppler_max_speed=None,
                 sound_speed=None):
    """Locate the 32-chip preamble with the CMRE Goertzel-bank and GO-CFAR detector.

    A start is returned on any recording long enough, the argmax when nothing
    crosses the threshold; decode it to tell a packet from noise.

    Parameters
    ----------
    waveform : array_like
        The real passband recording.
    sample_rate : float
        Sample rate of the recording, Hz, at least ``2*(fc + bandwidth/2)``.
    fc : float, optional
        Band centre frequency, Hz; the JANUS initial band. Default is 11520.0.
    bandwidth : float, optional
        Bandwidth, Hz; the tone spacing is ``bandwidth/26``. Default is 4160.0.
    chip_duration : float, optional
        Chip duration, s. Default is None: one over the tone spacing, 6.25 ms
        in the initial band.
    hop_sequence : array_like of int, optional
        Frequency-hop indices, each in ``0..12``, at least 176. Default is None:
        the JANUS sequence.
    doppler_max_speed : float, optional
        Half-range of the radial speeds searched, m/s, >= 0; it also shortens
        the Goertzel window, and 0 disables Doppler compensation. Default is
        None: 5.0.
    sound_speed : float, optional
        Sound speed converting that range to a Doppler scale, m/s. Default is
        None: 1500.0.

    Returns
    -------
    JanusDetection
        ``(start, statistic)``, with ``times`` and ``detected``; ``start`` a
        sample index of ``waveform``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``, ``fc``, ``bandwidth``, ``chip_duration``,
        ``sound_speed``); without a code: a band reaching 0 Hz, a band edge
        ``fc + bandwidth/2`` above ``sample_rate/2``, a ``hop_sequence`` too short
        or out of ``0..12``, a negative or
        non-finite ``doppler_max_speed``.

    Warns
    -----
    FallbackWarning
        ``sound_speed`` given with ``doppler_max_speed=0``: not used.

    See Also
    --------
    janus_demodulate : Detects and decodes.
    JanusDetection : The result.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = comms.JanusPacket(class_id=16, app_type=1).to_bits()
    >>> x = comms.janus_modulate(bits, sample_rate=48000.0)
    >>> rec = np.r_[np.zeros(4800), x, np.zeros(4800)]
    >>> comms.janus_detect(rec, 48000.0).start
    4800
    """
    sample_rate = require_positive_finite_scalar(
        sample_rate, "janus_detect", "sample_rate", " Hz")
    fc, bandwidth, chip_duration = _require_janus_band(
        fc, bandwidth, chip_duration, "janus_detect")
    _require_band_sampled(sample_rate, fc, bandwidth, "janus_detect",
                          "the recording holds those tones aliased")
    freq_min, fsw = _band_params(fc, bandwidth)
    chip_duration = 1.0 / fsw if chip_duration is None else chip_duration
    fh = (FH_SEQUENCE if hop_sequence is None else
          _require_hop_sequence(hop_sequence, "janus_detect"))
    doppler_max_speed = _doppler_max_speed(doppler_max_speed, "janus_detect")
    sound_speed = _doppler_sound_speed(sound_speed, None, doppler_max_speed,
                                       "janus_detect")
    fs = float(sample_rate)
    _, fs_c = _canonical_fs(chip_duration, fs)
    xc = _resample(np.asarray(waveform, dtype=float), fs_c / fs)
    start, stat, detected = _detect(xc, fs_c, freq_min, fsw, fh, chip_duration,
                                    doppler_max_speed, sound_speed)
    times = (None if stat is None else
             np.arange(np.size(stat)) * _column_samples(chip_duration, fs_c)
             / fs_c)
    if start is None:
        return JanusDetection(None, stat, times=times, detected=False)
    return JanusDetection(int(round(start * fs / fs_c)), stat, times=times,
                          detected=detected)


def _estimate_doppler(x, start, freq_min, fsw, fh, chip_duration, sample_rate, max_speed, sound_speed):
    """Maximum-likelihood Doppler scale ``a = v/c`` over the known preamble.

    The Doppler filter bank of Abraham, *Underwater Acoustic Signal
    Processing* (2019), Sect. 8.7: a bank of replicas of the known signal over
    the scales of interest, whose peak response estimates the arrival time and
    the Doppler scale together. The replica for a scale ``a`` and a start
    offset ``d`` is the 32-chip preamble compressed by ``1 + a``: chip ``k``
    spans ``start + d + round(k cd sample_rate / (1 + a))`` and carries tone
    ``f_k (1 + a)``. Each chip is integrated coherently and the chips
    incoherently (unknown phase per chip), so the statistic is
    ``sum_k |sum_n x[n] exp(-2 pi i f_k (1 + a) n / sample_rate)|^2``. It is maximised
    on a coarse grid (``_ML_SCALE_STEPS`` scales over
    ``|a| <= max_speed / sound_speed``, offsets over a quarter chip either
    side in ``_ML_OFFSET_STEP`` samples), then on a fine grid around the
    coarse peak, and the scale is refined by a parabola. ``a`` is the
    package's scale (:func:`~uacpy.comms.doppler_from_speed`), positive for a
    closing range.

    The start offset is searched because the detector's start carries a bias
    of about -3.3 samples per m/s at 48 kHz (300 samples per chip), which a
    scale-only search trades against the scale. The CMRE reference instead
    takes each chip's spectral peak and the median of the per-chip scales
    (``janus_doppler_execute``, ``external:doppler.c:296``, where
    ``gamma = 1 + a``; its chip acceptance hard-codes c = 1540 m/s,
    ``external:doppler.c:108, 297-298``). Measured on packets of the default
    window at 48 kHz, each exactly Doppler-shifted by ``a = v/1540`` and
    searched at ``sound_speed=1540``, with the default ``max_speed`` of
    5 m/s:

    - at -9 and -6 dB in-band SNR the per-chip median comes out shrunk toward
      zero, at 19-47 % of the true scale; the slope of this estimate's error
      against the true speed is -0.013 at -6 dB and +0.003 at +20 dB (the
      median's: -0.55 at -6 dB);
    - over -12 to -6 dB and -5 to +5 m/s, 16 seeds, correct decodes are 336
      here against 274 for the median, out of 528 (159 against 98 of 176 at
      -9 dB); at v = 0 the two tie within the noise (54 here and 58 for the
      median, of 64 at -9 dB), because shrinking toward zero is shrinking
      toward the truth there;
    - over -5 to +5 m/s, 8 seeds, at +20 dB the median / p95 speed error is
      0.011 / 0.076 m/s here, against 0.046 / 0.21 m/s for the median;
    - it costs 52 ms against 5 ms, about 14 % of a whole decode.
    """
    a_max = max_speed / sound_speed
    tones = _preamble_tones(fh, freq_min, fsw)
    chip = chip_duration * sample_rate
    k = np.arange(_PREAMBLE_CHIPS)
    n = int(np.floor(chip / (1.0 + a_max)))     # fits every candidate's chip
    reach = int(round(chip / 4))
    margin = _ML_FINE_OFFSETS
    lo = start - reach - margin
    hi = (start + reach + margin + n
          + int(np.ceil(_PREAMBLE_CHIPS * chip / (1.0 - a_max))))
    seg = np.zeros(hi - lo)
    a0, b0 = max(lo, 0), min(hi, x.size)
    if b0 > a0:
        seg[a0 - lo:b0 - lo] = x[a0:b0]
    t = np.arange(n)

    def bank(scales, offsets):
        out = np.empty((scales.size, offsets.size))
        for i, a in enumerate(scales):
            edges = np.round(k * chip / (1.0 + a)).astype(int)
            replica = np.exp(-2j * np.pi * (tones * (1.0 + a))[:, None]
                             * t[None, :] / sample_rate)
            idx = ((start - lo) + offsets[:, None, None]
                   + edges[None, :, None] + t[None, None, :])
            out[i] = np.sum(np.abs(np.einsum('dkn,kn->dk', seg[idx],
                                             replica)) ** 2, axis=1)
        return out

    coarse_a = np.linspace(-a_max, a_max, _ML_SCALE_STEPS)
    coarse_d = np.arange(-reach, reach + 1, _ML_OFFSET_STEP)
    ia, id_ = np.unravel_index(int(np.argmax(bank(coarse_a, coarse_d))),
                               (coarse_a.size, coarse_d.size))
    step = coarse_a[1] - coarse_a[0] if coarse_a.size > 1 else 0.0
    fine_a = np.linspace(coarse_a[ia] - step, coarse_a[ia] + step,
                         _ML_SCALE_STEPS)
    fine_d = np.arange(coarse_d[id_] - margin, coarse_d[id_] + margin + 1)
    fine = bank(fine_a, fine_d)
    ja, jd = np.unravel_index(int(np.argmax(fine)), fine.shape)
    a = float(fine_a[ja])
    if 0 < ja < fine_a.size - 1:
        y0, y1, y2 = fine[ja - 1, jd], fine[ja, jd], fine[ja + 1, jd]
        curvature = y0 - 2.0 * y1 + y2
        if curvature < 0:
            a += 0.5 * (y0 - y2) / curvature * (fine_a[1] - fine_a[0])
    return float(np.clip(a, -a_max, a_max))


class JanusReception(ResultTuple,
                     namedtuple("JanusReception", "bits crc_ok")):
    """What :func:`janus_demodulate` returns: the 64 decoded ``bits`` and ``crc_ok``.

    Unpacks as ``bits, crc_ok``; the other fields ride on attributes, which
    survive pickling and copying and take no part in equality.

    Parameters
    ----------
    bits : ndarray or None
        The 64 bits; None when no frame could be decoded.
    crc_ok : bool
        Whether the CRC-8 over the first 56 bits matches the last 8.
    detected : bool, optional
        Whether the GO-CFAR threshold was crossed. Default is None: no
        detection ran (``start=`` given).
    start : int, optional
        Sample index of the preamble in the input, before Doppler
        compensation. Default is None.
    doppler_scale : float, optional
        The scale ``a = v/c`` compensated, positive closing. Default is 0.0.
    statistic : ndarray, optional
        The chips-alignment statistic searched. Default is None.

    See Also
    --------
    janus_demodulate : Builds it.
    JanusPacket.from_bits : Parses the bits.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> r = comms.JanusReception(None, False)
    >>> bits, crc_ok = r
    >>> bits is None, crc_ok, r.doppler_scale
    (True, False, 0.0)
    """

    _attrs = ("detected", "start", "doppler_scale", "statistic")

    def __new__(cls, bits, crc_ok, *, detected=None, start=None,
                doppler_scale=0.0, statistic=None):
        self = super().__new__(cls, bits, crc_ok)
        self.detected = detected
        self.start = start
        self.doppler_scale = doppler_scale
        self.statistic = statistic
        return self

    def _field_units(self):
        return {"bits": "", "crc_ok": ""}


def _doppler_max_speed(value, who):
    """The radial-speed half-range (m/s) a JANUS receiver searches:
    :data:`DEFAULT_DOPPLER_MAX_SPEED` when ``value`` is ``None``, else
    ``value``, refused unless finite and non-negative (0 disables the
    Doppler stage)."""
    if value is None:
        return DEFAULT_DOPPLER_MAX_SPEED
    speed = real_scalar_or_none(value)
    if speed is None or not np.isfinite(speed) or speed < 0.0:
        raise ConfigurationError(
            f"{who}: doppler_max_speed is the half-range (m/s) of the radial "
            f"speeds searched, a finite number >= 0 (0 disables the Doppler "
            f"compensation); got {value!r}.")
    return speed


def _doppler_sound_speed(value, start, doppler_max_speed, who):
    """The sound speed (m/s) a JANUS receiver turns its radial-speed range
    into a Doppler scale with, in the detector's window and in the Doppler
    search: :data:`~uacpy.core.constants.DEFAULT_SOUND_SPEED` when
    ``value`` is ``None``, else ``value``, refused unless positive and
    finite.

    A run that converts no speed leaves it unread: one given ``start`` (it
    skips the detector and the Doppler stage), and one at
    ``doppler_max_speed=0``, where the detector's window is one chip
    whatever the speed. Such a run gets the default, so it is the unset run
    to the sample, and a given ``value`` (with a given ``doppler_max_speed``
    under ``start``) is named in a ``FallbackWarning``."""
    if value is not None:
        value = require_positive_finite_scalar(value, who, "sound_speed",
                                               " m/s")
    if start is not None:
        unused = [f"{name}={given!r}" for name, given in (
            ("doppler_max_speed", doppler_max_speed),
            ("sound_speed", value)) if given is not None]
        reason = "start= skips the detector and the Doppler compensation"
    elif doppler_max_speed == 0:
        unused = [] if value is None else [f"sound_speed={value!r}"]
        reason = "doppler_max_speed=0 disables the Doppler compensation"
    else:
        return DEFAULT_SOUND_SPEED if value is None else value
    if unused:
        warnings.warn(
            f"{who}: {reason}, so {' and '.join(unused)} "
            f"{'is' if len(unused) == 1 else 'are'} not used.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return DEFAULT_SOUND_SPEED


def janus_demodulate(waveform, sample_rate, fc=FC_INITIAL, bandwidth=BW_INITIAL,
                     chip_duration=None, hop_sequence=None, start=None,
                     doppler_max_speed=None, sound_speed=None):
    """Detect, Doppler-compensate and decode a JANUS recording.

    Soft Viterbi decoding on the difference of the two tone energies of each
    data chip over their sum; any ``sample_rate`` is resampled first.

    Parameters
    ----------
    waveform : array_like
        The real passband recording.
    sample_rate : float
        Sample rate of the recording, Hz, at least ``2*(fc + bandwidth/2)``.
    fc : float, optional
        Band centre frequency, Hz; the JANUS initial band. Default is 11520.0.
    bandwidth : float, optional
        Bandwidth, Hz; the tone spacing is ``bandwidth/26``. Default is 4160.0.
    chip_duration : float, optional
        Chip duration, s. Default is None: one over the tone spacing, 6.25 ms
        in the initial band.
    hop_sequence : array_like of int, optional
        Frequency-hop indices, each in ``0..12``, at least 176. Default is None:
        the JANUS sequence.
    start : int, optional
        Sample index of the preamble; given, it skips the detector and the
        Doppler compensation. Default is None: detected.
    doppler_max_speed : float, optional
        Half-range of the radial speeds searched, m/s, >= 0; it also shortens
        the Goertzel window, and 0 disables Doppler compensation. Default is
        None: 5.0.
    sound_speed : float, optional
        Sound speed converting that range to a Doppler scale, m/s. Default is
        None: 1500.0.

    Returns
    -------
    JanusReception
        ``(bits, crc_ok)``; ``bits`` None and ``crc_ok`` False when the frame
        runs past the recording or no data chip favours a tone.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sample_rate``, ``fc``, ``bandwidth``, ``chip_duration``,
        ``sound_speed``); without a code: a band reaching 0 Hz, a band edge
        ``fc + bandwidth/2`` above ``sample_rate/2``, a ``hop_sequence`` too short
        or out of ``0..12``, a negative or
        non-finite ``doppler_max_speed``, a recording too short for the detector, before or after
        Doppler compensation.

    Warns
    -----
    FallbackWarning
        ``doppler_max_speed`` or ``sound_speed`` given and not used
        (``start=`` given, or ``doppler_max_speed=0``).
    NumericsWarning
        A Doppler estimate at the edge of the search.

    See Also
    --------
    janus_modulate : The transmitter.
    janus_receive : Parses the bits too.
    JanusPacket.from_bits : Parses the bits.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = comms.JanusPacket(class_id=16, app_type=1).to_bits()
    >>> x = comms.janus_modulate(bits, sample_rate=48000.0)
    >>> rec = np.r_[np.zeros(4800), x, np.zeros(4800)]
    >>> r = comms.janus_demodulate(rec, 48000.0)
    >>> r.crc_ok, r.start, bool(np.array_equal(r.bits, bits))
    (True, 4800, True)
    """
    sample_rate = require_positive_finite_scalar(
        sample_rate, "janus_demodulate", "sample_rate", " Hz")
    fc, bandwidth, chip_duration = _require_janus_band(
        fc, bandwidth, chip_duration, "janus_demodulate")
    _require_band_sampled(sample_rate, fc, bandwidth, "janus_demodulate",
                          "the recording holds those tones aliased")
    sound_speed = _doppler_sound_speed(sound_speed, start, doppler_max_speed,
                                       "janus_demodulate")
    doppler_max_speed = _doppler_max_speed(doppler_max_speed,
                                           "janus_demodulate")
    freq_min, fsw = _band_params(fc, bandwidth)
    chip_duration = 1.0 / fsw if chip_duration is None else chip_duration
    fh = (FH_SEQUENCE if hop_sequence is None else
          _require_hop_sequence(hop_sequence, "janus_demodulate"))
    fs = float(sample_rate)
    _, fs_c = _canonical_fs(chip_duration, fs)
    x = _resample(np.asarray(waveform, dtype=float), fs_c / fs)
    fs_in = fs
    given_start = start
    if start is not None:
        start = int(round(start * fs_c / fs))
    fs = fs_c

    detected, statistic, a, found_at = None, None, 0.0, None
    # Where ``x`` starts in the (resampled) recording, and how long that
    # recording is: the Doppler stage below keeps only a stretch of it.
    offset, record_size = 0, x.size
    if start is None:
        start, statistic, detected = _detect(x, fs, freq_min, fsw, fh, chip_duration,
                                             doppler_max_speed, sound_speed)
        if start is not None:
            found_at = int(round(start * fs_in / fs_c))
        if start is None:
            raise ConfigurationError(
                f"janus_demodulate: preamble not found — no window of the "
                f"{x.size / fs:.3f} s waveform cleared the detector at "
                f"freq_min={freq_min} Hz. Check the recording carries a JANUS "
                f"packet on that band, or pass start= to skip detection.")
        if doppler_max_speed > 0:
            a = _estimate_doppler(x, start, freq_min, fsw, fh, chip_duration, fs,
                                  doppler_max_speed, sound_speed)
            if abs(a) >= doppler_max_speed / sound_speed:
                warnings.warn(
                    f"janus_demodulate: the Doppler estimate a = v/c = "
                    f"{a:+.6f} sits at the edge of the search, |a| <= "
                    f"doppler_max_speed/sound_speed = "
                    f"{doppler_max_speed / sound_speed:.6f} "
                    f"(doppler_max_speed={doppler_max_speed} m/s), so the "
                    f"true radial speed may lie beyond it. Raise "
                    f"doppler_max_speed to search wider.",
                    NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
            # The preamble moved with the record; re-detect where it went.
            # Only the stretch the re-detection and the frame read is
            # resampled: the detector's window around the moved start
            # (_near_bounds), extended by one frame past its far end, which
            # is as far as a frame starting inside the window reaches.
            guess = round(start * (1.0 + a))
            record_size = _resampled_size(x.size, 1.0 + a)
            offset, hi = _near_bounds(guess, record_size, fs, chip_duration)
            frame = int(_chip_bounds(_N_TOTAL_CHIPS, chip_duration, fs)[-1])
            x = _resample_stretch(x, 1.0 + a, offset,
                                  min(record_size, hi + frame))
            start = _detect_near(x, guess - offset, fs, freq_min, fsw, fh,
                                 chip_duration, doppler_max_speed, sound_speed)
            if start is None:
                # The preamble cleared the detector before resampling and not
                # after, so the Doppler stage is what lost it -- say which
                # stage failed, or the two raises read as the same failure.
                raise ConfigurationError(
                    f"janus_demodulate: preamble not found after Doppler "
                    f"correction (Doppler scale a = v/c = {a:+.6f}, "
                    f"estimated under "
                    f"doppler_max_speed={doppler_max_speed} m/s), though it "
                    f"was found before. Lower doppler_max_speed, set it to 0 "
                    f"to skip the correction, or pass start= directly.")

    bounds = start + _chip_bounds(_N_TOTAL_CHIPS, chip_duration, fs)
    # A data chip cut off by the end of the recording has nothing to decide;
    # it measures no energy, and a frame of such chips leaves the decoder its
    # tie-break, the all-zero packet, whose CRC-8 is valid. The reference
    # demodulates a chip only once all its samples have arrived
    # (external:demodulator.c:118-119). Half a chip is the tolerance: _detect
    # refines the start over two quarter-chip hops either side, so a frame
    # that ends with the recording can be placed up to half a chip late.
    data = bounds[_PREAMBLE_CHIPS:]
    held = np.clip(x.size - data[:-1], 0, np.diff(data))
    past = int(np.count_nonzero(held < np.diff(data) / 2.0))

    def reception(bits, crc_ok):
        return JanusReception(
            bits, crc_ok, detected=detected,
            start=given_start if given_start is not None else found_at,
            doppler_scale=a, statistic=statistic)

    if past:
        # No complete frame: an outcome, as on a buffer holding no packet,
        # not an error in what was asked.
        return reception(None, False)
    # The energy each data chip holds at its two tones, column 0 the tone
    # of a 0 and column 1 the tone of a 1.
    energy = np.empty((_N_CODED, 2))
    for i in range(_N_CODED):
        seg = x[bounds[_PREAMBLE_CHIPS + i]:bounds[_PREAMBLE_CHIPS + i + 1]]
        for bit in (0, 1):
            tone = _tone_freq(fh[_PREAMBLE_CHIPS + i], bit, freq_min, fsw)
            energy[i, bit] = _chip_energy(seg, tone, fs) ** 2
    # Soft decision per chip, as the reference demodulator forms it: the
    # two tone energies' difference over their sum
    # (external:demodulator.c:165-173), +1 when only the tone of a 1 was
    # received and -1 when only the tone of a 0. Normalising each chip by
    # its own energy keeps a hop that arrived faded from being outvoted by
    # one that arrived loud. A chip with no energy at either tone is an
    # erasure, 0, where the reference divides 0 by 0, and so is a chip
    # holding a sample that is not a finite number: its energies are not
    # numbers either, and a NaN among the decoder's costs would decide
    # every comparison it enters.
    with np.errstate(invalid='ignore', over='ignore'):
        total = energy.sum(axis=1)
        counted = np.isfinite(total) & (total > 0.0)
        soft = np.divide(energy[:, 1] - energy[:, 0], total,
                         out=np.zeros(_N_CODED), where=counted)
    if not np.any(soft):
        # No data chip casts a vote — silence, a click that puts the same
        # energy on both tones of its chip, a record that holds no finite
        # sample — so every path through the code costs the same and the
        # decoder's tie-break would return the all-zero packet, whose CRC-8
        # is valid: such a stretch holds no frame.
        return reception(None, False)
    bits64 = _decode_soft(soft)
    # CRC checked directly rather than via JanusPacket.from_bits: demodulate
    # returns bits + crc_ok only, and parsing the fields here would emit any
    # packet warning a second time when janus_receive parses the same bits.
    crc_ok = bool(np.array_equal(_crc8(bits64[:56]), bits64[56:64]))
    return reception(bits64, crc_ok)


def janus_transmit(packet: JanusPacket, *, sample_rate, **kwargs):
    """A :class:`JanusPacket` to its real JANUS waveform.

    Parameters
    ----------
    packet : JanusPacket
        The packet to send.
    sample_rate : float
        Sample rate, Hz.
    **kwargs
        :func:`janus_modulate`'s keywords.

    Returns
    -------
    ndarray
        The real passband waveform.

    Raises
    ------
    ConfigurationError
        :func:`janus_modulate`'s; without a code: a ``class_id`` outside ``0..255``, an
        ``app_type`` outside ``0..63``, ``app_data`` not 34 bits of 0/1, a flag
        not 0/1.

    See Also
    --------
    janus_receive : The inverse.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> x = comms.janus_transmit(comms.JanusPacket(), sample_rate=48000.0)
    >>> x.size
    52800
    """
    return janus_modulate(packet.to_bits(), sample_rate=sample_rate, **kwargs)


def janus_receive(waveform, sample_rate, **kwargs):
    """A JANUS recording to ``(packet, reception)``.

    Parameters
    ----------
    waveform : array_like
        The real passband recording.
    sample_rate : float
        Sample rate of the recording, Hz.
    **kwargs
        :func:`janus_demodulate`'s keywords.

    Returns
    -------
    packet : JanusPacket or None
        The packet the bits parse to; None when no frame was decoded.
    reception : JanusReception
        What :func:`janus_demodulate` returned; ``crc_ok`` tests the packet.

    Raises
    ------
    ConfigurationError
        :func:`janus_demodulate`'s.

    Warns
    -----
    FallbackWarning, NumericsWarning
        :func:`janus_demodulate`'s.
    IOWarning
        A valid CRC on a packet version other than 3.

    See Also
    --------
    janus_transmit : The transmitter.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = comms.JanusPacket(app_type=1)
    >>> x = comms.janus_transmit(p, sample_rate=48000.0)
    >>> q, rx = comms.janus_receive(np.r_[np.zeros(4800), x], 48000.0)
    >>> q == p, rx.crc_ok
    (True, True)
    """
    reception = janus_demodulate(waveform, sample_rate, **kwargs)
    if reception.bits is None:
        return None, reception
    pkt, _ = JanusPacket.from_bits(reception.bits)
    return pkt, reception
