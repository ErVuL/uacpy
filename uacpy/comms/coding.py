"""What protects and packs the bits: direct-sequence spreading, the
convolutional code and its Viterbi decoders, block interleaving, and the
framing that packs a byte payload with a header and a CRC."""

from __future__ import annotations

import operator
import zlib

import numpy as np

from uacpy.comms.constellations import _require_binary_bits
from uacpy.core.exceptions import ConfigurationError
from uacpy.core._repr import SettingsRepr


def spread(symbols, code):
    """Spread each symbol by the chip sequence ``code`` (a Kronecker product).

    Parameters
    ----------
    symbols : array_like
        Symbols to spread.
    code : array_like
        The chip sequence, at least one chip.

    Returns
    -------
    ndarray
        ``len(symbols) * len(code)`` chips.

    Raises
    ------
    ConfigurationError
        Without a code: an empty ``code``.

    See Also
    --------
    despread : The inverse.
    uacpy.acoustic_signal.m_sequence : A chip sequence.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.spread([1.0, -1.0], [1, -1, 1]).real.tolist()
    [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    """
    s = np.asarray(symbols, dtype=complex).ravel()
    c = np.asarray(code, dtype=complex).ravel()
    if c.size < 1:
        raise ConfigurationError(
            "spread: empty code (0 chips); pass the spreading sequence the "
            "receiver will despread with, e.g. m_sequence(n_stages, taps).")
    return np.kron(s, c)


def despread(chips, code):
    """Correlate chips against ``code`` per symbol period, giving symbol estimates.

    Normalised by the code energy ``sum(|c|**2)``, so
    ``despread(spread(s, c), c)`` is ``s`` for any code amplitude.

    Parameters
    ----------
    chips : array_like
        The received chip stream; a trailing partial symbol is dropped.
    code : array_like
        The chip sequence :func:`spread` used.

    Returns
    -------
    ndarray
        One estimate per whole symbol period.

    Raises
    ------
    ConfigurationError
        Without a code: an empty ``code``, a code of zero energy.

    See Also
    --------
    spread : The forward operation.
    spreading_gain_dB : The SNR it recovers.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> chips = comms.spread([1.0, -1.0], [1, -1, 1, 1])
    >>> comms.despread(chips, [1, -1, 1, 1]).real.tolist()
    [1.0, -1.0]
    """
    c = np.asarray(code, dtype=complex).ravel()
    x = np.asarray(chips, dtype=complex).ravel()
    if c.size < 1:
        raise ConfigurationError(
            "despread: empty code (0 chips); pass the same spreading "
            "sequence spread() was called with.")
    energy = float(np.sum(np.abs(c) ** 2))
    if energy == 0.0:
        raise ConfigurationError(
            "despread: code energy sum(|c|^2) is zero (every chip is 0), so "
            "the per-symbol correlation carries no signal and the "
            "normalisation is undefined.")
    n = c.size
    nsym = x.size // n
    blocks = x[: nsym * n].reshape(nsym, n)
    return (blocks @ np.conj(c)) / energy


def spreading_gain_dB(code):
    """Spreading gain ``10*log10(N)`` of an ``N``-chip code, dB.

    The SNR :func:`despread` recovers over the chip SNR.

    Parameters
    ----------
    code : array_like
        The chip sequence; only its length counts.

    Returns
    -------
    float
        The gain, dB.

    See Also
    --------
    uacpy.acoustic_signal.processing_gain_dB : The ``10*log10(B*T)`` form.
    despread : Recovers it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> round(comms.spreading_gain_dB(np.ones(100)), 1)
    20.0
    """
    return float(10.0 * np.log10(np.asarray(code).size))


# Rate-1/2 maximum-free-distance generator pair for K=7 (Proakis &
# Salehi Table 8.3-1, after Odenwalder 1970 / Larsen 1973): d_free = 10, which meets
# that table's upper bound, so no other K=7 rate-1/2 code does better.
DEFAULT_POLYS = (0o171, 0o133)


DEFAULT_CONSTRAINT_LENGTH = 7


def _poly_bits(poly, constraint_length):
    return [(poly >> (constraint_length - 1 - i)) & 1 for i in range(constraint_length)]


def _generator_taps(polys, constraint_length, who):
    """Each generator's ``constraint_length`` taps, refused when a generator
    is wider than ``constraint_length`` bits (its high taps would be dropped
    silently)."""
    k = int(constraint_length)
    for p in polys:
        if int(p) >> k:
            raise ConfigurationError(
                f"{who}: the generator {oct(int(p))} spans "
                f"{int(p).bit_length()} taps, more than "
                f"constraint_length={k}; its taps above the first {k} "
                f"would be dropped.",
                remediation=f"Pass constraint_length={int(p).bit_length()} "
                            f"for these generators, or generators below "
                            f"{oct(1 << k)} for constraint_length={k}.")
    return [_poly_bits(int(p), k) for p in polys]


def _encoded(code, bits):
    """``bits`` through ``code``'s encoder, or as an integer array when there
    is no code: the transmitted bit stream of a link with optional FEC."""
    return code.encode(bits) if code is not None else np.asarray(bits, int)


def _require_code(code, who, uses=('encode', 'decode')):
    """Refuse a ``code`` its caller cannot run: text (a name such as
    ``'conv'``), a class rather than an object (the bare :class:`ConvCode`),
    or an object without the callable methods ``uses`` the caller runs it
    through, naming what to pass. None passes."""
    if code is None:
        return
    if (isinstance(code, (str, bytes, type))
            or not all(callable(getattr(code, name, None)) for name in uses)):
        raise ConfigurationError(
            f"{who}: code must be a ConvCode or None; got "
            f"{type(code).__name__} {code!r:.60}.",
            remediation="Pass code=comms.ConvCode(...) for a convolutional "
                        "code, or None for an uncoded link.",
            code='code.not_a_code', parameter='code')


def conv_encode(bits, polys=DEFAULT_POLYS, constraint_length=DEFAULT_CONSTRAINT_LENGTH):
    """Convolutional encoding at rate ``1/len(polys)``, with a zero tail flush.

    Parameters
    ----------
    bits : array_like of int
        Information bits, 0/1.
    polys : tuple of int, optional
        Octal generator polynomials, each at most ``constraint_length`` bits
        wide; rate ``1/len(polys)``. Default is (0o171, 0o133).
    constraint_length : int, optional
        Constraint length K. Default is 7.

    Returns
    -------
    ndarray of int
        ``len(polys)`` coded bits per input bit, the ``K - 1`` flush bits
        included.

    Raises
    ------
    ConfigurationError
        Without a code: a generator wider than ``constraint_length``,
        a ``str``, a value other than 0 or 1.

    See Also
    --------
    viterbi_decode : The inverse.
    ConvCode : Encoder, decoder and interleaver with one set of settings.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.conv_encode([1, 0, 1, 1]).size
    20
    """
    b = list(_require_binary_bits("conv_encode", bits)) + [0] * (constraint_length - 1)
    taps = _generator_taps(polys, constraint_length, "conv_encode")
    reg = [0] * constraint_length
    out = []
    for bit in b:
        reg = [bit] + reg[:-1]
        for t in taps:
            out.append(sum(r & g for r, g in zip(reg, t)) & 1)
    return np.array(out, dtype=int)


def viterbi_decode(coded, polys=DEFAULT_POLYS, constraint_length=DEFAULT_CONSTRAINT_LENGTH):
    """Hard-decision Viterbi decoding, the inverse of :func:`conv_encode`.

    Parameters
    ----------
    coded : array_like of int
        Coded bits, 0/1; a trailing partial output word is dropped.
    polys : tuple of int, optional
        Octal generator polynomials, each at most ``constraint_length`` bits
        wide; rate ``1/len(polys)``. Default is (0o171, 0o133).
    constraint_length : int, optional
        Constraint length K. Default is 7.

    Returns
    -------
    ndarray of int
        The decoded information bits, tail removed.

    Raises
    ------
    ConfigurationError
        Without a code: a generator wider than ``constraint_length``.

    See Also
    --------
    conv_encode : The encoder.
    viterbi_from_branch_metrics : The trellis search alone.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = [1, 0, 1, 1, 0, 0, 1]
    >>> comms.viterbi_decode(comms.conv_encode(bits)).tolist()
    [1, 0, 1, 1, 0, 0, 1]
    """
    # The package's only Viterbi decoder: uacpy.comms.janus.janus_decode calls
    # it with the reversed CMRE generators and constraint_length=9, so JANUS and ConvCode share
    # one add-compare-select and traceback.
    n = len(polys)
    c = np.asarray(coded, dtype=int).ravel()
    c = c[: (c.size // n) * n]            # drop a trailing partial symbol (garbage)
    taps = _generator_taps(polys, constraint_length, "viterbi_decode")
    n_states = 1 << (constraint_length - 1)

    def outputs(state, bit):
        """Encoder output word for a state transition on ``bit``."""
        reg = [bit] + [(state >> (constraint_length - 2 - i)) & 1 for i in range(constraint_length - 1)]
        return [sum(r & g for r, g in zip(reg, t)) & 1 for t in taps]

    # Butterfly structure: the transition (st, bit) -> ((bit << (K-2)) |
    # (st >> 1)) means state s is reached from exactly two predecessors,
    # 2s and 2s+1 (mod n_states), both on input bit = the top bit of s.
    states = np.arange(n_states)
    prev0 = (states << 1) & (n_states - 1)
    prev1 = prev0 | 1
    bit_in = states >> (constraint_length - 2)
    # branch[st, b] = encoder output word (n bits) leaving state st on bit b
    branch = np.array([[outputs(st, b) for b in (0, 1)]
                       for st in range(n_states)], dtype=int)

    nsteps = c.size // n
    rx = c.reshape(nsteps, n)
    # Hamming branch metrics per step for the two transitions into each state:
    # bm0[k, s] = distance of rx[k] from the word on prev0[s] -> s.
    bm_all = np.count_nonzero(branch[None, :, :, :] ^ rx[:, None, None, :],
                              axis=3)
    bm0 = bm_all[:, prev0, bit_in]
    bm1 = bm_all[:, prev1, bit_in]

    bits = viterbi_from_branch_metrics(
        bm0, bm1, prev0, prev1, n_states,
        lambda state: (state >> (constraint_length - 2)) & 1)
    return bits[: nsteps - (constraint_length - 1)]


def viterbi_from_branch_metrics(bm0, bm1, prev0, prev1, n_states,
                                bit_of_state):
    """Viterbi add-compare-select and traceback over a binary-input trellis.

    The branch metrics are the caller's: Hamming distances for a hard
    decision, or any additive metric. Starts and ends in state 0.

    Parameters
    ----------
    bm0, bm1 : ndarray
        ``(n_steps, n_states)`` branch metrics into each state from
        ``prev0`` and ``prev1``.
    prev0, prev1 : ndarray of int
        The two predecessor states of each state.
    n_states : int
        Trellis states, ``2**(K-1)``.
    bit_of_state : callable
        The input bit that leads into a state.

    Returns
    -------
    ndarray of int
        The decoded input bits, one per step.

    See Also
    --------
    viterbi_decode : Builds Hamming metrics and calls this.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> # Two states, the state the last bit; the metric |r - bit|
    >>> r = np.array([1, 1, 0])
    >>> bm = np.abs(r[:, None] - np.arange(2))
    >>> prev0, prev1 = np.array([0, 0]), np.array([1, 1])
    >>> comms.viterbi_from_branch_metrics(bm, bm, prev0, prev1, 2,
    ...                                   lambda s: s).tolist()
    [1, 1, 0]
    """
    nsteps = len(bm0)
    pm = np.full(n_states, np.inf)
    pm[0] = 0.0
    back = np.zeros((nsteps, n_states), dtype=np.int32)   # prev-state index
    for k in range(nsteps):
        cand0 = pm[prev0] + bm0[k]
        cand1 = pm[prev1] + bm1[k]
        # Strict < keeps the even predecessor on a tie — the same survivor a
        # state-ascending scan that replaces only on improvement selects.
        take1 = cand1 < cand0
        pm = np.where(take1, cand1, cand0)
        back[k] = np.where(take1, prev1, prev0)
    state = 0
    bits = np.zeros(nsteps, dtype=int)
    for k in range(nsteps - 1, -1, -1):
        bits[k] = bit_of_state(state)
        state = back[k, state]
    return bits


class ConvCode(SettingsRepr):
    """Convolutional codec: encoder, Viterbi decoder and optional block interleaver.

    Holds one set of settings, so :meth:`encode` and :meth:`decode` match;
    no per-message state.

    Parameters
    ----------
    polys : tuple of int, optional
        Octal generator polynomials (rate ``1/len(polys)``). Default is
        (0o171, 0o133).
    constraint_length : int, optional
        Constraint length K. Default is 7.
    interleave_depth : int, optional
        Side of the block interleaver. Default is None: no interleaving.

    Raises
    ------
    ConfigurationError
        Without a code: a generator wider than ``constraint_length``.

    See Also
    --------
    conv_encode : The encoder alone.
    interleave : The interleaver.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> bits = np.random.default_rng(0).integers(0, 2, 64)
    >>> code = comms.ConvCode(interleave_depth=16)
    >>> rx = code.decode(code.encode(bits), info_len=bits.size)
    >>> bool(np.array_equal(rx, bits)), code.rate
    (True, 0.5)
    """

    def __init__(self, polys=DEFAULT_POLYS, constraint_length: int = DEFAULT_CONSTRAINT_LENGTH,
                 interleave_depth=None):
        self.polys = tuple(polys)
        self.constraint_length = int(constraint_length)
        _generator_taps(self.polys, self.constraint_length, "ConvCode")
        self.interleave_depth = interleave_depth

    @property
    def rate(self):
        """Code rate ``1 / len(polys)``.
        """
        return 1.0 / len(self.polys)

    def encode(self, bits):
        """Encode information bits, then interleave when ``interleave_depth`` is set.

        Parameters
        ----------
        bits : array_like of int
            Information bits, 0/1.

        Returns
        -------
        ndarray of int
            The coded bits.

        Raises
        ------
        ConfigurationError
            Without a code: a ``str``, a value other than 0 or 1, a negative ``interleave_depth``.
        """
        b = _require_binary_bits("ConvCode.encode", bits)
        coded = conv_encode(b, self.polys, self.constraint_length)
        if self.interleave_depth:
            coded = interleave(coded, self.interleave_depth)
        return coded

    def decode(self, coded, info_len=None):
        """Deinterleave when ``interleave_depth`` is set, then Viterbi-decode.

        Parameters
        ----------
        coded : array_like of int
            Hard-decision coded bits, 0/1, as :meth:`encode` returns them; a
            trailing partial symbol is dropped.
        info_len : int, optional
            Information bits to return, stripping the interleaver's padding.
            Default is None: the full Viterbi output, padding included.

        Returns
        -------
        ndarray of int
            The decoded bits.

        Raises
        ------
        ConfigurationError
            Without a code: an ``info_len`` not an integer or outside
            ``0..len(output)``, a negative ``interleave_depth``.
        """
        if self.interleave_depth:
            coded = deinterleave(coded, self.interleave_depth)
        bits = viterbi_decode(coded, self.polys, self.constraint_length)
        if info_len is None:
            return bits
        try:
            n_keep = operator.index(info_len)
        except TypeError:
            raise ConfigurationError(
                f"ConvCode.decode: info_len must be an integer; got "
                f"{info_len!r}.") from None
        if not 0 <= n_keep <= bits.size:
            raise ConfigurationError(
                f"ConvCode.decode: info_len={n_keep} must lie in "
                f"0..{bits.size}, the bits the coded stream decodes to.")
        return bits[:n_keep]


def _require_depth(who: str, depth) -> int:
    """Reject an interleaver depth below 1.

    The block size is ``depth*depth``, so depth 0 divides by zero and a
    negative depth reaches the reshape as an unknown dimension — both bare
    numpy/Python errors with nothing naming the argument.
    """
    d = int(depth)
    if d < 1:
        raise ConfigurationError(
            f"{who}: depth must be >= 1 (it is the side of the "
            f"depth x depth interleaver block); got {depth!r}.")
    return d


def interleave(bits, depth):
    """Block interleaver: transpose each ``depth x depth`` block.

    Zero-pads to a whole number of blocks, so the output length is a
    multiple of ``depth**2``.

    Parameters
    ----------
    bits : array_like of int
        Bits to interleave, 0/1.
    depth : int
        Side of the square block, at least 1.

    Returns
    -------
    ndarray of int
        The interleaved bits.

    Raises
    ------
    ConfigurationError
        Without a code: a ``str``, a value other than 0 or 1, a ``depth`` below 1.

    See Also
    --------
    deinterleave : The inverse.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.interleave([1, 0, 0, 1, 1, 0], 2).tolist()
    [1, 0, 0, 1, 1, 0, 0, 0]
    """
    b = _require_binary_bits("interleave", bits)
    d = _require_depth("interleave", depth)
    block = d * d
    nblk = int(np.ceil(b.size / block))
    pad = np.zeros(nblk * block, dtype=int)
    pad[: b.size] = b
    return pad.reshape(nblk, d, d).transpose(0, 2, 1).reshape(-1)


def deinterleave(bits, depth):
    """Inverse of :func:`interleave`; drops a trailing partial block.

    Parameters
    ----------
    bits : array_like of int
        Interleaved bits.
    depth : int
        The block side :func:`interleave` used.

    Returns
    -------
    ndarray of int
        The bits in their original order, padding included.

    Raises
    ------
    ConfigurationError
        Without a code: a ``depth`` below 1.

    See Also
    --------
    interleave : The forward operation.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.deinterleave(comms.interleave([1, 1, 0, 1], 2), 2).tolist()
    [1, 1, 0, 1]
    """
    b = np.asarray(bits, dtype=int).ravel()
    d = _require_depth("deinterleave", depth)
    block = d * d
    nblk = b.size // block
    b = b[: nblk * block]
    return b.reshape(nblk, d, d).transpose(0, 2, 1).reshape(-1)


_HEADER_BYTES = 4   # uint32 payload length


_CRC_BYTES = 4      # uint32 CRC-32


def bytes_to_bits(data):
    """Unpack bytes to MSB-first bits.

    Parameters
    ----------
    data : bytes-like
        The bytes; a ``str`` must be encoded first.

    Returns
    -------
    ndarray of uint8
        Eight bits per byte, 0/1.

    Raises
    ------
    ConfigurationError
        Without a code: a ``str``.

    See Also
    --------
    bits_to_bytes : The inverse.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.bytes_to_bits(b'A').tolist()
    [0, 1, 0, 0, 0, 0, 0, 1]
    """
    if isinstance(data, str):
        raise ConfigurationError(
            "bytes_to_bits: data is a str; the framing layer carries bytes "
            "— encode it first, e.g. data.encode('utf-8').")
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bits_to_bytes(bits):
    """Pack MSB-first bits to bytes; a trailing partial byte is dropped.

    Parameters
    ----------
    bits : array_like of int
        MSB-first bits, 0/1.

    Returns
    -------
    bytes
        The packed bytes.

    Raises
    ------
    ConfigurationError
        Without a code: a ``str``, a value other than 0 or 1.

    See Also
    --------
    bytes_to_bits : The inverse.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.bits_to_bytes([0, 1, 0, 0, 0, 0, 0, 1, 1])
    b'A'
    """
    return _packed_bytes(bits, "bits_to_bytes")


def _packed_bytes(bits, who):
    """:func:`bits_to_bytes`, its refusal naming ``who``."""
    b = _require_binary_bits(who, bits).astype(np.uint8)
    n = (b.size // 8) * 8
    return np.packbits(b[:n]).tobytes()


def pack_frame(payload):
    """Frame a byte payload as ``[length:4][payload][crc32:4]`` bits.

    Parameters
    ----------
    payload : bytes-like
        The payload; a ``str`` must be encoded first.

    Returns
    -------
    ndarray of uint8
        The framed bits, MSB first.

    Raises
    ------
    ConfigurationError
        Without a code: a ``str``.

    See Also
    --------
    unpack_frame : The inverse, with the CRC check.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.pack_frame(b'hi').size
    80
    """
    payload = bytes(payload)
    header = len(payload).to_bytes(_HEADER_BYTES, "big")
    # The CRC covers the header as well as the payload: a corrupted length
    # field otherwise steers the slice that the CRC is then read from, so the
    # check can never see the error that caused it.
    crc = zlib.crc32(header + payload).to_bytes(_CRC_BYTES, "big")
    return bytes_to_bits(header + payload + crc)


def unpack_frame(bits):
    """Recover ``(payload, crc_ok)`` from a framed bit stream.

    A stream too short or whose length header does not fit is a failed
    frame, ``(b'', False)``, not an error.

    Parameters
    ----------
    bits : array_like of int
        The framed bits, as :func:`pack_frame` made them.

    Returns
    -------
    payload : bytes
        The payload the header announces.
    crc_ok : bool
        Whether the CRC-32 over header and payload matches.

    Raises
    ------
    ConfigurationError
        Without a code: a ``str``, a value other than 0 or 1.

    See Also
    --------
    pack_frame : The forward operation.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.unpack_frame(comms.pack_frame(b'hi'))
    (b'hi', True)
    """
    data = _packed_bytes(bits, "unpack_frame")
    if len(data) < _HEADER_BYTES + _CRC_BYTES:
        return b"", False
    length = int.from_bytes(data[:_HEADER_BYTES], "big")
    end = _HEADER_BYTES + length
    if len(data) < end + _CRC_BYTES:
        return b"", False
    payload = data[_HEADER_BYTES:end]
    crc_rx = int.from_bytes(data[end:end + _CRC_BYTES], "big")
    return payload, zlib.crc32(data[:end]) == crc_rx
