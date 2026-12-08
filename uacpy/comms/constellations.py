"""Bits to symbols and back: the scheme table (:data:`SCHEMES`), the
Gray-mapped constellations (:func:`constellation`, :class:`Modulator`), the
hard slicer (:func:`slicer`), and the non-coherent DPSK and FSK modems."""

from __future__ import annotations

import warnings
from types import MappingProxyType

import numpy as np

from uacpy.core._validate import (
    require_below_nyquist, require_positive_finite_scalar,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._repr import SettingsRepr
from uacpy.core.exceptions import ConfigurationError, ValidityWarning


#: Every modulation scheme the package maps, by name: ``(family, order)``,
#: the family ``'psk'`` (phase shift keying) or ``'qam'`` (square quadrature
#: amplitude modulation) and the order ``M``. :func:`constellation`,
#: :class:`Modulator` and :func:`~uacpy.comms.ber_theory` read this one table.
SCHEMES = MappingProxyType({
    'bpsk': ('psk', 2), 'qpsk': ('psk', 4), '8psk': ('psk', 8),
    '16psk': ('psk', 16),
    '16qam': ('qam', 16), '64qam': ('qam', 64), '256qam': ('qam', 256),
})


def _gray(n):
    return n ^ (n >> 1)


def _psk_lut(order):
    """Gray-mapped unit-energy M-PSK LUT: ``lut[label]`` -> constellation point."""
    pts = np.exp(1j * 2 * np.pi * np.arange(order) / order)
    lut = np.empty(order, dtype=complex)
    for m in range(order):
        lut[_gray(m)] = pts[m]
    return lut


def _qam_lut(order):
    """Gray-mapped unit-average-energy square M-QAM LUT (M a perfect square)."""
    L = int(round(np.sqrt(order)))
    if L * L != order:
        raise ConfigurationError(f"square QAM needs a perfect-square order, got {order}.")
    levels = np.arange(-(L - 1), L, 2)  # PAM levels: -(L-1)..(L-1) step 2
    gray = [_gray(i) for i in range(L)]
    pos = {g: levels[i] for i, g in enumerate(gray)}  # gray-label -> PAM level
    bps_axis = int(np.log2(L))
    lut = np.empty(order, dtype=complex)
    for label in range(order):
        i_lbl = label >> bps_axis
        q_lbl = label & (L - 1)
        lut[label] = pos[i_lbl] + 1j * pos[q_lbl]
    lut /= np.sqrt(np.mean(np.abs(lut) ** 2))  # unit average energy
    return lut


def constellation(scheme):
    """Unit-average-energy Gray-mapped constellation of ``scheme``.

    Parameters
    ----------
    scheme : str
        A scheme of ``SCHEMES``, in any case: ``'bpsk'``, ``'qpsk'``,
        ``'8psk'``, ``'16psk'``, ``'16qam'``, ``'64qam'``, ``'256qam'``.

    Returns
    -------
    ndarray of complex
        The points, indexed by the integer bit label of each.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown scheme.

    See Also
    --------
    Modulator : Maps bits to these points and back.
    slicer : Nearest point of a symbol set.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> c = comms.constellation('16qam')
    >>> c.size, round(float(np.mean(np.abs(c) ** 2)), 6)
    (16, 1.0)
    """
    s = scheme.lower() if isinstance(scheme, str) else None
    if s in SCHEMES:
        family, order = SCHEMES[s]
        return _psk_lut(order) if family == 'psk' else _qam_lut(order)
    by_family = [sorted(name for name, (fam, _) in SCHEMES.items()
                        if fam == family) for family in ('psk', 'qam')]
    raise ConfigurationError(
        f"constellation: unknown scheme {scheme!r}; choose from "
        f"{by_family[0] + by_family[1]}."
    )


def _require_binary_bits(who: str, bits):
    """Return ``bits`` as a validated 1-D array of 0/1 integers.

    The bit-label arithmetic downstream (``groups @ weights``, trellis column
    lookup) indexes tables by value, so a -1 bit selects an entry from the
    END of its table — a silently wrong symbol, not an error. The package's
    own :func:`~uacpy.acoustic_signal.m_sequence` chips
    are bipolar ±1 exactly like that; map them back with
    ``bits = (1 - chips) // 2``. Strings are rejected rather than parsed as
    numbers.
    """
    if isinstance(bits, (str, bytes, bytearray)):
        raise ConfigurationError(
            f"{who}: bits must be a sequence of 0/1 integers, got "
            f"{type(bits).__name__} {bits!r:.60}; convert text with "
            f"uacpy.comms.bytes_to_bits(text.encode()) or "
            f"[int(ch) for ch in bit_string].")
    try:
        raw = np.asarray(bits)
        b = raw.astype(int).ravel()
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"{who}: bits must be a sequence of 0/1 integers "
            f"({exc}).") from exc
    # A float such as 0.5 casts to 0, so a fractional value is checked
    # before the cast; 0.0 and 1.0 are bits.
    values = raw.ravel() if raw.dtype.kind in "fc" else b
    bad = values[(values != 0) & (values != 1)]
    if bad.size:
        raise ConfigurationError(
            f"{who}: bits must be 0/1, got value(s) "
            f"{np.unique(bad)[:8].tolist()}. A bipolar ±1 sequence (the "
            f"m_sequence() chip convention) must be mapped back "
            f"first — bits = (1 - chips) // 2 — a -1 label would select "
            f"a symbol from the wrong end of the table.")
    return b


def _bits_to_labels(bits, bits_per_symbol):
    """Integer symbol labels from 0/1 ``bits``, ``bits_per_symbol`` at a
    time, most significant bit first; the last group is zero-padded to a
    whole symbol."""
    bps = int(bits_per_symbol)
    if bits.size % bps:
        bits = np.concatenate([bits, np.zeros(bps - bits.size % bps,
                                              dtype=int)])
    return bits.reshape(-1, bps) @ (1 << np.arange(bps - 1, -1, -1))


def _labels_to_bits(labels, bits_per_symbol):
    """The inverse of :func:`_bits_to_labels`: each integer label as
    ``bits_per_symbol`` bits, most significant first, in one 1-D array."""
    bps = int(bits_per_symbol)
    labels = np.asarray(labels, dtype=int)
    return ((labels[:, None] >> np.arange(bps - 1, -1, -1)) & 1).ravel()


def psk_qam_modulate(bits, scheme):
    """Map 0/1 bits to Gray-coded ``scheme`` symbols, zero-padded to a whole symbol.

    Parameters
    ----------
    bits : array_like of int
        Information bits, 0/1.
    scheme : str
        A scheme of ``SCHEMES``, in any case: ``'bpsk'``, ``'qpsk'``,
        ``'8psk'``, ``'16psk'``, ``'16qam'``, ``'64qam'``, ``'256qam'``.

    Returns
    -------
    ndarray of complex
        The symbols, at unit average energy.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown scheme, bits not a sequence of 0/1.

    See Also
    --------
    psk_qam_demodulate : The inverse.
    Modulator : The same mapping, configured once.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.psk_qam_modulate([1, 0, 1], 'qpsk').size
    2
    """
    table = constellation(scheme)
    return _modulate(bits, table, "psk_qam_modulate")


def psk_qam_demodulate(symbols, scheme):
    """Hard minimum-distance decision of symbols against a ``scheme`` constellation.

    The decision is at the constellation's unit average energy: restore the
    amplitude of a QAM input first.

    Parameters
    ----------
    symbols : array_like of complex
        Received symbols.
    scheme : str
        A scheme of ``SCHEMES``, in any case: ``'bpsk'``, ``'qpsk'``,
        ``'8psk'``, ``'16psk'``, ``'16qam'``, ``'64qam'``, ``'256qam'``.

    Returns
    -------
    ndarray of int
        The bits, ``log2(M)`` per symbol.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown scheme.

    See Also
    --------
    psk_qam_modulate : The forward mapping.
    slicer : The nearest-point search.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> s = comms.psk_qam_modulate([1, 1, 0, 1], '16qam')
    >>> comms.psk_qam_demodulate(1.05 * s, '16qam').tolist()
    [1, 1, 0, 1]
    """
    return _demodulate(symbols, constellation(scheme))


def _modulate(bits, table, who):
    """:func:`psk_qam_modulate` on the constellation ``table``; refusals
    name ``who``."""
    b = _require_binary_bits(who, bits)
    return table[_bits_to_labels(b, int(np.log2(table.size)))]


def _demodulate(symbols, table):
    """:func:`psk_qam_demodulate` on the constellation ``table``."""
    s = np.asarray(symbols, dtype=complex).ravel()
    return _labels_to_bits(_nearest_labels(s, table),
                           int(np.log2(table.size)))


class Modulator(SettingsRepr):
    """Bit-to-symbol mapper for one Gray-coded constellation.

    :func:`psk_qam_modulate` and :func:`psk_qam_demodulate` configured once;
    holds ``constellation``, ``order`` and ``bits_per_symbol``.

    Parameters
    ----------
    scheme : str, optional
        Constellation name, as :func:`constellation` takes it. Default is
        ``'qpsk'``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown scheme.

    See Also
    --------
    constellation : The points.
    psk_qam_modulate : The same mapping as a function.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> mod = comms.Modulator('16qam')
    >>> bits = np.random.default_rng(0).integers(0, 2, 40)
    >>> mod.bits_per_symbol, mod.modulate(bits).size
    (4, 10)
    >>> bool(np.array_equal(mod.demodulate(mod.modulate(bits)), bits))
    True
    """

    def __init__(self, scheme: str = "qpsk"):
        self.scheme = scheme
        self.constellation = constellation(scheme)
        self.order = self.constellation.size
        self.bits_per_symbol = int(np.log2(self.order))

    def modulate(self, bits):
        """:func:`psk_qam_modulate` of ``bits`` on this scheme.

        Parameters
        ----------
        bits : array_like of int
            Information bits, 0/1, zero-padded to a whole symbol.

        Returns
        -------
        ndarray of complex
            The symbols.

        Raises
        ------
        ConfigurationError
            Without a code: bits not a sequence of 0/1.
        """
        return _modulate(bits, self.constellation, "Modulator.modulate")

    def demodulate(self, symbols):
        """:func:`psk_qam_demodulate` of ``symbols`` on this scheme.

        Parameters
        ----------
        symbols : array_like of complex
            Received symbols, at the constellation's unit average energy.

        Returns
        -------
        ndarray of int
            The bits, ``bits_per_symbol`` per symbol.
        """
        return _demodulate(symbols, self.constellation)


def _require_power_of_two_m(who: str, order):
    """Reject an M-ary order that is not a power of two >= 2.

    ``bits_per_symbol`` is ``floor(log2(M))``, so a non-power-of-two M silently
    modulates onto only ``2**floor(log2(M))`` of the M phase points — order = 12
    uses 8 phases spaced 2*pi/12, covering two thirds of the circle at a
    smaller minimum distance than 8-DPSK, with no indication. M <= 1 divides by
    a zero bits-per-symbol. :func:`fsk_modulate` makes the same check.
    """
    m = int(order)
    if m < 2 or (m & (m - 1)):
        raise ConfigurationError(
            f"{who}: M must be a power of two >= 2 (got {order!r})")


def _dpsk_order(scheme, who: str) -> int:
    """The M of a DPSK scheme name ``'dpsk<M>'`` (``'dpsk2'``, ``'dpsk4'``
    …), M a power of two >= 2 (:func:`_require_power_of_two_m`)."""
    name = str(scheme).lower() if isinstance(scheme, str) else ''
    if not (name.startswith('dpsk') and name[4:].isdigit()):
        raise ConfigurationError(
            f"{who}: scheme={scheme!r} is not a DPSK scheme name; it is "
            f"'dpsk' and the order M, a power of two >= 2: 'dpsk2', "
            f"'dpsk4', 'dpsk8' ….")
    order = int(name[4:])
    _require_power_of_two_m(who, order)
    return order


def dpsk_modulate(bits, scheme):
    """Differential M-PSK: encode bits in phase differences, with no phase reference.

    Parameters
    ----------
    bits : array_like of int
        Information bits, 0/1.
    scheme : str
        ``'dpsk<M>'``, M a power of two >= 2: ``'dpsk2'``, ``'dpsk4'`` ...

    Returns
    -------
    ndarray of complex
        Unit-modulus symbols, a reference symbol first.

    Raises
    ------
    ConfigurationError
        Without a code: a scheme not ``'dpsk<M>'``, an M not a power of
        two >= 2, bits not a sequence of 0/1.

    See Also
    --------
    dpsk_demodulate : The inverse.
    ber_theory : ``'dpsk2'`` in closed form.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> s = comms.dpsk_modulate([0, 1, 1, 0], 'dpsk4')
    >>> s.size, comms.dpsk_demodulate(s * 1j, 'dpsk4').tolist()
    (3, [0, 1, 1, 0])
    """
    bits = _require_binary_bits("dpsk_modulate", bits)
    order = _dpsk_order(scheme, "dpsk_modulate")
    sym = _bits_to_labels(bits, int(np.log2(order)))
    # Gray constellation: bit-label `l` sits on phase point `p` with gray(p) = l,
    # the same labelling as the coherent `_psk_lut`.
    point = {_gray(p): p for p in range(order)}
    dphi = 2 * np.pi * np.array([point[int(s)] for s in sym]) / order
    phase = np.cumsum(np.concatenate([[0.0], dphi]))
    return np.exp(1j * phase)  # length len(sym)+1 (incl. reference symbol)


def dpsk_demodulate(symbols, scheme):
    """Differential phase detection, the inverse of :func:`dpsk_modulate`.

    Parameters
    ----------
    symbols : array_like
        Received symbols, the reference symbol first.
    scheme : str
        ``'dpsk<M>'``, M a power of two >= 2: ``'dpsk2'``, ``'dpsk4'`` ...

    Returns
    -------
    ndarray of int
        The bits; empty below two symbols.

    Raises
    ------
    ConfigurationError
        Without a code: a scheme not ``'dpsk<M>'``, an M not a power of
        two >= 2.

    See Also
    --------
    dpsk_modulate : The forward mapping.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.dpsk_demodulate([1, -1, -1], 'dpsk2').tolist()
    [1, 0]
    """
    s = np.asarray(symbols, dtype=complex).ravel()
    order = _dpsk_order(scheme, "dpsk_demodulate")
    if s.size < 2:
        return np.zeros(0, dtype=int)
    dphi = np.angle(s[1:] * np.conj(s[:-1])) % (2 * np.pi)
    sym = np.round(dphi / (2 * np.pi / order)).astype(int) % order
    label = np.array([_gray(int(p)) for p in sym])
    return _labels_to_bits(label, int(np.log2(order)))


def _whole_samples_per_symbol(who, duration, sample_rate) -> int:
    """``round(duration * sample_rate)``, the samples one FSK symbol
    spans, refused when it rounds to zero."""
    n = int(round(duration * float(sample_rate)))
    if n < 1:
        raise ConfigurationError(
            f"{who}: symbol_duration ({duration:g} s) x sample_rate "
            f"({float(sample_rate):g} Hz) is "
            f"{duration * float(sample_rate):g} samples per symbol, which "
            f"rounds to zero samples; require symbol_duration >= "
            f"0.5/sample_rate.")
    return n


def fsk_modulate(bits, frequencies, symbol_duration: float, *,
                 sample_rate: float):
    """M-FSK waveform: each symbol a tone of ``frequencies``, phase not continuous.

    Parameters
    ----------
    bits : array_like of int
        Information bits, 0/1.
    frequencies : array_like
        The M tone frequencies, Hz, M a power of two, below the Nyquist
        frequency.
    symbol_duration : float
        Symbol duration, s; ``round(symbol_duration * sample_rate)`` samples.
    sample_rate : float
        Sample rate of the waveform made, Hz.

    Returns
    -------
    ndarray
        The real passband waveform.

    Raises
    ------
    ConfigurationError
        ``frequency.above_nyquist`` (a tone at or above ``sample_rate/2``);
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``symbol_duration``); without a code: an M not a power of
        two >= 2, bits not a sequence of 0/1, a symbol shorter than half a sample.

    See Also
    --------
    fsk_demodulate : The non-coherent detector.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> x = comms.fsk_modulate([0, 1, 1, 0], [1000.0, 2000.0], 0.01,
    ...                        sample_rate=8000.0)
    >>> x.size
    320
    """
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    M = f.size
    _require_power_of_two_m("fsk_modulate", M)
    require_below_nyquist(f, sample_rate, "fsk_modulate", "tone(s)",
                          "the sampled tones alias")
    dur = require_positive_finite_scalar(
        symbol_duration, "fsk_modulate", "symbol_duration", " s")
    bps = int(np.log2(M))
    b = _require_binary_bits("fsk_modulate", bits)
    sym = _bits_to_labels(b, bps)
    if sym.size == 0:
        return np.zeros(0, dtype=float)
    n = _whole_samples_per_symbol("fsk_modulate", dur, sample_rate)
    t = np.arange(n) / float(sample_rate)
    return np.concatenate([np.cos(2 * np.pi * f[int(s)] * t) for s in sym])


# Largest distance, in cycles over one symbol, between a tone spacing times
# the symbol duration and the nearest whole number for the tones to count
# as orthogonal.
_FSK_ORTHOGONALITY_TOL = 1e-6


def _warn_unless_orthogonal_tones(f, duration):
    """Warn when two tones are not a whole number of cycles apart over one
    symbol: their correlators then leak into each other and the
    non-coherent detector falls short of ``ber_theory('bfsk')``."""
    cycles = np.abs(f[:, None] - f[None, :])[np.triu_indices(f.size, 1)] \
        * duration
    off = np.abs(cycles - np.round(cycles))
    bad = (off > _FSK_ORTHOGONALITY_TOL) | (np.round(cycles) < 1)
    if np.any(bad):
        worst = float(cycles[bad][0])
        warnings.warn(
            f"fsk_demodulate: tones {worst:g} cycles apart over one symbol "
            f"({duration:g} s as sampled); the correlators are orthogonal "
            f"only for a whole, non-zero number of cycles, i.e. a spacing "
            f"that is a multiple of 1/symbol_duration. Detection runs, but "
            f"each tone leaks into the others and the error rate exceeds the "
            f"orthogonal-FSK curve.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)


def fsk_demodulate(signal, sample_rate: float, frequencies,
                   symbol_duration: float):
    """Non-coherent M-FSK detection: the tone of most energy in each symbol.

    A trailing partial symbol is dropped.

    Parameters
    ----------
    signal : array_like
        The real received waveform, starting on a symbol boundary.
    sample_rate : float
        Its sample rate, Hz.
    frequencies : array_like
        The M tone frequencies, Hz, M a power of two, below the Nyquist
        frequency.
    symbol_duration : float
        Symbol duration, s; ``round(symbol_duration * sample_rate)`` samples.

    Returns
    -------
    ndarray of int
        The bits; empty for a signal shorter than one symbol.

    Raises
    ------
    ConfigurationError
        ``frequency.above_nyquist`` (a tone at or above ``sample_rate/2``);
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``symbol_duration``); without a code: an M not a power of
        two >= 2, a symbol shorter than half a sample.

    Warns
    -----
    ValidityWarning
        Tones not a whole, non-zero number of cycles apart over one symbol.

    See Also
    --------
    fsk_modulate : The modulator.
    ber_theory : ``'bfsk'``, orthogonal tones.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> f = [1000.0, 2000.0]
    >>> x = comms.fsk_modulate([0, 1, 1, 0], f, 0.01, sample_rate=8000.0)
    >>> comms.fsk_demodulate(x, 8000.0, f, 0.01).tolist()
    [0, 1, 1, 0]
    """
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    M = f.size
    _require_power_of_two_m("fsk_demodulate", M)
    # The detector builds its correlation bank from the same two quantities the
    # modulator validates, so it carries the same two guards. Without them an
    # above-Nyquist tone decodes its aliased image to plausible-looking bits,
    # and a non-finite, negative or subsample symbol duration reaches the
    # ``x.size // n`` below as NaN, a negative count (empty bit array) or zero
    # (ZeroDivisionError).
    require_below_nyquist(
        f, sample_rate, "fsk_demodulate", "tone(s)",
        "the correlation bank matches their aliased images rather than the "
        "tones themselves")
    dur = require_positive_finite_scalar(
        symbol_duration, "fsk_demodulate", "symbol_duration", " s")
    bps = int(np.log2(M))
    n = _whole_samples_per_symbol("fsk_demodulate", dur, sample_rate)
    _warn_unless_orthogonal_tones(f, n / float(sample_rate))
    x = np.asarray(signal, dtype=float)
    nsym = x.size // n
    t = np.arange(n) / float(sample_rate)
    bank = np.exp(-2j * np.pi * np.outer(f, t))  # (M, n)
    labels = [int(np.argmax(np.abs(bank @ x[k * n:(k + 1) * n])))
              for k in range(nsym)]
    return _labels_to_bits(np.array(labels, dtype=int), bps)


# Symbols per nearest-point block: the pairwise distance matrix is
# (block, M) instead of (N, M), so its size is bounded whatever the record
# length. The peak is 385 MiB for 256-QAM at this block size (measured with
# tracemalloc), not the 128 MiB of the distance matrix alone: the complex128
# `block[:, None] - constellation[None, :]` difference is 256 MiB and is live
# at the same time as the 128 MiB float64 `np.abs` result. 16-QAM peaks at
# 25 MiB.
_DEMOD_CHUNK = 1 << 16


def _nearest_labels(x, constellation):
    """Index of the nearest constellation point to each of the 1-D complex
    ``x``, searched in blocks of ``_DEMOD_CHUNK`` symbols. Each decision is
    independent, so the result is identical to the one-shot search."""
    labels = np.empty(x.size, dtype=np.intp)
    for i in range(0, x.size, _DEMOD_CHUNK):
        block = x[i:i + _DEMOD_CHUNK]
        d = np.abs(block[:, None] - constellation[None, :])
        labels[i:i + _DEMOD_CHUNK] = np.argmin(d, axis=1)
    return labels


def slicer(x, constellation):
    """Nearest constellation point to each symbol.

    Parameters
    ----------
    x : complex or array_like
        Symbols to decide.
    constellation : array_like
        The symbol set.

    Returns
    -------
    ndarray of complex
        The nearest point of each, in the shape of ``x``.

    See Also
    --------
    psk_qam_demodulate : The same search, returning bits.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.slicer([0.9, -0.2, 2.5], [-1, 1, 3]).real.tolist()
    [1.0, -1.0, 3.0]
    """
    c = np.asarray(constellation, dtype=complex)
    x = np.atleast_1d(np.asarray(x, dtype=complex))
    return c[_nearest_labels(x.ravel(), c).reshape(x.shape)]

