"""OFDM, both halves: the subcarrier modulator and demodulator, the
Schmidl-Cox preamble and timing metric, carrier-frequency-offset removal, and
the pilot channel estimate and one-tap subcarrier equalisation."""

from __future__ import annotations

import warnings

import numpy as np

from uacpy.comms.channel import _channel_array
from uacpy.comms.equalize import _regularizer
from uacpy.core._validate import require_generator
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
)


# Smallest fraction of the peak pilot magnitude a subcarrier can carry and
# still define a channel estimate. Relative because |pilot| carries whatever
# amplitude scale the caller's constellation is in: an absolute floor silently
# makes the result a function of those units. `comms.equalize._ZF_REL_FLOOR`
# is the same rule for |H|^2 and `acoustic_signal.frf._etfe_divide` for a
# transfer function.
_PILOT_REL_FLOOR = 1e-12


# Fraction of the channel's total energy beyond the cyclic prefix above which
# ofdm_demodulate warns of inter-block interference (ISI-to-signal ~ -20 dB;
# uacpy guidance).
# Relative to the channel's own energy, so the verdict is independent of its
# amplitude units and of its representation length: a full-length
# np.fft.ifft(H_est) of a channel whose support fits the prefix carries only
# numerical noise past cp+1 taps and passes silently.
_ISI_TAIL_REL_ENERGY = 0.01


def _require_subcarrier_count(n_subcarriers, who: str) -> int:
    """Validate ``n_subcarriers >= 1`` and return it as ``int``.

    Every entry point here divides or reshapes by this count: zero reaches
    ``%`` as ``integer modulo by zero``, a negative one reaches ``reshape``
    or ``np.fft`` as ``negative dimensions are not allowed`` — untyped errors
    naming no argument the caller passed.
    """
    nsc = int(n_subcarriers)
    if nsc < 1:
        raise ConfigurationError(
            f"{who}: n_subcarriers must be >= 1; got {n_subcarriers!r}. "
            f"It is the FFT length of one OFDM block, so every block, cyclic "
            f"prefix and subcarrier index is measured in it.")
    return nsc


def _require_cp_len(cp_len, nsc: int, who: str) -> int:
    """Validate ``0 <= cp_len <= n_subcarriers`` and return it as ``int``.

    A negative cp_len is as wrong as an over-long one and quieter: the
    modulator's ``time[:, nsc - cp:]`` slice returns fewer samples than a
    block, so the emitted signal carries no cyclic prefix and every later
    block is mis-framed by the demodulator's nsc + cp_len stride; the
    demodulator's ``[:, cp:]`` slice keeps the last ``|cp|`` columns of every
    mis-framed block and returns the wrong number of garbage symbols; and
    ``estimate_channel``'s ``rx[cp:cp + nsc]`` slice goes empty and reaches
    ``np.fft`` as a zero-point-FFT ValueError naming nothing the caller
    passed.
    """
    cp = int(cp_len)
    if not 0 <= cp <= nsc:
        raise ConfigurationError(
            f"{who}: cp_len ({cp_len}) must satisfy "
            f"0 <= cp_len <= n_subcarriers ({nsc})"
        )
    return cp


def ofdm_modulate(symbols, n_subcarriers, cp_len):
    """Map symbols onto ``n_subcarriers`` per block and prepend a cyclic prefix.

    Symbols are zero-padded to a whole number of blocks.

    Parameters
    ----------
    symbols : array_like
        Subcarrier symbols, filled block by block.
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, >= 1.
    cp_len : int
        Cyclic-prefix length in samples, in ``0..n_subcarriers``.

    Returns
    -------
    ndarray of complex
        The time-domain blocks, concatenated.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_subcarriers`` below 1, a ``cp_len``
        outside ``0..n_subcarriers``.

    See Also
    --------
    ofdm_demodulate : The inverse.
    ofdm_symbol : One block from its subcarrier values.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> s = comms.psk_qam_modulate(np.random.default_rng(0).integers(0, 2, 256),
    ...                            'qpsk')
    >>> comms.ofdm_modulate(s, 64, 16).size
    160
    """
    s = np.asarray(symbols, dtype=complex).ravel()
    nsc = _require_subcarrier_count(n_subcarriers, "ofdm_modulate")
    cp_len = _require_cp_len(cp_len, nsc, "ofdm_modulate")
    if s.size % nsc:
        s = np.concatenate([s, np.zeros(nsc - s.size % nsc, dtype=complex)])
    blocks = s.reshape(-1, nsc)
    time = np.fft.ifft(blocks, axis=1) * np.sqrt(nsc)   # unit-energy per subcarrier
    cp = time[:, nsc - cp_len:]
    return np.concatenate([cp, time], axis=1).ravel()


def ofdm_demodulate(received, n_subcarriers, cp_len, channel=None, snr_linear=None,
                    *, channel_response=None):
    """Recover symbols: strip the cyclic prefix, FFT, and equalize each subcarrier if asked.

    The channel is given as taps (``channel``) or as a response
    (``channel_response``), never both; zero-forcing, or MMSE with ``snr_linear``.

    Parameters
    ----------
    received : array_like
        The CP-prefixed blocks, starting on a block boundary.
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, >= 1.
    cp_len : int
        Cyclic-prefix length in samples, in ``0..n_subcarriers``.
    channel : array_like or ChannelTaps, optional
        The channel impulse response, no longer than ``n_subcarriers``.
        Default is None: no equalization, unless ``channel_response``.
    snr_linear : float, optional
        SNR at the equalizer input, a linear power ratio, selecting MMSE.
        Default is None: zero-forcing.
    channel_response : array_like, optional
        The frequency response, one value per subcarrier, as
        :func:`estimate_channel` gives it. Default is None.

    Returns
    -------
    ndarray of complex
        The symbols of every whole block, flat; unequalized without a channel.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_subcarriers`` below 1, a ``cp_len``
        outside ``0..n_subcarriers``, fewer samples than one block,
        ``channel`` and ``channel_response`` both given, a
        ``channel_response`` not one value per subcarrier, an empty
        ``channel`` or one longer than ``n_subcarriers``.

    Warns
    -----
    FallbackWarning
        ``snr_linear`` without a channel: not used.
    NumericsWarning
        More than 1 % of the channel energy beyond the cyclic prefix.

    See Also
    --------
    ofdm_modulate : The forward mapping.
    subcarrier_response : What ``channel`` is turned into.
    equalize_subcarriers : The per-subcarrier division.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> s = comms.psk_qam_modulate(np.random.default_rng(0).integers(0, 2, 256),
    ...                            'qpsk')
    >>> h = [1.0, 0.5j]
    >>> x = comms.ofdm_modulate(s, 64, 16)
    >>> y = comms.ofdm_demodulate(comms.apply_channel(x, h)[:x.size], 64, 16,
    ...                           channel=h)
    >>> bool(np.allclose(y[:s.size], s))
    True
    """
    nsc = _require_subcarrier_count(n_subcarriers, "ofdm_demodulate")
    cp = _require_cp_len(cp_len, nsc, "ofdm_demodulate")
    r = np.asarray(received, dtype=complex).ravel()
    blk = nsc + cp
    nblocks = r.size // blk
    if nblocks == 0:
        raise ConfigurationError(
            f"ofdm_demodulate: signal shorter than one block — received holds "
            f"{r.size} samples, and one block is n_subcarriers + cp_len = "
            f"{nsc} + {cp} = {blk}.")
    grid = r[: nblocks * blk].reshape(nblocks, blk)[:, cp:]
    freq = np.fft.fft(grid, axis=1) / np.sqrt(nsc)
    if channel is not None and channel_response is not None:
        raise ConfigurationError(
            "ofdm_demodulate: pass channel= (impulse-response taps) or "
            "channel_response= (per-subcarrier H), not both.")
    if snr_linear is not None and channel is None and channel_response is None:
        warnings.warn(
            f"ofdm_demodulate: snr_linear={snr_linear!r} selects the MMSE "
            f"weight of the per-subcarrier equalizer, and with neither "
            f"channel= nor channel_response= nothing is equalized, so it is "
            f"not used.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    if channel_response is not None:
        Hk = np.asarray(channel_response, dtype=complex).ravel()
        if Hk.size != nsc:
            raise ConfigurationError(
                f"ofdm_demodulate: channel_response has {Hk.size} values; "
                f"it is one response per subcarrier, {nsc} here.",
                remediation="Pass estimate_channel()'s output, or the taps "
                            "as channel=.")
        return equalize_subcarriers(freq, Hk, snr_linear).ravel()
    if channel is not None:
        hc = np.asarray(_channel_array(channel), dtype=complex).ravel()
        if hc.size > nsc:
            # The length-nsc transform would truncate the channel, equalizing
            # a shorter one than the caller described; and a channel longer
            # than a block breaks the cyclic-prefix assumption outright.
            raise ConfigurationError(
                f"ofdm_demodulate: channel has {hc.size} taps, longer than the "
                f"{nsc} subcarriers, so the length-{nsc} transform would drop "
                f"its tail. One-tap-per-subcarrier equalization needs a channel "
                f"no longer than the cyclic prefix ({cp} samples)."
            )
        total = float(np.sum(np.abs(hc) ** 2))
        tail = float(np.sum(np.abs(hc[cp + 1:]) ** 2))
        if tail > _ISI_TAIL_REL_ENERGY * total:
            # The equalization itself still runs — an under-CP study is a
            # legitimate experiment — but the result carries inter-block
            # interference, an error floor no SNR removes.
            warnings.warn(
                f"ofdm_demodulate: {tail / total:.2%} of the channel energy "
                f"lies in the taps beyond the {cp}-sample cyclic prefix, so "
                f"each block's convolution tail outlives the prefix and "
                f"leaks inter-block interference into the next block. If "
                f"this channel is a frequency response (estimate_channel's "
                f"output, one value per subcarrier), pass it as "
                f"channel_response= instead: channel= takes the taps.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
        freq = equalize_subcarriers(
            freq, subcarrier_response(hc, nsc), snr_linear)
    return freq.ravel()


def subcarrier_response(channel, n_subcarriers):
    """Channel response ``H`` on the OFDM subcarrier grid, unshifted.

    ``H[k]``, the ``n_subcarriers``-point DFT of the taps, is the gain of the
    subcarrier :func:`ofdm_modulate` addresses as ``k``.

    Parameters
    ----------
    channel : array_like or ChannelTaps
        The channel impulse response, no longer than ``n_subcarriers``.
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, >= 1.

    Returns
    -------
    ndarray of complex
        ``n_subcarriers`` gains.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_subcarriers`` below 1, an empty channel or one
        longer than ``n_subcarriers``.

    See Also
    --------
    ofdm_demodulate : Equalizes by it.
    uacpy.acoustic_signal.channel_response : The response on a centred frequency axis.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> H = comms.subcarrier_response([1.0, 0.5j], 64)
    >>> H.shape, complex(H[0])
    ((64,), (1+0.5j))
    """
    nsc = _require_subcarrier_count(n_subcarriers, "subcarrier_response")
    h = np.asarray(_channel_array(channel), dtype=complex).ravel()
    if h.size == 0:
        raise ConfigurationError(
            "subcarrier_response: channel is empty, so there is no response "
            "to sample.")
    if h.size > nsc:
        raise ConfigurationError(
            f"subcarrier_response: the channel is {h.size} taps and the grid "
            f"is {nsc} subcarriers, so the DFT would alias the tail back over "
            f"the head rather than truncate it. Use at least {h.size} "
            f"subcarriers, or shorten the channel.")
    return np.fft.fft(h, nsc)


def equalize_subcarriers(spectra, H, snr_linear=None):
    """One-tap-per-subcarrier equalization of block spectra by a channel response ``H``.

    ``conj(H) / (|H|**2 + eps)``: ``eps`` a floor at ``1e-12`` of the peak
    ``|H|**2`` (zero-forcing), or ``mean(|H|**2)/snr_linear`` (MMSE).

    Parameters
    ----------
    spectra : ndarray
        Block spectra, ``(..., n_subcarriers)``.
    H : ndarray
        The channel response per subcarrier.
    snr_linear : float, optional
        SNR at the equalizer input, a linear power ratio. Default is None:
        zero-forcing.

    Returns
    -------
    ndarray of complex
        The equalized spectra; zeros for a channel of no power.

    See Also
    --------
    estimate_channel : ``H`` from a pilot block.
    ofdm_demodulate : Calls it with a channel.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> H = comms.subcarrier_response([1.0, 0.5j], 8)
    >>> d = np.exp(0.25j * np.pi * np.arange(8))
    >>> bool(np.allclose(comms.equalize_subcarriers(d * H, H), d))
    True
    """
    h2 = np.abs(H) ** 2
    eps = _regularizer(h2, snr_linear)
    if eps <= 0.0:
        return np.zeros_like(spectra)
    return spectra * (np.conj(H) / (h2 + eps))


def ofdm_symbol(subcarrier_values, n_subcarriers, cp_len):
    """One CP-prefixed OFDM time-domain block from its ``n_subcarriers`` subcarrier values.

    Parameters
    ----------
    subcarrier_values : array_like
        The ``n_subcarriers`` values.
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, >= 1.
    cp_len : int
        Cyclic-prefix length in samples, in ``0..n_subcarriers``.

    Returns
    -------
    ndarray of complex
        ``cp_len + n_subcarriers`` samples.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_subcarriers`` below 1, a ``cp_len``
        outside ``0..n_subcarriers``, values not ``n_subcarriers``.

    See Also
    --------
    ofdm_modulate : Any number of symbols, padded to whole blocks.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> b = comms.ofdm_symbol(np.ones(64), 64, 16)
    >>> b.size, bool(np.allclose(b[:16], b[-16:]))
    (80, True)
    """
    nsc = _require_subcarrier_count(n_subcarriers, "ofdm_symbol")
    cp = _require_cp_len(cp_len, nsc, "ofdm_symbol")
    values = np.asarray(subcarrier_values)
    # The IFFT runs at the input's own length: any other length than nsc
    # gives a block of that length with a prefix sliced from the wrong place
    # (none at all for a shorter one).
    if values.shape != (nsc,):
        raise ConfigurationError(
            f"ofdm_symbol: subcarrier_values must hold the n_subcarriers = "
            f"{nsc} values of one block; got shape {values.shape}. "
            f"ofdm_modulate zero-pads any number of symbols to whole "
            f"blocks.")
    t = np.fft.ifft(values) * np.sqrt(nsc)
    return np.concatenate([t[nsc - cp:], t])


#: The integer the default Schmidl-Cox PN sequence is drawn from: a
#: transmitter and a receiver that both leave ``rng`` unset build the same
#: preamble.
_PREAMBLE_PN_SEED = 0x5C0FFEE


def schmidl_cox_preamble(n_subcarriers, cp_len, *, rng=None):
    """Schmidl & Cox training block: two identical time-domain halves.

    Even subcarriers carry a PN-QPSK sequence and odd ones are null.

    Parameters
    ----------
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, even.
    cp_len : int
        Cyclic-prefix length in samples, in ``0..n_subcarriers``.
    rng : numpy.random.Generator, optional
        The generator of the PN sequence; the receiver needs one in the same
        state. Default is None: the fixed sequence of
        ``np.random.default_rng(0x5C0FFEE)``.

    Returns
    -------
    ndarray of complex
        The CP-prefixed preamble, ``cp_len + n_subcarriers`` samples.

    Raises
    ------
    ConfigurationError
        ``rng.not_a_generator``; without a code: an ``n_subcarriers`` below 1, a ``cp_len``
        outside ``0..n_subcarriers``, an odd
        ``n_subcarriers``.

    See Also
    --------
    schmidl_cox_sync : Finds it in a record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = comms.schmidl_cox_preamble(64, 16)
    >>> p.size, bool(np.allclose(p[16:48], p[48:]))
    (80, True)
    """
    nsc = _require_subcarrier_count(n_subcarriers, "schmidl_cox_preamble")
    cp_len = _require_cp_len(cp_len, nsc, "schmidl_cox_preamble")
    if nsc % 2:
        # Loading only the even subcarriers of an odd-length FFT does not
        # produce two identical time-domain halves, so schmidl_cox_sync's
        # metric never reaches its plateau and the preamble is undetectable.
        raise ConfigurationError(
            f"schmidl_cox_preamble: n_subcarriers must be even; got {nsc}.")
    rng = (np.random.default_rng(_PREAMBLE_PN_SEED) if rng is None
           else require_generator(rng, "schmidl_cox_preamble"))
    freq = np.zeros(nsc, dtype=complex)
    even = np.arange(0, nsc, 2)
    # Schmidl & Cox 1997 sec. III-A: "the frequency components of this training
    # symbol are multiplied by sqrt(2) at the transmitter" — it compensates for
    # loading only the even subcarriers, so the block carries the same total
    # energy (nsc) as a fully loaded one.
    freq[even] = np.exp(1j * np.pi / 2 * rng.integers(0, 4, even.size)) * np.sqrt(2)
    return ofdm_symbol(freq, nsc, cp_len)


#: Fraction of the first half-window's energy that the second half's energy
#: R(d) must reach for the Schmidl-Cox timing metric to be evaluated (else
#: 0). By the Cauchy-Schwarz inequality ``|P(d)|² <= E1(d)·R(d)``, with
#: ``E1(d)`` the energy of the first half, so ``M(d) <= E1(d)/R(d)``: the
#: ratio can exceed its plateau value of 1 only where the second half is the
#: quieter one — the trailing edge of a loud stretch into a quiet one, where
#: it grows with the stretch's SNR and would outscore the preamble. The gate
#: compares the two halves of the window itself, so a window's metric depends
#: on no sample outside it (a burst elsewhere in the capture cannot hide the
#: frame) nor on the record's units. uacpy guidance: Schmidl & Cox (1997)
#: eq. (8) has no gate.
_SC_HALF_ENERGY_RATIO = 0.25


def _window_sums(x, L, n):
    """``x[d:d + L].sum()`` for ``d = 0 .. n - 1`` (``x`` holds at least
    ``n + L - 1`` samples).

    From prefix sums restarted every ``L`` samples, so a window's rounding
    error is set by the ``2L`` samples around it rather than by every sample
    before it in the record, and a window of exact zeros sums to exactly 0."""
    n_blocks = (n - 1) // L + 2
    padded = np.zeros(n_blocks * L, dtype=x.dtype)
    m = min(x.size, padded.size)
    padded[:m] = x[:m]
    prefix = np.zeros((n_blocks, L + 1), dtype=x.dtype)
    np.cumsum(padded.reshape(n_blocks, L), axis=1, out=prefix[:, 1:])
    block, j = np.divmod(np.arange(n), L)
    return (prefix[block, L] - prefix[block, j]) + prefix[block + 1, j]


def _schmidl_cox_terms(r, nsc):
    """``(metric, P)`` of Schmidl & Cox 1997 for ``d = 0 .. len(r) - nsc - 1``;
    both empty when the record is shorter than one symbol."""
    L = nsc // 2
    n = r.size - 2 * L
    if n <= 0:
        return np.zeros(0), np.zeros(0, dtype=complex)
    # Schmidl & Cox 1997 eqs. (5) and (7): P(d) = sum conj(r[d+m]) r[d+m+L]
    # and R(d) = sum |r[d+m+L]|^2 — both length-L sliding sums, O(n) here via
    # block prefix sums (_window_sums) rather than the paper's iterative form
    # (6). ``first`` is the energy of the first half, r[d : d+L].
    energy = np.abs(r) ** 2
    p = _window_sums(np.conj(r[:-L]) * r[L:], L, n)
    first = _window_sums(energy, L, n)
    rr = _window_sums(energy[L:], L, n)
    metric = np.zeros(n)
    # The gate runs first and the division is done only where it passes, so
    # the metric needs no epsilon. An absolute one would be wrong here anyway:
    # rr**2 scales as amplitude**4, so `rr**2 + 1e-12` would make M(d) a
    # function of the units the caller holds the record in — measured, a
    # noise-free frame that syncs in µPa returns (None, 0.0) in Pa, below
    # ~5e-4 amplitude. The same reasoning is written out at
    # `acoustic_signal.frf._etfe_divide`.
    balanced = (rr > 0.0) & (rr >= _SC_HALF_ENERGY_RATIO * first)
    # Timing metric M(d) = |P(d)|^2 / R(d)^2, eq. (8).
    metric[balanced] = np.abs(p[balanced]) ** 2 / rr[balanced] ** 2
    return metric, p


def schmidl_cox_metric(received, n_subcarriers):
    """Schmidl & Cox timing metric ``M(d) = |P(d)|**2 / R(d)**2`` over a record.

    Entry ``d`` scores the window starting at sample ``d``; two identical
    halves score 1.

    Parameters
    ----------
    received : array_like
        The record to score.
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, >= 1.

    Returns
    -------
    ndarray
        ``len(received) - n_subcarriers`` values, empty for a shorter record;
        0 where the second half carries under a quarter of the first's energy.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_subcarriers`` below 1.

    See Also
    --------
    schmidl_cox_sync : Searches it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = comms.schmidl_cox_preamble(64, 16)
    >>> m = comms.schmidl_cox_metric(np.r_[np.zeros(30), p, np.zeros(40)], 64)
    >>> m.size, round(float(m.max()), 6)
    (86, 1.0)
    """
    r = np.asarray(received, dtype=complex).ravel()
    nsc = _require_subcarrier_count(n_subcarriers, "schmidl_cox_metric")
    return _schmidl_cox_terms(r, nsc)[0]


#: Fraction of the timing-metric peak :func:`schmidl_cox_sync` walks left
#: to from its argmax.
_SC_EDGE_FRACTION = 0.9

#: The Schmidl-Cox timing metric a preamble plateau must reach, the default
#: of :func:`schmidl_cox_sync` and the OFDM receivers (uacpy guidance; see
#: :func:`schmidl_cox_sync` for what it costs at low SNR). A different
#: metric from :data:`~uacpy.comms.sync.PREAMBLE_THRESHOLD`'s matched-filter
#: correlation, which happens to share the value.
_SCHMIDL_COX_THRESHOLD = 0.5


def _schmidl_cox_backoff(n_subcarriers):
    """Samples :func:`schmidl_cox_sync` returns ahead of the frame boundary
    on a clean frame: the metric ramps as ``((L-k)/L)**2`` into its plateau,
    ``L = n_subcarriers/2``, and crosses :data:`_SC_EDGE_FRACTION` of the
    peak at ``k = (1 - sqrt(0.9))·L``, about ``L/20 = n_subcarriers/40``."""
    return int(np.ceil((1.0 - np.sqrt(_SC_EDGE_FRACTION))
                       * n_subcarriers / 2.0))


def _own_window_sums(x, L, n):
    """``x[d:d + L].sum()`` for ``d = 0 .. n - 1``, each window summed from
    its own samples: :func:`_window_sums` for :func:`_plateau_peak`, which
    compares the two half-windows' energies.

    The record is cut into blocks of ``L`` samples; a window starting ``j``
    samples into a block is the tail of that block from ``j`` on plus the
    first ``j`` samples of the next, both of them running sums kept per
    block (from the block's end backwards, and from its start forwards), so
    no window is a difference of larger totals. :func:`_window_sums` takes
    the tail as the block's total less its head, which carries the rounding
    of the block's loudest samples into every window after them: measured
    on a steady tone after a noise burst, the first-half energy of the
    tone-only windows that share a block with the burst's end is wrong by
    0.13 % of itself with the tone 120 dB below the burst and by 72 % at
    160 dB. The timing metric divides by the second half's energy, which
    such a block does not reach, and keeps its sums; a comparison of the
    two halves needs both right."""
    n_blocks = (n - 1) // L + 2
    padded = np.zeros(n_blocks * L, dtype=x.dtype)
    m = min(x.size, padded.size)
    padded[:m] = x[:m]
    blocks = padded.reshape(n_blocks, L)
    head = np.zeros((n_blocks, L + 1), dtype=x.dtype)
    np.cumsum(blocks, axis=1, out=head[:, 1:])
    tail = np.zeros((n_blocks, L + 1), dtype=x.dtype)
    tail[:, :L] = np.cumsum(blocks[:, ::-1], axis=1)[:, ::-1]
    block, j = np.divmod(np.arange(n), L)
    return tail[block, j] + head[block + 1, j]


def _plateau_peak(r, nsc, metric):
    """Index of the timing-metric maximum :func:`schmidl_cox_sync` reads the
    frame from: the largest ``metric`` value within one symbol of the
    stretch of ``r`` that ranks first.

    The metric divides ``|P(d)|²`` by the second half's energy alone, so it
    is at most the first half's energy over the second's (Cauchy-Schwarz,
    ``|P|² <= E1·E2``) and passes the plateau of a preamble wherever the
    level FALLS across the window: 1.9 on a tone burst ramping down beside
    a frame at 20 dB, where its maximum over the whole record is on the
    burst and the frame is lost. The stretches are ranked instead by
    ``|P|² / max(E1, E2)²``, which the same inequality bounds by 1: where
    the second half is the louder one it is the metric itself, so a level
    that rises ranks exactly as the metric ranks it, and where the first
    half is the louder one it is the metric of the record read backwards,
    so a level that falls is ranked no higher than one that rises. (The
    mean of the two energies in place of the larger would lift a rising
    level above the metric: measured, a tone 6 dB above a frame at 10 dB
    and ramping up took the start to 3280, true 600.) The metric is then
    read as it stands, so on a record whose first stretch by either
    measure is the same plateau — a frame in noise — the maximum, the frame
    start walked from it and the carrier offset are those of the metric's
    own maximum. A plateau is at most one symbol long (the cyclic prefix is
    at most ``nsc``), which sets the reach either side. A steady tone as
    loud as the frame ranks with a preamble under this as under the
    metric: its two halves are identical too.
    """
    L = nsc // 2
    n = metric.size
    energy = np.abs(r) ** 2
    p = _own_window_sums(np.conj(r[:-L]) * r[L:], L, n)
    louder = np.maximum(_own_window_sums(energy, L, n),
                        _own_window_sums(energy[L:], L, n))
    rank = np.zeros(n)
    # As for the metric, the division is done only where there is energy
    # to divide by, so no absolute floor ties the result to the record's
    # units.
    held = louder > 0.0
    rank[held] = np.abs(p[held]) ** 2 / louder[held] ** 2
    centre = int(np.argmax(rank))
    lo = max(0, centre - nsc)
    return lo + int(np.argmax(metric[lo:centre + nsc + 1]))


def schmidl_cox_sync(received, n_subcarriers, threshold=_SCHMIDL_COX_THRESHOLD):
    """Locate the Schmidl & Cox preamble and estimate the fractional carrier frequency offset.

    ``start`` is where the preamble's cyclic prefix begins, less a margin of
    ``ceil((1 - sqrt(0.9)) * n_subcarriers/2)`` samples left on purpose.

    Parameters
    ----------
    received : array_like
        The record to search.
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, >= 1.
    threshold : float, optional
        Lowest timing-metric peak taken as a preamble, in ``(0, 1]``; uacpy
        guidance. Default is 0.5.

    Returns
    -------
    start : int or None
        The start; None when the metric peak is below ``threshold``.
    cfo : float
        Carrier frequency offset, cycles/sample, from the half-symbol phase.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_subcarriers`` below 1, a ``threshold``
        outside ``(0, 1]``.

    See Also
    --------
    schmidl_cox_metric : The curve searched.
    remove_cfo : Takes ``cfo``.
    OFDMReceiver : Caps the margin at half the cyclic prefix.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = comms.schmidl_cox_preamble(64, 16)
    >>> x = np.r_[np.zeros(30), p, comms.ofdm_symbol(np.ones(64), 64, 16)]
    >>> comms.schmidl_cox_sync(x, 64)[0]
    28
    """
    r = np.asarray(received, dtype=complex).ravel()
    nsc = _require_subcarrier_count(n_subcarriers, "schmidl_cox_sync")
    thr = float(threshold)
    if not 0.0 < thr <= 1.0:
        raise ConfigurationError(
            f"schmidl_cox_sync: threshold must be in (0, 1], the range of "
            f"the timing metric; got {threshold!r}.")
    metric, p = _schmidl_cox_terms(r, nsc)
    if metric.size == 0 or not np.any(metric):
        return None, 0.0
    peak = _plateau_peak(r, nsc, metric)
    # Two exactly identical halves give |P| = R and hence M = 1; a peak below
    # `thr` is not taken as a preamble.
    if metric[peak] < thr:
        return None, 0.0
    # The two halves are L = nsc/2 samples apart, so P accumulates a phase of
    # 2*pi*cfo*L = pi*cfo*nsc; unambiguous only for |cfo| < 1/nsc.
    cfo = np.angle(p[peak]) / (np.pi * nsc)        # cycles/sample
    # The CP is a copy of the symbol tail, so M(d) is already maximal from
    # the frame boundary through the CP — the plateau STARTS at the frame
    # start and argmax wanders it under noise (S&C Fig. 3). Walk left from
    # the argmax to where M(d) crosses 90 % of the peak. M(d) ramps as
    # ((L-k)/L)^2 into the plateau, so the crossing sits (1 - sqrt(0.9))·L
    # ~ L/20 = nsc/40 samples BEFORE the frame boundary
    # (_schmidl_cox_backoff) — a deliberate margin that keeps the FFT
    # window inside the CP under multipath (measured: clean-frame yield at
    # 20 dB, D=6, is 100 % here against 50 % for a fixed -cp step). Lowering
    # the 0.9 constant widens that margin; raising it removes it. The margin
    # is spent from the CP, which this function does not know:
    # OFDMReceiver.receive caps it at half the CP.
    threshold = _SC_EDGE_FRACTION * metric[peak]
    start = peak
    while start > 0 and metric[start - 1] >= threshold:
        start -= 1
    return start, float(cfo)


def remove_cfo(signal, cfo):
    """Remove a carrier frequency offset from a baseband signal: ``x * exp(-2j*pi*cfo*n)``.

    ``remove_cfo(x, -cfo)`` puts an offset on.

    Parameters
    ----------
    signal : array_like
        Complex baseband samples.
    cfo : float
        The offset to remove, cycles/sample.

    Returns
    -------
    ndarray of complex
        The de-rotated samples.

    See Also
    --------
    schmidl_cox_sync : Estimates ``cfo``.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> x = np.exp(2j * np.pi * 0.01 * np.arange(4))
    >>> bool(np.allclose(comms.remove_cfo(x, 0.01), 1.0))
    True
    """
    x = np.asarray(signal, dtype=complex)
    n = np.arange(x.size)
    return x * np.exp(-2j * np.pi * float(cfo) * n)


def estimate_channel(rx_pilot_symbol, pilot_values, n_subcarriers, cp_len):
    """Per-subcarrier least-squares channel estimate ``H`` from one known pilot block.

    A subcarrier the pilot does not load (below ``1e-12`` of its peak
    magnitude) comes back as zero.

    Parameters
    ----------
    rx_pilot_symbol : array_like
        The received CP-prefixed pilot block, ``cp_len + n_subcarriers``
        samples.
    pilot_values : array_like
        The transmitted subcarrier values of the pilot.
    n_subcarriers : int
        Subcarriers per OFDM block, the FFT length, >= 1.
    cp_len : int
        Cyclic-prefix length in samples, in ``0..n_subcarriers``.

    Returns
    -------
    ndarray of complex
        ``H``, ``n_subcarriers`` values.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_subcarriers`` below 1, a ``cp_len``
        outside ``0..n_subcarriers``, a block of the wrong length.

    See Also
    --------
    ofdm_demodulate : Takes ``H`` as ``channel_response``.
    equalize_subcarriers : Divides by it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> pilot = np.exp(0.5j * np.pi * np.arange(64))
    >>> rx = comms.apply_channel(comms.ofdm_symbol(pilot, 64, 16), [1.0, 0.5j])
    >>> H = comms.estimate_channel(rx[:80], pilot, 64, 16)
    >>> bool(np.allclose(H, comms.subcarrier_response([1.0, 0.5j], 64)))
    True
    """
    nsc = _require_subcarrier_count(n_subcarriers, "estimate_channel")
    cp = _require_cp_len(cp_len, nsc, "estimate_channel")
    rx = np.asarray(rx_pilot_symbol, dtype=complex)
    # A short block slices to fewer than nsc samples and reaches the division
    # by ``pilot`` as a broadcast ValueError naming only the two lengths. The
    # frame layout is what the caller got wrong, so name it: zero-padding the
    # FFT instead would fabricate an estimate for subcarriers nothing excited.
    if rx.size < cp + nsc:
        raise ConfigurationError(
            f"estimate_channel: rx_pilot_symbol holds {rx.size} samples but a "
            f"CP-prefixed pilot block is cp_len + n_subcarriers = {cp} + "
            f"{nsc} = {cp + nsc} samples. Pass the whole block, starting at "
            f"the cyclic prefix.")
    rx = rx[cp:cp + nsc]
    rxf = np.fft.fft(rx) / np.sqrt(nsc)
    pilot = np.asarray(pilot_values, dtype=complex)
    mag = np.abs(pilot)
    peak = float(mag.max()) if mag.size else 0.0
    loaded = (mag > _PILOT_REL_FLOOR * peak if peak > 0.0
              else np.zeros(mag.shape, dtype=bool))
    return np.where(loaded, rxf / np.where(loaded, pilot, 1.0), 0.0)
