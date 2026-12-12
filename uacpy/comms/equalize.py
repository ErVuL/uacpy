"""Undoing the delay spread: least-squares and sparse (OMP) channel
estimates, the MMSE, LMS and RLS equalisers, and the decision-feedback
equaliser (:class:`DFE`) with its optional carrier PLL."""

from __future__ import annotations

import operator
from typing import Optional

import numpy as np

from uacpy.comms.channel import _channel_array
from uacpy.comms.constellations import slicer
from uacpy.core.exceptions import ConfigurationError
from uacpy.core._repr import SettingsRepr


#: The LMS step size and the RLS forgetting factor the adaptive
#: equalizers default to (uacpy guidance).
LMS_DEFAULT_STEP = 0.01
RLS_DEFAULT_FORGET = 0.99


#: The RLS initialisation ``P(0) = I / RLS_INIT_DELTA`` (uacpy guidance).
RLS_INIT_DELTA = 1e-2


#: Column-norm floor for OMP atom normalisation, RELATIVE to the largest
#: column norm. Guards the division against an all-zero column without
#: putting an absolute scale into a dimensional quantity.
_COLUMN_NORM_REL_FLOOR = 1e-12


def _conv_matrix(tx, n_taps, n_rows, who):
    """Tall convolution matrix ``A`` with ``A[k, l] = tx[k - l]`` (causal),
    its refusal naming ``who``."""
    if n_taps > n_rows:
        raise ConfigurationError(
            f"{who}: n_taps ({n_taps}) exceeds the number of "
            f"available pilot/received samples ({n_rows}); reduce n_taps or "
            "provide more pilots."
        )
    p = np.asarray(tx, dtype=complex)
    A = np.zeros((n_rows, n_taps), dtype=complex)
    for l in range(n_taps):
        A[l:, l] = p[: n_rows - l]
    return A


def ls_estimate(received, tx_pilots, n_taps):
    """Estimate an ``n_taps`` channel from known pilots by least squares.

    Solves ``received ≈ A h``, ``A`` the pilot convolution matrix.

    Parameters
    ----------
    received : array_like
        The received samples over the pilots.
    tx_pilots : array_like
        The transmitted pilot samples.
    n_taps : int
        Channel taps to estimate, at most the pilot count.

    Returns
    -------
    ndarray of complex
        The ``n_taps`` channel taps.

    Raises
    ------
    ConfigurationError
        Without a code: more taps than pilot samples.

    See Also
    --------
    omp_estimate : A sparse estimate.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = comms.psk_qam_modulate(np.random.default_rng(0).integers(0, 2, 100), 'qpsk')
    >>> h = comms.ls_estimate(comms.apply_channel(p, [1.0, 0.5])[:p.size], p, 2)
    >>> np.round(h.real, 6).tolist()
    [1.0, 0.5]
    """
    r = np.asarray(received, dtype=complex).ravel()
    n = min(r.size, np.asarray(tx_pilots).size)
    A = _conv_matrix(tx_pilots, n_taps, n, "ls_estimate")
    h, *_ = np.linalg.lstsq(A, r[:n], rcond=None)
    return h


def omp_estimate(received, tx_pilots, n_taps, sparsity):
    """Sparse channel estimate by orthogonal matching pursuit.

    At most ``sparsity`` non-zero taps among ``n_taps`` candidate delays.

    Parameters
    ----------
    received : array_like
        The received samples over the pilots.
    tx_pilots : array_like
        The transmitted pilot samples.
    n_taps : int
        Candidate delays (taps).
    sparsity : int
        Non-zero taps to recover, in ``1..n_taps``.

    Returns
    -------
    ndarray of complex
        ``n_taps`` taps, zero off the support.

    Raises
    ------
    ConfigurationError
        Without a code: a ``sparsity`` outside ``1..n_taps``, more taps than
        pilot samples.

    See Also
    --------
    ls_estimate : The dense estimate.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = comms.psk_qam_modulate(np.random.default_rng(0).integers(0, 2, 100), 'qpsk')
    >>> rx = comms.apply_channel(p, [1.0, 0, 0, 0.5])[:p.size]
    >>> np.round(np.abs(comms.omp_estimate(rx, p, 6, 2)), 6).tolist()
    [1.0, 0.0, 0.0, 0.5, 0.0, 0.0]
    """
    if sparsity < 1 or sparsity > n_taps:
        raise ConfigurationError(
            f"omp_estimate: need 1 <= sparsity <= n_taps; got "
            f"sparsity={sparsity}, n_taps={n_taps}.")
    r = np.asarray(received, dtype=complex).ravel()
    n = min(r.size, np.asarray(tx_pilots).size)
    A = _conv_matrix(tx_pilots, n_taps, n, "omp_estimate")
    y = r[:n]
    residual = y.copy()
    support: list[int] = []
    coeffs = np.zeros(0, dtype=complex)
    # The selection rule |A^H r| / norms is scale-invariant on its own:
    # scaling the pilots and the record together scales every projection
    # identically, so the argmax does not move. A bare ``+ 1e-12`` would break
    # that, because the offset is absolute while the norms are dimensional.
    # It bites whenever adjacent columns are near-degenerate, which is the
    # NORMAL condition here — neighbouring delay lags are highly correlated.
    # Measured on a 40-lag grid whose column norms span 49x, with the top
    # three normalised projections tied to six decimals: such an epsilon is
    # 2.3e-11 of the smallest norm at unit scale (harmless, support [3, 30])
    # and 2.3e-5 at 1e-6 scale, where it reorders the tie and returns
    # [0, 30] — the same channel in Pa rather than µPa would estimate a
    # different delay. A relative floor guards against an all-zero column,
    # the one case an offset is for, without setting a scale.
    # Same idiom as ``_ZF_REL_FLOOR`` here and ``_PILOT_REL_FLOOR`` in
    # comms.ofdm.
    raw_norms = np.linalg.norm(A, axis=0)
    peak_norm = float(raw_norms.max()) if raw_norms.size else 0.0
    norms = np.maximum(raw_norms, _COLUMN_NORM_REL_FLOOR * peak_norm) \
        if peak_norm > 0.0 else np.ones_like(raw_norms)
    for _ in range(int(sparsity)):
        proj = np.abs(A.conj().T @ residual) / norms
        proj[support] = -1.0
        support.append(int(np.argmax(proj)))
        As = A[:, support]
        coeffs, *_ = np.linalg.lstsq(As, y, rcond=None)
        residual = y - As @ coeffs
    h = np.zeros(n_taps, dtype=complex)
    h[support] = coeffs
    return h


# Zero-forcing floor, as a fraction of the channel's own peak power |H|^2.
# Relative because |H|^2 carries whatever amplitude scale the caller's channel
# is in: an absolute floor silently makes the result a function of those units
# — a channel holding 1e-5 of propagation gain equalised to EVM 0.014, and
# 1e-6 to 0.54. `acoustic_signal.frf._etfe_divide` states the same rule for
# a transfer function, and `comms.ofdm._PILOT_REL_FLOOR` for a pilot magnitude.
_ZF_REL_FLOOR = 1e-12


def _regularizer(h2, snr_linear):
    """Denominator offset for ``conj(H)/(|H|^2 + eps)``, in the units of ``h2``.

    Zero-forcing (``snr_linear is None``) uses a floor at ``_ZF_REL_FLOOR`` of
    the peak subcarrier power, which only keeps a spectral null finite. MMSE
    uses the physical noise-to-signal ratio, expressed in those same units:
    ``snr_linear`` is the SNR at the equalizer input, so the noise power that
    goes with it is ``mean(|H|^2) / snr``. Both return 0.0 for a channel with
    no power at all, which leaves the caller's ``0/0`` to be masked there.
    """
    peak = float(h2.max()) if h2.size else 0.0
    if peak <= 0.0:
        return 0.0
    if snr_linear is None:
        return _ZF_REL_FLOOR * peak
    return float(h2.mean()) / float(snr_linear)


def complex_gain(reference, received):
    """The least-squares complex gain ``g`` of ``received ≈ g * reference``.

    ``vdot(reference, received) / vdot(reference, reference)``: the one-tap
    equaliser of a known training sequence.

    Parameters
    ----------
    reference : array_like
        The known sequence.
    received : array_like
        The received copy of it.

    Returns
    -------
    complex
        The gain; NaN when ``reference`` carries no energy.

    See Also
    --------
    ls_estimate : A multi-tap channel estimate.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> complex(comms.complex_gain([1, 1j], [2j, -2]))
    2j
    """
    reference = np.asarray(reference, dtype=complex).ravel()
    received = np.asarray(received, dtype=complex).ravel()
    denom = np.vdot(reference, reference)
    return np.vdot(reference, received) / denom if denom else complex(np.nan)


def mmse_equalizer(received, h, snr_linear):
    """Block MMSE (Wiener) equalization of ``received`` for a known channel ``h``.

    ``W(f) = H*(f) / (|H(f)|**2 + mean(|H|**2)/snr_linear)``, applied by FFT, so
    the equalization is circular.

    Parameters
    ----------
    received : array_like
        The received samples, at least as long as ``h``.
    h : array_like or ChannelTaps
        The channel impulse response.
    snr_linear : float
        SNR at the equalizer input, a linear power ratio > 0; a large one
        approaches zero-forcing.

    Returns
    -------
    ndarray of complex
        The equalized samples; zeros for a channel of no power.

    Raises
    ------
    ConfigurationError
        Without a code: an ``snr_linear`` not > 0, ``h`` longer than
        ``received``.

    See Also
    --------
    ofdm_demodulate : The cyclic-prefix form, per subcarrier.
    dfe_equalizer : The adaptive form.

    Notes
    -----
    The wrap corrupts the first ``len(h) - 1`` outputs: give ``received`` a
    cyclic prefix of at least that length, or discard them.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> s = comms.psk_qam_modulate([0, 1, 1, 0] * 16, '16qam')
    >>> y = comms.mmse_equalizer(np.fft.ifft(np.fft.fft(s) * np.fft.fft([1, 0.5], s.size)),
    ...                          [1, 0.5], 1e12)
    >>> bool(np.allclose(y, s))
    True
    """
    r = np.asarray(received, dtype=complex)
    snr = float(snr_linear)
    if not snr > 0.0:
        raise ConfigurationError(
            f"mmse_equalizer: snr_linear must be > 0 (linear power ratio, not "
            f"dB); got {snr_linear!r}. A non-positive value makes the Wiener "
            "regularizer mean(|H|^2)/snr zero or negative, which un-damps "
            "the inverse.")
    hc = np.asarray(_channel_array(h), dtype=complex).ravel()
    if hc.size > r.size:
        # np.fft.fft(h, r.size) would truncate the channel to the transform
        # length and equalize a channel the caller never described.
        raise ConfigurationError(
            f"mmse_equalizer: channel h has {hc.size} taps but received is only "
            f"{r.size} samples, so the length-{r.size} transform would drop "
            f"the tail of h. The circular equalization needs received at least as "
            f"long as h (and a cyclic prefix of >= {hc.size - 1} samples).")
    H = np.fft.fft(hc, r.size)
    h2 = np.abs(H) ** 2
    eps = _regularizer(h2, snr)
    if eps <= 0.0:
        # A channel with no power anywhere: nothing is recoverable, which is
        # the all-zero output conj(H)/(0 + 1/snr) already gave.
        return np.zeros_like(r)
    W = np.conj(H) / (h2 + eps)
    return np.fft.ifft(np.fft.fft(r) * W)


def lms_equalizer(received, constellation, n_taps=11, step=LMS_DEFAULT_STEP,
                  train=None):
    """Symbol-spaced linear LMS equalizer.

    Trains on ``train``, then runs decision-directed.

    Parameters
    ----------
    received : array_like
        The received symbols, one sample per symbol.
    constellation : array_like
        The symbol set decisions are sliced to.
    n_taps : int, optional
        Equalizer taps, >= 1; uacpy guidance. Default is 11.
    step : float, optional
        LMS step size; uacpy guidance. Default is 0.01.
    train : array_like, optional
        Training symbols, the transmitted ones delayed by ``n_taps // 2``.
        Default is None: decision-directed from the start.

    Returns
    -------
    eq_symbols : ndarray of complex
        The equalised symbols, lagging ``received`` by the centre-tap index.
    mse : ndarray
        The squared error ``|e|**2`` at each symbol, the learning curve.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_taps`` below 1.

    See Also
    --------
    rls_equalizer : Converges faster.
    dfe_equalizer : Adds feedback taps and a PLL.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> rx = comms.psk_qam_modulate([0, 1] * 50, 'qpsk')
    >>> eq, mse = comms.lms_equalizer(rx, comms.constellation('qpsk'))
    >>> eq.shape, mse.shape
    ((50,), (50,))
    """
    return _dfe_core(received, constellation, n_taps, 0, step, None, 0.0, train,
                     who="lms_equalizer", taps_name="n_taps")


def rls_equalizer(received, constellation, n_taps=11,
                  forget=RLS_DEFAULT_FORGET, train=None):
    """Symbol-spaced linear RLS equalizer; faster to converge than LMS.

    Trains on ``train``, then runs decision-directed.

    Parameters
    ----------
    received : array_like
        The received symbols, one sample per symbol.
    constellation : array_like
        The symbol set decisions are sliced to.
    n_taps : int, optional
        Equalizer taps, >= 1; uacpy guidance. Default is 11.
    forget : float, optional
        RLS forgetting factor, in ``(0, 1]``; uacpy guidance. Default is 0.99.
    train : array_like, optional
        Training symbols, the transmitted ones delayed by ``n_taps // 2``.
        Default is None: decision-directed from the start.

    Returns
    -------
    eq_symbols : ndarray of complex
        The equalised symbols, lagging ``received`` by the centre-tap index.
    mse : ndarray
        The squared error ``|e|**2`` at each symbol, the learning curve.

    Raises
    ------
    ConfigurationError
        Without a code: an ``n_taps`` below 1, a ``forget`` outside ``(0, 1]``.

    See Also
    --------
    lms_equalizer : Cheaper per symbol.
    dfe_equalizer : Adds feedback taps and a PLL.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> rx = comms.psk_qam_modulate([0, 1] * 50, 'qpsk')
    >>> eq, mse = comms.rls_equalizer(rx, comms.constellation('qpsk'))
    >>> eq.shape
    (50,)
    """
    return _dfe_core(received, constellation, n_taps, 0, 0.0, forget, 0.0, train,
                     who="rls_equalizer", taps_name="n_taps")


def dfe_equalizer(received, constellation, n_ff=12, n_fb=6, step=None,
                  forget=None, pll_gain=0.0, train=None):
    """Adaptive decision-feedback equalizer with an optional carrier-phase PLL.

    LMS or RLS taps, trained on ``train`` then decision-directed; with
    ``n_fb=0`` and no PLL it is the linear :func:`lms_equalizer`.

    Parameters
    ----------
    received : array_like
        The received symbols, one sample per symbol.
    constellation : array_like
        The symbol set decisions are sliced to.
    n_ff : int, optional
        Feedforward taps, on the received samples, >= 1. Default is 12.
    n_fb : int, optional
        Feedback taps, on past decisions. Default is 6.
    step : float, optional
        LMS step size; refused with ``forget``. Default is None: 0.01 when
        ``forget`` is None.
    forget : float, optional
        RLS forgetting factor in ``(0, 1]``, selecting RLS. Default is None:
        LMS.
    pll_gain : float, optional
        Proportional gain of the second-order carrier PLL, rad per rad of
        error per symbol; 0 disables it. Default is 0.0.
    train : array_like, optional
        Training symbols, the transmitted ones delayed by the centre-tap
        index. Default is None: decision-directed from the start.

    Returns
    -------
    eq_symbols : ndarray of complex
        The equalised symbols, lagging ``received`` by the centre-tap index.
    mse : ndarray
        The squared error ``|e|**2`` at each symbol, the learning curve.

    Raises
    ------
    ConfigurationError
        Without a code: ``step`` and ``forget`` both given, an ``n_ff`` below 1, a ``forget`` outside
        ``(0, 1]``.

    See Also
    --------
    DFE : These settings, held for a link.
    lms_equalizer : The linear LMS form.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> c = comms.constellation('qpsk')
    >>> tx = comms.psk_qam_modulate(np.random.default_rng(0).integers(0, 2, 400), 'qpsk')
    >>> rx = comms.apply_channel(tx, [1.0, 0.4])[:tx.size]
    >>> train = np.r_[np.zeros(6), tx][:tx.size]
    >>> eq, mse = comms.dfe_equalizer(rx, c, forget=0.99, train=train)
    >>> bool(np.allclose(comms.slicer(eq[6:], c), tx[:-6]))
    True
    """
    return _dfe_equalizer(received, constellation, n_ff, n_fb, step, forget,
                          pll_gain, train, who="dfe_equalizer")


def _refuse_step_with_forget(step, forget, who):
    """Refuse an LMS ``step`` given beside the RLS ``forget``."""
    if step is not None and forget is not None:
        raise ConfigurationError(
            f"{who}: step={step!r} is the LMS step size and "
            f"forget={forget!r} switches to RLS adaptation, which reads "
            f"no step.",
            remediation="Pass step= for LMS or forget= for RLS, not both.")


def _dfe_equalizer(received, constellation, n_ff, n_fb, step, forget,
                   pll_gain, train, *, who):
    """:func:`dfe_equalizer` reporting its refusals as ``who``."""
    _refuse_step_with_forget(step, forget, who)
    step = LMS_DEFAULT_STEP if step is None else float(step)
    return _dfe_core(received, constellation, int(n_ff), int(n_fb), step,
                     forget, float(pll_gain), train, who=who)


class DFE(SettingsRepr):
    """Decision-feedback equalizer settings, with an optional carrier-phase PLL.

    The settings :func:`simulate_link`, :func:`ber_sweep` and
    :class:`CommsReceiver` take; :meth:`equalize` runs :func:`dfe_equalizer`.

    Parameters
    ----------
    n_ff : int, optional
        Feedforward taps, on the received samples, >= 1. Default is 12.
    n_fb : int, optional
        Feedback taps, on past decisions. Default is 6.
    step : float, optional
        LMS step size; refused with ``forget``. Default is None: 0.01 when
        ``forget`` is None.
    forget : float, optional
        RLS forgetting factor in ``(0, 1]``, selecting RLS. Default is None:
        LMS.
    pll_gain : float, optional
        Proportional gain of the second-order carrier PLL, rad per rad of
        error per symbol; 0 disables it. Default is 0.0.

    Raises
    ------
    ConfigurationError
        Without a code: ``step`` and ``forget`` both given.

    See Also
    --------
    dfe_equalizer : The equalizer as a function.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> eq = comms.DFE(forget=0.99, pll_gain=0.02)
    >>> eq.output_delay
    6
    """

    def __init__(self, n_ff: int = 12, n_fb: int = 6, *,
                 step: Optional[float] = None,
                 forget=None, pll_gain: float = 0.0):
        _refuse_step_with_forget(step, forget, "DFE")
        self.n_ff = int(n_ff)
        self.n_fb = int(n_fb)
        self.step = None if step is None else float(step)
        self.forget = forget
        self.pll_gain = float(pll_gain)

    @property
    def output_delay(self) -> int:
        """Symbols by which :meth:`equalize`'s output lags its input, ``n_ff // 2``.
        """
        return self.n_ff // 2

    def equalize(self, received, constellation, train=None):
        """Equalize symbol-spaced ``received`` with these settings.

        :func:`dfe_equalizer`; delay ``train`` by :attr:`output_delay` and read
        ``eq_symbols[output_delay:]``.

        Parameters
        ----------
        received : array_like
            The received symbols, one sample per symbol.
        constellation : array_like
            The symbol set decisions are sliced to.
        train : array_like, optional
            Training symbols, the transmitted ones delayed by :attr:`output_delay`.
            Default is None: decision-directed from the start.

        Returns
        -------
        eq_symbols : ndarray of complex
            The equalised symbols, lagging ``received`` by the centre-tap index.
        mse : ndarray
            The squared error ``|e|**2`` at each symbol, the learning curve.

        Raises
        ------
        ConfigurationError
            Without a code: an ``n_ff`` below 1, a ``forget`` outside
            ``(0, 1]``.
        """
        return _dfe_equalizer(received, constellation, self.n_ff, self.n_fb,
                              self.step, self.forget, self.pll_gain, train,
                              who="DFE.equalize")


def _require_equalizer(equalizer, who):
    """Refuse an ``equalizer`` the link harness and :class:`CommsReceiver`
    cannot run: one without the whole-number ``output_delay`` and the
    callable ``equalize`` they read (a name such as ``'dfe'``, or the
    :class:`DFE` class, whose ``output_delay`` is a property object),
    naming what to pass. None passes."""
    if equalizer is None:
        return
    try:
        operator.index(equalizer.output_delay)
        usable = callable(equalizer.equalize)
    except (AttributeError, TypeError):
        usable = False
    if not usable:
        raise ConfigurationError(
            f"{who}: equalizer must be a DFE or None; got "
            f"{type(equalizer).__name__} {equalizer!r:.60}.",
            remediation="Pass equalizer=comms.DFE(...) for a decision-"
                        "feedback equalizer, or None for none (a channel "
                        "is then divided by one fitted gain).",
            code='equalizer.not_an_equalizer', parameter='equalizer')


def _dfe_core(received, constellation, n_ff, n_fb, step, forget, pll_gain, train,
              *, who, taps_name="n_ff"):
    """The adaptive equaliser every entry point runs; refusals name ``who``,
    the function called, and ``taps_name``, its feed-forward length's
    parameter."""
    received = np.asarray(received, dtype=complex).ravel()
    c = np.asarray(constellation, dtype=complex)
    N = received.size
    ntaps = n_ff + n_fb
    if n_ff < 1:
        raise ConfigurationError(
            f"{who}: {taps_name} must be >= 1; got {n_ff}.")
    if forget is not None and not 0.0 < float(forget) <= 1.0:
        raise ConfigurationError(
            f"{who}: the RLS forgetting factor must be in (0, 1]; got "
            f"{forget!r}. The inverse-correlation update divides by it, so 0 "
            f"or a negative value makes the taps non-finite."
        )
    # Bring the record to unit mean power before adapting: the LMS step
    # bound, RLS's P(0), the centre-spike init and the unit-energy slicer all
    # carry an absolute scale, so unnormalised the answer would depend on the
    # caller's units (test_comms_equalizers pins the amplitude ladder). Done here
    # rather than tap-by-tap because the register mixes record-scale samples
    # with constellation-scale decisions; a no-op at unit input power.
    p_in = float(np.mean(np.abs(received) ** 2)) if received.size else 0.0
    if np.isfinite(p_in) and p_in > 0.0:
        received = received / np.sqrt(p_in)
    w = np.zeros(ntaps, dtype=complex)
    w[n_ff // 2] = 1.0                       # center-spike feedforward init
    uff = np.zeros(n_ff, dtype=complex)      # feedforward register (newest first)
    ufb = np.zeros(n_fb, dtype=complex)      # feedback register (past decisions)
    theta = 0.0
    phase_acc = 0.0
    kp = float(pll_gain)
    ki = kp * kp / 4.0                       # critically damped: kp = 2*z*wn, ki = wn^2 at z = 1
    use_rls = forget is not None
    if use_rls:
        lam = float(forget)
        P = np.eye(ntaps, dtype=complex) / RLS_INIT_DELTA   # P(0) = I/delta
    ntrain = 0 if train is None else len(np.asarray(train))
    train = None if train is None else np.asarray(train, dtype=complex)
    out = np.empty(N, dtype=complex)
    mse = np.empty(N)
    for k in range(N):
        uff = np.roll(uff, 1); uff[0] = received[k]
        # Carrier de-rotation applies to the received (feedforward)
        # section only — the feedback register holds decisions already in
        # the de-rotated constellation domain (Stojanovic-Proakis 1994).
        ur = np.concatenate([uff * np.exp(-1j * theta), ufb])
        d_hat = np.vdot(w, ur)               # w^H u
        d = train[k] if k < ntrain else slicer(d_hat, c)[0]
        e = d - d_hat
        mse[k] = abs(e) ** 2
        if use_rls:
            Pu = P @ ur
            g = Pu / (lam + np.vdot(ur, Pu))
            w = w + g * np.conj(e)
            P = (P - np.outer(g, np.conj(ur) @ P)) / lam
        else:
            w = w + step * ur * np.conj(e)
        if kp > 0:
            phi = np.angle(d_hat * np.conj(d))
            # NCO-based 2nd-order PLL (Stojanovic-Proakis 1994): theta is the
            # NCO phase accumulator, advanced each step by the proportional
            # correction kp*phi plus the integral (frequency) state phase_acc.
            # theta therefore tracks a constant CFO's ramping phase — it is the
            # loop integrator, not a double integration of phi.
            phase_acc += ki * phi
            theta += kp * phi + phase_acc
        ufb = np.roll(ufb, 1)
        if n_fb:
            ufb[0] = d
        out[k] = d_hat
    return out, mse
