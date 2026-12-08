"""Finding a known signal in a record: matched filtering, ambiguity and CFAR.

One question — *is my transmission in there, and where* — answered by
:func:`matched_filter` and :func:`pulse_compression`, with
:func:`processing_gain_dB` for what the compression buys and
:func:`ambiguity_function` for how delay and Doppler trade against each other.
:func:`cfar_normalize` divides an intensity record by a background estimate
from a split window around each cell, :func:`cfar_threshold` is the
constant that holds the false-alarm probability fixed for it, and
:func:`cfar_loss_dB` the SNR the estimate costs.
"""

from __future__ import annotations

import math
from collections import namedtuple
from typing import Optional
import warnings
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import (
    canonical_choice, require_non_negative, require_operating_point,
    require_positive_finite_scalar, require_probability, require_real_scalar,
    require_real_signal, require_whole_count, whole_number_or_none,
)
from uacpy.acoustic_signal._results import PlottedResult
from uacpy.acoustic_signal.spectral import _time_axis_last


# ──────────────────────────────────────────────────────────────────────
# Matched filtering, ambiguity and CFAR
#
# Finding a known transmission in a
# record, and what the compression buys.
# ──────────────────────────────────────────────────────────────────────


class AmbiguityResult(PlottedResult,
                      namedtuple("AmbiguityResult", "delays doppler_shifts amplitude")):
    """Ambiguity surface ``|chi|`` over ``delays`` and ``doppler_shifts``.

    The tuple is the measurement, so ``delays, doppler_shifts, amplitude = ...``
    keeps working; :meth:`plot` is the one obvious way to draw it.
    """

    __slots__ = ()

    _plotter = "plot_ambiguity"
    _plot_fields = ("delays", "doppler_shifts", "amplitude")

    def _field_units(self):
        return {"delays": "s", "doppler_shifts": "Hz", "amplitude": ""}


def matched_filter(received, replica, *, mode: str = "full", normalize: bool = True,
                   axis=None):
    """Matched-filter (replica-correlation) output = pulse compression.

    The sonar operation: correlate against a known transmit waveform. The
    comms receive filter that completes a Nyquist pulse is
    :func:`uacpy.comms.rrc_matched_filter`, a different thing under a name
    that is standard in its own field.

    Cross-correlates ``received`` with ``replica`` by convolving against the
    conjugated, time-reversed replica. For an LFM/HFM/m-sequence transmit, the
    output peaks at each echo delay with main-lobe width ~ ``1/B``. Complex
    inputs are supported (pass analytic signals for bandpass data).

    Parameters
    ----------
    received : array_like
        Received record, time along ``axis``; every other axis is a channel
        (an array recording), each filtered with the one replica.
    replica : 1-D array
        The transmitted replica.
    mode : {'full', 'same', 'valid'}
        Output length convention (see ``scipy.signal.fftconvolve``).
    normalize : bool
        Divide by the replica energy so a perfectly matched, unit-amplitude
        echo compresses to unit peak.
    axis : int, optional
        The time axis of a multichannel ``received``, as on
        :func:`~uacpy.acoustic_signal.welch`: unset, the last axis, and a 2-D
        record shaped like ``read_wav``'s ``(n_samples, n_channels)`` is
        refused rather than filtered across its channels — pass ``axis=0``.

    Returns
    -------
    ndarray
        Matched-filter output (complex if either input is complex): the
        channel axes first, the lag axis last.
    """
    h = np.asarray(replica)
    if h.ndim != 1:
        raise ConfigurationError(
            f"matched_filter: replica must be 1-D; got replica shape "
            f"{h.shape}.")
    r = np.asarray(_time_axis_last(received, axis, "matched_filter",
                                   name="received", verb="filtered"))
    if r.ndim == 0:
        raise ConfigurationError(
            "matched_filter: received has no time axis; got a scalar.")
    if h.size == 0:
        raise ConfigurationError("matched_filter: replica must be non-empty.")
    energy = float(np.sum(np.abs(h) ** 2))
    if normalize and energy == 0.0:
        raise ConfigurationError(
            "matched_filter: replica carries no energy, so the unit-peak "
            "normalisation divides by zero and every output sample is nan. "
            "Pass the transmitted waveform as the replica, or normalize=False "
            "for the un-normalised correlation.")
    kernel = np.conj(h[::-1]).reshape((1,) * (r.ndim - 1) + (h.size,))
    y = fftconvolve(r, kernel, mode=mode, axes=-1)
    if normalize:
        y = y / energy
    return y


def pulse_compression(received, replica, sample_rate: float, *, normalize: bool = True,
                      axis=None):
    """Matched filter returning a lag axis in seconds.

    Returns ``(lags, compressed)`` where ``lags`` is the echo-delay axis in
    seconds (lag 0 = replica aligned with the start of ``received``).

    Parameters
    ----------
    received : array_like
        The received record.
    replica : array_like
        The transmitted waveform.
    sample_rate : float
        Sample rate (Hz).
    normalize : bool, optional
        Divide by the replica energy, so a matched unit-amplitude echo
        compresses to unit peak. Default True.
    axis : int, optional
        The time axis of a multichannel ``received``, as on
        :func:`matched_filter`; ``compressed`` then carries the channel axes
        first and the lag axis last.
    """
    h = np.asarray(replica)
    fs = require_positive_finite_scalar(
        sample_rate, "pulse_compression", "sample_rate", " Hz")
    comp = matched_filter(received, h, mode="full", normalize=normalize,
                          axis=axis)
    lags = (np.arange(comp.shape[-1]) - (h.size - 1)) / fs
    return lags, comp


def processing_gain_dB(bandwidth: float, duration: float) -> float:
    """Matched-filter processing gain (dB) = ``10*log10(B*T)``.

    For a spreading code the same gain is ``10*log10(N)`` with ``N`` the chip
    count (``N = B*T`` for chips of duration ``1/B``); that form, taking the
    code itself, is :func:`uacpy.comms.spreading_gain_dB`.

    Parameters
    ----------
    bandwidth : float
        Signal bandwidth (Hz).
    duration : float
        Signal duration (s).
    """
    # Each factor on its own: two negatives make a positive product, and a
    # NaN fails every comparison.
    bandwidth, duration = float(bandwidth), float(duration)
    if not (np.isfinite(bandwidth) and bandwidth > 0.0
            and np.isfinite(duration) and duration > 0.0):
        raise ConfigurationError(
            f"processing_gain_dB: B and T must each be > 0 and finite; got "
            f"bandwidth={bandwidth!r}, duration={duration!r}.")
    return float(10.0 * np.log10(bandwidth * duration))


# Largest ambiguity surface ``ambiguity_function`` will allocate:
# n_doppler_shifts x (2N-1) float64 cells. 2**27 cells is 1 GiB, matching the 1 GiB
# ceiling ``channel._MAX_DEFAULT_TAPS`` sets for the same reason. A 10 s pulse
# at 96 kHz on the default 101-Doppler grid asks for 1.44 GiB, and the Python
# loop of full-length fftconvolves over it runs for minutes, so past this the
# caller decimates or narrows the grid rather than having one long waveform
# allocate that much silently.
_MAX_AMBIGUITY_CELLS = 1 << 27


#: Doppler bins :func:`ambiguity_function` evaluates when ``n_doppler_shifts`` is
#: unset, spanning ``+/- sample_rate / _AMBIGUITY_DOPPLER_SPAN_DIVISOR``
#: (uacpy guidance).
_AMBIGUITY_N_DOPPLER = 101
_AMBIGUITY_DOPPLER_SPAN_DIVISOR = 20.0


def ambiguity_function(waveform, sample_rate: float, *, doppler_shifts=None,
                       n_doppler_shifts: Optional[int] = None):
    """Narrowband range-Doppler ambiguity surface ``|chi(tau, nu)|``.

    ``chi(tau, nu) = sum_t s(t) conj(s(t - tau)) exp(j*2*pi*nu*t)``, normalised
    so the matched peak at ``(0, 0)`` is 1: the narrowband ambiguity function
    (Abraham, *Underwater Acoustic Signal Processing*, §8.3.2.1).

    Parameters
    ----------
    waveform : 1-D array
        Complex (or real) baseband transmit waveform.
    sample_rate : float
        Sample rate (Hz).
    doppler_shifts : array, optional
        Doppler shifts (Hz) to evaluate. Default: ``n_doppler_shifts`` points spanning
        ``+/- sample_rate/20`` (uacpy guidance).
    n_doppler_shifts : int, optional
        Number of Doppler bins when ``doppler_shifts`` is None; unset, 101
        (uacpy guidance). Given with ``doppler_shifts`` it is not used and
        gets a ``FallbackWarning``.

    Returns
    -------
    AmbiguityResult
        Namedtuple ``(delays, doppler_shifts, amplitude)``: the delay axis (s,
        length ``2*N-1``), the Doppler axis (Hz), and ``|chi|`` with shape
        ``(n_doppler_shifts, 2*N-1)``.
    """
    s = np.asarray(waveform, dtype=complex)
    if s.ndim != 1 or s.size == 0:
        raise ConfigurationError(
            "ambiguity_function: waveform must be 1-D non-empty; "
            f"got shape {s.shape}.")
    n = s.size
    fs = require_positive_finite_scalar(
        sample_rate, "ambiguity_function", "sample_rate", " Hz")
    t = np.arange(n) / fs
    if doppler_shifts is None:
        fmax = fs / _AMBIGUITY_DOPPLER_SPAN_DIVISOR
        doppler_shifts = np.linspace(
            -fmax, fmax,
            _AMBIGUITY_N_DOPPLER if n_doppler_shifts is None else int(n_doppler_shifts))
    elif n_doppler_shifts is not None:
        warnings.warn(
            f"ambiguity_function: doppler_shifts= is the Doppler axis itself, "
            f"so n_doppler_shifts={n_doppler_shifts!r}, which builds one, is not used.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    doppler_shifts = np.atleast_1d(np.asarray(doppler_shifts, dtype=float))
    cells = int(doppler_shifts.size) * (2 * n - 1)
    if cells > _MAX_AMBIGUITY_CELLS:
        raise ConfigurationError(
            f"ambiguity_function: the surface would be "
            f"{doppler_shifts.size} x {2 * n - 1} = {cells} float64 cells "
            f"({cells * 8 / 2 ** 30:.2f} GiB), past the "
            f"{_MAX_AMBIGUITY_CELLS} cell cap "
            f"({_MAX_AMBIGUITY_CELLS * 8 / 2 ** 30:.2f} GiB). It also runs "
            f"one full-length FFT convolution per Doppler row. Shorten the "
            f"waveform, decimate it, or pass fewer n_doppler_shifts / doppler_shifts "
            f"candidates.")
    energy = float(np.sum(np.abs(s) ** 2))
    if energy == 0.0:
        raise ConfigurationError(
            "ambiguity_function: waveform carries no energy, so normalising "
            "the (0, 0) peak to 1 divides by zero and the whole surface is "
            "nan. Pass the transmit waveform.")
    rev = np.conj(s[::-1])
    amp = np.empty((doppler_shifts.size, 2 * n - 1))
    for i, nu in enumerate(doppler_shifts):
        sd = s * np.exp(2j * np.pi * nu * t)
        amp[i] = np.abs(fftconvolve(sd, rev, mode="full"))
    amp /= energy
    lags = (np.arange(2 * n - 1) - (n - 1)) / fs
    return AmbiguityResult(lags, doppler_shifts, amp)


# ──────────────────────────────────────────────────────────────────────
# Constant false alarm rate (CFAR) normalisation
#
# A threshold on the matched-filter intensity set from the cells around
# the test cell, not from a known noise level.
# ──────────────────────────────────────────────────────────────────────

_CFAR_METHODS = ('cell_averaging', 'order_statistic')

#: Training values an order-statistic block holds at once; the whole record
#: would hold ``n_training`` copies of it.
_CFAR_BLOCK_VALUES = 1 << 22


def _cfar_rank(n_cells, method, rank, who, name):
    """``(method, L, k)`` for one CFAR call: the canonical method, the
    training-cell count ``n_cells`` passed as argument ``name`` (a float
    for ``'cell_averaging'``, which accepts the non-integer equivalent count
    of an oversampled window; an int for ``'order_statistic'``) and the
    rank (``None`` for cell averaging). A ``rank`` given with cell averaging
    is not used and gets a ``FallbackWarning``; unset, the order-statistic
    rank is ``ceil(3L/4)`` (Abraham, *Underwater Acoustic Signal
    Processing*, p.610, after his ref. [66])."""
    method = canonical_choice(method, _CFAR_METHODS, who, 'method')
    if method == 'cell_averaging':
        length = require_positive_finite_scalar(n_cells, who, name, ' cells')
        if rank is not None:
            warnings.warn(
                f"{who}: rank={rank!r} is the order-statistic rank, so "
                f"method='cell_averaging', which averages every training "
                f"cell, does not use it.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return method, length, None
    length = require_whole_count(n_cells, who, name, 'cells')
    if rank is None:
        return method, length, math.ceil(0.75 * length)
    k = require_whole_count(rank, who, 'rank', 'cells')
    if k > length:
        raise ConfigurationError(
            f"{who}: rank must not exceed {name}={length}; got {k}.",
            code='rank.out_of_range', parameter='rank')
    return method, length, k


def _cfar_threshold(pf, n_independent, *, method, rank, who):
    """Labelled twin of :func:`cfar_threshold`: ``who`` names the call in a
    refusal or warning, and ``pf`` is one probability or a sequence of them
    (one array out), so a caller needing two thresholds validates and warns
    once."""
    method, length, k = _cfar_rank(n_independent, method, rank, who,
                                   'n_independent')
    probs = np.atleast_1d(require_probability(pf, who, 'pf'))
    neg_log = -np.log(probs)
    if method == 'cell_averaging':
        with np.errstate(over='ignore'):
            return length * np.expm1(neg_log / length)
    if k == 1:
        with np.errstate(over='ignore'):
            return length * np.expm1(neg_log)
    cells = length - np.arange(k)            # L - l + 1 for l = 1..k
    out = np.empty(probs.size)
    for i, nl in enumerate(neg_log):
        def g(h):
            return np.sum(np.log1p(h / cells)) - nl
        lo = (length - k + 1) * math.expm1(nl / k)
        hi = length * math.expm1(nl / k)
        out[i] = brentq(g, 0.5 * lo, 2.0 * hi, xtol=1e-14 * hi,
                        rtol=4 * np.finfo(float).eps)
    return out


def cfar_threshold(pf, *, n_independent, method='cell_averaging',
                   rank=None) -> float:
    """Threshold ``h`` on the CFAR statistic ``T = Y / lambda_hat`` for a
    false-alarm probability ``pf``, in noise whose training cells are
    independent and exponentially distributed (a squared envelope of
    Gaussian noise).

    ``T`` is what :func:`cfar_normalize` returns: the test cell's intensity
    over the background estimate. ``'cell_averaging'`` divides by the mean of
    the ``L`` training cells, and ``P_f = (1 + h/L)**(-L)`` (Abraham,
    *Underwater Acoustic Signal Processing*, Eq. 8.336, p.596; Barkat,
    *Signal Detection and Estimation*, Eqs. 11.17-11.18, p.658, who
    thresholds the sum, hence ``h = L*T`` there), solved as
    ``h = L*expm1(-ln(pf)/L)``. It tends to ``-ln(pf)``, the threshold on a
    known noise power, as ``L`` grows (p.596). ``'order_statistic'`` divides
    by the ``k``-th smallest training cell, and
    ``P_f = prod_{l=1..k} [1 + h/(L - l + 1)]**(-1)`` (Eq. 8.372, p.606),
    solved by root finding on its logarithm; ``k = 1`` is the closed form
    ``h = L*expm1(-ln(pf))``.

    ``L`` is ``n_independent``, the number of independent training cells,
    not the window :func:`cfar_normalize` averages (its ``n_training``). An
    oversampled window holds fewer: pass the equivalent count
    ``L_eq = 2*T_half*W + 2`` for a split window of ``T_half`` seconds a
    side at bandwidth ``W`` (Eq. 8.339, p.597), which cell averaging accepts
    non-integer. The thresholds hold for a background that is stationary
    over the window and free of interferers; neither is checked.

    Parameters
    ----------
    pf : float
        Probability of false alarm, in (0, 1).
    n_independent : float or int
        Independent training cells ``L``, above 0; a whole number for
        ``'order_statistic'``.
    method : {'cell_averaging', 'order_statistic'}, optional
        Background estimate, matched in any case; default cell averaging.
    rank : int, optional
        Order-statistic rank ``k``, 1 to ``n_independent``; unset,
        ``ceil(3L/4)`` (Abraham p.610). Given with cell averaging it is not
        used and gets a ``FallbackWarning``.

    Returns
    -------
    float
        The threshold ``h`` on ``T``, linear (not dB). It is ``inf`` where
        its closed form passes the largest float ``DBL_MAX`` (about
        1.8e308): under cell averaging for ``pf < (L/DBL_MAX)**L``, which a
        float ``pf`` reaches only for ``n_independent`` below about 1.05
        (``pf=1e-200`` at ``n_independent=0.5``); under the order statistic
        with ``rank=1`` for ``pf < L/DBL_MAX``.
    """
    pf = require_real_scalar(pf, 'cfar_threshold: pf', parameter='pf')
    return float(_cfar_threshold(pf, n_independent, method=method,
                                 rank=rank, who='cfar_threshold')[0])


def cfar_loss_dB(pd, pf, *, n_independent, method='cell_averaging',
                 rank=None) -> float:
    """SNR (dB) a CFAR detector needs beyond a detector that knows the
    noise power, for the same ``pd`` at ``pf``: the cost of estimating the
    background from ``n_independent`` independent cells.

    The signal is Gaussian-fluctuating and one pulse; the deterministic
    signal is close to it (Abraham, *Underwater Acoustic Signal
    Processing*, p.601) but is not computed. With either normaliser, ``P_D``
    at signal-to-noise ratio ``S`` is the false-alarm probability at the
    threshold ``h/(1 + S)`` (Eq. 8.354 for cell averaging, Eq. 8.376 for the
    order statistic, p.600 and p.607), so the SNR needed is
    ``S = h_f/h_d - 1`` with ``h_f`` and ``h_d`` the thresholds of
    :func:`cfar_threshold` at ``pf`` and ``pd``. A known background needs
    ``S_inf = ln(pf)/ln(pd) - 1`` (Eq. 2.75, p.110), and

    ``loss = 10*log10((h_f/h_d - 1) / (ln(pf)/ln(pd) - 1))``.

    For cell averaging this is Eq. 8.356 (p.601), bounded by Eq. 8.357. The
    loss falls under 1 dB from ``n_independent = 11`` at ``pf = 1e-2`` and
    from 32 at ``pf = 1e-6`` (p.601, ``pd = 0.9``). Cell averaging takes a
    non-integer equivalent count for an oversampled window (Abraham
    Eq. 8.339, p.597), as :func:`cfar_threshold` does.

    Parameters
    ----------
    pd : float
        Probability of detection, in (0, 1) and above ``pf``.
    pf : float
        Probability of false alarm, in (0, 1).
    n_independent : float or int
        Independent training cells, as for :func:`cfar_threshold`.
    method : {'cell_averaging', 'order_statistic'}, optional
        Background estimate; default cell averaging.
    rank : int, optional
        Order-statistic rank; unset, ``ceil(3L/4)``. Given with cell
        averaging it is not used and gets a ``FallbackWarning``.

    Returns
    -------
    float
        CFAR loss, dB; ``inf`` where the threshold at ``pf`` overflows and
        the one at ``pd`` does not, NaN where both do (where a threshold
        overflows: :func:`cfar_threshold`).
    """
    who = 'cfar_loss_dB'
    pd, pf = require_operating_point(pd, pf, who)
    h_f, h_d = _cfar_threshold([pf, pd], n_independent, method=method,
                               rank=rank, who=who)
    snr = h_f / h_d - 1.0
    snr_known = np.log(pf) / np.log(pd) - 1.0
    return float(10.0 * np.log10(snr / snr_known))


def cfar_normalize(intensity, *, n_training, n_guard=0, method='cell_averaging',
                   rank=None, axis=None) -> np.ndarray:
    """Intensity over the background estimated from the cells around each
    one: ``Y / lambda_hat``, the statistic a CFAR detector compares with
    :func:`cfar_threshold` (Hodges, *Underwater Acoustics: Analysis, Design
    and Performance of Sonar*, §13.1.3.4, p.231).

    The training cells are the ``n_training/2`` cells on each side of the
    test cell, outside ``n_guard`` guard cells a side that keep the target's
    own energy out of the estimate (Hodges' "4-3-4" window is
    ``n_training=8, n_guard=1``). ``'cell_averaging'`` takes the mean of the
    training cells; ``'order_statistic'`` takes the ``k``-th smallest, not
    rescaled (its scale is in the order-statistic threshold of
    :func:`cfar_threshold`, Abraham, *Underwater Acoustic Signal Processing*,
    p.604).

    The first and last ``n_training/2 + n_guard`` cells have no full window
    and are NaN, rather than one-sided or wrapped (Hodges p.231 names both).
    A window of zero training power gives ``inf`` for a test cell above zero
    and NaN for a zero one, without a warning; under ``'order_statistic'``
    the same holds whenever the ``k``-th smallest training cell is zero,
    i.e. ``k`` or more training cells are zero.

    The thresholds assume training cells that are independent, exponential
    and share the test cell's mean. Oversampled data hold fewer independent
    cells than ``n_training``: pass the equivalent count to
    :func:`cfar_threshold` as its ``n_independent``, not here. Interferers in the training cells mask
    a target, and a background that varies across the window raises the
    false-alarm rate (Abraham §8.6.2, p.602-603). None of this is checked.

    Parameters
    ----------
    intensity : array
        Real, non-negative ``|matched-filter output|**2``; pass
        ``np.abs(z)**2`` for a complex output.
    n_training : int
        Total training cells ``L``, an even whole number.
    n_guard : int, optional
        Guard cells per side, 0 or more; default 0.
    method : {'cell_averaging', 'order_statistic'}, optional
        Background estimate, matched in any case; default cell averaging.
    rank : int, optional
        Order-statistic rank ``k``, 1 to ``n_training``; unset,
        ``ceil(3L/4)``. Given with cell averaging it is not used and gets a
        ``FallbackWarning``.
    axis : int, optional
        Axis of the cells; unset, the last. A 2-D array shaped like
        ``(n_samples, n_channels)`` is refused without ``axis=0``.

    Returns
    -------
    numpy.ndarray
        Float64, the shape of ``intensity``.
    """
    who = 'cfar_normalize'
    length = require_whole_count(n_training, who, 'n_training', 'cells')
    if length % 2:
        raise ConfigurationError(
            f"{who}: n_training must be even (half the training cells lie "
            f"each side of the test cell); got {length}.",
            code='count.not_even', parameter='n_training')
    guard = whole_number_or_none(n_guard)
    if guard is None:
        raise ConfigurationError(
            f"{who}: n_guard must be a whole number of cells; got "
            f"{n_guard!r}.", code='count.not_whole', parameter='n_guard')
    if guard < 0:
        raise ConfigurationError(
            f"{who}: n_guard must be non-negative, >= 0; got {guard}.",
            code='value.negative', parameter='n_guard')
    method, _, k = _cfar_rank(length, method, rank, who, 'n_training')
    x = _time_axis_last(intensity, axis, who, name='intensity',
                        verb='normalised')
    x = require_real_signal(
        x, who, ndim=np.ndim(x), name='intensity',
        why=' — pass np.abs(z)**2 of a complex matched-filter output.')
    require_non_negative(x, f'{who}: intensity', parameter='intensity')
    half = length // 2
    width = length + 2 * guard + 1
    if x.ndim == 0 or x.shape[-1] < width:
        raise ConfigurationError(
            f"{who}: intensity needs at least n_training + 2*n_guard + 1 = "
            f"{width} cells along its axis; got shape {x.shape}.",
            code='signal.too_short', parameter='intensity')
    n = x.shape[-1]
    edge = half + guard
    windows = sliding_window_view(x, width, axis=-1)
    if method == 'cell_averaging':
        # Direct window sums: cumulative-sum differences would lose the
        # cells next to a very strong echo to rounding.
        lam = (windows[..., :half].sum(-1)
               + windows[..., width - half:].sum(-1)) / length
    else:
        lam = np.empty(windows.shape[:-1])
        n_windows = windows.shape[-2]
        batch = max(1, int(np.prod(windows.shape[:-2])))
        step = max(1, _CFAR_BLOCK_VALUES // (length * batch))
        for start in range(0, n_windows, step):
            block = windows[..., start:start + step, :]
            training = np.concatenate(
                (block[..., :half], block[..., width - half:]), axis=-1)
            lam[..., start:start + step] = np.partition(
                training, k - 1, axis=-1)[..., k - 1]
    out = np.full(x.shape, np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        out[..., edge:n - edge] = x[..., edge:n - edge] / lam
    if axis is not None:
        out = np.moveaxis(out, -1, int(axis))
    return out
