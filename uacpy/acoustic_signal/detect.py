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
    """Ambiguity surface ``|chi|`` over delay and Doppler shift.

    A named tuple, so ``delays, doppler_shifts, amplitude = result`` unpacks
    it; ``plot()`` draws it.

    Parameters
    ----------
    delays : ndarray
        Delay axis, s, length ``2*N - 1`` for an ``N``-sample waveform.
    doppler_shifts : ndarray
        Doppler axis, Hz.
    amplitude : ndarray
        ``|chi|``, shape ``(len(doppler_shifts), len(delays))``, 1 at the
        matched peak.

    See Also
    --------
    ambiguity_function : Builds it.
    uacpy.plot.plot_ambiguity : The plotter ``plot()`` calls.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import ambiguity_function
    >>> result = ambiguity_function(np.ones(8), 1000.0, n_doppler_shifts=5)
    >>> result.amplitude.shape
    (5, 15)
    """

    __slots__ = ()

    _plotter = "plot_ambiguity"
    _plot_fields = ("delays", "doppler_shifts", "amplitude")

    def _field_units(self):
        return {"delays": "s", "doppler_shifts": "Hz", "amplitude": ""}


def matched_filter(received, replica, *, mode: str = "full", normalize: bool = True,
                   axis=None):
    """Return the matched-filter (replica-correlation) output, pulse compression.

    Correlates ``received`` with the conjugated, time-reversed replica; complex
    inputs are kept (pass analytic signals for bandpass data). The comms
    receive filter is :func:`uacpy.comms.rrc_matched_filter`.

    Parameters
    ----------
    received : array_like
        Received record, time along ``axis``; every other axis is a channel,
        each filtered with the one replica.
    replica : array_like
        Transmitted replica, 1-D and non-empty.
    mode : {'full', 'same', 'valid'}, optional
        Output length, as in ``scipy.signal.fftconvolve``. Default is ``'full'``.
    normalize : bool, optional
        Divide by the replica energy, so a matched unit-amplitude echo peaks at
        1. Default is True.
    axis : int, optional
        Time axis of a multichannel ``received``; a 2-D array shaped
        ``(n_samples, n_channels)`` is refused without ``axis=0``. Default is
        None: the last axis.

    Returns
    -------
    ndarray
        The output, complex if either input is; channel axes first, lag axis
        last.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``axis.ambiguous``,
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``; without a code: a replica not 1-D, empty, or with no
        energy under ``normalize``, a scalar ``received``.

    See Also
    --------
    pulse_compression : The same output with a lag axis in seconds.
    uacpy.comms.rrc_matched_filter : The comms receive filter.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import matched_filter
    >>> replica = np.array([1.0, -1.0, 1.0, 1.0])
    >>> received = np.concatenate([np.zeros(5), replica, np.zeros(3)])
    >>> y = matched_filter(received, replica)
    >>> int(np.argmax(y)) - (replica.size - 1), round(float(y.max()), 6)
    (5, 1.0)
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
    """Return the matched-filter output with its lag axis in seconds.

    Lag 0 is the replica aligned with the start of ``received``.

    Parameters
    ----------
    received : array_like
        Received record, time along ``axis``.
    replica : array_like
        Transmitted waveform, 1-D.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    normalize : bool, optional
        Divide by the replica energy, so a matched unit-amplitude echo peaks at
        1. Default is True.
    axis : int, optional
        Time axis of a multichannel ``received``; a 2-D array shaped
        ``(n_samples, n_channels)`` is refused without ``axis=0``. Default is
        None: the last axis.

    Returns
    -------
    lags : ndarray
        Echo-delay axis, s.
    compressed : ndarray
        The ``'full'`` output of :func:`matched_filter`, channel axes first,
        lag axis last.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``sample_rate``), and the refusals of :func:`matched_filter`.

    See Also
    --------
    matched_filter : The output on a sample axis, any ``mode``.
    processing_gain_dB : The gain it gives.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import pulse_compression
    >>> replica = np.array([1.0, -1.0, 1.0, 1.0])
    >>> received = np.concatenate([np.zeros(5), replica, np.zeros(3)])
    >>> lags, y = pulse_compression(received, replica, 1000.0)
    >>> float(lags[np.argmax(y)])
    0.005
    """
    h = np.asarray(replica)
    fs = require_positive_finite_scalar(
        sample_rate, "pulse_compression", "sample_rate", " Hz")
    comp = matched_filter(received, h, mode="full", normalize=normalize,
                          axis=axis)
    lags = (np.arange(comp.shape[-1]) - (h.size - 1)) / fs
    return lags, comp


def processing_gain_dB(bandwidth: float, duration: float) -> float:
    """Return the matched-filter processing gain ``10*log10(B*T)``, dB.

    The same gain for a spreading code of ``N`` chips is
    :func:`uacpy.comms.spreading_gain_dB`.

    Parameters
    ----------
    bandwidth : float
        Signal bandwidth ``B``, Hz, positive and finite.
    duration : float
        Signal duration ``T``, s, positive and finite.

    Returns
    -------
    float
        The gain, dB.

    Raises
    ------
    ConfigurationError
        Without a code: ``bandwidth`` or ``duration`` not positive and finite.

    See Also
    --------
    uacpy.comms.spreading_gain_dB : The gain from a chip count.
    pulse_compression : The compression that realises it.

    Examples
    --------
    >>> from uacpy.acoustic_signal import processing_gain_dB
    >>> round(processing_gain_dB(1000.0, 0.1), 3)
    20.0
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
    """Return the narrowband range-Doppler ambiguity surface ``|chi(tau, nu)|``.

    Normalised so the matched peak at ``(0, 0)`` is 1.

    Parameters
    ----------
    waveform : array_like
        Baseband transmit waveform, 1-D, complex or real, with energy.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    doppler_shifts : array_like, optional
        Doppler shifts to evaluate, Hz. Default is None: ``n_doppler_shifts``
        points over ``+/- sample_rate/20``.
    n_doppler_shifts : int, optional
        Doppler bin count when ``doppler_shifts`` is None. Default is None: 101.

    Returns
    -------
    AmbiguityResult
        ``(delays, doppler_shifts, amplitude)``: delays in s, shifts in Hz,
        ``|chi|`` of shape ``(n_doppler_shifts, 2*N - 1)``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``
        (``sample_rate``); without a code: a waveform not 1-D or empty, or with
        no energy, a surface past 2**27 cells (1 GiB).

    Warns
    -----
    FallbackWarning
        ``n_doppler_shifts`` given with ``doppler_shifts``, and not used.

    See Also
    --------
    uacpy.plot.plot_ambiguity : Draws the surface.
    matched_filter : Its zero-Doppler cut, against a received record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import ambiguity_function
    >>> result = ambiguity_function(np.ones(8), 1000.0, n_doppler_shifts=5)
    >>> result.amplitude.shape, round(float(result.amplitude.max()), 6)
    ((5, 15), 1.0)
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
    Processing*, §8.6.3.3, after his ref. [66])."""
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


def _cfar_threshold(pfa, n_independent, *, method, rank, who):
    """Labelled twin of :func:`cfar_threshold`: ``who`` names the call in a
    refusal or warning, and ``pfa`` is one probability or a sequence of them
    (one array out), so a caller needing two thresholds validates and warns
    once."""
    method, length, k = _cfar_rank(n_independent, method, rank, who,
                                   'n_independent')
    probs = np.atleast_1d(require_probability(pfa, who, 'pfa'))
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


def cfar_threshold(pfa, *, n_independent, method='cell_averaging',
                   rank=None) -> float:
    """Return the threshold ``h`` on the CFAR statistic for a false-alarm probability.

    For independent, exponentially distributed training cells (a squared
    envelope of Gaussian noise); the statistic is :func:`cfar_normalize`'s.

    Parameters
    ----------
    pfa : float
        Probability of false alarm, in (0, 1).
    n_independent : float or int
        Independent training cells ``L``, positive; whole for
        ``'order_statistic'``, an equivalent count otherwise.
    method : {'cell_averaging', 'order_statistic'}, optional
        Background estimate, the mean or the ``k``-th smallest training cell,
        matched in any case. Default is ``'cell_averaging'``.
    rank : int, optional
        Order-statistic rank ``k``, 1 to ``n_independent``. Default is None:
        ``ceil(3L/4)``.

    Returns
    -------
    float
        The threshold ``h``, linear; ``inf`` where its closed form passes the
        largest float.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range``, ``rank.out_of_range``,
        ``choice.unknown``, ``count.not_whole``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``, ``value.complex``.

    Warns
    -----
    FallbackWarning
        ``rank`` given with ``'cell_averaging'``, which does not use it.

    See Also
    --------
    cfar_normalize : The statistic it thresholds.
    cfar_loss_dB : The SNR cost of this threshold.

    Examples
    --------
    >>> from uacpy.acoustic_signal import cfar_threshold
    >>> round(cfar_threshold(1e-2, n_independent=8), 3)
    6.226
    """
    pfa = require_real_scalar(pfa, 'cfar_threshold: pfa', parameter='pfa')
    return float(_cfar_threshold(pfa, n_independent, method=method,
                                 rank=rank, who='cfar_threshold')[0])


def cfar_loss_dB(pd, pfa, *, n_independent, method='cell_averaging',
                 rank=None) -> float:
    """Return the extra SNR (dB) a CFAR detector needs over one that knows the noise power.

    For the same ``pd`` at ``pfa``, a Gaussian-fluctuating signal and one
    pulse: the cost of estimating the background from ``n_independent`` cells.

    Parameters
    ----------
    pd : float
        Probability of detection, in (0, 1) and above ``pfa``.
    pfa : float
        Probability of false alarm, in (0, 1).
    n_independent : float or int
        Independent training cells, as for :func:`cfar_threshold`.
    method : {'cell_averaging', 'order_statistic'}, optional
        Background estimate, the mean or the ``k``-th smallest training cell,
        matched in any case. Default is ``'cell_averaging'``.
    rank : int, optional
        Order-statistic rank. Default is None: ``ceil(3L/4)``.

    Returns
    -------
    float
        The loss, dB; ``inf`` where the threshold at ``pfa`` overflows and the
        one at ``pd`` does not, NaN where both do.

    Raises
    ------
    ConfigurationError
        ``operating_point.below_chance``, ``probability.out_of_range``, ``rank.out_of_range``,
        ``choice.unknown``, ``count.not_whole``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``, ``value.complex``.

    Warns
    -----
    FallbackWarning
        ``rank`` given with ``'cell_averaging'``, which does not use it.

    See Also
    --------
    cfar_threshold : The thresholds it compares.
    uacpy.sonar.square_law_detection_probability : P_D with a known noise power.

    Examples
    --------
    >>> from uacpy.acoustic_signal import cfar_loss_dB
    >>> round(cfar_loss_dB(0.9, 1e-2, n_independent=11), 2)
    0.94
    """
    who = 'cfar_loss_dB'
    pd, pfa = require_operating_point(pd, pfa, who)
    h_f, h_d = _cfar_threshold([pfa, pd], n_independent, method=method,
                               rank=rank, who=who)
    snr = h_f / h_d - 1.0
    snr_known = np.log(pfa) / np.log(pd) - 1.0
    return float(10.0 * np.log10(snr / snr_known))


def cfar_normalize(intensity, *, n_training, n_guard=0, method='cell_averaging',
                   rank=None, axis=None) -> np.ndarray:
    """Return the intensity over the background of the cells around each one.

    ``Y / lambda_hat``, the statistic :func:`cfar_threshold` thresholds. The
    training cells are ``n_training/2`` a side, outside ``n_guard`` guard
    cells a side; the order statistic is not rescaled.

    Parameters
    ----------
    intensity : array_like
        Real, non-negative ``|matched-filter output|**2``; pass ``np.abs(z)**2``
        for a complex output.
    n_training : int
        Training cells ``L`` in all, even and whole.
    n_guard : int, optional
        Guard cells per side, whole and non-negative. Default is 0.
    method : {'cell_averaging', 'order_statistic'}, optional
        Background estimate, the mean or the ``k``-th smallest training cell,
        matched in any case. Default is ``'cell_averaging'``.
    rank : int, optional
        Order-statistic rank ``k``, 1 to ``n_training``. Default is None:
        ``ceil(3L/4)``.
    axis : int, optional
        Axis of the cells; a 2-D ``(n_samples, n_channels)`` array is refused
        without ``axis=0``. Default is None: the last axis.

    Returns
    -------
    numpy.ndarray
        Float64, the shape of ``intensity``. The first and last
        ``n_training/2 + n_guard`` cells, with no full window, are NaN; a
        window of zero background gives ``inf`` (NaN for a zero test cell).

    Raises
    ------
    ConfigurationError
        ``count.not_even``, ``count.not_whole``, ``value.negative``,
        ``signal.too_short``, ``rank.out_of_range``, ``choice.unknown``,
        ``signal.complex``, ``signal.wrong_dimension``, ``signal.empty``,
        ``signal.not_finite``, ``signal.not_an_array``, ``axis.ambiguous``,
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``.

    Warns
    -----
    FallbackWarning
        ``rank`` given with ``'cell_averaging'``, which does not use it.

    See Also
    --------
    cfar_threshold : The threshold on this statistic for a false-alarm rate.
    cfar_loss_dB : What estimating the background costs.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import cfar_normalize
    >>> intensity = np.ones(21)
    >>> intensity[10] = 9.0
    >>> t = cfar_normalize(intensity, n_training=8, n_guard=1)
    >>> float(t[10]), int(np.isnan(t).sum())
    (9.0, 10)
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
