"""Finding the transmission and its timing: the matched-filter preamble
metric and detectors, the Doppler scale a moving platform imposes and its
compensation, and symbol-timing recovery."""

from __future__ import annotations

from collections import namedtuple

from scipy.signal import czt
import numpy as np
import scipy.signal as _sig

from uacpy.acoustic_signal._results import PlottedResult
from uacpy.comms.phy import _require_integer_sps
from uacpy.core._validate import require_positive_finite_scalar
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.exceptions import ConfigurationError


#: The default Doppler time-scale search: ``DOPPLER_SCALE_COUNT``
#: candidates over ``±DOPPLER_SCALE_MAX`` (±7.5 m/s at 1500 m/s), uacpy
#: guidance.
DOPPLER_SCALE_MAX = 5e-3
DOPPLER_SCALE_COUNT = 601


def _interp(x, idx):
    """Linear interpolation of ``x`` at fractional index ``idx``."""
    i = int(np.floor(idx))
    if i < 0:
        return x[0]
    if i >= x.size - 1:
        return x[-1]
    f = idx - i
    return x[i] * (1 - f) + x[i + 1] * f


def symbol_sync(samples, sps, loop_bw=0.005, damping=1.0, start=0):
    """Gardner timing recovery: one symbol-rate sample per symbol.

    A non-data-aided Gardner detector drives a PI loop that steers a linear
    interpolator; the stride is pinned at ``sps``.

    Parameters
    ----------
    samples : array_like
        Matched-filtered complex baseband at ``sps`` samples a symbol.
    sps : int
        Samples per symbol, a whole number >= 2.
    loop_bw : float, optional
        Normalised loop bandwidth, > 0; smaller is slower and steadier; uacpy
        guidance. Default is 0.005.
    damping : float, optional
        Loop damping factor, > 0; 1.0 is critical damping, uacpy guidance.
        Default is 1.0.
    start : int, optional
        Initial sample index; pass the matched filter's delay ``span*sps``.
        Default is 0.

    Returns
    -------
    ndarray of complex
        The symbol-rate samples.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``loop_bw``, ``damping``); without a code: an ``sps`` not
        whole or below 2.

    See Also
    --------
    rrc_matched_filter : Its input.
    CommsReceiver.from_passband : Starts it on the preamble.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> s = comms.psk_qam_modulate(np.random.default_rng(0).integers(0, 2, 400), 'qpsk')
    >>> y = comms.rrc_matched_filter(comms.pulse_shape(s, 4), 4)
    >>> r = comms.symbol_sync(y, 4, start=32)
    >>> bool(np.array_equal(comms.psk_qam_demodulate(r[:150], 'qpsk'),
    ...                     comms.psk_qam_demodulate(s[:150], 'qpsk')))
    True
    """
    return _symbol_sync(samples, sps, loop_bw, damping, start, None)


def _symbol_sync(samples, sps, loop_bw, damping, start, stop):
    """:func:`symbol_sync` over the stretch of ``samples`` from ``start`` up
    to ``stop`` (``None``: the record's end): the symbols whose on-time
    sample index lies in it. The detector's error is normalised by the mean
    power of the WHOLE record whatever the stretch, so a loop run over the
    stretch ahead of a frame has the gain of one run over all of it."""
    x = np.asarray(samples, dtype=complex).ravel()
    sps = _require_integer_sps("symbol_sync", sps)
    if sps < 2:
        raise ConfigurationError(
            f"symbol_sync: need sps >= 2 for Gardner; got {sps!r}.")
    # theta below is loop_bw / (damping + 1/(4*damping)): zero damping is a
    # bare ZeroDivisionError, and a non-positive loop bandwidth leaves the
    # loop gains at zero so the interpolator never steers.
    require_positive_finite_scalar(
        damping, "symbol_sync", "damping",
        why=" ~1.0 is critically damped; the loop constant divides by "
            "damping + 1/(4*damping).")
    require_positive_finite_scalar(
        loop_bw, "symbol_sync", "loop_bw",
        why=" At zero the proportional and integral gains are zero and the "
            "timing estimate never moves off `start`.")
    # Standard second-order proportional-integral loop filter: map the
    # requested noise bandwidth and damping to a per-sample loop constant
    # ``theta``, then to the proportional (``kp``) and integral (``ki``) gains.
    # A second-order loop has noise-equivalent bandwidth
    # ``B_n = (w_n/2)*(damping + 1/(4*damping))`` (Proakis & Salehi
    # eq. 5.2-22, with ``tau2*w_n = 2*damping``), so ``theta = w_n*T/2``
    # inverts to the line below for a per-symbol-period normalized
    # ``loop_bw = B_n*T``.
    theta = loop_bw / (damping + 0.25 / damping)
    denom = 1 + 2 * damping * theta + theta * theta
    kp = 4 * damping * theta / denom
    ki = 4 * theta * theta / denom
    # Normalize the TED gain to the signal level: the detector's numerator
    # scales as amplitude**2, and dividing by the record's own mean power puts
    # the error back at O(1) whatever the record is scaled to. An absolute
    # floor here would make the loop gain a function of that scale instead:
    # once mean|x|**2 fell to the floor (~1e-6 amplitude) the error would
    # shrink with amplitude**2, the correction go to zero, and the loop stop
    # adapting and decimate at a fixed stride — measured with such a floor,
    # the recovered symbols drift 7.2e-3 from the unit-amplitude answer at
    # 1e-6 and 1.4e-2 by 1e-8. An
    # all-zero record carries no timing information and has a zero numerator
    # too, so the 1.0 below keeps its error at 0 rather than 0/0.
    power = float(np.mean(np.abs(x) ** 2)) if x.size else 1.0
    if power == 0.0:
        power = 1.0

    mu = 0.0          # fractional delay in [0, 1)
    idx = int(start)
    vi = 0.0          # loop-filter integrator
    prev_on = 0j
    out = []
    end = x.size - 2 if stop is None else min(int(stop), x.size - 2)
    while idx < end:
        y_on = _interp(x, idx + mu)
        # Half a symbol back, which is a half-sample position when sps is
        # odd: the interpolator reads it there. Read at the whole sample
        # sps // 2 back instead, the two symbols either side weigh
        # unequally in it and the detector's mean error gains a constant
        # (0.42 at sps = 3 for a raised cosine of roll-off 0.25) larger than
        # its timing-dependent part, so the loop has no rest point and
        # slips symbols: measured over a 2064-symbol frame, 54 at sps = 3,
        # 32 at 5, 20 at 7.
        y_mid = _interp(x, idx - sps / 2 + mu)
        # Gardner TED (negative feedback for the positive-slope zero crossing)
        diff = y_on - prev_on
        e = -(diff.real * y_mid.real + diff.imag * y_mid.imag) / power
        # Three heuristic bounds on the normalized error scale (``power``
        # divides the TED down to O(1)): the first caps one outlier sample's
        # contribution, the second is integrator anti-windup, and the third
        # holds the per-symbol timing correction to half a symbol so the
        # interpolator cannot step past the crossing it is tracking.
        e = float(np.clip(e, -2.0, 2.0))
        vi = float(np.clip(vi + ki * e, -0.25, 0.25))
        adj = float(np.clip(kp * e + vi, -0.5, 0.5))
        out.append(y_on)
        prev_on = y_on
        # ``adj`` is in SYMBOLS — the loop constants are normalised to the
        # symbol period — and ``mu`` is in samples, so the correction scales
        # by ``sps``. Applied unscaled it would be ``sps`` times too small
        # (the TED slope, ~0.7 per symbol, would make the effective bandwidth
        # loop_bw/11): measured, pull-in from a quarter-symbol offset then
        # takes ~380 symbols instead of ~50, well past a 64-symbol preamble.
        mu += adj * sps
        idx += sps + int(np.floor(mu))
        mu -= np.floor(mu)
    return np.array(out, dtype=complex)


def matched_filter_metric(received, preamble):
    """Energy-normalised cross-correlation magnitude of ``received`` with ``preamble``.

    Parameters
    ----------
    received : array_like
        The record to search.
    preamble : array_like
        The known preamble, no longer than ``received``.

    Returns
    -------
    ndarray
        The metric in ``[0, 1]``, 1 a perfect match; entry ``k`` scores
        ``received[k:k + len(preamble)]``.

    Raises
    ------
    ConfigurationError
        Without a code: a preamble longer than ``received``.

    See Also
    --------
    detect_preamble : Its best peak.
    detect_frames : All its peaks.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> x = np.r_[np.zeros(5), [1, -1, 1, 1], np.zeros(5)]
    >>> m = comms.matched_filter_metric(x, [1, -1, 1, 1])
    >>> m.size, int(np.argmax(m)), round(float(m.max()), 6)
    (11, 5, 1.0)
    """
    r = np.asarray(received, dtype=complex)
    p = np.asarray(preamble, dtype=complex)
    if p.size > r.size:
        raise ConfigurationError(
            f"matched_filter_metric: preamble longer than signal — preamble "
            f"is {p.size} samples, received {r.size}.")
    return _matched_filter_core(r, p, float(np.sum(np.abs(p) ** 2)))


#: Largest rounding error, relative to a window's own energy, that
#: ``matched_filter_metric`` accepts from the whole-record running sums;
#: a window where the bound is larger is recomputed from its own stretch.
_MF_REL_PRECISION = 1e-8


def _matched_filter_core(r, p, pe):
    """``matched_filter_metric`` of a validated complex record ``r``.

    The correlation is an FFT correlation, O(N log N) where np.correlate
    is O(N*M): 0.08 s against 0.008 s for a 2000-sample preamble in a
    100 000-sample record, and estimate_doppler_scale calls this once per
    candidate. It is FFT whatever the sizes: scipy's cost model picks the
    direct sum for a preamble nearly as long as the record, which took
    4.6 s per candidate for a 1 s probe at 12 kHz. The sliding window
    energy is a difference of running sums, O(N).

    Both carry a rounding error set by the record's WHOLE energy — about
    N*eps of it for the running sum — so on their own they resolve a window
    far quieter than the loudest part of the record only coarsely (from the
    whole-record sums, a preamble 100 dB below a burst reads 0.999999 and
    one 110 dB below reads 0). A window whose energy is not at least
    ``1/_MF_REL_PRECISION`` times that bound is therefore recomputed from
    its own stretch of samples by the same two sums, whose error is then set
    by that stretch's energy; a stretch holding no energy at all scores 0.
    Every floor is relative to the energy it is compared with, so the metric
    does not depend on the units the record is held in; an absolute epsilon
    would make a Pa-scale record score 3e-5 where the same signal in µPa
    scores 1. Above the floor Cauchy-Schwarz bounds the ratio by 1;
    rounding can put a perfect match a few ulps above it, which the minimum
    removes.
    """
    m = p.size
    corr = _sig.correlate(r, p, mode="valid", method="fft")
    csum = np.concatenate(([0.0], np.cumsum(np.abs(r) ** 2)))
    win = csum[m:] - csum[:-m]
    floor = (4.0 * np.finfo(float).eps * r.size * csum[-1]
             / _MF_REL_PRECISION)
    denom = pe * win
    ok = (win > floor) & (denom > 0.0)
    metric = np.where(ok, np.minimum(
        np.abs(corr) / np.sqrt(np.where(ok, denom, 1.0)), 1.0), 0.0)
    # Runs of unresolved windows [a, b): their samples r[a:b+m-1] are all
    # quieter than the floor, so recomputing on that stretch alone resolves
    # them to the stretch's own precision. A stretch as long as the record
    # (nothing louder to separate from) or with no energy stays at 0.
    low = ~ok
    if np.any(low):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], low.astype(int),
                                                        [0]))))
        for a, b in zip(edges[::2], edges[1::2]):
            span = r[a:b + m - 1]
            if span.size < r.size and np.any(span):
                metric[a:b] = _matched_filter_core(span, p, pe)
    return metric


#: Default lowest matched-filter metric taken as a preamble detection, for
#: :func:`detect_preamble`, :func:`detect_frames`,
#: :meth:`~uacpy.comms.CommsReceiver.receive` and
#: :meth:`~uacpy.comms.CommsReceiver.receive_passband` (uacpy guidance; no
#: source sets it). Measured on the default 64-symbol QPSK preamble with 256 payload
#: symbols, 2000 trials each: 0.5 finds the start with probability 0.93 at
#: -3 dB per-symbol SNR, 0.24 at -6 dB and 1.0 from 0 dB, and no 370-symbol
#: noise-only record of 2000 reached it (their peak metric: median 0.30,
#: 99.9 % quantile 0.41); 0.4 finds 0.998 at -3 dB and 0.80 at -6 dB, and
#: 0.45 % of the noise-only records reach it. A false alarm grows with the
#: record searched, so the default keeps the threshold above the noise peak.
PREAMBLE_THRESHOLD = 0.5


def detect_preamble(received, preamble, threshold=PREAMBLE_THRESHOLD):
    """Index of the best preamble alignment, if its metric clears ``threshold``.

    Parameters
    ----------
    received : array_like
        The record to search.
    preamble : array_like
        The known preamble, no longer than ``received``.
    threshold : float, optional
        Lowest metric, in ``[0, 1]``, taken as a detection; uacpy guidance.
        Default is 0.5.

    Returns
    -------
    start_index : int or None
        The best alignment; None when no peak clears ``threshold``.
    metric : ndarray
        :func:`matched_filter_metric` of the record.

    Raises
    ------
    ConfigurationError
        Without a code: a preamble longer than ``received``.

    See Also
    --------
    detect_frames : Every frame start.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> x = np.r_[np.zeros(5), [1, -1, 1, 1], np.zeros(5)]
    >>> comms.detect_preamble(x, [1, -1, 1, 1])[0]
    5
    """
    metric = matched_filter_metric(received, preamble)
    k = int(np.argmax(metric))
    return (k if metric[k] >= threshold else None), metric


def _preamble_sample_start(samples, preamble, sps):
    """Sample index in ``samples`` of the first symbol of the earliest frame
    whose ``preamble`` is found there, or ``None`` when none is.

    ``samples`` is matched-filtered baseband at ``sps`` samples per symbol,
    where symbol ``n`` of a frame whose first symbol sits at sample ``k`` is
    ``samples[k + n*sps]``. Each of the ``sps`` sampling phases is one
    symbol-rate record, scored against the preamble with
    :func:`matched_filter_metric`. That is the correlation of the unfiltered
    baseband with the pulse-shaped preamble, read at sample resolution and
    normalised by the energy at the candidate symbol instants, so a peak
    names the sampling phase as well as the frame start: a frame arriving
    half a symbol off the record's own grid scores highest on the phase
    half a symbol along.

    The frame is where the score first reaches :data:`PREAMBLE_THRESHOLD`,
    at its largest value within the symbol that follows (the alignments a
    few samples either side of the true one score nearly as well). Below
    that score the best of the alignments is not evidence of a frame: a
    record of noise offers ``sps`` times as many as its symbol-rate record
    does, and a receiver that read the record on the best of them would
    find a preamble in noise more often than :data:`PREAMBLE_THRESHOLD`
    documents. Measured on 2000 noise records of 370 symbols at
    ``sps = 8``: the best alignment scores 0.4 or more in 1.9 % of them,
    where the record's own grid does in 0.4 %; none reaches 0.5 (largest
    0.46), nor in 300 records of 3000 symbols (0.47).

    The EARLIEST such alignment, not the strongest and not each one: a
    later alignment that scores as well is another frame or an echo of this
    one, and an echo can be the stronger arrival, so nothing in the score
    tells them apart.
    """
    r = np.asarray(samples, dtype=complex)
    p = np.asarray(preamble, dtype=complex)
    if p.size == 0:
        return None
    score = np.zeros(r.size)
    for phase in range(sps):
        grid = r[phase::sps]
        if grid.size < p.size:
            break
        metric = matched_filter_metric(grid, p)
        score[phase:phase + metric.size * sps:sps] = metric
    found = np.flatnonzero(score >= PREAMBLE_THRESHOLD)
    if found.size == 0:
        return None
    first = int(found[0])
    return first + int(np.argmax(score[first:first + sps]))


def detect_frames(received, preamble, threshold=PREAMBLE_THRESHOLD,
                  min_gap=None):
    """Every frame start whose metric clears ``threshold``, peak-picked.

    Parameters
    ----------
    received : array_like
        The record to search.
    preamble : array_like
        The known preamble, no longer than ``received``.
    threshold : float, optional
        Lowest metric, in ``[0, 1]``, taken as a detection; uacpy guidance.
        Default is 0.5.
    min_gap : int, optional
        Samples within which a weaker detection is suppressed. Default is
        None: the preamble length.

    Returns
    -------
    starts : list of int
        The frame starts.
    metric : ndarray
        :func:`matched_filter_metric` of the record.

    Raises
    ------
    ConfigurationError
        Without a code: a preamble longer than ``received``.

    See Also
    --------
    detect_preamble : The best start only.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> p = [1, -1, 1, 1]
    >>> x = np.r_[np.zeros(5), p, np.zeros(5), p]
    >>> comms.detect_frames(x, p)[0]
    [5, 14]
    """
    metric = matched_filter_metric(received, preamble)
    gap = int(min_gap) if min_gap is not None else np.asarray(preamble).size
    cand = np.flatnonzero(metric >= threshold)
    starts = []
    for k in cand[np.argsort(metric[cand])[::-1]]:
        if all(abs(k - s) >= gap for s in starts):
            starts.append(int(k))
    return sorted(starts), metric


# Largest |scale| ``compensate_doppler`` accepts. scale is the Doppler factor
# a = v/c: 0.1 corresponds to a 150 m/s platform at c = 1500 m/s, an order of
# magnitude beyond any underwater vehicle (a few m/s gives |a| ~ 1e-3), while
# the (1+a)*N output length keeps resampling memory within 1.1x the input.
_MAX_DOPPLER_SCALE = 0.1


def doppler_from_speed(speed, sound_speed=None):
    """Doppler scale factor ``a = v/c``, positive when the range is closing.

    Parameters
    ----------
    speed : float or array_like
        Radial speed, m/s, positive closing.
    sound_speed : float, optional
        Sound speed, m/s. Default is None: 1500.0.

    Returns
    -------
    float or ndarray
        ``a``, a float for a scalar ``speed``, else in its shape.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``sound_speed``).

    See Also
    --------
    compensate_doppler : Removes the dilation ``a`` describes.
    uacpy.acoustics.doppler_shifted_frequency : The shifted frequency of a tone.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> comms.doppler_from_speed(1.5)
    0.001
    """
    if sound_speed is None:
        sound_speed = DEFAULT_SOUND_SPEED
    c = require_positive_finite_scalar(
        sound_speed, "doppler_from_speed", "sound_speed", " m/s",
        why=" a = v/c divides by it.")
    v = np.asarray(speed, dtype=float)
    return float(v) / c if v.ndim == 0 else v / c


def compensate_doppler(signal, scale):
    """Undo a Doppler dilation: stretch the time base of ``signal`` by ``1 + scale``.

    Output sample ``m`` is the band-limited interpolant of the record at input
    time ``m/(1 + scale)``; apply it to the passband record.

    Parameters
    ----------
    signal : array_like
        The received record, real or complex.
    scale : float
        The Doppler factor ``a = v/c``, ``|a| <= 0.1``.

    Returns
    -------
    ndarray
        ``round((1 + scale) * N)`` samples, real for a real record.

    Raises
    ------
    ConfigurationError
        Without a code: ``|scale| > 0.1``, an output of fewer than 2 samples.

    See Also
    --------
    estimate_doppler_scale : Estimates ``scale``.
    doppler_from_speed : ``scale`` from a speed.

    Notes
    -----
    The record is read as one period of its Fourier series: one that does
    not start and end in silence rings at its edges (Gibbs).

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> y = comms.compensate_doppler(np.cos(0.3 * np.arange(100)), 0.01)
    >>> y.size, y.dtype
    (101, dtype('float64'))
    """
    x = np.asarray(signal)
    a = float(scale)
    if not abs(a) <= _MAX_DOPPLER_SCALE:
        raise ConfigurationError(
            f"compensate_doppler: scale = {scale!r}, but scale is the "
            f"Doppler factor a = v/c: |a| > {_MAX_DOPPLER_SCALE:g} means a "
            f"platform faster than {_MAX_DOPPLER_SCALE:g}·c (150 m/s at "
            f"c = 1500), an order of magnitude beyond any underwater "
            f"vehicle (a few m/s gives |a| ~ 1e-3). The output holds "
            f"round((1+scale)·N) samples, so a mis-scaled value (a speed "
            f"in m/s, a frequency shift in Hz) multiplies memory instead "
            f"of compensating Doppler.")
    n_out = int(round(x.size * (1.0 + a)))
    if n_out < 2:
        raise ConfigurationError(
            f"compensate_doppler: resampling {x.size} sample(s) by "
            f"1 + scale = {1.0 + a:g} leaves {n_out} output sample(s), "
            f"fewer than the 2 the resampler needs; the signal is too "
            f"short for this scale.")
    return _dilate(x, a, n_out)


def _dilate(x, a, n_out):
    """``n_out`` samples of ``x``'s discrete Fourier series at input times
    ``m/(1+a)``, ``m = 0 .. n_out-1``: the series
    ``(1/N) Σ_k X[k] exp(2πi f_k t)`` over the ``fftfreq`` frequencies
    ``f_k`` (cycles per sample), split into its non-negative and negative
    halves, each a chirp z-transform along the output index. An even record's
    Nyquist bin is shared between ``±1/2`` so a real record stays real.
    When ``1/(1+a) > 1`` the output samples the input more coarsely, and the
    frequencies above ``(1+a)/2`` that sampling cannot hold are dropped
    first."""
    n = x.size
    step = 1.0 / (1.0 + a)            # input samples per output sample
    X = np.fft.fft(x)
    if step > 1.0:
        X = np.where(np.abs(np.fft.fftfreq(n)) < 0.5 / step, X, 0.0)
    half = n // 2
    positive = X[:half + 1].copy()
    nyquist = 0.0
    if n % 2 == 0:
        nyquist = positive[half] / 2.0
        positive[half] = nyquist
    w = np.exp(2j * np.pi * step / n)
    m = np.arange(n_out)
    y = czt(positive, m=n_out, w=w, a=1.0)
    if half + 1 < n:
        y = y + (np.exp(2j * np.pi * (half + 1 - n) * step * m / n)
                 * czt(X[half + 1:], m=n_out, w=w, a=1.0))
    if nyquist:
        y = y + nyquist * np.exp(-1j * np.pi * step * m)
    y = y / n
    return y if np.iscomplexobj(x) else y.real


class DopplerEstimate(PlottedResult, namedtuple(
        "DopplerEstimate", "best_scale scales peak_metric")):
    """A Doppler-scale estimate and its scan, as :func:`estimate_doppler_scale` returns it.

    Unpacks as ``best_scale, scales, peak_metric``; ``plot()`` draws the
    ambiguity curve with :func:`~uacpy.plot.plot_doppler_ambiguity`.

    Parameters
    ----------
    best_scale : float
        The estimate ``a = v/c``, the scanned candidate of highest metric.
    scales : ndarray
        The candidates scanned.
    peak_metric : ndarray
        The matched-filter metric at each; NaN where the template outruns the
        compensated record.

    See Also
    --------
    estimate_doppler_scale : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> probe = np.sin(0.5 * np.arange(200))
    >>> est = comms.estimate_doppler_scale(np.r_[probe, np.zeros(50)], probe)
    >>> est.scales.size == est.peak_metric.size
    True
    """

    _plotter = "plot_doppler_ambiguity"

    def _field_units(self):
        return {"best_scale": "", "scales": "", "peak_metric": ""}


def estimate_doppler_scale(received, template, scales=None):
    """Estimate the Doppler scale ``a = v/c`` that distorts ``received``.

    Each candidate compensates ``received`` (:func:`compensate_doppler`) and
    scores it by :func:`matched_filter_metric` against ``template``.

    Parameters
    ----------
    received : array_like
        The received record; pass the stretch around the probe.
    template : array_like
        The known transmitted waveform.
    scales : array_like, optional
        Candidate scales, scanned in full. Default is None: 601 candidates
        over ``±5e-3``, searched coarse then fine.

    Returns
    -------
    DopplerEstimate
        ``(best_scale, scales, peak_metric)``, the scales evaluated only.

    Raises
    ------
    ConfigurationError
        Without a code: an empty template, no candidate yielding a metric, a
        candidate of ``|a| > 0.1``.

    See Also
    --------
    compensate_doppler : Feed ``best_scale`` straight back.
    DopplerEstimate : The result.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import comms
    >>> probe = np.sin(0.5 * np.arange(200))
    >>> rx = np.r_[np.zeros(50), probe, np.zeros(50)]
    >>> float(comms.estimate_doppler_scale(rx, probe).best_scale)
    0.0
    """
    r = np.asarray(received)
    t = np.asarray(template)
    if t.size == 0:
        raise ConfigurationError(
            "estimate_doppler_scale: empty template; the matched-filter "
            "metric needs the transmitted probe to score against.")
    if scales is not None:
        scales = np.asarray(scales, dtype=float)
        peak = _metric_scan(r, t, scales)
        _reject_all_zero_metric(peak, r, t, scales)
        return DopplerEstimate(float(scales[int(np.nanargmax(peak))]),
                               scales, peak)

    grid = np.linspace(-DOPPLER_SCALE_MAX, DOPPLER_SCALE_MAX,
                       DOPPLER_SCALE_COUNT)
    stride = _coarse_stride(r.size, float(grid[1] - grid[0]))
    # The last grid index joins the coarse pass: ``arange`` stops short of it
    # whenever the stride does not divide the span, leaving the truncated
    # plateau at the top edge of the scan unsampled — and that plateau can
    # hold the global maximum.
    coarse_idx = np.unique(np.append(np.arange(0, grid.size, stride),
                                     grid.size - 1))
    coarse_peak = _metric_scan(r, t, grid[coarse_idx])
    if not _any_metric(coarse_peak):
        # A metric confined to a sliver narrower than the coarse spacing is
        # the one case the coarse pass can miss; scan the full grid before
        # concluding the surface is all-zero.
        peak = _metric_scan(r, t, grid)
        _reject_all_zero_metric(peak, r, t, grid)
        return DopplerEstimate(float(grid[int(np.nanargmax(peak))]), grid,
                               peak)
    centre = int(coarse_idx[int(np.nanargmax(coarse_peak))])
    fine_idx = np.arange(max(0, centre - (stride - 1)),
                         min(grid.size, centre + stride))
    fine_peak = _metric_scan(r, t, grid[fine_idx])
    # Merge the two stages onto one ascending candidate axis (the centre
    # candidate appears in both; keep one copy), the curve the plot draws.
    idx = np.concatenate([coarse_idx, fine_idx])
    vals = np.concatenate([coarse_peak, fine_peak])
    order = np.argsort(idx, kind="stable")
    idx, vals = idx[order], vals[order]
    keep = np.ones(idx.size, dtype=bool)
    keep[1:] = idx[1:] != idx[:-1]
    idx, vals = idx[keep], vals[keep]
    scales_out = grid[idx]
    return DopplerEstimate(float(scales_out[int(np.nanargmax(vals))]),
                           scales_out, vals)


_MAX_COARSE_STRIDE = 15


def _doppler_scan_stretch(received, template):
    """The stretch of ``received`` a default Doppler scan over ``template``
    needs: the whole record when it is short, else a window centred on the
    template's matched-filter peak at ``a = 0``.

    Every candidate is scored over the record passed, so the scan costs time
    in proportion to its length, while the answer's resolution is the grid
    step. The window is ``1/grid_step`` samples — the length at which ``1/N``,
    the scale change that moves the record's end by one sample, reaches the
    grid step — and at least the template stretched by the largest scale
    with one template length either side (uacpy guidance)."""
    r = np.asarray(received)
    t = np.asarray(template)
    step = 2.0 * DOPPLER_SCALE_MAX / (DOPPLER_SCALE_COUNT - 1)
    span = max(int(np.ceil(1.0 / step)),
               int(np.ceil(t.size * (1.0 + DOPPLER_SCALE_MAX))) + 2 * t.size)
    if r.size <= span:
        return r
    start = int(np.argmax(matched_filter_metric(r, t)))
    lo = min(max(start - (span - t.size) // 2, 0), r.size - span)
    return r[lo:lo + span]


#: Coarse candidates per ``1/N`` of Doppler scale in the default two-stage
#: search (:func:`estimate_doppler_scale`; uacpy guidance, measured there).
_COARSE_PER_QUANTUM = 4


def _coarse_stride(n_samples: int, grid_step: float) -> int:
    """Coarse-pass stride that keeps the coarse candidates at most
    ``1/(4n)`` apart in ``a``: ``stride * grid_step <= 1/(4n)``, four per
    ``1/n``, the scale change that moves the end of an ``n_samples`` record
    by one sample.

    The cap is ``_MAX_COARSE_STRIDE``: the bound is slack for records shorter
    than ``1/(4 * _MAX_COARSE_STRIDE * grid_step)`` (1000 samples on the
    default grid), where the widest stride applies. Above that the stride
    shrinks with ``n`` and reaches 1 — the coarse pass is then the full
    grid — for records past ``1/(4 * grid_step)`` (15 000 samples).
    """
    return int(min(float(_MAX_COARSE_STRIDE),
                   max(1.0, np.floor(1.0 / (_COARSE_PER_QUANTUM
                                            * max(int(n_samples), 1)
                                            * grid_step)))))


def _metric_scan(r, t, scales):
    """Peak matched-filter metric of ``compensate_doppler(r, a)`` against ``t``
    for each candidate ``a``; a candidate the record cannot support is NaN,
    not evaluated (a 0 would read as a measured metric)."""
    peak = np.full(scales.size, np.nan)
    for i, a in enumerate(scales):
        try:
            comp = compensate_doppler(r, float(a))
        except ConfigurationError:
            continue
        if t.size > comp.size:
            continue
        peak[i] = float(matched_filter_metric(comp, t).max())
    return peak


def _any_metric(peak):
    """Whether any candidate was evaluated and scored above 0."""
    return bool(np.any(np.where(np.isfinite(peak), peak, 0.0) > 0))


def _reject_all_zero_metric(peak, r, t, scales):
    """Raise when no candidate produced a metric — the argmax of an all-zero
    surface would return the scan edge as a confident estimate."""
    if not _any_metric(peak):
        raise ConfigurationError(
            f"estimate_doppler_scale: no scale candidate produced a metric "
            f"(template of {t.size} samples vs record of {r.size}) — the "
            f"argmax of an all-zero surface would return the scan edge "
            f"{float(scales[0]):g} as a confident estimate.")
