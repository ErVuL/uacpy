"""What an array of receivers sees: steering, covariance and
beamforming.

:func:`steering_vectors`, :func:`snapshots` / :meth:`Snapshots.covariance`,
the Bartlett and MVDR processors (:func:`bartlett`, :func:`mvdr`, over any
bank of weight rows) and the MUSIC spectrum, :func:`beamform_field` over a
whole modelled field (its SNR in dB through
:meth:`BeamformedField.snr_dB`), with the array-gain references
(:func:`plane_wave_array_gain`, :func:`matched_replica_gain`).
"""

from __future__ import annotations

import warnings
from collections import namedtuple
from typing import Optional
import numpy as np
from scipy.signal import get_window
from uacpy.core.constants import DEFAULT_SOUND_SPEED
from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   ValidityWarning)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._beamforming import (
    MVDR_DIAGONAL_LOADING, loaded_inverse, quadratic_form, snapshot_covariance,
)
from uacpy.acoustic_signal._results import PlottedResult, ResultTuple
from uacpy.core._export import encode_attrs, join_complex
from uacpy.core.acoustics.arrays import steering_vectors
from uacpy.core._validate import (
    normalize_axis, require_finite_signal, require_positive_finite_scalar,
    require_real_scalar,
)
from uacpy.acoustic_signal._windows import _default_noverlap, _fk_tapers


# ──────────────────────────────────────────────────────────────────────
# Beamforming
#
# Steering vectors, the sample covariance a beamformer
# needs, and the conventional and adaptive spectra over them.
# ──────────────────────────────────────────────────────────────────────

class Snapshots(ResultTuple, namedtuple("Snapshots", "frequency data")):
    """Complex single-frequency snapshots, and the bin they were read at.

    The tuple is the measurement, so ``frequency, data = snapshots(...)``
    keeps working. ``data`` is ``(n_elements, n_snapshots)``, the shape
    :func:`uacpy.sonar.csdm` takes; :meth:`covariance` is that estimate.

    ``frequency`` is the DFT bin actually used, which is not the frequency
    asked for: a 1024-point segment at 2 kHz resolves 1.95 Hz, so a request
    for 200 Hz is answered at 199.22 Hz. It comes back first because the
    replicas must be built at the same frequency as the data — steering at
    the requested value instead of the bin mismatches the replica against
    the snapshots, and nothing downstream can detect that.
    """

    __slots__ = ()

    def covariance(self, *, diagonal_loading: float = 0.0):
        """The covariance ``K = (d dH)/L`` of these snapshots, plus
        ``diagonal_loading · tr(K)/N`` on its diagonal: what
        :func:`uacpy.sonar.csdm` returns for ``data``, through the same
        kernel."""
        return snapshot_covariance(self.data, "Snapshots.covariance",
                                   diagonal_loading=diagonal_loading)

    def _field_units(self):
        # The snapshots are unscaled DFT bins of the segments.
        return {"frequency": "Hz", "data": None}


def snapshots(data, sample_rate, frequency, *, nperseg, noverlap=None,
              window="boxcar", axis=0):
    """Single-frequency snapshots from an array time record.

    The bridge between what an array records and what the covariance
    estimators take. :func:`uacpy.sonar.csdm` averages over snapshots, but
    a hydrophone array delivers a real time series per element; getting from
    one to the other means segmenting the record, windowing, transforming
    each segment and reading one bin — with a transpose at the end, because
    the record is ``(n_samples, n_elements)`` (what :func:`fk_transform`
    takes) and the covariance wants ``(n_elements, n_snapshots)``.

    Parameters
    ----------
    data : ndarray, shape ``(n_samples, n_elements)``
        The array record, real or complex; ``(n_elements, n_samples)`` with
        ``axis=1``.
    sample_rate : float
        Sampling rate (Hz).
    frequency : float
        Frequency of interest (Hz). Answered at the nearest DFT bin, whose
        value is returned — see :class:`Snapshots`.
    nperseg : int
        Samples per segment. Required, and the only parameter that matters
        twice: it sets the frequency resolution (hence which bin answers
        ``frequency``) and the snapshot count (hence whether an adaptive
        estimator has enough). There is no defensible default for both.
    noverlap : int, optional
        Overlap between segments. Defaults to the window's own overlap, as on
        :func:`fk_transform` and :func:`welch` (half a segment for a
        rectangular or Hann window, 78 % for flat-top). Overlapped segments
        are correlated, so they buy fewer independent snapshots than their
        count suggests.
    window : str or tuple, optional
        Time taper, a :func:`scipy.signal.get_window` spec as
        :func:`fk_transform` takes it. Default ``'boxcar'``, no taper (as on
        :func:`fk_transform`), which ``None`` also selects: an on-bin tone
        keeps its full amplitude. Pass ``'hann'`` to trade that (a Hann
        halves a snapshot's amplitude) for lower leakage from strong
        neighbouring bins.
    axis : int, optional
        The time axis of ``data``. Default ``0``, ``(n_samples,
        n_elements)``.

    Returns
    -------
    Snapshots
        ``(frequency, data)`` — the bin frequency and the
        ``(n_elements, n_snapshots)`` complex array.

    Notes
    -----
    One bin, deliberately. Pooling a band of bins into one covariance and
    beamforming it with a single replica steers the off-centre bins at the
    wrong frequency: measured over 170-229 Hz on a 12-element array, that
    costs 2.4 dB of MVDR contrast against steering each bin at its own
    frequency. Broadband processing is a sum of per-bin surfaces, each with
    its own replica — a different operation, not a wider window here.
    """
    d = np.asarray(data)
    if d.ndim != 2:
        raise ConfigurationError(
            f"snapshots: data must be 2-D (n_samples, n_elements); got "
            f"shape {d.shape}.")
    d = np.moveaxis(d, normalize_axis(d, axis, "snapshots"), 0)
    nt, nx = d.shape
    fs = require_positive_finite_scalar(sample_rate, "snapshots",
                                        "sample_rate", " Hz")
    seg = int(nperseg)
    if seg < 1 or seg > nt:
        raise ConfigurationError(
            f"snapshots: nperseg ({seg}) must be in [1, n_samples={nt}].")
    ov = _default_noverlap(window, seg) if noverlap is None else int(noverlap)
    if not 0 <= ov < seg:
        raise ConfigurationError(
            f"snapshots: noverlap ({ov}) must be in [0, nperseg={seg}).")
    # 0 Hz is a bin like any other here, so this is a range check on one
    # real number rather than the positive-scalar rule.
    f0 = require_real_scalar(frequency, "snapshots: frequency", hint=" Hz")
    nyquist = fs / 2.0
    if not 0.0 <= f0 <= nyquist:
        raise ConfigurationError(
            f"snapshots: frequency ({f0:g} Hz) must lie in [0, Nyquist="
            f"{nyquist:g} Hz] for a {fs:g} Hz record.")
    wt, _ = _fk_tapers(window, seg, nx)

    # Clamped to the last non-negative bin. ``round`` is half-to-even, so a
    # request at exactly Nyquist with an odd ``nperseg`` of the form 4m+3
    # rounds *up* past seg//2 and lands on the first NEGATIVE-frequency bin —
    # whose frequency is not ``bin_index * fs / seg`` at all. Unclamped,
    # nperseg=255 at fs=2000 reported 1003.92 Hz for a 1000 Hz Nyquist,
    # reading the -996.08 Hz bin: neither the frequency asked for nor the one
    # supplied, which is the single thing this return value exists to be.
    bin_index = min(int(round(f0 * seg / fs)), seg // 2)
    bin_frequency = bin_index * fs / seg
    # Whole segments only, as fk_transform does: a trailing partial block
    # would be transformed at a different resolution and land in a different
    # bin, which is not the same measurement.
    starts = range(0, nt - seg + 1, seg - ov)
    columns = [np.fft.fft(d[s0:s0 + seg] * wt[:, None], axis=0)[bin_index]
               for s0 in starts]
    if not columns:
        raise ConfigurationError(
            f"snapshots: no whole segment fits — nperseg={seg} with "
            f"n_samples={nt}.")
    return Snapshots(bin_frequency, np.asarray(columns).T)


def _unit_rows(weights):
    """``weights`` with every row (last axis) scaled to unit norm. A row of
    zeros stays zero: it is a candidate a forward model put no energy at (a
    shadow-zone cell of a ray or PE replica bank, a source depth on a
    pressure-release boundary), and dividing it by 1 lets :func:`bartlett`
    score it as a genuine zero and :func:`mvdr` and :func:`music_spectrum` as
    undefined, instead of the 0/0 that would put a NaN and a RuntimeWarning
    in either surface (or, in MUSIC's ``1/denom``, a ``+inf`` that reads as
    the strongest peak)."""
    norm = np.linalg.norm(weights, axis=-1, keepdims=True)
    return weights / np.where(norm > 0, norm, 1.0)


def _weight_slices(covariance, weights, who):
    """``(R, W, stacked)``: the covariance as a complex ``(F, N, N)`` stack and
    the weights as a complex ``(F, P, N)`` stack of unit rows, with
    ``stacked`` saying whether the caller passed a stack. Refuses shapes that
    do not pair: a covariance that is not square, weights whose last axis is
    not the element count, a stack whose leading axis differs from the
    weights'."""
    R = np.asarray(covariance, dtype=complex)
    W = np.asarray(weights, dtype=complex)
    if R.ndim not in (2, 3) or R.shape[-1] != R.shape[-2]:
        raise ConfigurationError(
            f"{who}: covariance must be one (N, N) matrix or an (F, N, N) "
            f"stack of them; got shape {R.shape}.")
    n = R.shape[-1]
    if W.ndim < 1 or W.shape[-1] != n:
        raise ConfigurationError(
            f"{who}: weights must carry one row of {n} element weights per "
            f"candidate, shape (..., {n}), row-major; got shape {W.shape}. A "
            f"column-major bank (N, *grid) is np.moveaxis(bank, 0, -1).")
    stacked = R.ndim == 3
    if stacked:
        if W.ndim < 2 or W.shape[0] != R.shape[0]:
            raise ConfigurationError(
                f"{who}: a covariance stack of {R.shape[0]} matrices needs "
                f"weights of shape ({R.shape[0]}, ..., {n}), one bank per "
                f"matrix; got shape {W.shape}.")
        return R, _unit_rows(W.reshape(W.shape[0], -1, n)), True
    return R[None], _unit_rows(W.reshape(1, -1, n)), False


def bartlett(covariance, weights, *, normalize: Optional[str] = None):
    """Conventional (Bartlett) beamformer power: ``w^H R w`` for every weight
    row ``w``, each scaled to unit norm, with ``R`` the element
    ``covariance``.

    One processor for every weight bank in the package: plane-wave
    :func:`steering_vectors` (a power against look angle), a matched-field
    replica bank (a power against candidate source position), or any row of
    element weights. ``weights`` is row-major, ``(..., N)``, one row per
    candidate; the output has shape ``weights.shape[:-1]``. A row of zeros
    scores zero.

    ``covariance`` is one ``(N, N)`` matrix, or an ``(F, N, N)`` stack (one
    per frequency) with ``weights`` of shape ``(F, ..., N)``, one bank per
    matrix.

    ``normalize``:

    * ``None`` — the power in the units of ``covariance``;
    * ``'trace'`` — divided by ``tr R`` (each matrix's own), so the output is
      ``1`` where a weight row matches a rank-one covariance exactly and in
      ``[0, 1]`` everywhere. A covariance with zero trace is a matrix of
      zeros and so is the power: it is returned as it is, zero.

    :func:`uacpy.sonar.bartlett` and
    :meth:`uacpy.core.results.Covariance.bartlett` are this function over a
    :class:`~uacpy.core.results.Replicas` set, returning the surface as an
    ambiguity Field.

    Parameters
    ----------
    covariance : ndarray
        ``(N, N)`` element covariance, or an ``(F, N, N)`` stack.
    weights : ndarray
        Weight rows ``(..., N)``, or ``(F, ..., N)`` against a stack.
    normalize : {None, 'trace'}, optional
        Scale of the output (see above).
    """
    if normalize not in (None, 'trace'):
        raise ConfigurationError(
            f"bartlett: normalize must be None or 'trace'; got "
            f"{normalize!r}.")
    R, W, stacked = _weight_slices(covariance, weights, 'bartlett')
    out = np.empty(W.shape[:2], dtype=float)
    for f in range(R.shape[0]):
        # The shared Bartlett/MVDR core (core/_beamforming).
        power = quadratic_form(R[f], W[f])
        if normalize == 'trace':
            trace = np.real(np.trace(R[f]))
            # A zero-trace covariance is a positive-semidefinite matrix of
            # zeros, so the numerator is zero too: divide by 1 rather than
            # 0/0.
            power = power / (trace if trace != 0 else 1.0)
        out[f] = power
    shape = np.shape(weights)[:-1]
    return out.reshape(shape) if stacked else out[0].reshape(shape)


def _powerless_covariance(R, who: str) -> bool:
    """True when ``R`` carries no power, leaving a normalised spectrum undefined.

    ``diagonal_loading`` is a *fraction of* ``trace(R)/N``, so it vanishes with
    the trace: it stabilises a rank-deficient covariance that still carries
    power, but cannot rescue an all-zero one. That case is ordinary data, not a
    contrived input — the covariance of a silent segment (a dead
    element, a stretch of digital silence) returns exactly it. With no power
    MVDR's inverse is singular and MUSIC's noise subspace is arbitrary, so both
    decline rather than return a finite *uniform* pseudospectrum that looks
    like an answer.

    :func:`bartlett` needs no such guard: ``w^H R w`` inverts nothing, so a
    zero covariance simply gives zero power at every candidate.
    """
    trace = np.trace(R).real
    scale = trace / R.shape[0]
    if np.isfinite(scale) and scale > 0.0:
        return False
    warnings.warn(
        f"{who}: the covariance carries no power (trace={trace:g}), so the "
        f"output is undefined; returning NaN.",
        ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
    )
    return True


def mvdr(covariance, weights, *,
         diagonal_loading: float = MVDR_DIAGONAL_LOADING,
         normalize: Optional[str] = None):
    """MVDR / Capon power: ``1 / (w^H (R + δ I)^-1 w)`` for every weight row
    ``w``, each scaled to unit norm, with ``R`` the element ``covariance``
    and ``δ = diagonal_loading · tr(R)/N``.

    Laid out as :func:`bartlett`: ``weights`` row-major ``(..., N)`` (or
    ``(F, ..., N)`` against an ``(F, N, N)`` covariance stack), output of
    shape ``weights.shape[:-1]``.

    ``diagonal_loading`` (a fraction of ``tr(R)/N``) stabilises the inverse
    of a rank-deficient or snapshot-starved covariance: small values give
    sharp Capon peaks but are sensitive to mismatch, larger ones flatten the
    output toward Bartlett. It vanishes with the trace, so a covariance (or
    one matrix of a stack) carrying no power leaves its output undefined:
    NaN, with a warning. A candidate whose ``w^H (R + δ I)^-1 w`` is not
    positive — a zero weight row, or a covariance that is not
    positive-definite — is NaN too: neither is a power, and a finite value
    there would sit in the output as a genuine peak. This is *not* the
    Cox/Zeskind/Owen white-noise-constrained processor.

    ``normalize``: ``None`` leaves the power unscaled; ``'max'`` divides
    the whole output by its largest finite value, so it peaks at 1.

    :func:`uacpy.sonar.mvdr` and :meth:`uacpy.core.results.Covariance.mvdr`
    are this function over a :class:`~uacpy.core.results.Replicas` set.

    Parameters
    ----------
    covariance : ndarray
        ``(N, N)`` element covariance, or an ``(F, N, N)`` stack.
    weights : ndarray
        Weight rows ``(..., N)``, or ``(F, ..., N)`` against a stack.
    diagonal_loading : float, optional
        Loading as a fraction of ``tr(R)/N``. Default 1e-2
        (``MVDR_DIAGONAL_LOADING``, uacpy guidance), the one MVDR default
        :func:`uacpy.sonar.mvdr` and
        :meth:`~uacpy.core.results.Covariance.mvdr` share. For the
        minimum-variance processor "it may be necessary to diagonally load
        the matrix, i.e., add some small quantity to the diagonal"
        (Stergiopoulos, *Advanced Signal Processing Handbook*, §4.2.3),
        which gives no value.
    normalize : {None, 'max'}, optional
        Scale of the output (see above).
    """
    if normalize not in (None, 'max'):
        raise ConfigurationError(
            f"mvdr: normalize must be None or 'max'; got {normalize!r}.")
    R, W, stacked = _weight_slices(covariance, weights, 'mvdr')
    out = np.empty(W.shape[:2], dtype=float)
    for f in range(R.shape[0]):
        who = f"mvdr (frequency bin {f})" if stacked else "mvdr"
        if _powerless_covariance(R[f], who):
            out[f] = np.nan
            continue
        denom = quadratic_form(loaded_inverse(R[f], diagonal_loading), W[f])
        with np.errstate(divide='ignore', invalid='ignore'):
            out[f] = np.where(denom > 0, 1.0 / denom, np.nan)
    if normalize == 'max':
        out = _scaled_to_peak(out)
    shape = np.shape(weights)[:-1]
    return out.reshape(shape) if stacked else out[0].reshape(shape)


def _scaled_to_peak(out):
    """``out`` divided by its largest finite value, so it peaks at 1; as it
    is when it holds no finite positive value."""
    finite = out[np.isfinite(out)]
    peak = finite.max() if finite.size else 0.0
    return out / peak if peak > 0 else out


def music_spectrum(covariance, weights, n_sources: int, *,
                   normalize: Optional[str] = None):
    """MUSIC pseudospectrum vs angle.

    ``P(theta) = 1 / (e^H E_n E_n^H e)`` where ``E_n`` spans the noise subspace
    (eigenvectors of the element ``covariance`` beyond the ``n_sources``
    largest eigenvalues).

    Laid out as :func:`bartlett` and :func:`mvdr`: ``weights`` is row-major,
    ``(..., N)`` — the ``(n_angles, N)`` matrix from :func:`steering_vectors`,
    or a replica bank — each row scaled to unit norm, so a bank's row norms
    do not tilt the pseudospectrum; against an ``(F, N, N)`` covariance stack
    it is ``(F, ..., N)``, one bank per matrix. The output has shape
    ``weights.shape[:-1]``.

    ``normalize``: ``None`` leaves the pseudospectrum unscaled; ``'max'``
    divides it by its largest finite value, as :func:`mvdr` does (a
    pseudo-power has no trace-bounded form, so ``'trace'`` is not offered).
    A row exactly orthogonal to the noise subspace scores ``+inf``, the
    intended MUSIC peak, and stays ``+inf``. A row of zeros (a candidate the
    forward model put no energy at, as in a ray or PE replica bank's shadow)
    has no direction to score and is NaN, as in :func:`mvdr`; its ``1/0``
    would otherwise be the strongest peak of the surface.

    Parameters
    ----------
    covariance : ndarray
        ``(N, N)`` element covariance, or an ``(F, N, N)`` stack.
    weights : ndarray
        Weight (steering or replica) rows ``(..., N)``, or ``(F, ..., N)``
        against a stack.
    n_sources : int
        Signal-subspace dimension.
    normalize : {None, 'max'}, optional
        Scale of the output (see above).
    """
    if normalize not in (None, 'max'):
        raise ConfigurationError(
            f"music_spectrum: normalize must be None or 'max'; got "
            f"{normalize!r}.")
    R, E, stacked = _weight_slices(covariance, weights, 'music_spectrum')
    n = R.shape[-1]
    if not 1 <= n_sources < n:
        raise ConfigurationError(
            f"music_spectrum: n_sources must be in [1, {n - 1}], got {n_sources}."
        )
    out = np.empty(E.shape[:2], dtype=float)
    for f in range(R.shape[0]):
        who = (f"music_spectrum (frequency bin {f})" if stacked
               else "music_spectrum")
        if _powerless_covariance(R[f], who):
            out[f] = np.nan
            continue
        # np.linalg.eigh returns eigenvalues in ascending order, so the
        # leading n - n_sources columns are the smallest eigenvalues: the
        # noise subspace.
        evals, evecs = np.linalg.eigh(R[f])
        noise = evecs[:, : n - n_sources]
        denom = np.sum(np.abs(E[f].conj() @ noise) ** 2, axis=1)
        # denom -> 0 at a true source direction (steering orthogonal to the
        # noise subspace) is the *intended* sharp MUSIC peak -> 1/denom ->
        # +inf; do NOT clamp it, just silence the spurious divide warning.
        # A zero row's denom is 0 too, with no direction behind it: NaN.
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f] = np.where(np.any(E[f] != 0, axis=1), 1.0 / denom,
                              np.nan)
    if normalize == 'max':
        out = _scaled_to_peak(out)
    shape = np.shape(weights)[:-1]
    return out.reshape(shape) if stacked else out[0].reshape(shape)


def shading_taper(n_elements: int, window: str = "hann"):
    """Array-shading taper (amplitude weights), RMS-normalised: ``mean(w**2) = 1``.

    So ``||w|| = sqrt(n_elements)`` and a ``'boxcar'`` taper is all-ones — the
    normalisation that leaves a :func:`steering_vectors` row unit-norm after
    ``steering_vectors(...) * shading_taper(N)``, and leaves ``trace(R)``
    alone when the taper is applied to element data. A unit-*mean* taper
    would scale every power it touches by ``mean(w**2)``, +2.04 dB for a
    Hann window on 16 elements — in the direction that makes an array look
    better than it is.

    ``window`` is any ``scipy.signal.get_window`` name (e.g. ``'hann'``,
    ``'hamming'``, ``('chebwin', 30)``, ``('taylor', ...)``).

    Parameters
    ----------
    n_elements : int
        Elements in the array.
    window : str or tuple, optional
        A :func:`scipy.signal.get_window` spec. Default ``'hann'``, which
        ``None`` also selects; ``'boxcar'`` is unshaded.
    """
    w = get_window("hann" if window is None else window, int(n_elements),
                   fftbins=False)
    return w / np.sqrt(np.mean(w ** 2))


def _shaded_steering(positions, angles_deg, frequency, sound_speed, weights,
                     who):
    """Unit-norm steering bank, optionally shaded and re-normalised.

    The unit row norm is the convention that keeps the NOISE gain at 1, so a
    beam output stays readable as an SNR: without it a taper would rescale
    the noise along with the signal, and the peak of a matched plane wave
    would no longer be the array gain the taper leaves.
    """
    # Checked here so a refusal names the caller's function, not the
    # steering_vectors helper it reaches.
    frequency = require_positive_finite_scalar(frequency, who, "frequency",
                                               " Hz")
    sound_speed = require_positive_finite_scalar(sound_speed, who,
                                                 "sound_speed", " m/s")
    e = steering_vectors(positions, angles_deg, frequency, sound_speed)
    if weights is None:
        return e
    # Complex is kept, not cast away: a shading may carry phase — a fixed
    # taper steered off the scan grid, a null placed by design, an adaptive
    # weight vector. ``dtype=float`` on those discards the imaginary part
    # with only a numpy warning and returns a plausible wrong number.
    w = np.asarray(weights)
    if not np.issubdtype(w.dtype, np.number):
        raise ConfigurationError(
            f"{who}: weights must be numeric, one per element; got dtype "
            f"{w.dtype}."
        )
    w = w.astype(complex if np.iscomplexobj(w) else float)
    if w.shape != (e.shape[1],):
        raise ConfigurationError(
            f"{who}: weights must be one per element, shape "
            f"({e.shape[1]},); got {w.shape}. These are element shadings "
            f"(see shading_taper), not per-angle weights."
        )
    e = e * w[None, :]
    norm = np.linalg.norm(e, axis=1, keepdims=True)
    if not np.all(norm > 0.0):
        # 0/0 would hand back a bank of NaNs and every beam power downstream
        # would be NaN with nothing to say why.
        # The shaded row norm is sqrt(sum|w|^2 / N), which does not depend
        # on the look angle, so this is all-or-nothing: it fires only when
        # every weight is zero.
        raise ConfigurationError(
            f"{who}: weights carry no power, so the shaded steering "
            f"vector has no norm to divide by; got weights summing to "
            f"{float(np.sum(np.abs(w))):.3g} in modulus."
        )
    return e / norm


_BeamformedFields = namedtuple("BeamformedField",
                               "response angles_deg element_power frequencies")


class BeamformedField(PlottedResult, _BeamformedFields):
    """Beam output over a whole field grid, with the reference to read it against.

    ``response`` is the COMPLEX beam output, shape ``(n_angles, *grid)`` —
    every axis of the input after the element axis is carried through
    untouched, so a ``(n_elements, n_depths, n_ranges)`` plane gives a beam
    output per look angle at every point of that plane. ``power`` is its
    modulus squared, which is what an energy detector sees; the phase is
    kept because a time-domain reception cannot be rebuilt without it.

    ``element_power`` is the mean intensity across the elements at each
    point — the single-sensor reference an array gain is measured against.

    ``frequencies`` is ``None`` for a single-frequency beamformer. When it
    is an array, the LAST axis of ``response`` is frequency, every bin was
    steered at its own frequency, and :meth:`to_time_trace` can synthesise
    what the beam actually receives.

    ``grid_coords`` names the grid: a dict holding one 1-D coordinate array
    per grid axis, in axis order (the frequency axis of a band is
    ``frequencies``), when :func:`beamform_field` had it (a Field's grid
    coordinates, or ``grid_coords=`` beside an array), ``None`` otherwise.

    ``source_level_dB`` is the source level (dB re 1 µPa² m²) of the
    pressure Field beamformed, ``None`` when it carried none, when an array
    was beamformed, or a received spectrum, which already carries the
    source; :meth:`snr_dB` reads it.

    ``kind`` is what was beamformed: the kind of the Field, ``'pressure'``
    or ``'received_spectrum'`` (the transform of received traces, in Pa·s),
    and ``'pressure'`` for an array, which :func:`beamform_field` reads as
    complex pressure; ``sample_rate`` is a received spectrum's, the
    sample rate (Hz) of the record it was transformed from, ``None``
    otherwise. The beam of a received spectrum is not a transfer function:
    :meth:`snr_dB` refuses it, and :meth:`to_time_trace` hands it to
    :meth:`~uacpy.Field.to_time_trace`'s route as that kind, which refuses
    it (``field.not_a_transfer_function``).

    They ride as attributes, survive pickling, copying and saving, and
    take no part in equality.
    """

    _attrs = ("grid_coords", "source_level_dB", "kind", "sample_rate")

    def __new__(cls, response, angles_deg, element_power, frequencies, *,
                grid_coords=None, source_level_dB=None, kind='pressure',
                sample_rate=None):
        self = super().__new__(cls, response, angles_deg, element_power,
                               frequencies)
        self.grid_coords = grid_coords
        self.source_level_dB = (None if source_level_dB is None
                                else float(source_level_dB))
        self.kind = str(kind)
        self.sample_rate = (None if sample_rate is None
                            else float(sample_rate))
        return self

    @property
    def power(self):
        """Beam power, ``|response|**2`` — what an energy detector sees."""
        return np.abs(self.response) ** 2

    @property
    def best(self):
        """Power of the winning beam at each point — a scanning detector's output."""
        return self.power.max(axis=0)

    @property
    def best_angle_deg(self):
        """Look angle (deg) that won at each point; NaN at a point with no
        beam (a blank cell of the field).

        On a multi-mode arrival this hops between +/- theta rather than
        migrating smoothly, because the modes arrive in up- and down-going
        pairs and the interference decides which one wins.
        """
        power = self.power
        angle = np.asarray(self.angles_deg, dtype=float)[
            np.argmax(power, axis=0)]
        # A point with no beam (NaN power) has no winning angle.
        return np.where(np.isnan(power).any(axis=0), np.nan, angle)

    def snr_dB(self, noise_level_dB, source_level_dB=None):
        """Signal-to-noise ratio (dB) per look angle and grid point:
        ``20·log10|response| + source_level_dB - noise_level_dB``, with
        ``response`` read as the beam output of a transfer function from a
        0-dB source. The level of the Acoustics Toolbox's
        ``Matlab/beamform.m`` (vendored in ``third_party/Acoustics-Toolbox``),
        whose ``power = 20 * log10(abs(e * pressure)) + SL - NL`` this is.

        Parameters
        ----------
        noise_level_dB : float
            **Per-element, wideband** noise level in dB at the receiver (dB
            re 1 µPa², already integrated over the signal bandwidth). The
            unit-normalised steering rows fold the array gain
            ``10·log10(N)`` into ``|response|``, so do not pre-correct it for
            the number of elements. For a PSD in dB re 1 µPa²/Hz, add
            ``10·log10`` of the integration bandwidth in Hz first. Pass ``0``
            with ``source_level_dB=0`` to read the receive level of a 0-dB
            source.
        source_level_dB : float, optional
            Source level in dB re 1 µPa² m²; ``None`` is the one this result
            carries (:attr:`source_level_dB`, the beamformed Field's).
            Refused when neither states one (code
            ``field.no_source_level``).

        Returns
        -------
        ndarray
            The SNR in dB, the shape of ``response``; ``-inf`` where the
            beam output is zero.

        Raises
        ------
        ConfigurationError
            The beam of a received spectrum (``kind='received_spectrum'``,
            code ``field.not_a_transfer_function``): its response is a
            spectrum density in Pa·s, the source already on it, which has
            no SNR against a noise level in dB re 1 µPa² until it is
            integrated over a band.
        """
        if self.kind == 'received_spectrum':
            raise ConfigurationError(
                "BeamformedField.snr_dB: this is the beam of a received "
                "spectrum, not of a transfer function: its response is a "
                "spectrum density in Pa·s with the source already on it, "
                "and a density has no SNR against a noise level in dB re "
                "1 µPa² until it is integrated over a band.",
                remediation="Beamform the transfer function H(f) the run "
                            "returned, with the source level set on its "
                            "Source or passed as source_level_dB=.",
                code='field.not_a_transfer_function', parameter='kind')
        if source_level_dB is None:
            source_level_dB = self.source_level_dB
        if source_level_dB is None:
            raise ConfigurationError(
                "BeamformedField.snr_dB: no source level: the beamformed "
                "pressure carried none (an array, or a Field run without "
                "one) and none was given here.",
                remediation="Pass source_level_dB=, or set "
                            "Source(source_level_dB=...) on the run and "
                            "beamform its Field.",
                code='field.no_source_level', parameter='source_level_dB')
        for name, level in (("source_level_dB", source_level_dB),
                            ("noise_level_dB", noise_level_dB)):
            if not (np.ndim(level) == 0 and np.isfinite(level)):
                raise ConfigurationError(
                    f"BeamformedField.snr_dB: {name} must be a finite "
                    f"scalar in dB; got {level!r}.")
        mag = np.abs(self.response)
        if not np.any(mag):
            warnings.warn(
                "BeamformedField.snr_dB: every beam output is zero (an "
                "all-zero pressure?), so the SNR is -inf at every angle.",
                ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
        with np.errstate(divide='ignore'):
            return (20.0 * np.log10(mag) + float(source_level_dB)
                    - float(noise_level_dB))

    def array_gain(self):
        """Realised array gain (dB) at each point:
        :func:`realised_array_gain` of this field's ``response`` over its
        ``element_power`` (what the ratio is, and where it is the array
        gain, is set out there)."""
        return realised_array_gain(self.response, self.element_power)

    _plotter = "plot_beam_power"

    def plot(self, ax=None, **kwargs):
        """Draw the beam power against look angle.

        Dispatches to :func:`uacpy.plot.plot_beam_power`. Spelled
        ``plot()`` like the other carriers, because a beamformed field has
        only the one rendering — unlike a :class:`~uacpy.Source`, whose
        ``plot_beam_pattern`` is named for its attribute because its other
        rendering is the marker an environment draws.
        """
        return super().plot(ax=ax, **kwargs)

    def _field_units(self):
        # response and element_power carry the input field's samples,
        # steered and summed, unscaled.
        return {"response": None, "angles_deg": "deg", "element_power": None,
                "frequencies": "Hz"}

    def _grid_dims(self):
        """The grid axes' names: ``grid_coords``' keys, else
        ``grid_dim<i>``."""
        n_grid = (np.ndim(self.response) - 1
                  - (self.frequencies is not None))
        names = list(self.grid_coords) if self.grid_coords else []
        return tuple(names if len(names) == n_grid
                     else [f"grid_dim{i}" for i in range(n_grid)])

    def _declared_dims(self):
        # response leads the fields, so its axes are named here: the look
        # angle, the grid, and the band when there is one.
        band = ("frequencies",) if self.frequencies is not None else ()
        grid = self._grid_dims()
        return {"response": ("angles_deg",) + grid + band,
                "element_power": grid + band}

    def _axis_coords(self):
        return {name: (np.asarray(values, dtype=float), "")
                for name, values in (self.grid_coords or {}).items()}

    def _export_attrs(self):
        # grid_coords travels as the grid's coordinates, not an attribute.
        attrs = {}
        encode_attrs({"source_level_dB": self.source_level_dB,
                      "kind": self.kind, "sample_rate": self.sample_rate},
                     attrs, who="BeamformedField.to_xarray")
        return attrs

    @classmethod
    def from_xarray(cls, obj):
        """The result :meth:`to_xarray` wrote, its grid coordinates back in
        ``grid_coords``."""
        obj = join_complex(obj)
        out = super().from_xarray(obj)
        grid = obj["response"].dims[1:]
        if out.frequencies is not None:
            grid = grid[:-1]
        if grid and all(d in obj.coords for d in grid):
            out.grid_coords = {d: np.asarray(obj.coords[d].values)
                               for d in grid}
        return out

    def to_time_trace(self, angle_deg, *, range, sample_rate,
                      source_waveform=None, window='boxcar', t_start=None):
        """What one beam actually receives, as a time series.

        Only defined for a broadband beamformer — a single frequency has no
        band to transform. Selects the look angle nearest ``angle_deg`` and
        hands its complex response, one cell over ``frequency`` with the
        separation as its ``range``, to the package's one route,
        :meth:`uacpy.Field.to_time_trace`: the beam's impulse response, or
        with ``source_waveform`` its reception, so the window, the time base
        and the source convolution are not a second implementation of them.
        Returns a :class:`~uacpy.Field` over ``time`` with the separation
        pinned as its ``range``; a beam has no depth, so none is pinned.
        The cell is of this beam's :attr:`kind`, with its
        :attr:`sample_rate`, so the beam of a received spectrum is refused
        there, with or without ``source_waveform``
        (``field.not_a_transfer_function``).

        ``range`` is the source-to-array separation in metres, keyword-only
        like :meth:`Field.to_time_trace`'s, and it is required
        rather than defaulted: it sets where the time window starts, and
        there is no range at which a default would be right. Left at zero
        the window would open at t = 0 — before anything can have arrived —
        and the wrap warning below is itself suppressed at t_start = 0, so
        the one certainly-wrong time base would be the one that said
        nothing.

        ``sample_rate``, ``source_waveform``, ``window`` and ``t_start`` are
        :meth:`Field.to_time_trace`'s: the trace comes back at exactly
        ``sample_rate``, a record shorter than the waveform is refused, and
        ``window='boxcar'`` (the default; ``None`` takes it too) is the
        response itself —
        ``window='hann'`` displays the impulse response without band-edge
        ringing. ``t_start`` is worth setting: the default window is
        anchored on a nominal sound speed, and a faster path arrives before
        the window and wraps to the end of the record.
        """
        # Local because this is the only method that needs it, and
        # beamforming.py is imported on nearly every uacpy path.
        from uacpy.core.results import Field
        who = "BeamformedField.to_time_trace"
        if self.frequencies is None:
            raise ConfigurationError(
                "BeamformedField.to_time_trace: this beamformer ran at a "
                "single frequency, so there is no band to transform. Pass a "
                "frequency array to beamform_field (the shape a BROADBAND "
                "run returns) to synthesise a reception."
            )
        if self.response.ndim != 2:
            raise ConfigurationError(
                f"BeamformedField.to_time_trace: needs the beam at one "
                f"point in space, i.e. response of shape (n_angles, "
                f"n_frequencies); got {self.response.shape}. Select the "
                f"grid point first — a whole plane of receptions is a set "
                f"of traces, not one."
            )
        idx = int(np.argmin(np.abs(np.asarray(self.angles_deg, dtype=float)
                                   - float(angle_deg))))
        # The beam's own kind and record rate, so the route refuses a beam
        # that is no transfer function as it refuses the Field; the
        # ``sample_rate`` argument is the trace's.
        beam = Field(data=np.asarray(self.response)[idx],
                     coords={'frequency': np.asarray(self.frequencies,
                                                     dtype=float)},
                     pinned={'range': float(range)}, kind=self.kind,
                     sample_rate=self.sample_rate)
        return beam._time_trace(sample_rate, depth=None, range=None,
                                source_waveform=source_waveform,
                                window=window, t_start=t_start, who=who)


def beamform_field(pressure, angles_deg, *, positions=None, frequency=None,
                   sound_speed: float = DEFAULT_SOUND_SPEED,
                   weights=None, grid_coords=None) -> BeamformedField:
    """Conventional beamformer over every point of a field.

    It answers "what does this array hear at every point of a modelled
    field": the complex beam output, its power, and the look angle that won
    — what a coverage map, a realised array gain or a re-steering study
    needs. :meth:`BeamformedField.snr_dB` levels it with a source level and
    a per-element noise level.

    Parameters
    ----------
    pressure : ndarray or Field
        Complex pressure, element axis FIRST: ``(n_elements, *grid)``. The
        grid may be anything — ``(n_ranges,)``, ``(n_depths, n_ranges)`` —
        and comes back unchanged behind the angle axis. A complex pressure
        :class:`~uacpy.Field` is read as a vertical array: its ``depth``
        axis holds the elements, its other axes are the grid in their order
        (their coordinates the result's ``grid_coords``), and its
        ``frequency`` axis, when it has one, goes last — so a model run at
        the array's receivers goes in whole, and states its own
        ``positions``, ``grid_coords`` and ``frequency``; its ``kind``
        and its ``source_level_dB`` ride on the result, where
        :meth:`BeamformedField.snr_dB` reads the level. A received
        spectrum (kind ``'received_spectrum'``, the transform of received
        traces) is beamformed too, the beam of each bin as for a pressure;
        it hands on its ``sample_rate`` and no source level, since the
        source is already on it, and its beam, not a transfer function, is
        refused by ``snr_dB`` and ``to_time_trace``. A Field with a
        ``source_depth`` axis of several sources beside its ``depth`` axis
        is refused as ambiguous: pass one source,
        ``field.at(source_depth=...)``, for a receiver array, or, for a
        reciprocity array (sources at the element depths), the array
        ``field.p`` with ``positions=``.
    angles_deg : array_like
        Look angles to scan, in degrees from broadside.
    positions : array_like, optional
        Element positions (m), one per element of ``pressure``'s first axis.
        Required with an array. A Field's are its ``depth`` axis, and this
        is refused beside one (code ``positions.restates_field``).
    frequency : float or array_like, optional
        One frequency, or a whole band. Required with an array. A Field's is
        its ``frequency`` axis (a band), else the frequency it is pinned to
        or the one its ``frequencies`` names, and this is refused beside a
        Field that states one (code ``frequency.restates_field``); a Field
        that states none takes it from here. Given a band, the LAST axis of
        ``pressure`` is taken as the frequency axis — the shape a
        ``RunMode.BROADBAND`` run returns — and **each bin is steered at its
        own frequency**. That is not a refinement: a beam delay is a
        frequency-dependent phase, so one steering vector at the band centre
        mis-steers both edges. A band also makes
        :meth:`BeamformedField.to_time_trace` available.
    sound_speed : float, optional
        Reference sound speed (m/s) for the steering vectors.
    weights : array_like, optional
        Per-element shading, one value per element — any real or **complex**
        vector, not only a :func:`shading_taper` output. Applied to the
        steering bank and re-normalised to unit row norm, so the noise gain
        stays 1 whatever scale the weights arrive at. Complex entries carry
        phase, which is how a fixed taper steers off the scan grid or places
        a null by design. What this is *not* is a per-angle weight **bank**:
        an adaptive design with a different vector per look angle is a
        different object, and a ``(n_angles, n_elements)`` array is refused
        rather than broadcast.
    grid_coords : dict, optional
        One 1-D coordinate array per grid axis, in axis order, e.g.
        ``{'depth': z, 'range': r}`` for ``(n_elements, n_depths,
        n_ranges)``; the frequency axis of a band is not a grid axis. Carried
        on the result as ``BeamformedField.grid_coords``. With an array
        only: a Field's grid axes carry their coordinates, and this is
        refused beside one (code ``grid_coords.restates_field``).

    Returns
    -------
    BeamformedField
        ``response`` (complex) ``(n_angles, *grid)``, ``angles_deg``,
        ``element_power`` ``(*grid,)`` and ``frequencies``, with
        ``grid_coords``, ``source_level_dB`` and ``sample_rate`` (a
        Field's, ``None`` for an array) and ``kind`` (a Field's,
        ``'pressure'`` for an array) as attributes; with ``.power``,
        ``.best``, ``.best_angle_deg``, ``.array_gain()`` and — for a band
        — ``.to_time_trace()``.

    Examples
    --------
    A plane wave from 20° on a 16-element λ/2 line (λ = 1 m) is found at
    20°, with the matched gain ``10·log10(16)``:

    >>> import numpy as np
    >>> positions = 0.5 * np.arange(16)
    >>> p = np.exp(-2j * np.pi * positions * np.sin(np.radians(20.0)))
    >>> beams = beamform_field(p[:, None], np.linspace(-60.0, 60.0, 121),
    ...                        positions=positions, frequency=1500.0)
    >>> float(beams.best_angle_deg[0]), round(float(beams.array_gain()[0]), 2)
    (20.0, 12.04)
    """
    # Deferred, as BeamformedField.to_time_trace's: a Field is the result
    # layer's carrier, read here only when one is handed in.
    from uacpy.core.results import Field
    source_level_dB = sample_rate = None
    kind = 'pressure'
    if isinstance(pressure, Field):
        kind = pressure.kind
        # A received spectrum carries the source already, so it hands on
        # no source level, and its record's rate rides with its kind.
        if kind == 'received_spectrum':
            sample_rate = pressure.sample_rate
        else:
            source_level_dB = pressure.source_level_dB
        pressure, positions, frequency, grid_coords = _field_element_block(
            pressure, positions, frequency, grid_coords)
    elif positions is None:
        raise ConfigurationError(
            "beamform_field: an array of pressure carries no element "
            "positions, so positions= is required.",
            remediation="Pass positions=, one position (m) per element of "
                        "the first axis; a Field states its own.",
            code='positions.missing', parameter='positions')
    elif frequency is None:
        raise ConfigurationError(
            "beamform_field: an array of pressure carries no frequency, so "
            "frequency= is required.",
            remediation="Pass frequency= in Hz: one value, or the band of "
                        "the last axis; a Field states its own.",
            code='frequency.missing', parameter='frequency')
    p = np.asarray(pressure)
    if p.dtype == object or p.size == 0:
        # Refuses an empty or non-numeric pressure in the shared words.
        require_finite_signal(pressure, "beamform_field", "pressure")
    pos = np.asarray(positions, dtype=float).ravel()
    if p.ndim < 1 or p.shape[0] != pos.size:
        raise ConfigurationError(
            f"beamform_field: the FIRST axis of pressure is the element "
            f"axis, so it must be {pos.size} long to match positions; got "
            f"shape {p.shape}. Grid axes follow it — e.g. "
            f"(n_elements, n_depths, n_ranges)."
        )
    angles = np.asarray(angles_deg, dtype=float).ravel()
    # A frequency AXIS (more than one value) makes the last axis of
    # ``pressure`` the frequency axis and turns this into a broadband
    # beamformer; a scalar keeps the narrowband shape exactly as it was.
    # An ARRAY means broadband, however short. Switching on size instead
    # would make a one-bin band silently narrowband, and to_time_trace
    # would then tell the caller to pass a frequency array — which they did.
    freq_in = np.asarray(frequency, dtype=float)
    freqs = np.atleast_1d(freq_in) if freq_in.ndim > 0 else None
    freq_arr = np.atleast_1d(freq_in)
    if freqs is not None:
        if p.ndim < 2 or p.shape[-1] != freqs.size:
            raise ConfigurationError(
                f"beamform_field: {freqs.size} frequencies were given, so "
                f"the LAST axis of pressure is the frequency axis and must "
                f"be {freqs.size} long; got shape {p.shape}. A broadband "
                f"field is (n_elements, *grid, n_frequencies) — the shape "
                f"a BROADBAND run returns."
            )
        e = None
    else:
        e = _shaded_steering(pos, angles, float(freq_arr[0]), sound_speed,
                             weights,
                             "beamform_field")
    if grid_coords is not None:
        grid_coords = _checked_grid_coords(
            grid_coords, p.shape[1:-1] if freqs is not None else p.shape[1:],
            freqs is not None)
    if freqs is None:
        # One matrix product over the element axis, with every grid axis
        # folded into a single column axis and restored afterwards, so the
        # same code serves a range line and a depth-range plane.
        flat = np.reshape(p, (p.shape[0], -1))
        resp = np.reshape(e.conj() @ flat, (angles.size,) + p.shape[1:])
    else:
        # A beam delay is a frequency-dependent phase, so each bin gets its
        # own steering bank. Steering the band once at its centre mis-steers
        # both edges, by the fractional bandwidth times the steer angle.
        flat = np.reshape(p, (p.shape[0], -1, freqs.size))
        resp = np.empty((angles.size, flat.shape[1], freqs.size),
                        dtype=complex)
        for i, f_i in enumerate(freqs):
            e_i = _shaded_steering(pos, angles, f_i, sound_speed, weights,
                                   "beamform_field")
            resp[:, :, i] = e_i.conj() @ flat[:, :, i]
        resp = np.reshape(resp, (angles.size,) + p.shape[1:])
    element_power = np.mean(np.abs(p) ** 2, axis=0)
    # A grid point (a bin of it, on a band) with a non-finite element sample
    # — a blank cell of a modelled field: a ray shadow, a cell below the
    # seafloor — has no beam: its column of the product is NaN and stays
    # local to it, so the other points are unaffected.
    blank = ~np.all(np.isfinite(p), axis=0)
    if blank.any():
        points = blank.any(axis=-1) if freqs is not None else blank
        if points.all():
            raise ConfigurationError(
                "beamform_field: every grid point of pressure holds a "
                "non-finite element sample, so no beam can be formed.",
                remediation="Pass a field with finite samples on every "
                            "element at the points to beamform.")
        resp[:, blank] = np.nan
        element_power = np.where(blank, np.nan, element_power)
        warnings.warn(
            f"beamform_field: {int(points.sum())} of {points.size} grid "
            f"points hold a non-finite element sample (a blank cell of the "
            f"field, such as a ray shadow or a cell below the seafloor); "
            f"their beams and element power are NaN.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return BeamformedField(resp, angles, element_power,
                           freqs, grid_coords=grid_coords,
                           source_level_dB=source_level_dB, kind=kind,
                           sample_rate=sample_rate)


def _field_element_block(field, positions, frequency, grid_coords):
    """A pressure Field or a received spectrum as :func:`beamform_field`'s
    ``(pressure, positions, frequency, grid_coords)``: ``depth`` (the
    elements) first and ``frequency`` last, the positions its depths, the
    frequency the one it states (``Field._stated_frequency``), the grid
    axes' coordinates as ``grid_coords``. Refused when it holds no phase or no depth axis, when
    it also holds a ``source_depth`` axis of several sources (which axis is
    the array is then ambiguous), when the call states again what the Field
    states (``positions`` and ``grid_coords`` always, ``frequency`` when the
    Field states one), and when neither the Field nor the call states a
    frequency."""
    if field.kind not in ('pressure', 'received_spectrum') or not (
            field.is_complex):
        raise ConfigurationError(
            f"beamform_field: the Field holds {field.kind!r} "
            f"({field.data.dtype}), and a beam sums complex pressure: the "
            f"phase across the elements is what steers it.",
            remediation="Pass the complex pressure Field the model returns "
                        "(not its TL), or the complex array, element axis "
                        "first.")
    axes = field.axes
    if 'depth' not in axes:
        raise ConfigurationError(
            f"beamform_field: a Field is read as a vertical array, its "
            f"elements on the depth axis, and this one has axes {axes}.",
            remediation="Pass the complex array with the element axis "
                        "first for another geometry.")
    sources = np.size(field.coords.get('source_depth', ()))
    if sources > 1:
        # A reciprocity run (sources at the element depths, receivers over
        # a plane) and a receiver array lit by several sources have the
        # same axes; only the caller knows which axis holds the elements.
        raise ConfigurationError(
            f"beamform_field: this Field has a source_depth axis of "
            f"{sources} sources beside its depth axis, so the array is "
            f"ambiguous: receivers on its depth axis, or, by reciprocity, "
            f"sources at the element depths over a plane of receivers.",
            remediation="For a receiver array, beamform one source: "
                        "field.at(source_depth=...). For a reciprocity "
                        "array, pass field.p (source_depth axis first) with "
                        "positions= its source depths and frequency=.",
            code='axis.ambiguous', parameter='pressure')
    # What the Field states is not stated again, even at the same value:
    # the Field is the one record of where and at what frequency its
    # pressure was computed.
    if positions is not None:
        raise ConfigurationError(
            "beamform_field: positions= beside a Field, whose elements are "
            "at the depths of its depth axis.",
            remediation="Leave positions= out, or pass the complex array "
                        "(element axis first) with the positions to steer "
                        "at.",
            code='positions.restates_field', parameter='positions')
    if grid_coords is not None:
        raise ConfigurationError(
            "beamform_field: grid_coords= beside a Field, whose grid axes "
            "carry their own coordinates.",
            remediation="Leave grid_coords= out, or pass the complex array "
                        "(element axis first) with the grid's coordinates.",
            code='grid_coords.restates_field', parameter='grid_coords')
    depths = np.asarray(field.coords['depth'], dtype=float)
    own = field._stated_frequency()
    if own is None and frequency is None:
        raise ConfigurationError(
            "beamform_field: the Field states no frequency (no frequency "
            "axis, none pinned, and not one in its frequencies, or a time "
            "trace, whose frequencies are the band it was synthesised "
            "from), so frequency= is required.",
            remediation="Pass frequency= in Hz, the one the pressure was "
                        "computed at.",
            code='frequency.missing', parameter='frequency')
    if own is not None and frequency is not None:
        raise ConfigurationError(
            "beamform_field: frequency= beside a Field that states its "
            "frequency (a frequency axis, a pinned frequency, or the one "
            "its frequencies names).",
            remediation="Leave frequency= out; it is for a Field that "
                        "states none.",
            code='frequency.restates_field', parameter='frequency')
    grid = [a for a in axes if a not in ('depth', 'frequency')]
    order = ['depth'] + grid + (['frequency'] if 'frequency' in axes else [])
    data = np.transpose(np.asarray(field.data),
                        [axes.index(a) for a in order])
    grid_coords = {a: np.asarray(field.coords[a]) for a in grid}
    return data, depths, (frequency if own is None else own), grid_coords


def _checked_grid_coords(grid_coords, grid_shape, band: bool) -> dict:
    """``grid_coords`` as ``{name: float copy}``, one 1-D array per axis of
    ``grid_shape`` and as long as it; refused otherwise."""
    coords = dict(grid_coords)
    if len(coords) != len(grid_shape):
        raise ConfigurationError(
            f"beamform_field: grid_coords names {len(coords)} axes "
            f"({list(coords)}), but pressure has {len(grid_shape)} grid "
            f"axes {tuple(grid_shape)} after the element axis"
            + (" (its last axis is the frequency band, which frequencies "
               "names)" if band else "") + ".")
    checked = {}
    for (name, values), n in zip(coords.items(), grid_shape):
        arr = np.array(values, dtype=float)
        if arr.shape != (n,):
            raise ConfigurationError(
                f"beamform_field: grid_coords[{name!r}] must be 1-D with "
                f"{n} values, one per point of that grid axis; got shape "
                f"{arr.shape}.")
        checked[str(name)] = arr
    return checked


def plane_wave_array_gain(weights) -> float:
    """Array gain (dB) a weight vector realises on a BROADSIDE plane wave.

    ``AG = |sum w|^2 / ||w||^2`` — the coherent sum of the weights against
    the noise power a unit-norm version of them passes. For an unshaded
    array this is ``10log10(N)``; a Hann taper (:func:`shading_taper`)
    spends ``10log10(N) - AG = -10log10((sum w)^2 / (N sum w^2))`` of it on
    sidelobes, which depends on N: 2.34 dB at N = 8, 1.90 dB at N = 32.

    **Broadside, not "matched".** For a real taper the two are the same
    thing: the weights are in phase, so the wave they are matched to is the
    one arriving broadside. A *complex* taper steers, and then they part
    company — its matched wave arrives at the steered angle, and this
    function still reports the gain at broadside. With a phase ramp of 8
    radians across 16 elements that is -0.33 dB here against 10.0 dB for
    the wave the taper is actually matched to, found by
    :meth:`BeamformedField.array_gain`. Both are right; they answer
    different questions, and which one a budget wants depends on where the
    signal is coming from.

    The broadside value is the one that keeps a superdirective design
    honest: Butler & Sherman's alternating shading gives a genuinely
    NEGATIVE broadside gain, which a magnitudes-only form would erase.

    This is Abraham's shaded-line-array directivity index (§8.4.4) at the
    DESIGN frequency: ``DI ~ 10log10[(f_c/f_d)(sum w)^2 / sum w^2]`` with
    ``f_c = f_d``. Away from the design frequency that leading factor is
    real — see :meth:`BeamformedField.array_gain`, which measures it.

    It is the **white-noise gain** — the gain against spatially
    uncorrelated noise. That equals the directivity index against isotropic
    noise only at half-wavelength spacing; against any other noise field the
    sonar equation's AG needs that field's coherence (isotropic noise has a
    ``sinc(k d)`` cross-spectral matrix), which this function does not model.

    It is **not** ``-10log10(sum |w|^4)``, which is the inverse of a
    normalised effective element count: the two agree for a boxcar and
    differ by about 1.1 dB for a Hann taper, which is small enough to read
    as plausible and wrong enough to matter.

    Scale-invariant, so an unnormalised taper may be passed directly, and
    defined for complex weights too — ``|sum w|`` is then a coherent sum, so
    a phase ramp across the elements legitimately lowers the gain. Weights
    that sum to zero null the steered direction, which Butler & Sherman's
    alternating superdirective shading does on purpose; the answer is
    ``-inf`` dB rather than an error.

    Parameters
    ----------
    weights : array_like
        Element weights, real or complex, any scale.
    """
    w = np.asarray(weights)
    if not np.issubdtype(w.dtype, np.number):
        raise ConfigurationError(
            f"plane_wave_array_gain: weights must be numeric; got dtype "
            f"{w.dtype}."
        )
    w = w.astype(complex if np.iscomplexobj(w) else float).ravel()
    if w.size == 0:
        raise ConfigurationError(
            "plane_wave_array_gain: weights is empty; expected one shading "
            "per element."
        )
    denom = float(np.sum(np.abs(w) ** 2))
    if denom <= 0.0:
        raise ConfigurationError(
            "plane_wave_array_gain: weights carry no power, so the gain is "
            "undefined; got all zeros."
        )
    # A weight vector summing to zero nulls the steered direction outright
    # — Butler & Sherman's alternating superdirective shading does exactly
    # that — so -inf is the answer, not an error and not a numpy warning.
    with np.errstate(divide='ignore'):
        return float(10.0 * np.log10(np.abs(np.sum(w)) ** 2 / denom))


def realised_array_gain(response, element_power):
    """Realised array gain (dB) at each point: best beam over mean element.

    ``response`` is a complex beam output ``(n_angles, *grid)`` and
    ``element_power`` the mean element intensity ``(*grid,)`` it is
    measured against: what :func:`beamform_field` returns as
    ``BeamformedField.response`` and ``.element_power``, whose
    :meth:`~BeamformedField.array_gain` is this function. The pair to
    :func:`matched_replica_gain`, the same ratio for the matched replica.

    This is Ainslie's Equation (6.70) prescription — the signal-to-noise
    ratio "calculated not just once, but twice, with and without the
    effects of the beamformer" — evaluated on a modelled field, and it
    is what a scalar AG misses when the signal is not one plane wave.

    The reference is the MEAN element power, not any single element's: a
    lone hydrophone can sit in an interference null, which reads as
    enormous "gain" from an array whose ceiling is ``10log10(N)``.

    **What this ratio is, exactly.** It is a ratio of SIGNAL powers.
    Array gain is a ratio of signal-to-NOISE ratios — Abraham gives it
    for a general noise covariance ``Q`` and weight vector ``w`` as
    ``G_a = v|w^H d|^2 / (w^H Q w)`` (*Underwater Acoustic Signal
    Processing*, 8.4.4) — so the two agree only when the beamformer
    passes the noise unchanged:

        AG = signal gain - 10log10(w^H R_n w)

    The weights are unit-norm, so the noise term vanishes when the noise
    is spatially uncorrelated across the elements — which for isotropic
    3-D noise, coherence ``sinc(k*d)``, holds at every integer multiple
    of ``lambda/2`` and at no spacing between them. Only the first is
    useful: the rest are grating-lobed. At the design frequency of a
    half-wavelength array this method IS the array gain. Away from it
    the noise term is real and is NOT included here. For a 24-element
    lambda/2-at-200-Hz array with a Hann taper (the case example 42
    runs), the correction is

        150 Hz  +1.25 dB      225 Hz  -0.51 dB
        175 Hz  +0.58 dB      250 Hz  -0.97 dB
        200 Hz   0.00 dB      300 Hz  -1.76 dB

    so a broadband call returns per-bin signal gains that are array
    gains only in the bin where the spacing is half a wavelength. A
    positive correction means this method OVERSTATES the array gain.

    Those entries are the exact quadratic form ``w^H R_n w`` for
    ``R_n = sinc(k*d_ij)``, and they land on the ``f_c/f_d`` factor in
    Abraham's shaded-line-array directivity index (*Underwater Acoustic
    Signal Processing*, §8.4.4),
    ``DI ~ 10log10[(f_c/f_d)(sum w)^2 / sum w^2]``, which "illustrates a
    10-dB-per-decade reduction when operating the array at frequencies
    below the design". Abraham writes that with ``~``, and the size of the
    approximation is exactly statable. Writing the quadratic form as an
    integral of the array factor over ``s = sin(theta)``,

        w^H R_n w = (1/2u) * integral_{-u}^{u} |W(pi*s)|^2 ds,
        u = f_c / f_d

    and using ``integral_{-1}^{1} |W|^2 ds = 2||w||^2``, the departure
    from Abraham's factor IS the array-factor energy lying outside
    ``|sin(theta)| <= f_c/f_d`` — an identity, verified here to 1e-14.

    So the condition is about where a window puts its energy, not about
    which window it is: one tapering to zero at the edges leaves almost
    nothing outside (~1e-6 dB), while an unshaded array leaves 1.3 % of
    it out at half the design frequency, worth 0.058 dB. Predict your
    own case from that rather than from this table, which is one
    taper's arithmetic. Above the design frequency ``u > 1``, the
    containment window exceeds a period, and the agreement genuinely
    breaks — which is also where the array is spatially aliased and
    Abraham's approximation is not intended at all.
    Real ocean noise is not isotropic either (Butler & Sherman 8.3.1:
    "sea noise is probably never isotropic"), which moves it again.

    Parameters
    ----------
    response : ndarray
        Complex beam output ``(n_angles, *grid)``.
    element_power : ndarray
        Mean element intensity ``(*grid,)``.
    """
    r = np.asarray(response)
    if r.ndim < 1 or r.shape[0] < 1:
        raise ConfigurationError(
            "realised_array_gain: the first axis of response is the "
            f"look-angle axis and must be non-empty; got shape {r.shape}.")
    best = (np.abs(r) ** 2).max(axis=0)
    element_power = np.asarray(element_power)
    if element_power.shape != best.shape:
        raise ConfigurationError(
            f"realised_array_gain: element_power must have the grid shape "
            f"{best.shape} of response after its angle axis; got "
            f"{element_power.shape}.")
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(best / element_power)


def matched_replica_gain(pressure):
    """Array gain (dB) of the replica matched to the field itself.

    The ceiling a conventional scan is measured against. Correlating the
    field with ``p / ||p||`` gives ``||p||^2`` against a mean element power
    of ``||p||^2 / N``, so the gain is ``10log10(N)`` exactly — whatever
    shape the field has, with no plane wave anywhere in it. That is the
    point: the shortfall a plane-wave scan shows in a waveguide belongs to
    the *replica*, not to the channel, and the right replica is the
    channel's own Green's function (matched-field processing — see
    :mod:`uacpy.sonar.matched_field`).

    Computed from ``pressure`` rather than returned as a constant, so a
    point with no signal comes back NaN instead of a confident number.

    Parameters
    ----------
    pressure : array_like
        Complex pressure, elements on the first axis.
    """
    p = np.asarray(pressure)
    if p.ndim < 1 or p.shape[0] < 1:
        raise ConfigurationError(
            "matched_replica_gain: the first axis of pressure is the element "
            f"axis and must be non-empty; got shape {p.shape}."
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(np.linalg.norm(p, axis=0) ** 2
                               / np.mean(np.abs(p) ** 2, axis=0))


def _decorrelation_spacing(positions, weights, frequency, sound_speed,
                           unshaded):
    """Spacing in ``sin(theta)`` at which two beams' NOISE outputs decorrelate.

    Two beams a distance ``delta`` apart in ``sin(theta)`` have outputs
    whose correlation in spatially white noise is

        w(theta)^H w(theta+delta) = sum_n |w_n|^2 exp(-j k z_n delta)

    — the array factor of the POWER weights, not of the weights. Two
    consequences fall out of that form: a phase ramp on the taper cancels
    exactly (steering a beam moves it without widening it), and the
    relevant width is that of ``|w|^2``, which is broader than the beam
    pattern's. For a Hann taper the pattern's first null sits at two DFT
    bins while ``hann^2`` reaches its first null at three, so the looks a
    scan really has are fewer than the *resolution* argument suggests.

    This is deliberately NOT the resolution criterion — "half the
    first-null beamwidth (FNBW/2)" (Balanis, *Antenna Theory*, §2.5) — which
    answers a different question: whether two SOURCES can be told apart.
    A false-alarm count is about when two beams' NOISE stops being shared,
    and those coincide only for an unshaded array, where both reduce to
    ``lambda/(N*d)``.
    """
    z = np.asarray(positions, dtype=float).ravel()
    w = np.abs(np.asarray(weights)) ** 2
    k = 2.0 * np.pi * float(frequency) / float(sound_speed)
    # Search out to 8 unshaded cells: Blackman needs ~3, and anything
    # broader than 8 is a weighting with essentially no main lobe.
    grid = np.linspace(unshaded / 512.0, 8.0 * unshaded, 8193)
    af = np.abs(np.exp(-1j * k * np.outer(grid, z)) @ w)
    rising = np.flatnonzero(np.diff(np.sign(np.diff(af))) > 0)
    if rising.size == 0:
        warnings.warn(
            "independent_beams: these weights give a beam with no null within "
            "8 unshaded cells, so the resolution cell cannot be measured; "
            "falling back to the unshaded spacing, which OVER-counts the looks "
            "and so sets a stricter threshold than needed.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return unshaded
    return float(grid[rising[0] + 1])


def independent_beams(positions, angles_deg, frequency, *,
                      sound_speed: float = DEFAULT_SOUND_SPEED,
                      weights=None) -> float:
    """How many INDEPENDENT looks a scan over ``angles_deg`` really holds.

    Beams spaced ``lambda / (N*d)`` apart in ``sin(theta)`` are mutually
    orthogonal for a uniform line array — the DFT spacing — so a sector
    spanning ``span`` in ``sin(theta)`` holds ``span * N*d / lambda``
    resolution cells however finely it is sampled. Scanning 361 angles does
    not buy 361 looks. Over the whole visible region a half-wavelength array
    of N sensors gives exactly N, which is Stergiopoulos's count: "with any
    array of (2N + 1) sensors, we may produce a beamforming network with
    (2N + 1) orthogonal beam ports" (*Advanced Signal Processing Handbook*,
    ch. 2, adaptive beamformer, the orthogonal-beam set).

    Pass ``weights`` and the count becomes taper-aware. Shading widens the
    cell, so a shaded scan holds FEWER independent looks than the DFT count
    — measured here, a Hann taper costs a factor 3.2 at 16 elements (3.0 in
    the limit) and Blackman 5.3. Omitting ``weights`` on a shaded array
    over-counts the looks, which sets a stricter threshold than necessary:
    safe, but it spends detection performance.

    Feed the result to :func:`uacpy.sonar.per_look_false_alarm`: a detector
    that keeps the largest of these looks false-alarms at the scan's rate,
    not at one beam's.

    ``N*d`` is the element span plus one mean spacing, which is exactly
    ``N*d`` for a uniform array and degrades sensibly for a ragged one. Note
    this is NOT the aperture ``(N-1)*d``: beams at the aperture spacing are
    still correlated: |corr| = 1/N at that spacing, 0.062 for 16
    elements and 0.042 for 24, against 1e-16 here. Being the wider spacing
    it also yields FEWER cells — for a +/-45 deg scan, 10.61 against 11.31
    at N=16 and 16.26 against 16.97 at N=24 — so a threshold set from it is
    set for fewer looks than the detector really takes, and is optimistic.

    Parameters
    ----------
    positions : array_like
        Element coordinates along the array axis (m).
    angles_deg : array_like
        Look angles from broadside (deg), positive downward.
    frequency : float
        Frequency (Hz).
    sound_speed : float, optional
        Sound speed (m/s). Default
        :data:`~uacpy.core.constants.DEFAULT_SOUND_SPEED`.
    weights : array_like, optional
        The array shading; given, the count is taper-aware.
    """
    frequency = require_positive_finite_scalar(
        frequency, "independent_beams", "frequency", " Hz")
    sound_speed = require_positive_finite_scalar(
        sound_speed, "independent_beams", "sound_speed", " m/s")
    pos = np.asarray(positions, dtype=float).ravel()
    if pos.size < 2:
        raise ConfigurationError(
            f"independent_beams: needs at least 2 elements to have a beam "
            f"width at all; got {pos.size}."
        )
    if weights is not None:
        w_arr = np.asarray(weights)
        if not np.issubdtype(w_arr.dtype, np.number):
            raise ConfigurationError(
                f"independent_beams: weights must be numeric, one per "
                f"element; got dtype {w_arr.dtype}."
            )
        if w_arr.shape != (pos.size,):
            raise ConfigurationError(
                f"independent_beams: weights must be one per element, shape "
                f"({pos.size},); got {w_arr.shape}."
            )
    span_m = float(np.ptp(pos))
    if span_m <= 0.0:
        raise ConfigurationError(
            "independent_beams: every element is at the same position, so "
            "the array has no aperture and forms one beam."
        )
    effective_m = span_m * pos.size / (pos.size - 1)      # == N*d if uniform
    span_sin = float(np.ptp(np.sin(np.deg2rad(
        np.asarray(angles_deg, dtype=float)))))
    wavelength = sound_speed / frequency
    unshaded = wavelength / effective_m
    if weights is None:
        return span_sin / unshaded
    return span_sin / _decorrelation_spacing(pos, weights, frequency,
                                             sound_speed,
                                             unshaded)
