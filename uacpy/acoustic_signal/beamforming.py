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
    """Complex single-frequency snapshots, and the DFT bin they were read at.

    What :func:`snapshots` returns; ``frequency, data = snaps`` unpacks it.
    Build replicas at ``frequency``, the bin, not the frequency asked for.

    Parameters
    ----------
    frequency : float
        The DFT bin read, Hz.
    data : numpy.ndarray
        The snapshots, ``(n_elements, n_snapshots)``, complex, the shape
        :func:`uacpy.sonar.csdm` takes.

    See Also
    --------
    snapshots : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import snapshots
    >>> s = snapshots(np.ones((64, 2)), 64.0, 0.0, nperseg=16)
    >>> s.covariance().shape
    (2, 2)
    """

    __slots__ = ()

    def covariance(self, *, diagonal_loading: float = 0.0):
        """Return the covariance ``K = (d d^H)/L`` of these snapshots.

        What :func:`uacpy.sonar.csdm` returns for ``data``, through the same
        kernel.

        Parameters
        ----------
        diagonal_loading : float, optional
            Added to the diagonal as a fraction of ``tr(K)/N``, non-negative.
            Default is 0.0.

        Returns
        -------
        numpy.ndarray
            The ``(n_elements, n_elements)`` covariance.

        Raises
        ------
        ConfigurationError
            Without a code: a negative ``diagonal_loading``.
        """
        return snapshot_covariance(self.data, "Snapshots.covariance",
                                   diagonal_loading=diagonal_loading)

    def _field_units(self):
        # The snapshots are unscaled DFT bins of the segments.
        return {"frequency": "Hz", "data": None}


def snapshots(data, sample_rate, frequency, *, nperseg, noverlap=None,
              window="boxcar", axis=0):
    """Return the single-frequency snapshots of an array time record.

    Segments, windows and transforms the record and reads one DFT bin, the
    nearest to ``frequency``: what the covariance estimators take.

    Parameters
    ----------
    data : numpy.ndarray
        The record ``(n_samples, n_elements)``, real or complex;
        ``(n_elements, n_samples)`` with ``axis=1``.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    frequency : float
        Frequency, Hz, from 0 to Nyquist; answered at the nearest bin.
    nperseg : int
        Samples per segment: sets both the bin spacing and the snapshot
        count.
    noverlap : int, optional
        Overlap between segments, from 0 to ``nperseg - 1``. Default is None:
        the window's own (half a segment for boxcar or Hann, 78 % flat-top).
    window : str or tuple, optional
        A ``scipy.signal.get_window`` spec; None also selects
        ``'boxcar'``. Default is ``'boxcar'``.
    axis : int, optional
        The time axis of ``data``. Default is 0.

    Returns
    -------
    Snapshots
        The bin frequency and the ``(n_elements, n_snapshots)`` complex
        snapshots.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``sample_rate``).
        Without a code: ``data`` not 2-D, ``nperseg`` or ``noverlap`` out of
        range, a frequency past Nyquist, no whole segment.

    See Also
    --------
    Snapshots.covariance : The covariance estimate.
    uacpy.sonar.csdm : The same estimate from any snapshots.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import snapshots
    >>> t = np.arange(2048) / 2000.0
    >>> data = np.cos(2 * np.pi * 200.0 * t)[:, None] * np.ones(4)
    >>> f, d = snapshots(data, 2000.0, 200.0, nperseg=1024)
    >>> round(f, 2), d.shape
    (199.22, (4, 3))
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
    """Return the conventional (Bartlett) power ``w^H R w`` of every weight row.

    One processor for every weight bank: a power against look angle for
    steering vectors, against candidate position for a replica bank. A row of
    zeros scores zero.

    Parameters
    ----------
    covariance : numpy.ndarray
        Element covariance ``(N, N)``, or an ``(F, N, N)`` stack, one per
        frequency.
    weights : numpy.ndarray
        Weight rows ``(..., N)``, one per candidate (steering vectors or a
        replica bank), each scaled to unit norm; ``(F, ..., N)`` against a
        stack.
    normalize : {None, 'trace'}, optional
        ``'trace'`` divides by each matrix's trace: 1 where a row matches a
        rank-one covariance, within ``[0, 1]`` elsewhere, zero for a zero
        trace. Default is None: the units of ``covariance``.

    Returns
    -------
    numpy.ndarray
        The power, shape ``weights.shape[:-1]``.

    Raises
    ------
    ConfigurationError
        Without a code: a covariance that is not ``(N, N)`` or ``(F, N, N)``, weights
        that are not ``(..., N)`` rows or not ``(F, ..., N)`` against a stack, an unknown ``normalize``.

    See Also
    --------
    mvdr : The adaptive processor on the same layout.
    uacpy.sonar.mfp_bartlett : The same over a Replicas set, as a Field.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import bartlett, steering_vectors
    >>> z = 0.5 * np.arange(8)
    >>> e = steering_vectors(z, [-30.0, 0.0, 30.0], 1500.0)
    >>> R = np.outer(e[2], e[2].conj())
    >>> p = bartlett(R, e, normalize='trace')
    >>> int(np.argmax(p)), round(float(p.max()), 3)
    (2, 1.0)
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
    """Return the MVDR (Capon) power ``1 / (w^H (R + δI)^-1 w)`` of every weight row.

    ``δ`` is ``diagonal_loading · tr(R)/N``. Laid out as :func:`bartlett`.
    Not the white-noise-constrained processor of Cox, Zeskind and Owen.

    Parameters
    ----------
    covariance : numpy.ndarray
        Element covariance ``(N, N)``, or an ``(F, N, N)`` stack, one per
        frequency.
    weights : numpy.ndarray
        Weight rows ``(..., N)``, one per candidate (steering vectors or a
        replica bank), each scaled to unit norm; ``(F, ..., N)`` against a
        stack.
    diagonal_loading : float, optional
        Loading as a fraction of ``tr(R)/N``: small gives sharp peaks
        sensitive to mismatch, large tends to Bartlett. Default is 0.01.
    normalize : {None, 'max'}, optional
        ``'max'`` divides by the largest finite value. Default is None:
        unscaled.

    Returns
    -------
    numpy.ndarray
        The power, shape ``weights.shape[:-1]``; NaN for a zero row, a
        non-positive quadratic form, or a covariance with no power.

    Raises
    ------
    ConfigurationError
        Without a code: a covariance that is not ``(N, N)`` or ``(F, N, N)``, weights
        that are not ``(..., N)`` rows or not ``(F, ..., N)`` against a stack, an unknown ``normalize``.

    Warns
    -----
    ValidityWarning
        A covariance (or a matrix of a stack) carrying no power: NaN.

    See Also
    --------
    bartlett : The conventional processor.
    uacpy.sonar.mfp_mvdr : The same over a Replicas set, as a Field.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import mvdr, steering_vectors
    >>> z = 0.5 * np.arange(8)
    >>> e = steering_vectors(z, [-30.0, 0.0, 30.0], 1500.0)
    >>> R = np.outer(e[2], e[2].conj())
    >>> mvdr(R, e, normalize='max').round(4).tolist()
    [0.0012, 0.0012, 1.0]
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
    """Return the MUSIC pseudospectrum of every weight row.

    ``1 / (w^H E_n E_n^H w)``, ``E_n`` the noise subspace: the eigenvectors
    past the ``n_sources`` largest. Laid out as :func:`bartlett`.

    Parameters
    ----------
    covariance : numpy.ndarray
        Element covariance ``(N, N)``, or an ``(F, N, N)`` stack, one per
        frequency.
    weights : numpy.ndarray
        Weight rows ``(..., N)``, one per candidate (steering vectors or a
        replica bank), each scaled to unit norm; ``(F, ..., N)`` against a
        stack.
    n_sources : int
        Signal-subspace dimension, 1 to ``N - 1``.
    normalize : {None, 'max'}, optional
        ``'max'`` divides by the largest finite value. Default is None:
        unscaled.

    Returns
    -------
    numpy.ndarray
        The pseudospectrum, shape ``weights.shape[:-1]``; ``+inf`` for a row
        orthogonal to the noise subspace, NaN for a zero row or a covariance
        with no power.

    Raises
    ------
    ConfigurationError
        Without a code: a covariance that is not ``(N, N)`` or ``(F, N, N)``, weights
        that are not ``(..., N)`` rows or not ``(F, ..., N)`` against a stack, an unknown ``normalize``,
        ``n_sources`` outside 1 to ``N - 1``.

    Warns
    -----
    ValidityWarning
        A covariance (or a matrix of a stack) carrying no power: NaN.

    See Also
    --------
    mvdr : An adaptive processor without a subspace count.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import music_spectrum, steering_vectors
    >>> z = 0.5 * np.arange(8)
    >>> e = steering_vectors(z, [-30.0, 0.0, 30.0], 1500.0)
    >>> R = np.outer(e[2], e[2].conj())
    >>> R = R + 0.01 * np.eye(8)
    >>> p = music_spectrum(R, e, 1, normalize='max')
    >>> int(np.argmax(p))
    2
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
    """Return an array-shading taper normalised so that ``mean(w**2) = 1``.

    So ``boxcar`` is all ones, a steering row times the taper keeps its unit
    norm, and the trace of the shaded covariance is unchanged.

    Parameters
    ----------
    n_elements : int
        Elements in the array.
    window : str or tuple, optional
        A ``scipy.signal.get_window`` spec (``'hamming'``,
        ``('chebwin', 30)``); None also selects ``'hann'``. Default is
        ``'hann'``.

    Returns
    -------
    numpy.ndarray
        The ``n_elements`` real amplitude weights.

    See Also
    --------
    plane_wave_array_gain : The gain the taper keeps.
    beamform_field : Takes it as ``weights``.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import shading_taper
    >>> w = shading_taper(16)
    >>> round(float(np.mean(w ** 2)), 6)
    1.0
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
    """The complex beam output over a field grid, with the element power it is read against.

    What :func:`beamform_field` returns. The attributes survive pickling,
    copying and saving and take no part in equality.

    Parameters
    ----------
    response : numpy.ndarray
        Complex beam output ``(n_angles, *grid)``; frequency last for a band.
    angles_deg : numpy.ndarray
        Look angles, degrees from broadside.
    element_power : numpy.ndarray
        Mean intensity across the elements ``(*grid,)``, the single-sensor
        reference of the array gain.
    frequencies : numpy.ndarray or None
        The band, each bin steered at its own frequency, Hz; None for one
        frequency.
    grid_coords : dict, optional
        One 1-D coordinate array per grid axis. Default is None.
    source_level_dB : float, optional
        Source level of the Field beamformed, dB re 1 µPa² m². Default is
        None: none carried.
    kind : str, optional
        What was beamformed, ``'pressure'`` or ``'received_spectrum'``; the
        beam of a received spectrum is not a transfer function
        (``field.not_a_transfer_function`` in :meth:`snr_dB` and
        :meth:`to_time_trace`). Default is ``'pressure'``.
    sample_rate : float, optional
        A received spectrum's record sample rate, Hz. Default is None.

    See Also
    --------
    beamform_field : Builds it.
    uacpy.plot.plot_beam_power : Draws it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import beamform_field
    >>> b = beamform_field(np.ones((4, 3)), [0.0, 30.0], positions=[0, 1, 2, 3],
    ...                    frequency=750.0)
    >>> b.response.shape, b.best_angle_deg.tolist()
    ((2, 3), [0.0, 0.0, 0.0])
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
        """Beam power ``|response|**2``, what an energy detector sees.
        """
        return np.abs(self.response) ** 2

    @property
    def best(self):
        """Power of the winning beam at each point, a scanning detector's output.
        """
        return self.power.max(axis=0)

    @property
    def best_angle_deg(self):
        """Look angle (degrees) that won at each point; NaN at a blank cell.

        Notes
        -----
        On a field of several modes it can hop between ±θ: each mode is an
        up- and a down-going pair, and their interference picks the winner.
        """
        power = self.power
        angle = np.asarray(self.angles_deg, dtype=float)[
            np.argmax(power, axis=0)]
        # A point with no beam (NaN power) has no winning angle.
        return np.where(np.isnan(power).any(axis=0), np.nan, angle)

    def snr_dB(self, noise_level_dB, source_level_dB=None):
        """Return the SNR (dB) per look angle and grid point.

        ``20·log10|response| + source_level_dB - noise_level_dB``, the response
        read as a transfer function from a 0 dB source.

        Parameters
        ----------
        noise_level_dB : float
            Per-element wideband noise level, dB re 1 µPa², integrated over the
            signal band; not corrected for the element count.
        source_level_dB : float, optional
            Source level, dB re 1 µPa² m². Default is None: the one this result
            carries.

        Returns
        -------
        numpy.ndarray
            The SNR, dB, the shape of ``response``; ``-inf`` where the beam is
            zero.

        Raises
        ------
        ConfigurationError
            ``field.not_a_transfer_function`` (the beam of a received spectrum),
            ``field.no_source_level`` (no level given or carried). Without a
            code: a level that is not a finite scalar.

        Warns
        -----
        ValidityWarning
            Every beam output zero (an all-zero pressure).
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
        # The level Acoustics-Toolbox Matlab/beamform.m:20 computes.
        with np.errstate(divide='ignore'):
            return (20.0 * np.log10(mag) + float(source_level_dB)
                    - float(noise_level_dB))

    def array_gain(self):
        """Return the realised array gain (dB) at each point.

        :func:`realised_array_gain` of ``response`` over ``element_power``.

        Returns
        -------
        numpy.ndarray
            The gain, dB, the grid's shape.
        """
        return realised_array_gain(self.response, self.element_power)

    _plotter = "plot_beam_power"

    def plot(self, ax=None, **kwargs):
        """Draw the beam power against look angle.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. Default is None: a new figure.
        **kwargs
            Passed to :func:`uacpy.plot.plot_beam_power`.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            Its axes.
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
        """Build the result from the ``xarray.Dataset`` its ``to_xarray`` writes.

        Its grid coordinates come back in ``grid_coords``.

        Parameters
        ----------
        obj : xarray.Dataset
            A Dataset as ``to_xarray`` writes it.

        Returns
        -------
        BeamformedField
            The result.
        """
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
        """Return what one beam receives, as a time series.

        The look angle nearest ``angle_deg``, its band handed to
        :meth:`uacpy.Field.to_time_trace` as one cell at ``range``: the impulse
        response, or with ``source_waveform`` the reception.

        Parameters
        ----------
        angle_deg : float
            Look angle, degrees; the nearest scanned one is used.
        range : float
            Source-to-array separation, m, where the time window starts.
        sample_rate : float
            Sample rate of the trace, Hz.
        source_waveform : array_like, optional
            Source waveform sampled at ``sample_rate``. Default is None: the
            impulse response.
        window : str, optional
            Spectral window; None also selects ``'boxcar'``, the response itself.
            Default is ``'boxcar'``.
        t_start : float, optional
            Start of the time window, s. Default is None: from ``range`` and a
            nominal sound speed.

        Returns
        -------
        Field
            The trace over ``time``, its ``range`` pinned.

        Raises
        ------
        ConfigurationError
            ``field.not_a_transfer_function`` (the beam of a received spectrum).
            Without a code: a single-frequency beamformer, a response of more
            than one grid point, a record shorter than the waveform.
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
    """Return the conventional beam output at every point of a field.

    A complex pressure Field is read as a vertical array stating its own
    positions, grid and frequency; each bin of a band is steered at its own
    frequency.

    Parameters
    ----------
    pressure : numpy.ndarray or Field
        Complex pressure ``(n_elements, *grid)``, frequency last for a band;
        or a pressure or ``'received_spectrum'`` Field.
    angles_deg : array_like
        Look angles from broadside, degrees.
    positions : array_like, optional
        Element positions, m, one per element. Default is None: a Field's
        ``depth`` axis; required with an array.
    frequency : float or array_like, optional
        One frequency, or a band along the last axis, Hz. Default is None: a
        Field's frequency; required with an array.
    sound_speed : float, optional
        Reference sound speed of the steering vectors, m/s. Default is 1500.0.
    weights : array_like, optional
        One real or complex shading per element, renormalised to unit row
        norm. Default is None: unshaded.
    grid_coords : dict, optional
        One 1-D coordinate array per grid axis, in axis order. Default is
        None: a Field's grid coordinates, none for an array.

    Returns
    -------
    BeamformedField
        The complex response ``(n_angles, *grid)`` and its reference.

    Raises
    ------
    ConfigurationError
        ``positions.missing``, ``frequency.missing`` (an array without them,
        a Field stating no frequency); ``positions.restates_field``,
        ``grid_coords.restates_field``, ``frequency.restates_field`` (beside
        a Field); ``axis.ambiguous`` (a Field with several sources beside its
        depth axis); ``value.not_positive``, ``value.not_finite``
        (``frequency``, ``sound_speed``). Without a code: axes that do not
        fit ``positions`` or the band, no finite grid point, a Field of
        another kind or without a depth axis, ill-fitting ``grid_coords``,
        weights not numeric, not one per element (a per-angle bank) or
        without power.

    Warns
    -----
    ValidityWarning
        Grid points holding a non-finite element sample (a blank cell).

    See Also
    --------
    BeamformedField : The result.
    steering_vectors : The replicas it scans.
    uacpy.sonar.mfp_bartlett : Matched-field processing of a covariance.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import beamform_field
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
    """Return the array gain (dB) a weight vector realises on a broadside plane wave.

    ``|Σw|² / ‖w‖²``, the white-noise gain: ``10·log10(N)`` unshaded, less
    for a taper, ``-inf`` for weights summing to zero.

    Parameters
    ----------
    weights : array_like
        Element weights, real or complex, any scale.

    Returns
    -------
    float
        The gain, dB.

    Raises
    ------
    ConfigurationError
        Without a code: non-numeric, empty or all-zero weights.

    See Also
    --------
    BeamformedField.array_gain : The gain on the wave the weights match.
    shading_taper : The tapers it scores.

    Examples
    --------
    >>> from uacpy.acoustic_signal import plane_wave_array_gain, shading_taper
    >>> round(plane_wave_array_gain([1.0] * 16), 2)
    12.04
    >>> round(plane_wave_array_gain(shading_taper(8)), 2)
    6.69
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
    """Return the realised array gain (dB) at each point: best beam over mean element.

    The mean, not one element: a lone hydrophone can sit in an interference
    null. A ratio of signal powers, the array gain only where the noise is
    uncorrelated across the elements.

    Parameters
    ----------
    response : numpy.ndarray
        Complex beam output ``(n_angles, *grid)``.
    element_power : numpy.ndarray
        Mean element intensity ``(*grid,)``.

    Returns
    -------
    numpy.ndarray
        The gain, dB, shape ``(*grid,)``.

    Raises
    ------
    ConfigurationError
        Without a code: an empty angle axis, an ``element_power`` not of the
        grid's shape.

    See Also
    --------
    matched_replica_gain : The ceiling.
    BeamformedField.array_gain : This on a result.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import realised_array_gain
    >>> response = np.array([[4.0], [1.0]])
    >>> realised_array_gain(response, np.array([1.0])).round(2).tolist()
    [12.04]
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
    """Return the array gain (dB) of the replica matched to the field itself.

    ``10·log10(N)`` whatever the field's shape: the ceiling a conventional
    scan is measured against. A point with no signal is NaN.

    Parameters
    ----------
    pressure : array_like
        Complex pressure, elements on the first axis.

    Returns
    -------
    numpy.ndarray
        The gain, dB, the shape of ``pressure`` after its first axis.

    Raises
    ------
    ConfigurationError
        Without a code: an empty element axis.

    See Also
    --------
    realised_array_gain : The gain a plane-wave scan reaches.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import matched_replica_gain
    >>> p = np.array([1.0, -2.0, 0.5j, 3.0])[:, None]
    >>> matched_replica_gain(p).round(2).tolist()
    [6.02]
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
    """Return how many independent looks a scan over ``angles_deg`` holds.

    Beams ``λ/(N·d)`` apart in ``sin θ`` are orthogonal, so the count is the
    span in ``sin θ`` over that, however finely the scan samples it; a taper
    widens the cell.

    Parameters
    ----------
    positions : array_like
        Element coordinates along the array axis, m, 1-D.
    angles_deg : array_like
        Look angles from broadside, degrees, positive down.
    frequency : float
        Frequency, Hz, positive and finite.
    sound_speed : float, optional
        Sound speed, m/s. Default is 1500.0.
    weights : array_like, optional
        The array shading, one per element. Default is None: unshaded.

    Returns
    -------
    float
        The number of resolution cells in the scan.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``frequency``,
        ``sound_speed``). Without a code: fewer than 2 elements, all at one
        position, weights not numeric or not one per element.

    Warns
    -----
    FallbackWarning
        Weights whose beam has no null within 8 unshaded cells: the unshaded
        cell is used.

    See Also
    --------
    uacpy.sonar.per_look_false_alarm : The per-look rate the count sets.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import independent_beams
    >>> round(independent_beams(0.5 * np.arange(16), np.linspace(-90, 90, 361),
    ...                         1500.0), 2)
    16.0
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
