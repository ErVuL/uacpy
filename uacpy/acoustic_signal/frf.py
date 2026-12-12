"""Frequency-response estimation. Four functions estimate a transfer
function from one input/output record pair, or from a 2-D block of them
averaged (``measurements_axis=``), and return an :class:`FRFResult`:
:func:`frf_welch` (H1/H2 from Welch spectra, with the coherence), :func:`etfe`
(the empirical transfer function estimate), :func:`periodic_etfe` (the ETFE
of the period-averaged records) and :func:`lsfir` (a least-squares FIR fit,
with order selection). :class:`FRF` is the configuration of one of them, run
on a record pair or a block of measurements.
"""

from __future__ import annotations

import warnings
from collections import namedtuple

import numpy as np
import scipy.signal as _sig
from scipy.linalg import get_lapack_funcs, toeplitz
from uacpy.acoustic_signal._results import PlottedResult
from uacpy.acoustic_signal._windows import (
    _welch_noverlap, _welch_nperseg,
)
from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning, ValidityWarning,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._repr import SettingsRepr
from uacpy.core._validate import (
    normalize_axis, require_positive_finite_scalar, require_whole_count)


# ──────────────────────────────────────────────────────────────────────
# Frequency-response estimation
#
# Functions of one record pair; FRF holds the configuration that runs them.
# ──────────────────────────────────────────────────────────────────────

def _info_matrices(u, y, N, order):
    """Normal equations ``(Minfo, Vinfo)`` of the least-squares FIR fit.

    Assembled from *circular* correlations with the wrap-around terms then
    subtracted, which avoids forming the ``(N - order + 1, order)`` design
    matrix:

    * ``phiuu[i]`` and ``phiuy[i]`` are the circular correlations of ``u`` with
      itself and with ``y`` at lag ``i`` (each shift of ``u_temp`` rotates the
      record by one sample), so ``toeplitz(phiuu)`` is the circular
      autocorrelation matrix.
    * ``W``'s ``order - 1`` rows hold exactly the wrapped segments of ``u``
      that a circular correlation counts and a linear one does not.

    The results are therefore ``X.T @ X`` and ``X.T @ y[order - 1:]`` for the
    covariance-method design matrix ``X[n, k] = u[order - 1 + n - k]``: the fit
    uses only the samples over which the whole filter overlaps the data, and
    assumes no prehistory before ``u[0]``.
    """
    u_temp = u[:N].copy()
    phiuu = np.zeros(order)
    phiuy = np.zeros(order)
    for i in range(order):
        phiuu[i] = np.dot(u[:N], u_temp)
        phiuy[i] = np.dot(y[:N], u_temp)
        u_temp = np.concatenate(([u_temp[-1]], u_temp[:-1]))  # rotate right

    A = toeplitz(phiuu)
    u_flipped = np.flip(u[:N]).copy()
    W = np.zeros((order - 1, order))
    for i in range(order - 1):
        u_flipped = np.concatenate(([u_flipped[-1]], u_flipped[:-1]))
        W[i, :] = u_flipped[:order]

    return A - np.dot(W.T, W), phiuy - np.dot(W.T, y[: order - 1])


#: Reciprocal condition number at which the LU solve of the normal equations
#: stops carrying a correct digit: ``cond(Minfo) * eps >= 1``. The bound is on
#: a *reciprocal condition number*, which is dimensionless and invariant to the
#: amplitude scale of the data — ``rcond(c*Minfo) == rcond(Minfo)`` exactly,
#: because both norms in it scale by the same ``c`` — so the branch below
#: cannot make the fit depend on whether a record is read in Pa or in µPa.
_INFO_RCOND_FLOOR = np.finfo(float).eps


def _solve_info_matrices(Minfo, Vinfo, order):
    """``(g, rcond)`` from the normal equations, minimum-norm when singular.

    ``Minfo`` is ``X.T @ X`` for the design matrix ``X``, so its condition
    number is ``cond(X)**2`` and a band-limited excitation squares its way past
    what float64 can represent: an ordinary 100 Hz - 20 kHz sweep at
    fs = 48 kHz reaches ``cond(X) = 4.2e11`` and ``cond(Minfo) = 6.4e18`` at
    order 512, ``FRF``'s default ``order``, where the LU solve returns an
    impulse response 34x over-scale and a frequency response 5.2 dB wrong
    across the excited band (measured).

    ``rcond`` is LAPACK's 1-norm reciprocal condition estimate, taken from the
    same LU factorization that solves the system, so it costs one extra
    ``O(order**2)`` pass rather than a second factorization. Above
    ``_INFO_RCOND_FLOOR`` the LU solution is returned. That is the same
    algorithm ``np.linalg.solve`` runs — LAPACK ``getrf`` + ``getrs`` — but not
    necessarily the same *build* of it: numpy and scipy ship separate OpenBLAS
    binaries, so the two agree to a few ULP of the solution rather than bit for
    bit. Measured over 60 well-conditioned solves (3 excitations x 10 orders x
    2 record lengths, ``rcond`` down to 3.5e-11): identical in 30 of them and
    never further apart than **2.75 eps of the peak coefficient**. At or below
    ``_INFO_RCOND_FLOOR`` the equations are numerically singular, the LU
    coefficients carry no correct digit, and the *minimum-norm* least-squares
    solution of the same equations is returned instead — the truncation drops
    the directions of ``X`` whose singular values fall below ``sqrt(eps)``
    times the largest, which are exactly the ones the ``X.T @ X`` product
    cannot represent. The user is warned there, because the answer that comes
    back is then a choice of regularization rather than a fit the data
    determines.

    An *exactly* singular ``Minfo`` still raises ``LinAlgError``, the way
    ``np.linalg.solve`` does, so the order-selection loop's skip and the typed
    degenerate-input errors keep firing on an all-zero or constant input.
    """
    getrf, gecon, getrs = get_lapack_funcs(('getrf', 'gecon', 'getrs'),
                                           (Minfo, Vinfo))
    anorm = float(np.max(np.sum(np.abs(Minfo), axis=0))) if Minfo.size else 0.0
    lu, piv, info = getrf(Minfo)
    if info != 0:
        raise np.linalg.LinAlgError("Singular matrix.")
    rcond = float(gecon(lu, anorm, norm='1')[0])

    if rcond > _INFO_RCOND_FLOOR:
        return getrs(lu, piv, Vinfo)[0], rcond

    # numpy's own least-squares cutoff, spelled out rather than left to the
    # ``rcond=None`` default: singular values of Minfo below order*eps times
    # the largest are treated as zero.
    g = np.linalg.lstsq(Minfo, Vinfo,
                        rcond=Minfo.shape[0] * np.finfo(float).eps)[0]
    warnings.warn(
        f"lsfir: the information matrix at FIR order {order} is "
        f"numerically singular (reciprocal condition number {rcond:.2e} <= "
        f"{_INFO_RCOND_FLOOR:.2e}), so its LU solution carries no correct "
        f"digit; the impulse response returned is the minimum-norm "
        f"least-squares solution of the same normal equations, and the "
        f"frequency response is undetermined wherever the input does not "
        f"excite. Lower the FIR order, or excite the whole band up to "
        f"Nyquist.",
        NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
    )
    return g, rcond


_ETFE_REL_FLOOR = 1e-12          # relative to max|X| over the record


def _etfe_divide(Y, X, who: str, quantity="the transfer function",
                 denominator="input energy"):
    """``Y/X`` with bins whose denominator is numerically zero returned as nan.

    The threshold is relative to ``max|X|`` because a transfer function is a
    ratio: adding an absolute epsilon made the estimate at a numerically empty
    bin a function of the units the caller happened to use — the same signal
    in Pa and in µPa gave answers 1e12 apart, and a bin with no excitation
    came back as a finite ~1/eps number rather than as undefined.
    ``quantity`` and ``denominator`` name the estimate and its denominator
    spectrum in the warning (the Welch H2 and coherence guards divide by
    spectra other than the input's).
    """
    peak = float(np.max(np.abs(X))) if X.size else 0.0
    excited = (np.abs(X) > _ETFE_REL_FLOOR * peak if peak > 0
               else np.zeros(X.shape, bool))
    if not excited.all():
        # Each estimator reaches this divide at its own depth — called
        # directly, or through ``FRF.compute`` — so no single frame count
        # reaches the user: a hand-counted ``stacklevel=3`` names a line in
        # this module (measured). ``skip_file_prefixes`` counts no frames at
        # all — it walks to the first file outside the package.
        warnings.warn(
            f"{who}: {int((~excited).sum())} of {excited.size} frequency "
            f"bins carry no {denominator} (denominator magnitude <= "
            f"{_ETFE_REL_FLOOR:g} of its peak); {quantity} is undefined "
            f"there and is returned as nan. Excite the whole band, or "
            f"restrict the analysis to the excited band.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    return np.where(excited, Y / np.where(excited, X, 1.0), np.nan)


#: Transfer-function estimators :func:`frf_welch` computes.
_FRF_ESTIMATORS = ("H1", "H2")


def _require_estimator(estimator, who):
    """Refuse an estimator name :func:`frf_welch` does not compute, naming the valid
    ones; a silent fall-through to H1 hands an H2 caller the estimate biased
    low by the input noise."""
    if estimator not in _FRF_ESTIMATORS:
        raise ConfigurationError(
            f"{who}: unknown estimator={estimator!r}; valid: "
            f"{', '.join(repr(e) for e in _FRF_ESTIMATORS)} (case-sensitive).")
    return estimator


#: Order-selection criteria :func:`lsfir` accepts in place of an order.
_ORDER_CRITERIA = ("AIC", "BIC", "FPE", "CP")


class FRFResult(PlottedResult,
                namedtuple("FRFResult", "frequencies transfer_function")):
    """A transfer-function estimate: complex ``transfer_function`` on ``frequencies`` (Hz).

    Unpacks as ``frequencies, transfer_function``; ``plot()`` draws it with
    ``uacpy.plot.plot_frf``. The other attributes are None where the method
    gives no such value.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis, Hz.
    transfer_function : ndarray
        Complex transfer function on ``frequencies``.
    method : {'welch', 'etfe', 'periodic_etfe', 'lsfir'}
        The :class:`FRF` name of the estimator that ran.
    estimator : {'H1', 'H2'}, optional
        ``'welch'`` only. Default is None.
    coherence : ndarray, optional
        Magnitude-squared coherence on ``frequencies``, ``'welch'`` only.
    impulse_response : ndarray, optional
        Fitted FIR taps, ``'lsfir'`` only.
    order : int, optional
        The FIR order, ``'lsfir'`` only.
    criterion : str, optional
        The criterion that chose the order, None for a given order.
    rcond : float, optional
        Reciprocal condition number of the normal equations; at or below
        2.2e-16 the FIR is a minimum-norm choice.
    information_matrix : ndarray, optional
        The normal-equation matrix the FIR was solved from.
    information_vector : ndarray, optional
        Its right-hand side.

    See Also
    --------
    FRF : Runs an estimator on records.
    uacpy.plot.plot_frf : Draws it.

    Notes
    -----
    From :meth:`FRF.compute` on a block, ``transfer_function`` and
    ``coherence`` come from the averaged spectra; for ``'lsfir'`` each
    ``'lsfir'`` attribute is a tuple of one entry per measurement.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import FRFResult
    >>> result = FRFResult(np.array([0.0, 1.0]), np.ones(2, complex), method='etfe')
    >>> result.method, result.coherence is None
    ('etfe', True)
    """

    _attrs = ("method", "estimator", "coherence", "impulse_response",
              "order", "criterion", "rcond", "information_matrix",
              "information_vector")
    _plotter = "plot_frf"
    _plot_fields = ("frequencies", "transfer_function")

    def __new__(cls, frequencies, transfer_function, *, method,
                estimator=None, coherence=None, impulse_response=None,
                order=None, criterion=None, rcond=None,
                information_matrix=None, information_vector=None):
        self = super().__new__(cls, frequencies, transfer_function)
        self.method = str(method)
        self.estimator = estimator
        self.coherence = coherence
        self.impulse_response = impulse_response
        self.order = order
        self.criterion = criterion
        self.rcond = rcond
        self.information_matrix = information_matrix
        self.information_vector = information_vector
        return self

    def _field_units(self):
        # The ratio of an output to an input in the same unit.
        return {"frequencies": "Hz", "transfer_function": ""}


def _paired_records(x, y, who):
    """``x`` and ``y`` as one input/output record pair: real, 1-D, of one
    length, not empty. Every estimator pairs ``x[n]`` with ``y[n]`` sample
    by sample, on the one-sided frequency grid up to Nyquist that a real
    record has."""
    x = np.asarray(x)
    y = np.asarray(y)
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        raise ConfigurationError(
            f"{who}: x and y must be real passband records; got "
            f"{x.dtype} and {y.dtype}. The FRF family works on the one-sided "
            f"grid up to Nyquist, which a complex (baseband) record does not "
            f"have.",
            remediation="Upconvert a baseband pair to passband first "
                        "(uacpy.comms.upconvert), then identify the "
                        "passband channel.")
    if x.ndim != 1 or y.ndim != 1:
        raise ConfigurationError(
            f"{who}: x and y must be 1-D records; got shapes {x.shape} and "
            f"{y.shape}.",
            remediation="Pass one record pair, or pass measurements_axis=, "
                        "the axis that runs over the measurements, to "
                        "average a 2-D block of them.")
    if x.shape != y.shape:
        raise ConfigurationError(
            f"{who}: x and y must hold records of the same length; "
            f"got {x.size} and {y.size} samples.",
            remediation="Trim both records to a common span before "
                        "computing the FRF.")
    if x.size == 0:
        raise ConfigurationError(f"{who}: x and y hold no samples.")
    return x, y


def _paired_block(x, y, measurements_axis, who):
    """``x`` and ``y`` as one record pair (1-D, ``measurements_axis``
    unset) or as a block of record pairs, rows = measurements (2-D, the
    measurements along ``measurements_axis``), each row a pair
    :func:`_paired_records` accepts."""
    if measurements_axis is None:
        return _paired_records(x, y, who)
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 2 or y.ndim != 2:
        raise ConfigurationError(
            f"{who}: measurements_axis={measurements_axis!r} names the "
            f"measurements axis of a 2-D block (measurements x samples); got "
            f"shapes {x.shape} and {y.shape}.",
            remediation="Pass x and y as 2-D blocks, or leave "
                        "measurements_axis unset for one record pair.")
    axis = normalize_axis(x, measurements_axis, who, 'measurements_axis')
    x = np.moveaxis(x, axis, 0)
    y = np.moveaxis(y, axis, 0)
    if x.shape[0] != y.shape[0]:
        raise ConfigurationError(
            f"{who}: x and y must have the same number of measurements; "
            f"got {x.shape[0]} and {y.shape[0]}.")
    if x.shape[0] == 0:
        raise ConfigurationError(
            f"{who}: x and y hold no measurements (zero rows).")
    for x_i, y_i in zip(x, y):
        _paired_records(x_i, y_i, who)
    return x, y


def frf_welch(x, y, sample_rate, *, estimator="H1", nperseg=None,
              noverlap=None, measurements_axis=None, **welch_options):
    """Return the H1 or H2 transfer function and the coherence from Welch spectra.

    ``H1 = Sxy/Sxx`` is unbiased by output noise, ``H2 = Syy/Syx`` by input
    noise, ``Sxy = E[X*·Y]`` (scipy's convention); for stationary signals.

    Parameters
    ----------
    x, y : array_like
        Real input (reference) and output records, 1-D, of one length; or 2-D
        blocks of them with ``measurements_axis``.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    estimator : {'H1', 'H2'}, optional
        The estimator, case-sensitive. Default is ``'H1'``.
    nperseg : int, optional
        Welch segment length, no longer than the record; the grid is its rfft
        grid. Default is None: 8192, the record if shorter, an array window's length.
    noverlap : int, optional
        Segment overlap, 0 to ``nperseg - 1``. Default is None: the window's
        overlap, as on :func:`welch`.
    measurements_axis : int, optional
        The axis over the measurements of 2-D blocks; its Welch spectra are averaged before H and the coherence are formed. Default is None:
        one 1-D record pair.
    **welch_options
        Further ``scipy.signal.welch`` / ``csd`` keywords (``window``,
        ``detrend``, ...); ``fs`` and ``scaling`` are refused.

    Returns
    -------
    FRFResult
        ``method='welch'``, with ``estimator`` and ``coherence``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``; without a code: records complex, not 1-D (or
        2-D with ``measurements_axis``), of two lengths or empty, blocks of two
        measurement counts, an unknown estimator, ``fs`` or ``scaling``, an
        ``nperseg`` or array window longer than the record or disagreeing,
        ``noverlap`` out of range.

    Warns
    -----
    ValidityWarning
        Bins whose denominator is under 1e-12 of its peak, returned as NaN.

    See Also
    --------
    lsfir : A parametric FIR fit on the same grid.
    etfe : The raw spectral ratio.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.signal import lfilter
    >>> from uacpy import acoustic_signal as sig
    >>> x = np.random.default_rng(0).standard_normal(4096)
    >>> y = lfilter([1.0, 0.5], [1.0], x)
    >>> result = sig.frf_welch(x, y, 1000.0, nperseg=256)
    >>> result.frequencies.shape, round(float(abs(result.transfer_function[0])), 2)
    ((129,), 1.48)
    """
    estimator = _require_estimator(estimator, "frf_welch")
    reserved = {"fs", "scaling"} & set(welch_options)
    if reserved:
        raise ConfigurationError(
            f"frf_welch: {sorted(reserved)} cannot be passed as Welch "
            "options — the sample rate is the sample_rate argument, and the "
            "spectral scaling is fixed to 'density' internally (the transfer "
            "function is a spectral ratio, so a common scaling cancels).")
    x, y = _paired_block(x, y, measurements_axis, "frf_welch")
    sample_rate = require_positive_finite_scalar(
        sample_rate, "frf_welch", "sample_rate", " Hz")
    params = dict(nperseg=nperseg, noverlap=noverlap, **welch_options)
    return _welch_frf(x, y, sample_rate, estimator, params, "frf_welch")


def _welch_frf(x, y, sample_rate, estimator, params, who):
    """:func:`frf_welch`'s estimate from one record pair (1-D) or from the
    rows of a block (2-D, rows = measurements).

    A block's Welch spectra ``Sxx``, ``Syy`` and ``Sxy`` are averaged over
    the rows first, and H1, H2 and the coherence formed from the averages:
    a two-channel analyser "averages corresponding values of |X|², |Y|² and
    X*Y, from which estimates of Sxx, Syy and Sxy are determined. In turn
    the frequency response … can be calculated" (Jacobsen & Juhl,
    *Fundamentals of General Linear Acoustics*, App. B.7.3, Eqs. B.74, B.75,
    B.82)."""
    params = dict(params)
    window = params.get("window", "hann")
    params["nperseg"] = _welch_nperseg(params.get("nperseg"), window,
                                       x.shape[-1], who)
    params["noverlap"] = _welch_noverlap(params.get("noverlap"), window,
                                         params["nperseg"], who)
    freqs, Pxx = _sig.welch(x, sample_rate, scaling="density", **params)
    _, Pyy = _sig.welch(y, sample_rate, scaling="density", **params)
    # ``Pxy`` holds csd(y, x) = Syx = conj(Sxy); the H1 expression
    # ``conj(Pxy)/Pxx`` is the textbook ``Sxy/Sxx``.
    _, Pxy = _sig.csd(y, x, sample_rate, scaling="density", **params)
    if x.ndim == 2:
        Pxx, Pyy, Pxy = (np.mean(P, axis=0) for P in (Pxx, Pyy, Pxy))
    # Each division masks bins whose denominator spectrum is numerically
    # zero (relative to its own peak) to nan with a warning, the same
    # policy _etfe_divide applies to the ETFE estimators; a zero or
    # constant record yields masked nan rather than dividing through to
    # inf/nan noise.
    if estimator == "H2":
        tf = _etfe_divide(Pyy, Pxy, who,
                          denominator="cross-spectral energy")
    else:
        tf = _etfe_divide(np.conj(Pxy), Pxx, who)
    coh = _etfe_divide(np.abs(Pxy) ** 2, Pxx * Pyy, who,
                       quantity="the coherence",
                       denominator="input or output energy")
    return FRFResult(freqs, tf, method="welch", estimator=estimator,
                     coherence=coh)


def etfe(x, y, sample_rate, *, measurements_axis=None):
    """Return the empirical transfer function estimate ``rfft(y) / rfft(x)``.

    Unbiased but not consistent: its variance does not fall as the record
    grows. On the rfft grid of the whole record, finer than :func:`frf_welch`'s.

    Parameters
    ----------
    x, y : array_like
        Real input (reference) and output records, 1-D, of one length; or 2-D
        blocks of them with ``measurements_axis``.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    measurements_axis : int, optional
        The axis over the measurements of 2-D blocks; the estimate is ``sum(X*·Y) / sum(|X|**2)`` over them. Default is None:
        one 1-D record pair.

    Returns
    -------
    FRFResult
        ``method='etfe'``, on ``k * sample_rate / len(x)`` up to Nyquist.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``; without a code: records complex, not 1-D (or
        2-D with ``measurements_axis``), of two lengths or empty, blocks of two
        measurement counts.

    Warns
    -----
    ValidityWarning
        Bins whose denominator is under 1e-12 of its peak, returned as NaN.

    See Also
    --------
    periodic_etfe : Consistent on a periodic excitation.
    frf_welch : Consistent on a stationary one.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import etfe
    >>> x = np.random.default_rng(0).standard_normal(64)
    >>> result = etfe(x, 2.0 * x, 1000.0)
    >>> result.frequencies.shape, bool(np.allclose(result.transfer_function, 2.0))
    ((33,), True)
    """
    x, y = _paired_block(x, y, measurements_axis, "etfe")
    sample_rate = require_positive_finite_scalar(
        sample_rate, "etfe", "sample_rate", " Hz")
    X = np.fft.rfft(x, axis=-1)
    Y = np.fft.rfft(y, axis=-1)
    freqs = np.fft.rfftfreq(x.shape[-1], d=1 / sample_rate)
    tf = (_etfe_divide(Y, X, "etfe") if x.ndim == 1
          else _pooled_etfe(X, Y, "etfe"))
    return FRFResult(freqs, tf, method="etfe")


def periodic_etfe(x, y, sample_rate, *, period, measurements_axis=None):
    """Return the ETFE of records averaged over whole periods of a periodic excitation.

    Averaging the time records over periods makes it consistent; samples after
    the last whole period are not used.

    Parameters
    ----------
    x, y : array_like
        Real input (reference) and output records, 1-D, of one length; or 2-D
        blocks of them with ``measurements_axis``.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    period : int
        Excitation period, samples, whole and at least 1; the grid is its rfft
        grid, ``k * sample_rate / period``.
    measurements_axis : int, optional
        The axis over the measurements of 2-D blocks; each is period-averaged, then pooled as :func:`etfe` pools. Default is None:
        one 1-D record pair.

    Returns
    -------
    FRFResult
        ``method='periodic_etfe'``.

    Raises
    ------
    ConfigurationError
        ``count.not_whole`` (``period``), ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``; without a code: records complex, not 1-D (or
        2-D with ``measurements_axis``), of two lengths or empty, blocks of two
        measurement counts, records shorter
        than one period.

    Warns
    -----
    ValidityWarning
        Bins whose denominator is under 1e-12 of its peak, returned as NaN.

    See Also
    --------
    etfe : One period, the whole record.
    uacpy.acoustic_signal.m_sequence : A periodic excitation.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import periodic_etfe
    >>> x = np.tile(np.random.default_rng(0).standard_normal(64), 8)
    >>> periodic_etfe(x, 2.0 * x, 1000.0, period=64).frequencies.shape
    (33,)
    """
    x, y = _paired_block(x, y, measurements_axis, "periodic_etfe")
    sample_rate = require_positive_finite_scalar(
        sample_rate, "periodic_etfe", "sample_rate", " Hz")
    period = _whole_period(period, "periodic_etfe")
    X = np.fft.rfft(_period_average(x, period, "periodic_etfe"), axis=-1)
    Y = np.fft.rfft(_period_average(y, period, "periodic_etfe"), axis=-1)
    freqs = np.fft.rfftfreq(period, d=1 / sample_rate)
    tf = (_etfe_divide(Y, X, "periodic_etfe") if x.ndim == 1
          else _pooled_etfe(X, Y, "periodic_etfe"))
    return FRFResult(freqs, tf, method="periodic_etfe")


def _period_average(records, period, who):
    """The mean of the whole ``period``-sample periods along the last axis of
    ``records``; samples after the last whole period are not used."""
    n_samples = records.shape[-1]
    n_periods = n_samples // period
    if n_periods < 1:
        raise ConfigurationError(
            f"{who}: signal length must be at least one period; got "
            f"len(x)={n_samples} samples, period={period} samples.")
    whole = records[..., : n_periods * period]
    return np.mean(whole.reshape(*records.shape[:-1], n_periods, period),
                   axis=-2)


def _pooled_etfe(X, Y, who):
    """``Σ X_i*·Y_i / Σ |X_i|²`` over the rows of the input and output
    spectra ``X`` and ``Y`` (rows = measurements).

    This is the averaged transient estimate of Jacobsen & Juhl,
    *Fundamentals of General Linear Acoustics*, App. B.6.2, which "will
    approach the true frequency response function as m increases, since the
    phase spectrum of the different noise sequences can be expected to vary
    randomly from one record to another"; the input transients need not be
    identical. The mean of the rows' ratios ``Y_i/X_i`` is not that
    estimate: on a 4-tap FIR, 40 white-noise records of 4096 samples and
    output noise of standard deviation 0.5, its worst error over 100-3500 Hz
    was 3.4 to 9.8 across five seeds where this one's was 0.22 to 0.26
    (measured).

    A bin is masked where the root of the summed input power is numerically
    zero, so one row is masked exactly where :func:`etfe` masks ``Y/X``.
    """
    root_power = np.sqrt(np.sum(np.abs(X) ** 2, axis=0))
    cross = np.sum(np.conj(X) * Y, axis=0)
    return _etfe_divide(cross / np.where(root_power > 0, root_power, 1.0),
                        root_power, who)


def lsfir(x, y, sample_rate, *, order, n_samples=None, max_order=4096,
          stop_count=50, nperseg=None, measurements_axis=None):
    """Return a least-squares FIR fit of a record pair, with its frequency response.

    Solves the covariance-method normal equations; given a criterion instead
    of an order, selects the order.

    Parameters
    ----------
    x, y : array_like
        Real input (reference) and output records, 1-D, of one length; or 2-D
        blocks of them with ``measurements_axis``.
    sample_rate : float
        Sample rate, Hz, positive and finite.
    order : int or {'AIC', 'BIC', 'FPE', 'CP'}
        FIR order (taps), at least 1 and at most ``n_samples``, or the
        criterion selecting it.
    n_samples : int, optional
        Leading samples the fit uses, 1 to the record length. Default is None:
        all of them.
    max_order : int, optional
        Highest order a criterion search tries. Default is 4096.
    stop_count : int, optional
        Consecutive orders without improvement that end a search. Default is 50.
    nperseg : int, optional
        The response's rfft grid length, to line up with :func:`frf_welch`.
        Default is None: :func:`frf_welch`'s, 8192 or the record if shorter.
    measurements_axis : int, optional
        The axis over the measurements of 2-D blocks; each pair is fitted alone and the responses averaged; the fit attributes become tuples. Default is None:
        one 1-D record pair.

    Returns
    -------
    FRFResult
        ``method='lsfir'``, with ``impulse_response``, ``order``,
        ``criterion``, ``rcond``, ``information_matrix`` and
        ``information_vector``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``,
        ``value.not_a_number``; without a code: records complex, not 1-D (or
        2-D with ``measurements_axis``), of two lengths or empty, blocks of two
        measurement counts, ``n_samples`` or ``order`` out of range, an unknown
        criterion, every order or the ``'CP'`` reference fit singular.
    numpy.linalg.LinAlgError
        A given order whose normal equations are exactly singular (an all-zero
        or constant input).

    Warns
    -----
    NumericsWarning
        Normal equations numerically singular at the order fitted, so the FIR
        is a minimum-norm choice.

    See Also
    --------
    frf_welch : The nonparametric estimate on the same grid.
    FRF : Runs it with fixed settings.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.signal import lfilter
    >>> from uacpy import acoustic_signal as sig
    >>> x = np.random.default_rng(0).standard_normal(4096)
    >>> y = lfilter([1.0, 0.5], [1.0], x)
    >>> result = sig.lsfir(x, y, 1000.0, order=2)
    >>> np.round(result.impulse_response, 6).tolist(), result.criterion
    ([1.0, 0.5], None)
    """
    u, y = _paired_block(x, y, measurements_axis, "lsfir")
    sample_rate = require_positive_finite_scalar(
        sample_rate, "lsfir", "sample_rate", " Hz")
    if u.ndim == 2:
        results = [lsfir(u_i, y_i, sample_rate, order=order,
                         n_samples=n_samples, max_order=max_order,
                         stop_count=stop_count, nperseg=nperseg)
                   for u_i, y_i in zip(u, y)]
        per_fit = {name: tuple(getattr(r, name) for r in results)
                   for name in ("impulse_response", "order", "rcond",
                                "information_matrix", "information_vector")}
        return FRFResult(
            results[0].frequencies,
            np.mean([r.transfer_function for r in results], axis=0),
            method="lsfir", criterion=results[0].criterion, **per_fit)
    N = u.size if n_samples is None else int(n_samples)
    if not 1 <= N <= u.size:
        raise ConfigurationError(
            f"lsfir: n_samples ({N}) must be in [1, {u.size}] — it counts "
            f"the leading samples of the records the fit uses.")
    if isinstance(order, str) and order not in _ORDER_CRITERIA:
        raise ConfigurationError(
            f"lsfir: order={order!r} is neither an FIR order nor a selection "
            f"criterion.",
            remediation=f"Pass an integer order, or one of "
                        f"{', '.join(repr(c) for c in _ORDER_CRITERIA)} "
                        f"(upper case).")
    criterion = order if order in _ORDER_CRITERIA else None
    m = order

    if criterion is not None:
        # Model order selection
        m_max = min(max_order, N - 1)
        best_score = np.inf
        best_m = 1
        best_g = None
        count = 0
        # "Numerically exact fit" is judged against the output power, so the
        # decision is invariant to the amplitude scale of the data.
        exact_tol = np.finfo(float).eps * float(np.mean(y[:N] ** 2))

        if m == "CP":
            # Mallows' Cp: σ̂² is the residual variance of a low-bias
            # reference fit (order well above any plausible true order,
            # well below N), not the raw output variance.
            full_model_m = min(m_max, max(2, N // 4))
            # Every Cp score below divides by sigma2, so the reference fit
            # cannot be skipped the way the candidate loop skips a singular
            # order — continuing past it would leave sigma2 unbound. A
            # degenerate input is reported here instead, matching the typed
            # error the other criteria reach after their loop.
            try:
                g_full = np.linalg.solve(
                    *_info_matrices(u, y, N, full_model_m))
            except np.linalg.LinAlgError as exc:
                raise ConfigurationError(
                    f"lsfir: criterion 'CP' needs a reference "
                    f"fit at order {full_model_m} to set its residual "
                    f"variance, and that fit gave a singular information "
                    f"matrix. The input is degenerate (constant, "
                    f"all-zero, or too short); use a persistently exciting "
                    f"input, pass an explicit integer order, or choose "
                    f"'AIC'/'BIC'/'FPE', which select an order without a "
                    f"reference fit.") from exc
            y_hat_full = np.convolve(u[:N], g_full, mode="full")[:N]
            sigma2 = np.sum((y[:N] - y_hat_full) ** 2) / (N - full_model_m)

        for m_candidate in range(1, m_max + 1):
            try:
                Minfo, Vinfo = _info_matrices(u, y, N, m_candidate)
                g = np.linalg.solve(Minfo, Vinfo)
                # np.convolve assumes u is zero before index 0, so the
                # first m_candidate - 1 residuals are start-up transients
                # outside the covariance-method fit window and count toward
                # sse for every candidate order.
                y_hat = np.convolve(u[:N], g, mode="full")[:N]
                residuals = y[:N] - y_hat
                sse = float(np.sum(residuals**2))
                loss = sse / N              # Ljung's V, the mean squared residual

                if loss <= exact_tol:
                    # Residual at the rounding floor: this order explains
                    # the data exactly, and it is the lowest one that does.
                    best_m = m_candidate
                    best_g = g
                    break

                # The published forms (Notes): Akaike's AIC and FPE,
                # Schwarz's BIC, Mallows' Cp.
                if m == "AIC":
                    score = np.log(loss) + 2.0 * m_candidate / N
                elif m == "FPE":
                    score = loss * (N + m_candidate) / (N - m_candidate)
                elif m == "CP":
                    score = sse / sigma2 - N + 2 * (m_candidate + 1)
                elif m == "BIC":
                    score = np.log(loss) + m_candidate * np.log(N) / N

                if score < best_score:
                    best_score = score
                    best_m = m_candidate
                    best_g = g
                    count = 0
                else:
                    count += 1

                if best_g is not None and count >= stop_count:
                    break  # Stop search early

            except np.linalg.LinAlgError:
                continue  # Skip singular matrices

        if best_g is None:
            raise ConfigurationError(
                f"lsfir: no FIR order in 1..{m_max} could be "
                f"fitted with criterion {m!r} — every candidate gave a "
                "singular information matrix. The input is degenerate "
                "(constant, all-zero, or too short); use a persistently "
                "exciting input, or pass an explicit integer order."
            )
        m = best_m
        # Re-solve the normal equations for the order actually selected
        # through the rank-revealing path. The search above compares orders
        # under one solve, and its LU is also its identifiability screen: a
        # candidate whose equations are singular is skipped, and one that is
        # merely near-singular fits worse and scores worse, so neither is
        # selected. The order that *is* selected then gets its coefficients
        # from _solve_info_matrices, which returns the same numbers bit for
        # bit whenever the LU is trustworthy and says so when it is not.
    else:
        m = int(m)
        if m < 1:
            raise ConfigurationError(
                f"lsfir: FIR order must be at least 1; got {m}. Pass a "
                f"positive order, or a selection criterion ('AIC', 'BIC', "
                f"'FPE', 'CP').")
        if m > N:
            raise ConfigurationError(
                f"lsfir: FIR order ({m}) must be <= n_samples "
                f"({N}) — the fit solves for that many coefficients from "
                "n_samples data points. Reduce the order, raise n_samples, "
                "or pass a selection criterion ('AIC', 'BIC', 'FPE', 'CP') "
                "to choose the order automatically.")
    Minfo, Vinfo = _info_matrices(u, y, N, m)
    g, rcond = _solve_info_matrices(Minfo, Vinfo, m)

    # Frequency response on the nperseg rfft grid, so an lsfir result
    # lines up bin-for-bin with a welch one (unset, the same segment
    # frf_welch derives for this record under its default window), and with
    # a periodic_etfe one whose period is nperseg ('etfe' uses the
    # full-record grid instead).
    n_grid = (_welch_nperseg(None, "hann", u.size, "lsfir") if nperseg is None
              else int(nperseg))
    freqs = np.fft.rfftfreq(n_grid, d=1.0 / sample_rate)
    _, h = _sig.freqz(g, worN=freqs, fs=sample_rate)
    return FRFResult(freqs, h, method="lsfir", impulse_response=g,
                     order=int(m), criterion=criterion, rcond=rcond,
                     information_matrix=Minfo, information_vector=Vinfo)


#: The estimator each :class:`FRF` method runs.
_FRF_METHODS = ("welch", "lsfir", "etfe", "periodic_etfe")

#: The FIR order :class:`FRF` fits under ``method='lsfir'`` when ``order``
#: is unset (uacpy guidance).
_FRF_DEFAULT_ORDER = 512

#: The methods that read each :class:`FRF` setting; a Welch option not
#: listed is read by ``'welch'`` alone.
_FRF_READERS = {"estimator": ("welch",), "order": ("lsfir",),
                "max_order": ("lsfir",), "stop_count": ("lsfir",),
                "nperseg": ("welch", "lsfir")}


def _refuse_unread_settings(method, order, settings, who):
    """Refuse every setting in ``settings`` (name → value, ``None`` = unset)
    that ``method`` does not read, naming the method that does: a setting
    the run drops would read as one that shaped the estimate. ``max_order``
    and ``stop_count`` bound a criterion search, so an integer ``order``
    (512 when unset) does not read them either."""
    def readers(name):
        return _FRF_READERS.get(name, ("welch",))

    unread = [name for name, value in settings.items()
              if value is not None and method not in readers(name)]
    fit_order = _FRF_DEFAULT_ORDER if order is None else order
    by_order = [name for name in ("max_order", "stop_count")
                if method == "lsfir" and fit_order not in _ORDER_CRITERIA
                and settings.get(name) is not None]
    unread += by_order
    if not unread:
        return
    where = "; ".join(
        f"{name}= by " + " or ".join(f"method={m!r}" for m in readers(name))
        + (" with an order criterion" if name in ("max_order", "stop_count")
           else "")
        for name in unread)
    them = "it" if len(unread) == 1 else "them"
    raise ConfigurationError(
        f"{who}: method={method!r}"
        + (f" with order={fit_order!r}" + (" (unset)" if order is None else "")
           if by_order else "")
        + f" does not read {', '.join(n + '=' for n in unread)}.",
        remediation=f"Drop {them}, or use the method that reads {them}: "
                    f"{where}.")


def _resolve_period(method, period, who):
    """The ``'periodic_etfe'`` excitation period as a whole number of samples, or
    ``None`` for another method; refused where the method does not match
    it, since only ``'periodic_etfe'`` reads a period and it cannot run without
    one."""
    if method != "periodic_etfe":
        if period is not None:
            raise ConfigurationError(
                f"{who}: period= is the excitation period of method='periodic_etfe'; "
                f"method={method!r} does not read it.",
                remediation="Drop period=, or use method='periodic_etfe'.")
        return None
    if period is None:
        raise ConfigurationError(
            f"{who}: method='periodic_etfe' averages whole periods of a periodic "
            f"excitation, and no period= was given.",
            remediation="Pass period=, the excitation's period in samples.")
    return _whole_period(period, who)


def _whole_period(period, who):
    """``period`` as an ``int`` of samples, refused unless it is a real
    whole number of at least 1: a ``bool``, a string or 2.5 is not a period,
    and truncating one would average over a period nobody asked for."""
    return require_whole_count(period, who, "period", "samples")


class FRF(SettingsRepr):
    """A frequency-response estimator's configuration, run on each record pair :meth:`compute` is given.

    The estimation is :func:`frf_welch`, :func:`etfe`, :func:`periodic_etfe`
    or :func:`lsfir`; the object keeps no result. A setting the method does
    not read is refused, naming the method that reads it.

    Parameters
    ----------
    method : {'welch', 'lsfir', 'etfe', 'periodic_etfe'}, optional
        The estimator function that runs. Default is ``'welch'``.
    estimator : {'H1', 'H2'}, optional
        ``'welch'`` only. Default is None: ``'H1'``.
    order : int or {'AIC', 'BIC', 'FPE', 'CP'}, optional
        ``'lsfir'`` FIR order, or the criterion selecting it. Default is None:
        512, one fit at a fixed length.
    period : int, optional
        Excitation period, samples, whole; required by ``'periodic_etfe'``,
        refused by the others.
    max_order : int, optional
        Highest order a ``'lsfir'`` criterion search tries. Default is None:
        4096.
    stop_count : int, optional
        Orders without improvement that end a ``'lsfir'`` criterion search.
        Default is None: 50.
    **kwargs
        Welch options (``nperseg``, ``noverlap``, ``window``, ...) as on
        :func:`frf_welch`; ``nperseg`` is also the ``'lsfir'`` grid.

    Raises
    ------
    ConfigurationError
        ``count.not_whole`` (``period``); without a code: an unknown method or
        estimator, ``fs`` or ``scaling`` or a non-Welch keyword, a setting the
        method does not read, ``'periodic_etfe'`` without ``period``.

    See Also
    --------
    FRFResult : What :meth:`compute` returns.
    frf_welch : The default estimator.

    Notes
    -----
    An ``'lsfir'`` order longer than the band the input excites makes the
    normal equations numerically singular: match it to the response length,
    or let a criterion pick it.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.signal import lfilter
    >>> from uacpy import acoustic_signal as sig
    >>> x = np.random.default_rng(0).standard_normal(4096)
    >>> y = lfilter([1.0, 0.5], [1.0], x)
    >>> result = sig.FRF('lsfir', order=2).compute(x, y, 1000.0)
    >>> result.method, np.round(result.impulse_response, 6).tolist()
    ('lsfir', [1.0, 0.5])
    """

    def __init__(self, method="welch", estimator=None, order=None, *,
                 period=None, max_order=None, stop_count=None, **kwargs):
        """Set the estimator and its settings; the parameters are the class's.
        """
        # 'fs' and 'scaling' are set internally at every welch/csd call site:
        # the sample rate is compute()'s sample_rate argument, and the spectral
        # scaling is fixed to 'density' — the FRF is a ratio of cross- to
        # auto-spectra, so any common Welch scaling cancels and cannot change
        # the result. Letting either through would collide with the internal
        # keyword and die in scipy with a bare TypeError.
        reserved = {"fs", "scaling"} & set(kwargs)
        if reserved:
            raise ConfigurationError(
                f"FRF: {sorted(reserved)} cannot be passed as Welch options — "
                "the sample rate is the sample_rate argument of compute(), and "
                "the spectral scaling is fixed to 'density' internally (the "
                "transfer function is a spectral ratio, so a common scaling "
                "cancels).")
        import inspect
        from scipy import signal as _scipy_signal
        welch_options = (set(inspect.signature(_scipy_signal.welch).parameters)
                         - {"x", "fs", "scaling", "axis"})
        unknown = sorted(set(kwargs) - welch_options)
        if unknown:
            raise ConfigurationError(
                f"FRF: {unknown} are not Welch options, which is what the "
                f"keyword arguments after method/estimator/order are.",
                remediation=f"Use order= for the 'lsfir' FIR order; Welch "
                            f"options are {sorted(welch_options)}.")
        if method not in _FRF_METHODS:
            raise ConfigurationError(
                f"FRF: unknown method={method!r}; "
                "valid: 'welch', 'lsfir', 'etfe', 'periodic_etfe'.")
        _refuse_unread_settings(
            method, order, {"estimator": estimator, "order": order,
                            "max_order": max_order, "stop_count": stop_count,
                            **kwargs}, "FRF")
        self.params = dict(kwargs)
        self.method = method
        self.estimator = (None if estimator is None
                          else _require_estimator(estimator, "FRF"))
        self.order = order
        self.period = _resolve_period(method, period, "FRF")
        self.max_order = max_order
        self.stop_count = stop_count

    def compute(self, x, y, sample_rate):
        """Return the frequency response of one record pair, or of a 2-D block of them.

        A block's spectra are averaged first, as a two-channel analyser does; for
        ``'lsfir'``, its FIR responses are averaged.

        Parameters
        ----------
        x : array_like
            Input (reference) record, 1-D, or 2-D with one measurement per row.
        y : array_like
            Output record, the shape of ``x``.
        sample_rate : float
            Sample rate, Hz.

        Returns
        -------
        FRFResult
            The estimator function's result, a block passed with
            ``measurements_axis=0``.

        Raises
        ------
        ConfigurationError
            The refusals of the estimator function.
        """
        method, period, params = self.method, self.period, dict(self.params)
        estimator = "H1" if self.estimator is None else self.estimator
        order = _FRF_DEFAULT_ORDER if self.order is None else self.order
        # lsfir's own defaults for what is unset.
        fit_options = {name: value for name, value in (
            ("max_order", self.max_order), ("stop_count", self.stop_count),
            ("nperseg", params.get("nperseg"))) if value is not None}
        # One record pair, or a 2-D block with the measurements on its rows:
        # the estimator functions take both and average a block themselves.
        block = {} if np.ndim(x) == 1 else {"measurements_axis": 0}
        if method == "welch":
            return frf_welch(x, y, sample_rate, estimator=estimator, **block,
                             **params)
        if method == "etfe":
            return etfe(x, y, sample_rate, **block)
        if method == "periodic_etfe":
            return periodic_etfe(x, y, sample_rate, period=period, **block)
        return lsfir(x, y, sample_rate, order=order, **block, **fit_options)
