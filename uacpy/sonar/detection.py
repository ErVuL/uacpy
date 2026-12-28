"""Detection-theory utilities linking (P_D, P_F) to required SNR / DT.

Gaussian (equal-variance) binary detection and standard sonar/radar closed
forms used to populate the detection-threshold term of the sonar equation,
and the square-law detector for four signal-fluctuation models
(:func:`square_law_detection_probability`, :func:`square_law_snr`). The SNR
a CFAR normaliser costs is :func:`uacpy.acoustic_signal.cfar_loss_dB`,
beside the CFAR threshold.

Three heavy-tailed clutter models, each a false-alarm probability of the
squared envelope against a threshold in dB re the mean intensity and its
inverse, the threshold in dB: the K-distribution
(:func:`k_distribution_false_alarm`, :func:`k_distribution_threshold_dB`),
the log-normal (:func:`lognormal_false_alarm`,
:func:`lognormal_threshold_dB`) and the mixture of Rayleigh components
(:func:`rayleigh_mixture_false_alarm`, :func:`rayleigh_mixture_threshold_dB`).

References
----------
Urick, R.J. (1983). *Principles of Underwater Sound*, 3rd ed., Ch. 12.
Albersheim, W.J. (1981). A closed-form approximation to Robertson's
    detection characteristics. Proc. IEEE 69(7), 839.
Richards, M.A. (2014). "Alternative Forms of Albersheim's Equation" —
    states eq. (1) and its accuracy/validity ranges verbatim.
Abraham, D.A. (2019). *Underwater Acoustic Signal Processing*, §2.3.5.2 —
    the Tufts & Cann accuracy envelope; §7.5 — the signal models of the
    square-law detector.
"""

from __future__ import annotations

import warnings
from collections import namedtuple
from typing import NamedTuple, Optional, cast

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, kve, logsumexp
from scipy.stats import gamma, nbinom, ncx2, norm, poisson

from uacpy.acoustic_signal._results import PlottedResult
from uacpy.core._validate import (
    canonical_choice, require_finite, require_non_negative,
    require_operating_point, require_positive_finite_scalar,
    require_probability, require_probability_scalar, require_real_array,
    require_real_scalar, require_whole_count,
)
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning, ValidityWarning,
)


def deflection_coefficient(pd: float, pfa: float) -> float:
    """Return the Gaussian deflection ``d' = Φ⁻¹(P_D) - Φ⁻¹(P_F)`` of an operating point.

    The separation, in noise standard deviations, of the signal-absent and
    signal-present decision statistics that achieves ``(pd, pfa)``.

    Parameters
    ----------
    pd : float
        Probability of detection, in (0, 1) and above ``pfa``.
    pfa : float
        Probability of false alarm, in (0, 1).

    Returns
    -------
    float
        The deflection ``d'``.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``operating_point.below_chance`` (``pd`` not above ``pfa``), ``value.not_a_number`` (a bool, complex value or text).

    See Also
    --------
    probability_of_detection : Its inverse, ``P_D`` from ``d'``.
    detection_index : Its square, Urick's detection index.

    Examples
    --------
    >>> from uacpy.sonar import deflection_coefficient
    >>> round(deflection_coefficient(0.5, 1e-4), 3)
    3.719
    """
    pd, pfa = require_operating_point(pd, pfa, "deflection_coefficient")
    return float(norm.ppf(pd) - norm.ppf(pfa))


def detection_index(pd: float, pfa: float) -> float:
    """Return Urick's detection index ``d = (d')²`` of an operating point.

    The square of :func:`deflection_coefficient`: a ``d`` goes back to ``P_D``
    as ``probability_of_detection(np.sqrt(d), pfa)``.

    Parameters
    ----------
    pd : float
        Probability of detection, in (0, 1) and above ``pfa``.
    pfa : float
        Probability of false alarm, in (0, 1).

    Returns
    -------
    float
        The detection index ``d``.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``operating_point.below_chance`` (``pd`` not above ``pfa``), ``value.not_a_number`` (a bool, complex value or text).

    See Also
    --------
    deflection_coefficient : The deflection it squares.
    detection_threshold_energy : The threshold of an energy detector from it.

    Examples
    --------
    >>> from uacpy.sonar import detection_index
    >>> round(detection_index(0.5, 1e-4), 2)
    13.83
    """
    return deflection_coefficient(pd, pfa) ** 2


def probability_of_detection(deflection, pfa):
    """Return ``P_D = Q(Q⁻¹(P_F) - d')`` of a Gaussian detector.

    Unit-variance Gaussian statistics separated by the deflection ``d'``, the
    threshold set by ``pfa``: the inverse of :func:`deflection_coefficient`.

    Parameters
    ----------
    deflection : float or array_like
        Deflection ``d'``, finite; a detection index ``d`` goes in as
        ``np.sqrt(d)``.
    pfa : float or array_like
        Probability of false alarm, each in (0, 1); broadcasts against
        ``deflection``.

    Returns
    -------
    float or ndarray
        Probability of detection, the broadcast shape.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``value.not_a_number`` (a bool, complex value or text) (``pfa``); without a code, a deflection not finite.

    See Also
    --------
    roc_curve : ``P_D`` over a range of ``P_F``.
    uacpy.sonar.transition_probability : Urick's transition curve, another model.

    Examples
    --------
    >>> from uacpy.sonar import probability_of_detection
    >>> round(float(probability_of_detection(3.719, 1e-4)), 3)
    0.5
    """
    # A NaN false-alarm rate is refused with the out-of-range ones: it would
    # otherwise give a silent NaN P_D.
    pfa = require_probability(pfa, 'probability_of_detection', 'pfa')
    d = np.asarray(deflection, dtype=float)
    # The guard above refuses a NaN ``pfa`` because it would give a silent NaN
    # P_D; a NaN ``deflection`` gives that same silent NaN through the other
    # argument, so it is refused at the same door. ``inf`` and ``-inf`` return
    # a perfectly valid-looking probability — exactly 1.0 and 0.0 — which is
    # the degenerate limit of a detector rather than one, and is what
    # :func:`roc_curve`, this function's only in-package caller, already
    # refuses before it gets here.
    if np.any(~np.isfinite(d)):
        raise ConfigurationError(
            f"probability_of_detection: deflection must be finite; got "
            f"{np.unique(d[~np.isfinite(d)]).tolist()}.")
    return norm.sf(norm.isf(pfa) - d)


class RocCurve(PlottedResult, namedtuple("RocCurve", "pfa pd")):
    """Receiver operating characteristic: detection probability ``pd`` at each ``pfa``.

    What :func:`roc_curve` returns. A named tuple, so ``pfa, pd = curve``
    unpacks it; ``plot()`` draws ``pd`` against a log ``pfa`` axis.

    Parameters
    ----------
    pfa : array_like
        False-alarm probabilities.
    pd : array_like
        Detection probability at each ``pfa``.
    deflection : float, optional
        The deflection ``d'`` the curve was computed for, kept as
        ``.deflection``. Default is None: not stated.

    See Also
    --------
    roc_curve : Builds one for a Gaussian detector.
    uacpy.plot.plot_roc : The plotter ``plot()`` calls; ``ax=`` shares an axes.

    Examples
    --------
    >>> from uacpy.sonar import RocCurve
    >>> curve = RocCurve([1e-3, 1e-2], [0.5, 0.8], deflection=2.0)
    >>> curve.pd.tolist(), curve.deflection
    ([0.5, 0.8], 2.0)
    """

    _attrs = ("deflection",)
    _plotter = "plot_roc"

    def __new__(cls, pfa, pd, *, deflection=None):
        self = super().__new__(cls, np.asarray(pfa, dtype=float),
                               np.asarray(pd, dtype=float))
        self.deflection = None if deflection is None else float(deflection)
        return self

    def _field_units(self):
        return {"pfa": "", "pd": ""}


def roc_curve(deflection: float, n_points: int = 200) -> RocCurve:
    """Return the ROC ``(P_F, P_D)`` of a Gaussian detector of the given deflection.

    ``P_F`` is sampled logarithmically over ``[1e-6, ~1]``, a display grid.

    Parameters
    ----------
    deflection : float
        Deflection ``d'``, at least 0 and finite.
    n_points : int, optional
        Points on the curve. Default is 200.

    Returns
    -------
    RocCurve
        ``(pfa, pd)``, the deflection as ``.deflection``.

    Raises
    ------
    ConfigurationError
        Without a code: a deflection negative or not finite.

    See Also
    --------
    RocCurve : The curve returned, which plots itself.
    probability_of_detection : ``P_D`` at each ``P_F``.

    Examples
    --------
    >>> from uacpy.sonar import roc_curve
    >>> pfa, pd = roc_curve(2.0, n_points=5)
    >>> pfa.shape
    (5,)
    """
    # Negated admissible condition so a NaN deflection is refused instead of
    # returning an all-NaN curve. ``isfinite`` is the other half of the
    # message's "and finite", and this is the site where its absence was
    # invisible: ``inf >= 0`` is True, and an infinite deflection returns a
    # perfectly FINITE curve — P_D == 1 at every P_F — so nothing downstream
    # looks wrong. It is the degenerate perfect detector, not a ROC, and the
    # only signal that the argument was nonsense is this guard.
    if not np.isfinite(deflection) or not (deflection >= 0.0):
        raise ConfigurationError(
            f"roc_curve: deflection must be >= 0 and finite; got "
            f"{deflection!r}.")
    pfa = np.logspace(-6.0, np.log10(0.99), int(n_points))
    pd = probability_of_detection(deflection, pfa)
    return RocCurve(pfa, pd, deflection=deflection)


def albersheim_snr(pd: float, pfa: float, n_pulses: int = 1) -> float:
    """Return the per-sample SNR (dB) a detector needs, by Albersheim's equation.

    The fit for ``n_pulses`` samples integrated non-coherently through an
    envelope detector; a warning marks a point outside its accuracy envelope.

    Parameters
    ----------
    pd : float
        Probability of detection, in (0, 1) and above ``pfa``.
    pfa : float
        Probability of false alarm, in (0, 1).
    n_pulses : int, optional
        Samples integrated non-coherently, at least 1. Default is 1.

    Returns
    -------
    float
        Required SNR per sample, dB.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``operating_point.below_chance`` (``pd`` not above ``pfa``), ``value.not_a_number`` (a bool, complex value or text), ``count.not_whole`` (``n_pulses``).

    Warns
    -----
    ValidityWarning
        ``(pd, pfa, n_pulses)`` outside ``0.1 <= pd <= 0.9``,
        ``1e-7 <= pfa <= 1e-3``, ``1 <= n_pulses <= 8096``.

    See Also
    --------
    square_law_snr : The exact value for a square-law detector.

    Examples
    --------
    >>> from uacpy.sonar import albersheim_snr
    >>> round(albersheim_snr(0.5, 1e-4), 2)
    9.4
    """
    pd, pfa = require_operating_point(pd, pfa, "albersheim_snr")
    # A count is used as given: 2.7 is refused, not truncated to 2.
    n = require_whole_count(n_pulses, "albersheim_snr", "n_pulses",
                            "samples")
    if not (0.1 <= pd <= 0.9 and 1e-7 <= pfa <= 1e-3 and n <= 8096):
        warnings.warn(
            f"albersheim_snr: (pd={pd:g}, pfa={pfa:g}, n_pulses={n}) is outside "
            f"the envelope Albersheim's equation was fitted over — "
            f"0.1 <= pd <= 0.9, 1e-7 <= pfa <= 1e-3, 1 <= N <= 8096 "
            f"(Richards 2014) — so the ~0.2 dB accuracy bound does not apply "
            f"and the value is an extrapolation of an empirical fit.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    a = np.log(0.62 / pfa)
    b = np.log(pd / (1.0 - pd))
    snr_dB = (
        -5.0 * np.log10(n)
        + (6.2 + 4.54 / np.sqrt(n + 0.44))
        * np.log10(a + 0.12 * a * b + 1.7 * b)
    )
    return float(snr_dB)


#: How far the shipped large-M approximation may sit from the exact
#: energy-detector threshold before ``detection_threshold_energy`` warns.
#: Abraham's own accuracy statement for eq. (2.77) is quoted in dB, so the
#: envelope is policed in the units it is promised in.
_DT_APPROXIMATION_TOLERANCE_DB = 1.0

#: Time-bandwidth product below which the large-M approximation is reported
#: where the exact threshold cannot be computed to check it: Abraham states
#: its error as "more than 1 dB for M = 10 and on the order of 0.5 dB for
#: M = 100" (*Underwater Acoustic Signal Processing*, sect. 2.3.5.1, below
#: eq. 2.77), so M = 100 is the smallest product the source puts inside the
#: 1 dB the approximation claims.
_DT_LARGE_M_FALLBACK = 100.0


def _exact_detection_threshold_dB(pd: float, pfa: float, m: float) -> float:
    """Exact required per-cell SNR (dB) for the noise-normalised energy detector.

    ``M`` independent cells of unit-mean noise give ``T ~ Gamma(M, 1)`` under
    ``H0``; a Gaussian-fluctuating signal at per-cell SNR ``S`` scales it to
    ``(1 + S)·Gamma(M, 1)`` under ``H1``. The threshold is therefore
    ``h = Ginv(1 - Pf; M)`` and ``h/(1 + S) = Ginv(1 - Pd; M)``, so
    ``S = Ginv(1-Pf; M) / Ginv(1-Pd; M) - 1``. Feeding that ``S`` back through
    the Gamma survival function recovers the requested operating point exactly,
    which is what makes it the benchmark rather than a second approximation.

    Returns a non-finite value where the quantiles do not resolve one; the
    caller falls back rather than suppressing its own check.
    """
    with np.errstate(all="ignore"):
        try:
            snr = gamma.isf(pfa, m) / gamma.isf(pd, m) - 1.0
        except (ValueError, ZeroDivisionError):
            return float("nan")
        return float(10.0 * np.log10(snr))


def _check_n_looks(n_looks, who: str) -> float:
    """Validate a look count: at least one, finite."""
    n = float(np.asarray(n_looks, dtype=float))
    if not np.isfinite(n) or n < 1.0:
        raise ConfigurationError(
            f"{who}: n_looks must be a finite count of at least 1; got "
            f"{n_looks!r}. It is the number of INDEPENDENT looks the "
            f"detector maximises over — for a beam scan that is the "
            f"resolution cells in the sector (one beam is lambda/L wide in "
            f"sin(theta)), not the number of steering angles computed."
        )
    return n


def per_look_false_alarm(pfa_scan: float, n_looks: float) -> float:
    """Return the per-look ``P_F`` that holds a scan's false-alarm probability at ``pfa_scan``.

    ``1 - (1 - pfa_scan)**(1/n_looks)``, the inverse of :func:`scan_false_alarm`:
    the one to set a threshold from a required scan-level rate.

    Parameters
    ----------
    pfa_scan : float
        False-alarm probability of the whole scan, in (0, 1).
    n_looks : float
        Independent looks in the scan (resolution cells of any kind), finite
        and at least 1.

    Returns
    -------
    float
        False-alarm probability of one look.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``value.not_a_number`` (a bool, complex value or text); without a code, ``n_looks`` below 1 or not finite.

    See Also
    --------
    scan_false_alarm : The scan's rate from one look's.
    uacpy.acoustic_signal.independent_beams : The spatial factor of ``n_looks``.

    Examples
    --------
    >>> from uacpy.sonar import per_look_false_alarm
    >>> round(per_look_false_alarm(1e-3, 100), 8)
    1e-05
    """
    pfa = require_probability_scalar(pfa_scan, "per_look_false_alarm",
                                     "pfa_scan")
    n = _check_n_looks(n_looks, "per_look_false_alarm")
    # log1p/expm1 rather than the literal formula: at pfa=1e-12 over 1e5
    # looks, ``1 - (1 - pfa) ** (1/n)`` rounds to exactly 0.0, and
    # scan_false_alarm then raises on this function's own output.
    return float(-np.expm1(np.log1p(-pfa) / n))


def scan_false_alarm(pfa_look: float, n_looks: float) -> float:
    """Return the false-alarm probability of a max-over-looks scan, ``1 - (1 - pfa_look)**n_looks``.

    The rate a scan achieves when each of ``n_looks`` independent looks is
    thresholded at ``pfa_look``; the inverse of :func:`per_look_false_alarm`.

    Parameters
    ----------
    pfa_look : float
        False-alarm probability of one look, in (0, 1).
    n_looks : float
        Independent looks in the scan (resolution cells of any kind), finite
        and at least 1.

    Returns
    -------
    float
        False-alarm probability of the scan.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``value.not_a_number`` (a bool, complex value or text); without a code, ``n_looks`` below 1 or not finite.

    See Also
    --------
    per_look_false_alarm : The per-look rate for a scan's.

    Examples
    --------
    >>> from uacpy.sonar import scan_false_alarm
    >>> round(scan_false_alarm(1e-5, 100), 6)
    0.001
    """
    pfa = require_probability_scalar(pfa_look, "scan_false_alarm", "pfa_look")
    n = _check_n_looks(n_looks, "scan_false_alarm")
    return float(-np.expm1(n * np.log1p(-pfa)))      # see per_look_false_alarm


def detection_threshold_energy(
    pd: float, pfa: float, bandwidth: float, integration_time: float,
    *, exact: bool = True,
) -> float:
    """Return the detection threshold (dB) of an incoherent energy detector.

    A unitless power ratio, valid when the budget's source and noise levels
    share one band reference; ``M = bandwidth * integration_time``.

    Parameters
    ----------
    pd : float
        Probability of detection, in (0, 1) and above ``pfa``.
    pfa : float
        Probability of false alarm, in (0, 1).
    bandwidth : float
        Processing bandwidth ``w``, Hz, above 0 and finite.
    integration_time : float
        Integration time ``t``, s, above 0 and finite.
    exact : bool, optional
        ``True``: the exact threshold of the noise-normalised energy detector.
        ``False``: Abraham's large-``M`` form ``5 log10(d/M)``. Default is
        True.

    Returns
    -------
    float
        ``DT``, dB; NaN where the exact threshold does not resolve.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``operating_point.below_chance`` (``pd`` not above ``pfa``), ``value.not_a_number`` (a bool, complex value or text); without a code, a ``bandwidth`` or ``integration_time``
        not above 0 or not finite.

    Warns
    -----
    NumericsWarning
        The exact threshold does not resolve at ``(pd, pfa, M)``: NaN.
    ValidityWarning
        ``exact=False`` more than 1 dB from the exact threshold.

    See Also
    --------
    square_law_snr : The same threshold for a whole ``M``, other signal models.
    uacpy.sonar.noise_background : The band rule the threshold pairs with.

    Examples
    --------
    >>> from uacpy.sonar import detection_threshold_energy
    >>> round(detection_threshold_energy(0.5, 1e-4, 100.0, 1.0), 2)
    -3.77
    """
    # Negated admissible condition so NaN is refused: a NaN bandwidth or
    # integration time would otherwise give a silent NaN threshold.
    # ``isfinite`` is the other half of the message's "and finite": the sign
    # test admits ``+inf``, and an infinite bandwidth or integration time
    # drives ``d/(w*t)`` to zero for a ``DT`` of -inf — "no signal at all is
    # needed", the most dangerous direction for a threshold to be wrong in.
    if (not np.isfinite(bandwidth) or not (bandwidth > 0.0)
            or not np.isfinite(integration_time)
            or not (integration_time > 0.0)):
        raise ConfigurationError(
            f"detection_threshold_energy: bandwidth and integration_time"
            f" must be > 0 and finite; got bandwidth={bandwidth!r}, "
            f"integration_time={integration_time!r}."
        )
    d = detection_index(pd, pfa)
    m = float(bandwidth) * float(integration_time)
    # The envelope is policed against the exact threshold at *this* operating
    # point rather than against a bound fitted over the (Pd, Pf, M) space. Two
    # Gamma quantiles cost ~100 us, and the criterion then is the promise: the
    # warning fires when and only when the approximation is off by more than
    # it claims, so it cannot warn on a correct value or stay silent on a
    # wrong one. Where the exact quantiles do not resolve, Abraham's stated
    # M = 100 (_DT_LARGE_M_FALLBACK) backs it up so the check never
    # disappears silently.
    exact_dB = _exact_detection_threshold_dB(pd, pfa, m)
    if exact:
        if not np.isfinite(exact_dB):
            warnings.warn(
                f"detection_threshold_energy: the exact threshold did not "
                f"resolve at pd={pd:g}, pfa={pfa:g}, M={m:g} (the Gamma "
                f"quantiles give no positive SNR); returning NaN.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
            return float("nan")
        return float(exact_dB)
    value = 5.0 * np.log10(d / m)
    with np.errstate(invalid="ignore"):
        error_dB = value - exact_dB
    if np.isfinite(error_dB):
        # Compared as printed, so a warning never reads "1.00 dB — more
        # than the 1 dB it claims".
        outside = bool(
            round(abs(error_dB), 2) > _DT_APPROXIMATION_TOLERANCE_DB)
        detail = (f"it is optimistic by {-error_dB:.2f} dB here (exact "
                  f"threshold {exact_dB:.2f} dB)" if error_dB < 0 else
                  f"it is off by {error_dB:.2f} dB here (exact threshold "
                  f"{exact_dB:.2f} dB)")
    else:
        outside = m < _DT_LARGE_M_FALLBACK
        detail = (f"the exact threshold did not resolve at this operating "
                  f"point, and M = {m:g} is below the "
                  f"{_DT_LARGE_M_FALLBACK:g} at which Abraham (sect. "
                  f"2.3.5.1) puts the approximation's error near 0.5 dB")
    if outside:
        warnings.warn(
            f"detection_threshold_energy: DT = 5*log10(d/M) is Abraham's "
            f"large-M approximation (eq. 2.77) and at M = "
            f"bandwidth*integration_time = {m:g} (pd={pd:g}, pfa={pfa:g}) "
            f"{detail} — more than the "
            f"{_DT_APPROXIMATION_TOLERANCE_DB:g} dB it claims. The error is "
            f"optimistic at every operating point, so it reports signal "
            f"excess that is not there. Raise the time-bandwidth product, or "
            f"pass exact=True for the exact threshold.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    return float(value)


# ---------------------------------------------------------------------------
# Square-law detection under signal fluctuation
#
# Notation (Abraham, *Underwater Acoustic Signal Processing*, §2.3.5 and
# §7.5): ``S`` is the SNR per sample at the squared-envelope detector, the
# quantity ``albersheim_snr`` and ``detection_threshold_energy`` return;
# ``M`` samples are summed incoherently; the noise power is 1, so the
# noise-only threshold is ``h = Ginv(1 - P_f; M)``.
# ---------------------------------------------------------------------------

_FLUCTUATIONS = ('deterministic', 'gaussian', 'rician', 'gamma')


class _SignalModel(NamedTuple):
    fluctuation: str
    n_pulses: int
    rice_ratio: Optional[float]
    alpha: Optional[float]


def _signal_model(fluctuation, n_pulses, rice_ratio_dB, scintillation_index,
                  who: str) -> _SignalModel:
    """Validate the signal-model arguments shared by the forward function
    and its inverse, warn once for a conditional keyword that is given but
    not read, and return the linear parameters."""
    fluct = canonical_choice(fluctuation, _FLUCTUATIONS, who, 'fluctuation')
    m = require_whole_count(n_pulses, who, 'n_pulses', 'samples')
    rice_ratio = None
    alpha = None
    if fluct == 'rician' and rice_ratio_dB is None:
        raise ConfigurationError(
            f"{who}: fluctuation='rician' needs rice_ratio_dB, the ratio of "
            f"the steady to the fluctuating signal power in dB.",
            code='fluctuation.parameter_missing',
            parameter='rice_ratio_dB')
    if fluct == 'gamma':
        if m > 1:
            raise ConfigurationError(
                f"{who}: fluctuation='gamma' is implemented for one pulse "
                f"only (n_pulses=1); Abraham prints no M > 1 formula "
                f"(§7.5.4); got n_pulses={m}.",
                code='fluctuation.single_pulse_only', parameter='n_pulses')
        if scintillation_index is None:
            raise ConfigurationError(
                f"{who}: fluctuation='gamma' needs scintillation_index, "
                f"the variance of the signal intensity over its squared "
                f"mean.",
                code='fluctuation.parameter_missing',
                parameter='scintillation_index')
    if rice_ratio_dB is not None:
        rr = require_real_scalar(rice_ratio_dB, f"{who}: rice_ratio_dB",
                                 parameter='rice_ratio_dB')
        if not np.isfinite(rr):
            raise ConfigurationError(
                f"{who}: rice_ratio_dB must be finite; got {rr!r}.",
                code='value.not_finite', parameter='rice_ratio_dB')
        if fluct == 'rician':
            rice_ratio = float(10.0 ** (rr / 10.0))
        else:
            warnings.warn(
                f"{who}: rice_ratio_dB={rice_ratio_dB!r} is read only by "
                f"fluctuation='rician', so fluctuation={fluct!r} does not "
                f"use it.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    if scintillation_index is not None:
        si = require_positive_finite_scalar(
            scintillation_index, who, 'scintillation_index')
        if fluct == 'gamma':
            alpha = 1.0 / si
        else:
            warnings.warn(
                f"{who}: scintillation_index={scintillation_index!r} is "
                f"read only by fluctuation='gamma', so "
                f"fluctuation={fluct!r} does not use it.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return _SignalModel(fluct, m, rice_ratio, alpha)


def _noncentral_sf(x, dof, nc):
    """``ncx2.sf(x, dof, nc)`` with the certain detections set to 1 first.

    The miss probability is at most ``Phi(sqrt(x) - sqrt(nc))`` for any
    ``dof`` (project the Gaussian vector onto the direction of its mean), and
    ``Phi(-8.5) < 2**-53``, so where ``sqrt(nc) - sqrt(x) > 8.5`` the value
    is 1 to double precision. SciPy is not called there: it returns NaN from
    ``nc`` near 1e19, raises ``OverflowError`` for a small ``x`` with a
    moderate ``nc``, and stalls for ``nc`` near 1e10 and above.
    """
    x, nc = np.broadcast_arrays(np.asarray(x, dtype=float),
                                np.asarray(nc, dtype=float))
    out = np.ones(x.shape)
    todo = ~(np.sqrt(nc) - np.sqrt(x) > 8.5)
    if todo.any():
        out[todo] = ncx2.sf(x[todo], dof, nc[todo])
    return out


def _gamma_fluctuating_pd(S, h, alpha) -> np.ndarray:
    """One-pulse ``P_D`` for a gamma-distributed signal intensity of shape
    ``alpha = 1/SI`` (Abraham Eq. 7.231).

    Eq. 7.231 prints the CDF with the lower incomplete gamma; ``P_D`` is the
    sum ``sum_i NB(i; alpha, beta) * Gbar(i + 1, h)`` (the NB weights sum
    to 1) with ``beta = alpha/(alpha + S)``, evaluated reordered, an exact
    identity since ``Gbar(i + 1, h) = sum_{k<=i} Poisson(k; h)``::

        P_D = sum_{k=0..K} Poisson(k; h) * NB_sf(k - 1; alpha, beta)

    The term count ``K`` depends on ``h`` alone. Because ``NB_sf(k - 1)``
    is non-increasing in ``k`` and at most 1, the relative truncation error
    is below ``poisson.sf(K, h)``, under 1e-30 for the ``K`` used.
    ``S`` must be finite.
    """
    beta = 1.0 / (1.0 + S / alpha)
    # ``S / alpha`` overflows only past ~1e308, where beta is 0 and the
    # detection is certain; keep those entries out of ``nbinom``.
    sure = beta == 0.0
    beta = np.where(sure, 1.0, beta)
    h_max = float(np.max(h))
    k_max = int(np.ceil(h_max + 12.0 * np.sqrt(h_max) + 40.0))
    # Accumulated term by term: a (size, K) array would be large for a
    # broadcast over many operating points.
    total = poisson.pmf(0, h)
    for k in range(1, k_max + 1):
        total = total + poisson.pmf(k, h) * nbinom.sf(k - 1, alpha, beta)
    return np.where(sure, 1.0, np.minimum(total, 1.0))


def _square_law_pd(S, pfa, model: _SignalModel) -> np.ndarray:
    """``P_D`` of the square-law detector for linear SNR ``S`` and false-alarm
    probability ``pfa`` (float arrays that broadcast). ``S = inf`` detects
    with certainty and is not evaluated."""
    S, pfa = np.broadcast_arrays(np.asarray(S, dtype=float),
                                 np.asarray(pfa, dtype=float))
    out = np.ones(S.shape)
    ok = np.isfinite(S)
    # A finite S near the float limit overflows the products below; the
    # overflowed values land where the models return 1.
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        out[ok] = _square_law_pd_finite(S[ok], pfa[ok], model)
    return out[()]


def _square_law_pd_finite(s, pfa, model: _SignalModel) -> np.ndarray:
    """:func:`_square_law_pd` on the entries where ``S`` is finite."""
    if s.size == 0:
        return s
    m = model.n_pulses
    h = gamma.isf(pfa, m)
    if model.fluctuation == 'deterministic':
        return _noncentral_sf(2.0 * h, 2 * m, 2.0 * m * s)
    if model.fluctuation == 'gaussian':
        return gamma.sf(h / (1.0 + s), m)
    if model.fluctuation == 'rician':
        g = cast(float, model.rice_ratio)
        p_c = s / (1.0 + 1.0 / g)
        p_i = s / (1.0 + g)
        return _noncentral_sf(2.0 * h / (p_i + 1.0), 2 * m,
                              2.0 * m * p_c / (p_i + 1.0))
    return _gamma_fluctuating_pd(s, h, model.alpha)


def square_law_detection_probability(
    snr_dB, pfa, *, fluctuation, n_pulses=1, rice_ratio_dB=None,
    scintillation_index=None,
) -> np.ndarray:
    """Return the detection probability of a square-law detector summing ``n_pulses`` samples.

    ``snr_dB`` is the SNR per sample at the squared-envelope detector, unit
    noise power; the signal fluctuates by one of four models.

    Parameters
    ----------
    snr_dB : float or array_like
        SNR per sample, dB, finite; broadcasts against ``pfa``.
    pfa : float or array_like
        Probability of false alarm, each in (0, 1).
    fluctuation : {'deterministic', 'gaussian', 'rician', 'gamma'}
        Signal model, matched in any case; no default, it is a claim about the
        signal.
    n_pulses : int, optional
        Samples ``M`` summed incoherently, at least 1; 1 for ``'gamma'``.
        Default is 1.
    rice_ratio_dB : float, optional
        Steady-to-fluctuating power ratio, dB, any sign; required by
        ``'rician'``, unused by the others. Default is None.
    scintillation_index : float, optional
        Variance of the signal intensity over its squared mean, above 0;
        required by ``'gamma'``, unused by the others. Default is None.

    Returns
    -------
    numpy.ndarray
        Detection probability, float64, the broadcast shape (a NumPy scalar
        for two scalars).

    Raises
    ------
    ConfigurationError
        ``choice.unknown`` (``fluctuation``),
        ``count.not_whole`` (``n_pulses``), ``fluctuation.parameter_missing``,
        ``fluctuation.single_pulse_only`` (``'gamma'`` with ``n_pulses > 1``),
        ``value.not_finite`` (``rice_ratio_dB``), ``value.not_positive``
        (``scintillation_index``), ``probability.out_of_range`` (``pfa``),
        ``value.not_finite`` and ``value.not_a_number`` (a bool, complex value or text) (``snr_dB``).

    Warns
    -----
    FallbackWarning
        ``rice_ratio_dB`` or ``scintillation_index`` given to a model that does
        not read it.

    See Also
    --------
    square_law_snr : Its inverse in ``snr_dB``.
    RocCurve : Holds ``P_D`` against ``P_F`` for a plot.

    Notes
    -----
    ``'gaussian'`` and the fluctuating part of ``'rician'`` are independent
    from sample to sample (Swerling 2); a signal that fluctuates slowly
    across the samples is not modelled.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.sonar import square_law_detection_probability
    >>> pd = square_law_detection_probability([5.0, 10.0, 15.0], 1e-4,
    ...                                       fluctuation='deterministic')
    >>> np.round(pd, 3).tolist()
    [0.052, 0.616, 1.0]
    """
    who = 'square_law_detection_probability'
    model = _signal_model(fluctuation, n_pulses, rice_ratio_dB,
                          scintillation_index, who)
    snr = require_real_array(snr_dB, f"{who}: snr_dB", parameter='snr_dB')
    require_finite(snr, f"{who}: snr_dB", parameter='snr_dB')
    pfa = require_probability(pfa, who, 'pfa')
    snr, pfa = np.broadcast_arrays(snr, pfa)
    with np.errstate(over='ignore'):
        S = 10.0 ** (snr / 10.0)
    return _square_law_pd(S, pfa, model)


def _solve_in_dB(f, low: float, high: float, *, who: str, what: str,
                 quantity: str = 'SNR') -> float:
    """Root of ``f`` (a function of ``quantity``, an SNR by default, in dB)
    in ``[low, high]``.

    ``f`` may increase or decrease. Where it is not finite at an end or has
    the same sign at both, there is no root in the window: a
    ``NumericsWarning`` and NaN.
    """
    f_low, f_high = f(low), f(high)
    if (np.isfinite(f_low) and np.isfinite(f_high)
            and f_low * f_high <= 0.0):
        return float(brentq(f, low, high, xtol=1e-10))
    warnings.warn(
        f"{who}: no {quantity} in [{low:g}, {high:g}] dB reaches {what}; "
        f"returning NaN.",
        NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return float('nan')


def square_law_snr(
    pd, pfa, *, fluctuation, n_pulses=1, rice_ratio_dB=None,
    scintillation_index=None,
) -> float:
    """Return the SNR per sample (dB) a square-law detector needs for ``pd`` at ``pfa``.

    The inverse of :func:`square_law_detection_probability`: closed form for
    ``'gaussian'``, root finding over -150 to 200 dB for the others.

    Parameters
    ----------
    pd : float
        Probability of detection, in (0, 1) and above ``pfa``.
    pfa : float
        Probability of false alarm, in (0, 1).
    fluctuation : {'deterministic', 'gaussian', 'rician', 'gamma'}
        Signal model, matched in any case; no default, it is a claim about the
        signal.
    n_pulses : int, optional
        Samples ``M`` summed incoherently, at least 1; 1 for ``'gamma'``.
        Default is 1.
    rice_ratio_dB : float, optional
        Steady-to-fluctuating power ratio, dB, any sign; required by
        ``'rician'``, unused by the others. Default is None.
    scintillation_index : float, optional
        Variance of the signal intensity over its squared mean, above 0;
        required by ``'gamma'``, unused by the others. Default is None.

    Returns
    -------
    float
        SNR per sample, dB; NaN when no SNR in the window reaches ``pd``.

    Raises
    ------
    ConfigurationError
        ``choice.unknown`` (``fluctuation``),
        ``count.not_whole`` (``n_pulses``), ``fluctuation.parameter_missing``,
        ``fluctuation.single_pulse_only`` (``'gamma'`` with ``n_pulses > 1``),
        ``value.not_finite`` (``rice_ratio_dB``), ``value.not_positive``
        (``scintillation_index``), ``probability.out_of_range`` (NaN included), ``operating_point.below_chance`` (``pd`` not above ``pfa``), ``value.not_a_number`` (a bool, complex value or text).

    Warns
    -----
    NumericsWarning
        No SNR in the window reaches ``pd``: NaN.
    FallbackWarning
        ``rice_ratio_dB`` or ``scintillation_index`` given to a model that does
        not read it.

    See Also
    --------
    albersheim_snr : The envelope-detector fit.
    detection_threshold_energy : The ``'gaussian'`` value from a band and a time.

    Examples
    --------
    >>> from uacpy.sonar import square_law_snr
    >>> round(square_law_snr(0.5, 1e-4, fluctuation='deterministic'), 2)
    9.4
    """
    who = 'square_law_snr'
    pd, pfa = require_operating_point(pd, pfa, who)
    model = _signal_model(fluctuation, n_pulses, rice_ratio_dB,
                          scintillation_index, who)
    if model.fluctuation == 'gaussian':
        snr = _exact_detection_threshold_dB(pd, pfa, model.n_pulses)
        if not np.isfinite(snr):
            warnings.warn(
                f"{who}: the Gamma quantiles give no positive SNR at "
                f"pd={pd:g}, pfa={pfa:g}, M={model.n_pulses}; returning NaN.",
                NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
            return float('nan')
        return float(snr)

    def excess(u):
        return float(_square_law_pd(10.0 ** (u / 10.0), pfa, model)) - pd

    return _solve_in_dB(
        excess, -150.0, 200.0, who=who,
        what=f"pd={pd:g} at pfa={pfa:g} for "
             f"fluctuation={model.fluctuation!r}")


# ---------------------------------------------------------------------------
# Clutter tails. The squared envelope has unit mean; a threshold is in dB re
# that mean, h = 10**(threshold_dB / 10) (Abraham, *Underwater Acoustic
# Signal Processing*, Fig. 7.9).
# ---------------------------------------------------------------------------

#: Order from which the Stirling remainder of ln Gamma is its series: four
#: terms leave under 2e-15 there, where the difference of ln Gamma and its
#: leading terms would lose ``nu*eps``.
_STIRLING_SERIES_FROM = 20.0


def _stirling_remainder(nu: float) -> float:
    """``ln Gamma(nu) - [(nu - 1/2)*ln(nu) - nu + ln(2*pi)/2]``, the
    remainder of Stirling's formula: the series
    ``1/(12nu) - 1/(360nu^3) + 1/(1260nu^5) - 1/(1680nu^7)`` from
    :data:`_STIRLING_SERIES_FROM` up, the difference itself below it."""
    if nu < _STIRLING_SERIES_FROM:
        return float(gammaln(nu) - ((nu - 0.5) * np.log(nu) - nu
                                    + 0.5 * np.log(2.0 * np.pi)))
    inv = 1.0 / nu
    inv2 = inv * inv
    return inv * (1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260
                                                     - inv2 / 1680)))


def _k_uniform_log_false_alarm(h: np.ndarray, nu: float) -> np.ndarray:
    """``ln P_f`` of unit-mean K clutter of shape ``nu`` at the positive
    finite thresholds ``h``, with ``K_nu`` from its uniform large-order
    expansion (NIST DLMF 10.41.4, through ``u2``):
    ``K_nu(nu*z) ~ sqrt(pi/(2nu)) * exp(-nu*eta) / (1 + z^2)^(1/4)
    * (1 - u1(p)/nu + u2(p)/nu^2)``, ``eta = s + ln(z/(1 + s))``,
    ``s = sqrt(1 + z^2)``, ``p = 1/s``, ``u1 = (3p - 5p^3)/24``,
    ``u2 = (81p^2 - 462p^4 + 385p^6)/1152``, at ``z = 2*sqrt(h/nu)``.

    Put into Abraham's Eq. 7.144, the powers of ``nu`` and ``ln Gamma(nu)``
    cancel down to the Stirling remainder ``r(nu)``
    (:func:`_stirling_remainder`), so that
    ``ln P_f = -nu*[d - ln(1 + d/2)] - ln(1 + z^2)/4 + ln(1 - u1/nu +
    u2/nu^2) - r(nu)`` with ``d = s - 1 = z^2/(1 + s)``: no term grows with
    ``nu``, which keeps the digits the terms of the form of Eq. 7.144 would
    cancel at a large shape (``ln P_f -> -h`` as ``nu`` grows). The
    first omitted term, ``u3``, is ``139/(51840 nu^3)`` relative at small
    ``z`` and smaller elsewhere.

    ``h/nu`` is held below 1e300: it passes that only where ``kve`` is NaN
    at an argument ``2*sqrt(nu*h)`` above about 1e9 (a shape below 1, a
    threshold past about 3000 dB), where ``P_f`` is 0.0 either way."""
    with np.errstate(over='ignore'):
        z2 = 4.0 * np.minimum(h / nu, 1e300)
    s = np.sqrt(1.0 + z2)
    d = z2 / (1.0 + s)
    p2 = 1.0 / (1.0 + z2)
    p = np.sqrt(p2)
    u1 = p * (3.0 - 5.0 * p2) / 24.0
    u2 = p2 * (81.0 - p2 * (462.0 - 385.0 * p2)) / 1152.0
    return (-nu * (d - np.log1p(0.5 * d)) - 0.25 * np.log1p(z2)
            + np.log1p((u2 / nu - u1) / nu) - _stirling_remainder(nu))


def _k_log_false_alarm(h, shape) -> np.ndarray:
    """``ln P_f`` of the K-distribution of unit mean intensity at the
    thresholds ``h`` (linear, re the mean) and shape ``alpha``, never above
    0: Abraham Eq. 7.144, through the scaled Bessel function
    ``kve``, and where that Bessel value is not finite (``K_alpha``
    overflows at a large shape and a small threshold; ``kve`` is NaN past
    an argument of about 1e9) the uniform large-order expansion of
    :func:`_k_uniform_log_false_alarm`. ``h = 0``
    is ``P_f = 1`` and ``h = inf`` is ``P_f = 0``."""
    h = np.asarray(h, dtype=float)
    alpha = float(shape)
    out = np.zeros(h.shape)
    out[np.isposinf(h)] = -np.inf
    live = (h > 0.0) & np.isfinite(h)
    if not live.any():
        return out
    hv = h[live]
    # ln(alpha*h) through the logarithms, so that the product neither
    # overflows nor underflows on its way into the Bessel argument.
    ln_x = np.log(alpha) + np.log(hv)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        z = 2.0 * np.exp(0.5 * ln_x)
        lnp = (np.log(2.0) - gammaln(alpha) + 0.5 * alpha * ln_x
               + np.log(kve(alpha, z)) - z)
    bad = ~np.isfinite(lnp)
    if bad.any():
        lnp[bad] = _k_uniform_log_false_alarm(hv[bad], alpha)
    out[live] = np.minimum(lnp, 0.0)
    return out


def k_distribution_false_alarm(threshold_dB, *, shape) -> np.ndarray:
    """Return the probability that K-distributed clutter exceeds a threshold.

    The false-alarm probability of the squared envelope in K clutter of unit
    mean intensity; ``shape`` to infinity is Rayleigh clutter, ``exp(-h)``.

    Parameters
    ----------
    threshold_dB : float or array_like
        Threshold, dB re the mean intensity, finite.
    shape : float
        Shape parameter ``alpha`` of the K-distribution, above 0 and finite.

    Returns
    -------
    numpy.ndarray
        False-alarm probability, the shape of ``threshold_dB`` (a NumPy float64
        scalar for a scalar).

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``shape``),
        ``value.not_finite`` and ``value.not_a_number`` (a bool, complex value or text) (``threshold_dB``).

    See Also
    --------
    k_distribution_threshold_dB : Its inverse.
    rayleigh_mixture_false_alarm : Another heavy-tailed clutter model.

    Examples
    --------
    >>> from uacpy.sonar import k_distribution_false_alarm
    >>> round(float(k_distribution_false_alarm(10.0, shape=1.0)), 6)
    0.005968
    """
    who = 'k_distribution_false_alarm'
    alpha = require_positive_finite_scalar(shape, who, 'shape')
    t = require_real_array(threshold_dB, f'{who}: threshold_dB',
                           parameter='threshold_dB')
    require_finite(t, f'{who}: threshold_dB', parameter='threshold_dB')
    with np.errstate(over='ignore'):
        h = 10.0 ** (t / 10.0)
    return np.exp(_k_log_false_alarm(h, alpha))[()]


def k_distribution_threshold_dB(pfa, *, shape) -> float:
    """Return the threshold (dB re the mean intensity) K clutter exceeds with probability ``pfa``.

    The inverse of :func:`k_distribution_false_alarm`, by root finding over
    -1000 to 1000 dB.

    Parameters
    ----------
    pfa : float
        Probability of false alarm, in (0, 1).
    shape : float
        Shape parameter of the K-distribution, above 0 and finite.

    Returns
    -------
    float
        Threshold, dB re the mean intensity; NaN when none in the window
        reaches ``pfa``.

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``value.not_a_number`` (a bool, complex value or text) (``pfa``), ``value.not_positive``, ``value.not_finite``
        (``shape``).

    Warns
    -----
    NumericsWarning
        No threshold in the window reaches ``pfa``: NaN.

    See Also
    --------
    k_distribution_false_alarm : The model it inverts.

    Examples
    --------
    >>> from uacpy.sonar import k_distribution_threshold_dB
    >>> round(k_distribution_threshold_dB(1e-4, shape=1.0), 2)
    14.53
    """
    who = 'k_distribution_threshold_dB'
    alpha = require_positive_finite_scalar(shape, who, 'shape')
    pfa = require_probability_scalar(pfa, who, 'pfa')
    ln_pf = float(np.log(pfa))

    def excess(t):
        return float(_k_log_false_alarm(
            np.asarray(10.0 ** (t / 10.0)), alpha)) - ln_pf

    return _solve_in_dB(excess, -1000.0, 1000.0, who=who,
                        what=f"pfa={pfa:g} at shape={alpha:g}",
                        quantity='threshold')


def lognormal_false_alarm(threshold_dB, *, sigma_dB) -> np.ndarray:
    """Return the probability that log-normal clutter exceeds a threshold.

    The intensity has unit mean and its logarithm is normal, of standard
    deviation ``sigma_dB`` in dB.

    Parameters
    ----------
    threshold_dB : float or array_like
        Threshold, dB re the mean intensity, finite.
    sigma_dB : float
        Standard deviation of the intensity, dB, above 0 and finite.

    Returns
    -------
    numpy.ndarray
        False-alarm probability, the shape of ``threshold_dB`` (a NumPy float64
        scalar for a scalar).

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``sigma_dB``),
        ``value.not_finite`` and ``value.not_a_number`` (a bool, complex value or text) (``threshold_dB``).

    See Also
    --------
    lognormal_threshold_dB : Its inverse.

    Examples
    --------
    >>> from uacpy.sonar import lognormal_false_alarm
    >>> round(float(lognormal_false_alarm(10.0, sigma_dB=5.6)), 4)
    0.0075
    """
    who = 'lognormal_false_alarm'
    sigma = require_positive_finite_scalar(sigma_dB, who, 'sigma_dB', ' dB')
    t = require_real_array(threshold_dB, f'{who}: threshold_dB',
                           parameter='threshold_dB')
    require_finite(t, f'{who}: threshold_dB', parameter='threshold_dB')
    s = sigma * np.log(10.0) / 10.0
    ln_h = t * (np.log(10.0) / 10.0)
    with np.errstate(over='ignore'):
        out = norm.sf(ln_h / s + 0.5 * s)
    return np.asarray(out, dtype=float)[()]


def lognormal_threshold_dB(pfa, *, sigma_dB) -> float:
    """Return the threshold (dB re the mean) log-normal clutter exceeds with probability ``pfa``.

    The inverse of :func:`lognormal_false_alarm`, in closed form.

    Parameters
    ----------
    pfa : float
        Probability of false alarm, in (0, 1).
    sigma_dB : float
        Standard deviation of the intensity, dB, above 0 and finite.

    Returns
    -------
    float
        Threshold, dB re the mean intensity; ``-inf`` where it lies below the
        float range (``sigma_dB`` beyond about 1e153).

    Raises
    ------
    ConfigurationError
        ``probability.out_of_range`` (NaN included), ``value.not_a_number`` (a bool, complex value or text) (``pfa``), ``value.not_positive``, ``value.not_finite``
        (``sigma_dB``).

    See Also
    --------
    lognormal_false_alarm : The model it inverts.

    Examples
    --------
    >>> from uacpy.sonar import lognormal_threshold_dB
    >>> round(lognormal_threshold_dB(1e-4, sigma_dB=5.6), 2)
    17.22
    """
    who = 'lognormal_threshold_dB'
    sigma = require_positive_finite_scalar(sigma_dB, who, 'sigma_dB', ' dB')
    pfa = require_probability_scalar(pfa, who, 'pfa')
    s = np.float64(sigma) * np.log(10.0) / 10.0
    with np.errstate(over='ignore'):
        return float((10.0 / np.log(10.0))
                     * (s * norm.isf(pfa) - 0.5 * s * s))


def _mixture_parameters(weights, powers_dB, who: str):
    """Validated ``(weights, ln of the component intensities)`` of a Rayleigh
    mixture, the intensities scaled so that the mixture has unit mean. The
    logarithm keeps powers thousands of dB apart representable."""
    w = require_real_array(weights, f'{who}: weights', parameter='weights')
    p = require_real_array(powers_dB, f'{who}: powers_dB',
                           parameter='powers_dB')
    if w.ndim != 1 or p.ndim != 1 or w.shape != p.shape:
        raise ConfigurationError(
            f"{who}: weights and powers_dB must be 1-D arrays of one "
            f"length; got shapes {w.shape} and {p.shape}.",
            code='weights.shapes_differ', parameter='weights')
    require_finite(p, f'{who}: powers_dB', parameter='powers_dB')
    require_non_negative(w, f'{who}: weights', parameter='weights')
    if not abs(float(w.sum()) - 1.0) <= 1e-9:
        raise ConfigurationError(
            f"{who}: weights must sum to 1; got {float(w.sum())!r}.",
            code='weights.not_normalised', parameter='weights')
    keep = w > 0.0
    w, p = w[keep], p[keep]
    ln_lam = (p - p.max()) * (np.log(10.0) / 10.0)
    return w, ln_lam - float(logsumexp(ln_lam, b=w))


def rayleigh_mixture_false_alarm(threshold_dB, *, weights,
                                 powers_dB) -> np.ndarray:
    """Return the probability that a mixture of Rayleigh clutter exceeds a threshold.

    ``P_f = Σ w_i exp(-h/λ_i)``, the intensities ``λ_i`` scaled so the mixture
    has unit mean; ``h`` is re the mixture's mean, not a component's.

    Parameters
    ----------
    threshold_dB : float or array_like
        Threshold, dB re the mixture's mean intensity, finite.
    weights : array_like
        Component weights, 1-D, non-negative and finite, summing to 1 within
        1e-9; a zero weight drops its component.
    powers_dB : array_like
        Component mean intensities, dB, finite, one per weight; only their
        differences matter.

    Returns
    -------
    numpy.ndarray
        False-alarm probability, the shape of ``threshold_dB`` (a NumPy float64
        scalar for a scalar).

    Raises
    ------
    ConfigurationError
        ``weights.shapes_differ`` (not 1-D of one length),
        ``weights.not_normalised``, ``value.negative`` (a weight),
        ``value.not_finite``, ``value.not_a_number``, and those two for ``threshold_dB``.

    See Also
    --------
    rayleigh_mixture_threshold_dB : Its inverse.
    k_distribution_false_alarm : The K-distributed clutter model.

    Examples
    --------
    >>> from uacpy.sonar import rayleigh_mixture_false_alarm
    >>> p = rayleigh_mixture_false_alarm(10.0, weights=[0.9, 0.1],
    ...                                  powers_dB=[0.0, 10.0])
    >>> round(float(p), 5)
    0.01496
    """
    who = 'rayleigh_mixture_false_alarm'
    w, ln_lam = _mixture_parameters(weights, powers_dB, who)
    t = require_real_array(threshold_dB, f'{who}: threshold_dB',
                           parameter='threshold_dB')
    require_finite(t, f'{who}: threshold_dB', parameter='threshold_dB')
    ln_h = t * (np.log(10.0) / 10.0)
    out = np.zeros(t.shape)
    for wi, ln_li in zip(w, ln_lam):
        with np.errstate(over='ignore'):
            out = out + wi * np.exp(-np.exp(ln_h - ln_li))
    return np.asarray(out, dtype=float)[()]


def rayleigh_mixture_threshold_dB(pfa, *, weights, powers_dB) -> float:
    """Return the threshold (dB re the mean) a Rayleigh mixture exceeds with probability ``pfa``.

    The inverse of :func:`rayleigh_mixture_false_alarm`, by root finding.

    Parameters
    ----------
    pfa : float
        Probability of false alarm, in (0, 1).
    weights : array_like
        Component weights, 1-D, non-negative and finite, summing to 1 within
        1e-9; a zero weight drops its component.
    powers_dB : array_like
        Component mean intensities, dB, finite, one per weight; only their
        differences matter.

    Returns
    -------
    float
        Threshold, dB re the mixture's mean intensity.

    Raises
    ------
    ConfigurationError
        ``weights.shapes_differ`` (not 1-D of one length),
        ``weights.not_normalised``, ``value.negative`` (a weight),
        ``value.not_finite``, ``value.not_a_number``, ``probability.out_of_range`` (NaN included), ``value.not_a_number`` (a bool, complex value or text) (``pfa``).

    See Also
    --------
    rayleigh_mixture_false_alarm : The model it inverts.

    Examples
    --------
    >>> from uacpy.sonar import rayleigh_mixture_threshold_dB
    >>> round(rayleigh_mixture_threshold_dB(1e-4, weights=[0.9, 0.1],
    ...                                     powers_dB=[0.0, 10.0]), 2)
    15.61
    """
    who = 'rayleigh_mixture_threshold_dB'
    w, ln_lam = _mixture_parameters(weights, powers_dB, who)
    pfa = require_probability_scalar(pfa, who, 'pfa')
    ln_pf = float(np.log(pfa))

    def excess(u):
        # u = ln h: the root is found in log h so that thresholds hundreds of
        # dB apart neither overflow nor underflow the bracket.
        with np.errstate(over='ignore'):
            return float(logsumexp(-np.exp(u - ln_lam), b=w)) - ln_pf

    # exp(-h/lam_min) <= P_f(h) <= exp(-h/lam_max), so the root lies in
    # [-lam_min*ln(pfa), -lam_max*ln(pfa)]; the factors 1/2 and 2 keep the
    # signs strict when the components are (nearly) equal.
    ln_neg = np.log(-ln_pf)
    lo = np.log(0.5) + ln_lam.min() + ln_neg
    hi = np.log(2.0) + ln_lam.max() + ln_neg
    u = brentq(excess, lo, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps,
               maxiter=500)
    return float(u * 10.0 / np.log(10.0))
