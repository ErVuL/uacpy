"""Power-delay-profile statistics of a channel: :func:`rms_delay_spread`,
:func:`energy_support`, the coherence bandwidth
(:func:`coherence_bandwidth`, its ``k`` named in
:data:`COHERENCE_BANDWIDTH_FACTORS`) and the
:func:`channel_regime` verdict they add up to; and the frequency grid a
synthesis of the profile needs (:func:`synthesis_band`), with what a record
too short for it folds (:func:`_fold_notice`, the notice the synthesis
methods give).
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Optional

import numpy as np
from uacpy.core._export import CarrierExport
from uacpy.core._repr import FieldsRepr
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
)
from uacpy.core._validate import require_positive, require_positive_finite_scalar
from uacpy.core._warn_frames import USER_FRAME_SKIP


# ──────────────────────────────────────────────────────────────────────
# Power delay profile
#
# A power delay profile is a list of delays and the power arriving at each.
# It comes from a model's arrival list, from a chirp sounding, from a
# measured channel in a file — these functions ask nothing about which.
# `Arrivals` supplies its own delays and absorption-corrected powers and
# wraps each of them.
# ──────────────────────────────────────────────────────────────────────

#: ``k`` of ``1 / (k tau_rms)``. ``inverse_spread`` is what the underwater
#: acoustics sources state (APL-UW TR 9407 sect. II.7.b p. II-32; Abraham
#: sect. 8.8.1); the Rappaport correlation rules (*Wireless
#: Communications*, 2nd ed., sect. 5.4.3, eqs 5.39-5.40, a radio-channel
#: text) are options and not the default.
COHERENCE_BANDWIDTH_FACTORS = {'inverse_spread': 1.0,
                               'rappaport_0.5': 5.0,
                               'rappaport_0.9': 50.0}

#: The convention :func:`coherence_bandwidth` and :func:`channel_regime`
#: take when neither ``convention`` nor ``factor`` is given (see
#: :func:`coherence_bandwidth` for its sources).
_DEFAULT_COHERENCE_CONVENTION = 'inverse_spread'

#: Headroom :func:`synthesis_band` puts on a derived window when ``margin``
#: is unset (uacpy guidance; see its docstring for what it buys).
_SYNTHESIS_MARGIN = 1.2


@dataclass(frozen=True)
class ChannelRegime(FieldsRepr, CarrierExport):
    """Verdict of :func:`channel_regime` for one symbol rate.

    ``to_dict`` / ``from_dict`` go through the constructor; ``to_xarray`` /
    ``to_netcdf`` store the fields as JSON.

    Parameters
    ----------
    coherence_bandwidth : float
        Coherence bandwidth, Hz.
    signal_bandwidth : float
        ``(1 + rolloff) * symbol_rate``, Hz.
    rms_delay_spread : float
        Rms delay spread, s.
    symbol_duration : float
        One symbol period, s.
    frequency_selective : bool
        ``signal_bandwidth > coherence_bandwidth``.
    isi_symbols : float
        Rms delay spread in symbol periods, a width, not the span an
        equaliser covers.
    convention : str
        The ``k`` judged under, by name or as ``'factor=k'``.

    See Also
    --------
    channel_regime : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> r = sig.channel_regime([0.0, 0.002], [1.0, 1.0], 2000.0)
    >>> r.frequency_selective, r.isi_symbols, r.convention
    (True, 2.0, 'inverse_spread')
    """
    _REPR_UNITS = {'coherence_bandwidth': 'Hz', 'signal_bandwidth': 'Hz',
                   'rms_delay_spread': 's', 'symbol_duration': 's'}

    coherence_bandwidth: float
    signal_bandwidth: float
    rms_delay_spread: float
    symbol_duration: float
    frequency_selective: bool
    isi_symbols: float
    convention: str

    def __str__(self) -> str:
        verdict = ("frequency-selective" if self.frequency_selective
                   else "frequency-flat")
        sign = ">" if self.frequency_selective else "<="
        return (f"{verdict}: signal {self.signal_bandwidth:g} Hz {sign} "
                f"coherence {self.coherence_bandwidth:g} Hz "
                f"[{self.convention}] (rms delay spread "
                f"{self.rms_delay_spread:g} s = {self.isi_symbols:g} "
                f"symbols of {self.symbol_duration:g} s)")


def _profile(delays, powers, who):
    """The two arrays every function below takes, checked once."""
    delays = np.asarray(delays, dtype=float).ravel()
    power = np.asarray(powers, dtype=float).ravel()
    if delays.size != power.size:
        raise ConfigurationError(
            f"{who}: delays and powers must have the same length; got "
            f"{delays.size} and {power.size}.")
    if np.any(power < 0.0):
        raise ConfigurationError(
            f"{who}: powers must be non-negative — this is a POWER delay "
            f"profile, so pass |a|**2, not the complex amplitudes.")
    return delays, power


def rms_delay_spread(delays, powers) -> float:
    """Energy-weighted rms spread of a power delay profile ``(delays, powers)``, s.

    The second central moment; unlike ``ptp(delays)``, a faint late straggler
    barely moves it.

    Parameters
    ----------
    delays : array_like
        Arrival delays, s, in any order.
    powers : array_like
        Power at each delay, non-negative (``|a|**2``), any scale.

    Returns
    -------
    float
        Seconds; 0.0 for one arrival or no energy, NaN for a non-finite
        delay or power.

    Raises
    ------
    ConfigurationError
        Without a code: delays and powers of two lengths, a negative
        power.

    See Also
    --------
    energy_support : The span holding a share of the energy.
    coherence_bandwidth : Its reciprocal, with a constant.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> sig.rms_delay_spread([0.0, 0.002], [1.0, 1.0])
    0.001
    """
    return _rms_delay_spread(delays, powers)


def _rms_delay_spread(delays, powers, *,
                     who: str = "rms_delay_spread") -> float:
    """:func:`rms_delay_spread` reporting its refusals as ``who``."""
    delays, power = _profile(delays, powers, who)
    total = float(power.sum())
    if delays.size < 2 or total <= 0.0:
        return 0.0
    weights = power / total
    mean = float((weights * delays).sum())
    return float(np.sqrt((weights * (delays - mean) ** 2).sum()))


def energy_support(delays, powers, fraction: float = 0.999) -> float:
    """Delay span holding ``fraction`` of a power delay profile's energy, s, from the first arrival.

    The window a synthesis needs, which neither ``ptp(delays)`` nor
    :func:`rms_delay_spread` gives.

    Parameters
    ----------
    delays : array_like
        Arrival delays, s, in any order.
    powers : array_like
        Power at each delay, non-negative (``|a|**2``), any scale.
    fraction : float, optional
        Share of the energy held, in ``(0, 1]``; 1.0 is the peak-to-peak
        span. Default is 0.999.

    Returns
    -------
    float
        Seconds; 0.0 for one arrival or no energy, NaN for a non-finite
        delay or power.

    Raises
    ------
    ConfigurationError
        Without a code: ``fraction`` outside ``(0, 1]``, delays and powers of two lengths, a negative
        power.

    See Also
    --------
    synthesis_band : Sizes a record from it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> sig.energy_support([0.0, 0.002, 1.0], [1.0, 1.0, 1e-6])
    0.002
    """
    return _energy_support(delays, powers, fraction)


def _energy_support(delays, powers, fraction: float = 0.999, *,
                   who: str = "energy_support") -> float:
    """:func:`energy_support` reporting its refusals as ``who``."""
    fraction = float(fraction)
    if not 0.0 < fraction <= 1.0:
        raise ConfigurationError(
            f"{who}: fraction={fraction:g} is not a share of the energy. "
            f"Pass 0 < fraction <= 1 (1.0 spans every arrival, i.e. the "
            f"peak-to-peak delay).")
    delays, power = _profile(delays, powers, who)
    if delays.size < 2:
        return 0.0
    if not (np.all(np.isfinite(delays)) and np.all(np.isfinite(power))):
        return float('nan')
    total = float(power.sum())
    if total <= 0.0:
        return 0.0
    order = np.argsort(delays)
    delays = delays[order]
    # The cumulative share is monotone, so the first entry at or above the
    # target is the last arrival that has to fit. Rounding can leave the
    # final entry a hair under 1.0, which would put the index one past the
    # end, so clamp it.
    cumulative = np.cumsum(power[order]) / total
    cut = min(int(np.searchsorted(cumulative, fraction, side='left')),
              delays.size - 1)
    return float(delays[cut] - delays[0])


def _fold_notice(delays, powers, record: float, *, who: str, remediation: str,
                first=None) -> Optional[str]:
    """What a ``record``-second synthesis record folds, as text, or ``None``.

    ``delays`` and ``powers`` are per arrival. ``first`` is where each
    arrival's record starts — one value, or one per arrival when several
    receiver cells share a record and each starts at its own earliest
    arrival — and defaults to the earliest delay. An inverse FFT is
    circular, so an arrival later than ``first + record`` is not dropped:
    it lands back on the early part of the trace, where it reads as an
    extra early path. The level it returns at is the one number that says
    whether that matters, so it is stated rather than left to be discovered
    in the trace; ``who`` names the caller and ``remediation`` its way out.
    ``None`` when nothing folds, and for fewer than two arrivals or a
    non-finite delay.

    Parameters
    ----------
    delays : array_like
        Arrival delays (s).
    powers : array_like
        Arrival powers.
    record : float
        Record length (s) of the synthesis.
    who : str
        Name of the caller, opening the text.
    remediation : str
        The caller's way out, closing the text.
    first : float or array_like, optional
        Where each record starts (s); ``None`` is the earliest delay.
    """
    delays = np.asarray(delays, dtype=float).ravel()
    power = np.asarray(powers, dtype=float).ravel()
    if delays.size < 2 or not np.all(np.isfinite(delays)):
        return None
    start = (float(delays.min()) if first is None
             else np.asarray(first, dtype=float))
    folded = delays > start + record
    if not folded.any():
        return None
    total = float(power.sum())
    share = float(power[folded].sum()) / total if total > 0.0 else 0.0
    level = (f"{10.0 * np.log10(share):.0f} dB" if share > 0.0
             else "no measurable level")
    return (f"{who}: a {record:g} s record does not reach the last arrival "
            f"at {float(delays.max()):g} s, so the {int(folded.sum())} "
            f"arrival(s) past its end fold back onto the early trace at "
            f"{level} relative to the whole. {remediation}")


def synthesis_band(delays, powers, *, bandwidth: float, fc: float,
                   output_duration: Optional[float] = None,
                   energy_fraction: Optional[float] = None,
                   margin: Optional[float] = None,
                   t_start: Optional[str] = None,
                   reduction_speed: Optional[float] = None,
                   ranges=None) -> np.ndarray:
    """Frequency grid over ``fc +- bandwidth/2`` whose record ``1/df`` holds a power delay profile un-aliased.

    The record is ``output_duration`` when given, else the
    :func:`energy_support` of ``energy_fraction`` times ``margin``, never
    shorter than ``1/bandwidth``.

    Parameters
    ----------
    delays : array_like
        Arrival delays, s, in any order.
    powers : array_like
        Power at each delay, non-negative (``|a|**2``), any scale.
    bandwidth : float
        Width of the band, Hz.
    fc : float
        Centre frequency, Hz; the band starts above 0 Hz.
    output_duration : float, optional
        The record, s, stated; refused with ``energy_fraction``. Default is
        None: derived.
    energy_fraction : float, optional
        Share of the energy the derived record holds. Default is None: 0.999.
    margin : float, optional
        Headroom on the derived span, at least 1; 2 or more for an energy
        product. Default is None: 1.2.
    t_start : {None, 'reduced'}, optional
        None: one record every arrival shares. ``'reduced'``: each range its
        own record on ``t - |r|/c``. Default is None.
    reduction_speed : float, optional
        The ``c`` of ``'reduced'``, m/s, required there. Default is None.
    ranges : array_like, optional
        Receiver range of each delay, m, required with ``'reduced'``. Default
        is None.

    Returns
    -------
    ndarray
        Ascending frequencies, Hz, ``max(ceil(bandwidth*record) + 1, 2)`` of
        them.

    Raises
    ------
    ConfigurationError
        ``value.complex``, ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: a band reaching 0 Hz,
        ``output_duration`` with ``energy_fraction``, a ``margin`` below 1, a
        non-finite profile without ``output_duration``, an unknown
        ``t_start``, ``'reduced'`` without ``reduction_speed`` or one range
        per delay, ``energy_fraction`` outside ``(0, 1]``, delays and powers of two lengths, a negative
        power.

    Warns
    -----
    FallbackWarning
        ``margin`` with ``output_duration``, or ``reduction_speed`` or
        ``ranges`` with ``t_start=None``: not used.
    NumericsWarning
        A record that does not reach the last arrival: how many fold back,
        at what level.

    See Also
    --------
    energy_support : The span it derives.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> f = sig.synthesis_band([0.0, 0.002], [1.0, 1.0], bandwidth=1000.0,
    ...                        fc=2000.0)
    >>> f.size, float(f[0]), float(f[-1])
    (4, 1500.0, 2500.0)
    """
    return _synthesis_band(
        delays,
        powers,
        bandwidth=bandwidth,
        fc=fc,
        output_duration=output_duration,
        energy_fraction=energy_fraction,
        margin=margin,
        t_start=t_start,
        reduction_speed=reduction_speed,
        ranges=ranges)


def _synthesis_band(delays, powers, *, bandwidth: float, fc: float,
                   output_duration: Optional[float] = None,
                   energy_fraction: Optional[float] = None,
                   margin: Optional[float] = None,
                   t_start: Optional[str] = None,
                   reduction_speed: Optional[float] = None,
                   ranges=None,
                   who: str = "synthesis_band") -> np.ndarray:
    """:func:`synthesis_band` reporting its refusals as ``who``.

    With ``t_start='reduced'`` the delays are reduced to ``τ − |r|/c``
    (:func:`_reduced_delays`), the delays of a record that runs with range
    (Jensen et al., *Computational Ocean Acoustics*, sect. 8.2.1.3,
    eq. 8.15), whose start is the reduced time 0 less the lead
    :func:`~uacpy.acoustic_signal._synthesis.record_lead` places before
    it. The derived window then spans from that anchor and the record also
    holds the lead."""
    delays, running_window = _reduced_delays(delays, t_start,
                                             reduction_speed, ranges, who)
    bandwidth = float(bandwidth)
    require_positive(bandwidth, f"{who} bandwidth", hint="Hz")
    fc = float(fc)
    require_positive(fc, f"{who} fc", hint="Hz")
    # A positive centre and a positive width still describe a band that
    # runs through 0 Hz into negative frequency when the width exceeds
    # twice the centre, and a model run on it returns an H that is not
    # conjugate-symmetric, which an IFFT turns into a complex trace.
    if fc - bandwidth / 2.0 <= 0.0:
        raise ConfigurationError(
            f"{who}: a {bandwidth:g} Hz band centred on "
            f"{fc:g} Hz starts at "
            f"{fc - bandwidth / 2.0:g} Hz, at or below 0 Hz — there "
            f"is no field to synthesise there. Narrow bandwidth= below "
            f"{2.0 * fc:g} Hz, or pass fc= high enough to carry "
            f"the band.")
    if output_duration is not None and energy_fraction is not None:
        raise ConfigurationError(
            f"{who}: output_duration= and energy_fraction= are "
            "two answers to one question — how long the record has to "
            "be. Pass output_duration= (s) to state the window, or "
            "energy_fraction= to derive it from these arrivals.")
    if output_duration is not None:
        record = float(output_duration)
        require_positive(record, f"{who} output_duration", hint="s")
        if margin is not None:
            warnings.warn(
                f"{who}: margin={margin!r} is headroom on a derived window, "
                f"and output_duration={output_duration!r} states the window, "
                f"so margin is not used.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    else:
        margin = _SYNTHESIS_MARGIN if margin is None else float(margin)
        if margin < 1.0:
            raise ConfigurationError(
                f"{who}: margin={margin:g} would size "
                f"the record SHORTER than the span it has to hold, which "
                f"is the aliasing this function exists to prevent. Pass "
                f"margin >= 1 (1.2 leaves the last arrival inside the "
                f"window off the final sample).")
        anchored = (np.append(np.asarray(delays, dtype=float).ravel(), 0.0)
                    if running_window else delays)
        support = _energy_support(
            anchored,
            np.append(np.asarray(powers, dtype=float).ravel(), 0.0)
            if running_window else powers,
            0.999 if energy_fraction is None else energy_fraction, who=who)
        if not np.isfinite(support):
            raise ConfigurationError(
                f"{who}: these arrivals carry a "
                "non-finite delay or amplitude, so the span they occupy "
                "is undefined and no window can be derived from them. "
                "Pass output_duration= (s) to state one.")
        span = margin * support
        if running_window:
            span = _running_record(span, bandwidth)
        # A single arrival spans no time, and a grid still needs two
        # points to define a spacing: fall back to the shortest record
        # that holds it.
        record = max(span, 1.0 / bandwidth)
    delays = np.asarray(delays, dtype=float).ravel()
    if delays.size >= 2 and np.all(np.isfinite(delays)):
        start = None
        span = float(delays.max() - delays.min())
        if running_window:
            from uacpy.acoustic_signal._synthesis import record_lead
            start = -record_lead(record, bandwidth)
            span = _running_record(float(delays.max()), bandwidth)
        notice = _fold_notice(
            delays, powers, record, who=who, first=start,
            remediation=(f"Pass energy_fraction=1.0 (or output_duration="
                         f"{span:g}) to hold "
                    f"every arrival, or drop the tail arrivals before "
                    f"sizing the band rather than folding them."))
        if notice is not None:
            warnings.warn(notice, NumericsWarning,
                          skip_file_prefixes=USER_FRAME_SKIP)
    n_freq = max(int(np.ceil(bandwidth * record)) + 1, 2)
    return np.linspace(fc - bandwidth / 2.0,
                       fc + bandwidth / 2.0, n_freq)


def _reduced_delays(delays, t_start, reduction_speed, ranges, who: str):
    """``(delays, running_window)`` of :func:`synthesis_band`'s ``t_start``:
    the delays as given for ``None`` (one shared record; a
    ``reduction_speed`` or ``ranges`` given then is not used and said so),
    ``τ − |r|/c`` for ``'reduced'``, which needs the speed and one range per
    delay. Another ``t_start`` is refused."""
    if t_start is None:
        unused = ([] if reduction_speed is None
                  else [f"reduction_speed={reduction_speed!r}"])
        if ranges is not None:
            unused.append("ranges=")
        if unused:
            several = len(unused) > 1
            warnings.warn(
                f"{who}: {' and '.join(unused)} "
                f"{'are' if several else 'is'} for t_start='reduced', and "
                f"t_start=None budgets one shared record, which no speed "
                f"reduces, so {'they are' if several else 'it is'} not "
                f"used.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        return delays, False
    if t_start != 'reduced':
        raise ConfigurationError(
            f"{who}: t_start must be None (one shared record) or "
            f"'reduced' (each range its own record on the reduced time); "
            f"got {t_start!r}.")
    if reduction_speed is None:
        raise ConfigurationError(
            f"{who}: t_start='reduced' budgets the records on the reduced "
            f"time t − |r|/c and needs that c.",
            remediation="Pass reduction_speed= (m/s): the speed the "
                        "synthesised field is reduced by (its "
                        "Field.reduction_speed: the fastest speed its run "
                        "stamps, for Bellhop the environment's fastest "
                        "water sound speed).")
    speed = require_positive_finite_scalar(reduction_speed, who,
                                           "reduction_speed", " m/s")
    tau = np.asarray(delays, dtype=float).ravel()
    distance = (None if ranges is None
                else np.abs(np.asarray(ranges, dtype=float).ravel()))
    if distance is None or distance.shape != tau.shape:
        raise ConfigurationError(
            f"{who}: t_start='reduced' reduces each delay by its receiver "
            f"range, and needs one range per delay ({tau.size}); got "
            f"{'none' if distance is None else distance.size}.",
            remediation="Pass ranges= (m), the receiver range of each "
                        "arrival.")
    return tau - distance / speed, True


def _running_record(span: float, bandwidth: float) -> float:
    """The least record ``T`` (s) of a running window that holds ``span``
    seconds after its anchor. The record opens
    :func:`~uacpy.acoustic_signal._synthesis.record_lead` before the
    anchor — the larger of ``RECORD_LEAD_FRACTION·T`` and
    ``RECORD_ONSET_BANDWIDTHS/bandwidth``, never more than ``T/2`` — so
    ``T − lead(T) >= span`` takes the larger of the two forms below."""
    from uacpy.acoustic_signal._synthesis import (RECORD_LEAD_FRACTION,
                                                  RECORD_ONSET_BANDWIDTHS)
    return max(span / (1.0 - RECORD_LEAD_FRACTION),
               span + RECORD_ONSET_BANDWIDTHS / bandwidth)


def _coherence_factor(convention, factor, *, who: str) -> float:
    """The ``k`` of ``1 / (k tau_rms)``: ``factor`` when given (any finite
    ``k > 0``), else the named convention's in
    :data:`COHERENCE_BANDWIDTH_FACTORS` (unset:
    :data:`_DEFAULT_COHERENCE_CONVENTION`); both given are two answers to
    one question and refused. Refusals name ``who``."""
    if factor is not None and convention is not None:
        raise ConfigurationError(
            f"{who}: convention={convention!r} and factor={factor!r} are two "
            f"answers to one question — the k of 1 / (k * tau_rms).",
            remediation="Pass convention= for a named k, or factor= for any "
                        "other k > 0, not both.")
    if factor is not None:
        return require_positive_finite_scalar(
            factor, who, "factor",
            why=" It is the k of 1 / (k * tau_rms).")
    if convention is None:
        convention = _DEFAULT_COHERENCE_CONVENTION
    try:
        return COHERENCE_BANDWIDTH_FACTORS[convention]
    except KeyError:
        raise ConfigurationError(
            f"{who}: convention must be one of "
            f"{sorted(COHERENCE_BANDWIDTH_FACTORS)} (1/tau_rms, "
            f"1/(5 tau_rms), 1/(50 tau_rms)), or pass factor=k for "
            f"1/(k tau_rms); got {convention!r}.") from None


def coherence_bandwidth(delays, powers, *,
                        convention: Optional[str] = None,
                        factor=None) -> float:
    """Bandwidth over which a channel's transfer function stays correlated, ``1/(k*tau_rms)`` Hz.

    ``tau_rms`` is the :func:`rms_delay_spread`; ``inf`` for one arrival.

    Parameters
    ----------
    delays : array_like
        Arrival delays, s, in any order.
    powers : array_like
        Power at each delay, non-negative (``|a|**2``), any scale.
    convention : {'inverse_spread', 'rappaport_0.5', 'rappaport_0.9'}, optional
        Named ``k``: 1, 5 or 50. Default is None: ``'inverse_spread'``.
    factor : float, optional
        An explicit ``k > 0``, not with ``convention``. Default is None.

    Returns
    -------
    float
        Hz; ``inf`` with no spread, NaN when the spread is.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number`` (``factor``); without a code: ``convention`` with
        ``factor``, an unknown convention, delays and powers of two lengths, a negative
        power.

    See Also
    --------
    channel_regime : Compares it with a modem's band.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> sig.coherence_bandwidth([0.0, 0.002], [1.0, 1.0])
    1000.0
    """
    return _coherence_bandwidth(
        delays,
        powers,
        convention=convention,
        factor=factor)


def _coherence_bandwidth(delays, powers, *,
                        convention: Optional[str] = None,
                        factor=None, who: str = "coherence_bandwidth"
                        ) -> float:
    """:func:`coherence_bandwidth` reporting its refusals as ``who``."""
    k = _coherence_factor(convention, factor, who=who)
    return _coherence_from_spread(_rms_delay_spread(delays, powers, who=who),
                                  k)


def _coherence_from_spread(spread: float, k: float) -> float:
    """``1/(k·spread)``: NaN for an undefined spread, infinite for none."""
    if not np.isfinite(spread):
        return float('nan')
    if spread <= 0.0:
        return float('inf')
    return 1.0 / (k * spread)


def channel_regime(delays, powers, symbol_rate: float, *,
                   convention: Optional[str] = None, factor=None,
                   rolloff: float = 0.25) -> ChannelRegime:
    """Whether a modem at ``symbol_rate`` sees a power delay profile as flat or frequency-selective.

    Selective when ``(1 + rolloff) * symbol_rate`` exceeds the
    :func:`coherence_bandwidth`.

    Parameters
    ----------
    delays : array_like
        Arrival delays, s, in any order.
    powers : array_like
        Power at each delay, non-negative (``|a|**2``), any scale.
    symbol_rate : float
        Symbol rate, Bd.
    convention : str, optional
        As on :func:`coherence_bandwidth`. Default is None:
        ``'inverse_spread'``.
    factor : float, optional
        As on :func:`coherence_bandwidth`. Default is None.
    rolloff : float, optional
        Excess bandwidth of the pulse, in ``[0, 1]``; 0 is the Nyquist
        bandwidth. Default is 0.25.

    Returns
    -------
    ChannelRegime
        The verdict and the quantities behind it.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite``, ``value.not_a_number``; without a code: ``rolloff`` outside ``[0, 1]``,
        ``convention`` with ``factor``, an unknown convention,
        delays and powers of two lengths, a negative
        power.

    See Also
    --------
    ChannelRegime : The result.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> sig.channel_regime([0.0, 0.002], [1.0, 1.0], 2000.0).frequency_selective
    True
    """
    return _channel_regime(
        delays,
        powers,
        symbol_rate,
        convention=convention,
        factor=factor,
        rolloff=rolloff)


def _channel_regime(delays, powers, symbol_rate: float, *,
                   convention: Optional[str] = None, factor=None,
                   rolloff: float = 0.25,
                   who: str = "channel_regime") -> ChannelRegime:
    """:func:`channel_regime` reporting its refusals as ``who``."""
    symbol_rate = require_positive_finite_scalar(
        symbol_rate, who, "symbol_rate", " Bd")
    rolloff = float(rolloff)
    if not 0.0 <= rolloff <= 1.0:
        raise ConfigurationError(
            f"{who}: rolloff must be in [0, 1]; got {rolloff!r}.")
    k = _coherence_factor(convention, factor, who=who)
    spread = _rms_delay_spread(delays, powers, who=who)
    coherence = _coherence_from_spread(spread, k)
    signal = (1.0 + rolloff) * symbol_rate
    return ChannelRegime(
        coherence_bandwidth=coherence,
        signal_bandwidth=signal,
        rms_delay_spread=spread,
        symbol_duration=1.0 / symbol_rate,
        frequency_selective=bool(signal > coherence),
        isi_symbols=spread * symbol_rate,
        convention=(f"factor={float(factor):g}" if factor is not None
                    else _DEFAULT_COHERENCE_CONVENTION if convention is None
                    else str(convention)),
    )
