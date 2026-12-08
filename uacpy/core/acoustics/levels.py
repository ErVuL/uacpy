"""From volts to pascals to decibels.

The three steps a recording takes to become a level: :func:`pressure_from_recording` turns
the recorded voltage (or ADC counts) into pascals given the hydrophone
sensitivity and preamplifier gain, :func:`spl` turns a pressure waveform into
a sound pressure level, and :func:`power_to_dB` turns a spectral estimate —
already a power — into decibels against the same reference.

Two seams to watch. :func:`pressure_from_recording` returns **pascals**, and the sensitivity
it takes is dB re 1 V/µPa, so the µPa→Pa factor lives inside it and not in the
caller. The two dB doors then default to ``ref=1e-6`` Pa
(:data:`~uacpy.core.constants.REFERENCE_PRESSURE_WATER`, the underwater
convention) and take ``ref`` for the others — quote the same waveform against
1 Pa and the level reads 120 dB lower.

A complex record is two different things, and the numbers cannot say which,
so :func:`spl`, :func:`peak_level` and :func:`sound_exposure_level` refuse one
unless ``complex_record=`` names it:

* ``'analytic'`` — ``x = p + i·H{p}``, the record itself plus its Hilbert
  quadrature. The pressure is the real part; ``|x|²`` is twice ``p²`` and
  would read 3.01 dB high.
* ``'baseband'`` — the complex envelope, ``p(t) = Re{x(t)·e^{iω_c t}}``. Its
  real part depends on the carrier phase, so the level comes from ``|x|``:
  mean square ``|x|²/2`` (``10·log10(mean|x|²/2 / ref²)``) and peak ``|x|``.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from typing import Optional, Tuple

from uacpy.core.exceptions import ConfigurationError, ValidityWarning
from uacpy.core._export import ExportRecord
from uacpy.core._grid import interpolate_dB
from uacpy.core._plotting import plotter
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.acoustics._bins import (
    bin_edges, covered_extent, fractional_bin_weights, overlaps_a_counted_bin,
)
from uacpy.core.acoustics.seawater import _sequence_as_array
from uacpy.core.acoustics.weighting import _real_pressure, _weighted_blocks
from uacpy.core._weighting_inputs import warn_in_air_group_in_water
from uacpy.core._validate import (
    normalize_axes, normalize_axis, refuse_non_finite_samples,
    require_positive_finite_scalar)


#: Relative slack on a band edge's comparison with a grid end, which
#: a band edge computed in floating point may miss by rounding.
BAND_EDGE_RTOL = 1e-12

#: Hz. The exposure functions refuse a ``sample_rate`` below this as a
#: sample interval passed for the rate: ``1/fs`` read as a rate puts the
#: level ``20·log10(fs)`` high (93.6 dB at 48 kHz). The bound is uacpy
#: guidance.
_MIN_EXPOSURE_SAMPLE_RATE = 1.0

__all__ = [
    'BAND_EDGE_RTOL',
    'pressure_from_recording', 'recording_from_pressure',
    'spl',
    'power_to_dB',
    'peak_level',
    'sound_exposure_level',
    'cumulative_sound_exposure_level',
    'CumulativeExposure',
    'track_exposure',
    'transmission_loss_dB',
    'received_level_dB',
    'sum_levels_dB',
    'integrate_psd',
    'band_level',
]


def pressure_from_recording(
    x: np.ndarray,
    sensitivity_dB: float,
    gain_dB: float,
    volt_params: Optional[Tuple[int, float]] = None,
    x_scale: str = 'counts',
) -> np.ndarray:
    """Return the acoustic pressure (Pa) a recording stands for.

    Volts or ADC counts through the hydrophone sensitivity and the gain, in the
    pascals every level function and plotter of the package reads.

    Parameters
    ----------
    x : array_like
        The recording: volts, or with ``volt_params`` ADC counts or fractions
        of full scale.
    sensitivity_dB : float
        Receiving sensitivity of the hydrophone, dB re 1 V/µPa, negative (a
        typical value is -180).
    gain_dB : float
        Preamplifier gain, dB.
    volt_params : tuple of (int, float), optional
        ``(nbits, v_ref)``: bits per sample and the ADC's full-scale (0-peak)
        voltage, that of count ``2**(nbits-1)``. Default is None: volts.
    x_scale : {'counts', 'read_wav'}, optional
        With ``volt_params``: ADC counts, or the fractions of full scale
        :func:`uacpy.io.read_wav` returns. Default is ``'counts'``.

    Returns
    -------
    ndarray
        Acoustic pressure, Pa, the shape of ``x``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``x_scale``, ``'read_wav'`` without
        ``volt_params``.

    Warns
    -----
    ValidityWarning
        A positive ``sensitivity_dB`` (more than 1 V per µPa), usually a sign
        slip.

    See Also
    --------
    recording_from_pressure : The inverse.
    spl : The level of the pressure.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import pressure_from_recording
    >>> counts = np.array([0, 16384, -16384])
    >>> pressure_from_recording(counts, sensitivity_dB=0, gain_dB=0,
    ...                         volt_params=(16, 1.0)).tolist()
    [0.0, 5e-07, -5e-07]
    """
    who = 'pressure_from_recording'
    _check_recording_scale(volt_params, x_scale, who)
    x = _sequence_as_array(x)
    _warn_positive_sensitivity(
        sensitivity_dB, 'sensitivity_dB', who,
        f"the pressure returned is {2 * sensitivity_dB:g} dB below what "
        f"-{sensitivity_dB:g} gives")
    nu = 10 ** (sensitivity_dB / 20)
    G = 10 ** (gain_dB / 20)

    if volt_params is not None:
        nbits, v_ref = volt_params
        if x_scale == 'read_wav':
            x = x * (2 ** (nbits - 1) - 1)
        x = x * v_ref / (2 ** (nbits - 1))

    # 1e-6: SH is quoted per micropascal, so the division lands in µPa and
    # this carries the result to the pascals everything downstream defaults to.
    return 1e-6 * x / (nu * G)


def recording_from_pressure(
    p: np.ndarray,
    sensitivity_dB: float,
    gain_dB: float,
    volt_params: Optional[Tuple[int, float]] = None,
    x_scale: str = 'counts',
) -> np.ndarray:
    """Return what a recorder reads from an acoustic pressure: volts or ADC counts.

    The inverse of :func:`pressure_from_recording`, unrounded and unclipped.

    Parameters
    ----------
    p : array_like
        Acoustic pressure, Pa.
    sensitivity_dB : float
        Receiving sensitivity of the hydrophone, dB re 1 V/µPa, negative (a
        typical value is -180).
    gain_dB : float
        Preamplifier gain, dB.
    volt_params : tuple of (int, float), optional
        ``(nbits, v_ref)``: bits per sample and the ADC's full-scale (0-peak)
        voltage, that of count ``2**(nbits-1)``. Default is None: volts.
    x_scale : {'counts', 'read_wav'}, optional
        With ``volt_params``: ADC counts, or the fractions of full scale
        :func:`uacpy.io.read_wav` returns. Default is ``'counts'``.

    Returns
    -------
    ndarray
        Volts, counts or fractions of full scale, the shape of ``p``; an entry
        past full scale is one the recorder would clip.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``x_scale``, ``'read_wav'`` without
        ``volt_params``.

    Warns
    -----
    ValidityWarning
        A positive ``sensitivity_dB`` (more than 1 V per µPa), usually a sign
        slip.

    See Also
    --------
    pressure_from_recording : The inverse.
    uacpy.io.write_wav : Writes fractions of full scale.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import recording_from_pressure
    >>> p = np.array([0.0, 5e-7, -5e-7])
    >>> recording_from_pressure(p, sensitivity_dB=0, gain_dB=0,
    ...                         volt_params=(16, 1.0)).tolist()
    [0.0, 16384.0, -16384.0]
    """
    who = 'recording_from_pressure'
    _check_recording_scale(volt_params, x_scale, who)
    p = _sequence_as_array(p)
    _warn_positive_sensitivity(
        sensitivity_dB, 'sensitivity_dB', who,
        f"the recording returned is {2 * sensitivity_dB:g} dB above what "
        f"-{sensitivity_dB:g} gives")
    x = 1e6 * p * 10 ** (sensitivity_dB / 20) * 10 ** (gain_dB / 20)
    if volt_params is not None:
        nbits, v_ref = volt_params
        x = x * (2 ** (nbits - 1)) / v_ref
        if x_scale == 'read_wav':
            x = x / (2 ** (nbits - 1) - 1)
    return x


def _check_recording_scale(volt_params, x_scale, who):
    """Refuse an ``x_scale`` that is not one of the two, and ``'read_wav'``
    without the bit depth it needs."""
    if x_scale not in ('counts', 'read_wav'):
        raise ConfigurationError(
            f"{who}: x_scale={x_scale!r} is not one of 'counts' (ADC counts) "
            f"or 'read_wav' (uacpy.io.read_wav's output).",
            remediation="Pass x_scale='counts' or x_scale='read_wav'.")
    if x_scale == 'read_wav' and volt_params is None:
        raise ConfigurationError(
            f"{who}: x_scale='read_wav' relates read_wav's fractions of full "
            f"scale to counts, which needs the bit depth, and no volt_params "
            f"was given.",
            remediation="Pass volt_params=(uacpy.io.read_wav_info(path).bits, "
                        "v_ref).")


def _warn_positive_sensitivity(sensitivity, name, who, consequence):
    """Warn when a receiving sensitivity is positive, naming what a sign
    slip does to the result (``consequence``)."""
    if sensitivity > 0:
        # RVS = 20 log10 |M|, M in V/µPa (Butler & Sherman, *Transducers
        # and Arrays for Underwater Sound*, §6.1.1): a positive value is
        # more than 1 V per µPa, a million volts for a 1 Pa wave. A sign
        # slip (+165 for -165) puts the result 330 dB off.
        warnings.warn(
            f"{who}: {name}={sensitivity:g} dB re 1 V/µPa means "
            f"{10 ** (sensitivity / 20):.3g} V per µPa; hydrophone "
            f"sensitivities are negative (e.g. -201 dB re 1 V/µPa, "
            f"Istepanian & Stojanovic, *Underwater Acoustic Digital Signal "
            f"Processing and Communication Systems*, §3.2). Check its sign: "
            f"{consequence}.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)


_COMPLEX_RECORDS = ('analytic', 'baseband')


def _complex_rule(x, complex_record, who):
    """``x`` as an array, with the complex-record reading checked: ``None``
    for a real record, else the named reading (see the module docstring)."""
    x = np.asarray(x)
    if not np.iscomplexobj(x):
        return x, None
    if complex_record not in _COMPLEX_RECORDS:
        raise ConfigurationError(
            f"{who}: a complex record is either an analytic signal or a "
            f"baseband (complex-envelope) one, and they give different "
            f"levels; got complex_record={complex_record!r}.",
            remediation="Pass complex_record='analytic' (the pressure is the "
                        "real part) or complex_record='baseband' (the level "
                        "comes from |x|, mean square |x|²/2).")
    return x, complex_record


def _squared_pressure(x, complex_record, who):
    """``p²`` per sample, under the complex-record reading."""
    x, rule = _complex_rule(x, complex_record, who)
    if rule is None:
        return x ** 2
    if rule == 'analytic':
        return x.real ** 2
    return np.abs(x) ** 2 / 2.0


def _peak_amplitude(x, complex_record, who):
    """``|p|`` per sample whose maximum is the peak pressure."""
    x, rule = _complex_rule(x, complex_record, who)
    if rule == 'analytic':
        return np.abs(x.real)
    # A real record's |p|, or a baseband envelope, whose passband peak over a
    # carrier cycle is |x| itself.
    return np.abs(x)


def spl(x: np.ndarray, ref: float = REFERENCE_PRESSURE_WATER,
        *, axis=None, complex_record: Optional[str] = None):
    """Return the sound pressure level (dB re ``ref``) of a pressure record.

    The level of its root-mean-square pressure; ``-inf`` for a silent record.

    Parameters
    ----------
    x : array_like
        Pressure record, Pa.
    ref : float, optional
        Reference pressure, Pa, one µPa in water; ``20e-6`` in air. Default is
        1e-06.
    axis : int or tuple of int, optional
        Axes averaged over; ``-1`` gives one level per record of a block.
        Default is None: every axis, a scalar.
    complex_record : {'analytic', 'baseband'}, optional
        Required for a complex record, ignored for a real one: an analytic
        signal (pressure its real part) or a complex envelope. Default is
        None.

    Returns
    -------
    float or ndarray
        Level, dB re ``ref``: a scalar for ``axis=None``, else ``x``'s shape
        without ``axis``.

    Raises
    ------
    ConfigurationError
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``,
        ``array_axis.repeated`` (``axis``); ``signal.not_finite`` (a NaN or inf
        sample, named by its sample and channel). Without a code: an empty
        record, a complex record without ``complex_record``.

    See Also
    --------
    peak_level : The level a peak sets.
    sound_exposure_level : The level of the energy.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import spl
    >>> round(float(spl(np.full(100, 1e-4))), 2)
    40.0
    """
    axis = normalize_axes(np.asarray(x), axis, 'spl')
    _refuse_an_empty_record(x, 'spl', axis)
    rmsx = np.sqrt(np.mean(_squared_pressure(x, complex_record, 'spl'),
                           axis=axis))
    _refuse_a_non_finite_record(rmsx, x, 'spl', axis)
    with np.errstate(divide='ignore'):
        return 20 * np.log10(rmsx / ref)


def power_to_dB(power, ref: float = REFERENCE_PRESSURE_WATER):
    """Return the level (dB re ``ref``) of a squared-pressure quantity.

    For a PSD, an exposure or a mean square; a zero reads ``-inf``, a NaN stays
    NaN.

    Parameters
    ----------
    power : array_like
        Squared-pressure quantity in the units of ``ref**2`` (Pa², Pa²/Hz,
        Pa²·s).
    ref : float, optional
        Reference pressure, Pa, one µPa in water; ``20e-6`` in air. Default is
        1e-06.

    Returns
    -------
    numpy.ndarray
        Level, dB re ``ref``, the shape of ``power``.

    See Also
    --------
    spl : The level of a pressure record.

    Examples
    --------
    >>> from uacpy.acoustics import power_to_dB
    >>> round(float(power_to_dB(1.0)), 1)
    120.0
    """
    power = np.asarray(power, dtype=float)
    with np.errstate(divide='ignore'):
        return 10.0 * np.log10(power / (ref ** 2))


def peak_level(x, ref: float = REFERENCE_PRESSURE_WATER, *, axis=None,
               complex_record: Optional[str] = None):
    """Return the peak pressure level (dB re ``ref``) of a record.

    The level its largest absolute pressure sets, beside the rms of
    :func:`spl`; ``-inf`` for a silent record.

    Parameters
    ----------
    x : array_like
        Pressure record, Pa; a complex record peaks at ``max|Re x|``
        (analytic) or ``max|x|`` (baseband).
    ref : float, optional
        Reference pressure, Pa, one µPa in water; ``20e-6`` in air. Default is
        1e-06.
    axis : int or tuple of int, optional
        Axes the maximum is taken over. Default is None: every axis, a scalar.
    complex_record : {'analytic', 'baseband'}, optional
        Required for a complex record, ignored for a real one: an analytic
        signal (pressure its real part) or a complex envelope. Default is
        None.

    Returns
    -------
    float or ndarray
        Level, dB re ``ref``: a scalar for ``axis=None``, else ``x``'s shape
        without ``axis``.

    Raises
    ------
    ConfigurationError
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``,
        ``array_axis.repeated`` (``axis``); ``signal.not_finite`` (a NaN or inf
        sample, named by its sample and channel). Without a code: an empty
        record, a complex record without ``complex_record``.

    See Also
    --------
    spl : The rms level.
    sound_exposure_level : The exposure a peak is paired with.

    Examples
    --------
    >>> from uacpy.acoustics import peak_level
    >>> round(float(peak_level([0.0, 1.0, -2.0])), 2)
    126.02
    """
    axis = normalize_axes(np.asarray(x), axis, 'peak_level')
    _refuse_an_empty_record(x, 'peak_level', axis)
    peak = np.max(_peak_amplitude(x, complex_record, 'peak_level'),
                  axis=axis)
    _refuse_a_non_finite_record(peak, x, 'peak_level', axis)
    with np.errstate(divide='ignore'):
        return 20 * np.log10(peak / ref)


def sound_exposure_level(pressure, sample_rate: float,
                         ref: float = REFERENCE_PRESSURE_WATER, *,
                         axis: int = -1,
                         complex_record: Optional[str] = None,
                         weighting=None):
    """Return the sound exposure level (dB re ref²·s) of a pressure record.

    The level of its energy, the time integral of the squared pressure,
    frequency-weighted with ``weighting``; ``-inf`` for a silent record.

    Parameters
    ----------
    pressure : array_like
        Pressure record, Pa, time along ``axis``.
    sample_rate : float
        Sample rate, Hz, at least 1.
    ref : float, optional
        Reference pressure, Pa, one µPa in water; ``20e-6`` in air. Default is
        1e-06.
    axis : int, optional
        Time axis; every other axis is carried through. Default is -1.
    complex_record : {'analytic', 'baseband'}, optional
        Required for a complex record, ignored for a real one: an analytic
        signal (pressure its real part) or a complex envelope. Default is
        None. A weighted level refuses a baseband record.
    weighting : str, callable or (array_like, array_like), optional
        A hearing group of :data:`~uacpy.noise.HEARING_GROUPS`, a function
        ``W(frequency) -> dB`` or a ``(frequencies, W_dB)`` table. Default is
        None: unweighted.

    Returns
    -------
    float or ndarray
        Level, dB re ref²·s: a float for one record, else the shape of
        ``pressure`` without ``axis``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``sample_rate``);
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``;
        ``signal.not_finite`` (a NaN or inf sample); ``weighting.not_a_gain``
        (a weighting of NaN or ``+inf`` dB). Without a code: a ``sample_rate``
        below 1 Hz (an interval passed as a rate), an empty record, a
        complex record without ``complex_record``, an unknown hearing group or
        malformed weighting, a weighted baseband record.

    Warns
    -----
    ValidityWarning
        An in-air hearing group (``'PCA'``, ``'OCA'``) on the underwater
        reference; a weighting table that leaves more than half of the energy
        outside its span.

    See Also
    --------
    cumulative_sound_exposure_level : Its build-up over a record.
    sum_levels_dB : The exposure of several events.
    uacpy.acoustic_signal.sound_exposure : The same energy in standard bands.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import sound_exposure_level
    >>> p = np.sqrt(2) * np.sin(2 * np.pi * 100.0 * np.arange(8000) / 8000)
    >>> round(float(sound_exposure_level(p, 8000.0)), 2)
    120.0
    """
    who = 'sound_exposure_level'
    fs = _exposure_rate(sample_rate, who)
    warn_in_air_group_in_water(weighting, ref, who)
    axis = normalize_axis(np.asarray(pressure), axis, who)
    _refuse_an_empty_record(pressure, who, axis)
    if weighting is None:
        p2 = _squared_pressure(pressure, complex_record, who)
        energy = np.sum(p2, axis=axis)
        _refuse_a_non_finite_record(energy, pressure, who, axis)
        return power_to_dB(energy / fs, ref)
    x = np.moveaxis(_real_pressure(np.asarray(pressure), complex_record, who),
                    axis, -1)
    rows = x.reshape(-1, x.shape[-1])
    energy = np.zeros(rows.shape[0])
    for channels, _start, y in _weighted_blocks(rows, fs, weighting, who=who):
        energy[channels] += np.sum(y ** 2, axis=-1)
    return power_to_dB(energy.reshape(x.shape[:-1]) / fs, ref)


def _refuse_an_empty_record(pressure, who, axis):
    """Refuse a record with no sample along ``axis`` (``None`` or a tuple:
    no sample at all), the one answer of every level function: the mean
    square and the peak of no sample are undefined, and an exposure summed
    over none would read as the no-energy level of a silent record."""
    x = np.asarray(pressure)
    if axis is None or isinstance(axis, tuple) or x.ndim == 0:
        n = x.size
    elif -x.ndim <= axis < x.ndim:
        n = x.shape[axis]
    else:
        return  # numpy names an axis out of range itself
    if n == 0:
        raise ConfigurationError(
            f"{who}: the record is empty (shape {x.shape}, no sample along "
            f"the axis the level is taken over).",
            remediation="Pass a record holding at least one sample; a "
                        "time window cut outside the record leaves none.")


def _refuse_a_non_finite_record(level, pressure, who, axis):
    """Refuse ``pressure`` at its first NaN or inf once ``level``, the
    quantity reduced from it, came out non-finite
    (:func:`~uacpy.core._validate.refuse_non_finite_samples`).

    The time axis is ``axis``; ``None`` or a tuple reads the record
    flattened. The record is scanned only on that path, a block of
    :data:`_UNWEIGHTED_BLOCK` samples at a time, so a finite record pays
    nothing and a ``np.memmap`` is never loaded whole. A level that
    overflowed from finite samples finds none and passes."""
    if np.all(np.isfinite(level)):
        return
    x = np.asarray(pressure)
    if axis is None or isinstance(axis, tuple) or x.ndim == 0:
        rows = x.reshape(1, -1)
        label = 'sample' if x.ndim <= 1 else 'flat index'
    else:
        x = np.moveaxis(x, axis, -1)
        rows = x.reshape(-1, x.shape[-1])
        label = 'sample'
    for start in range(0, rows.shape[-1], _UNWEIGHTED_BLOCK):
        refuse_non_finite_samples(rows[:, start:start + _UNWEIGHTED_BLOCK],
                                  who, start=start, n_channels=rows.shape[0],
                                  label=label)


def _exposure_rate(sample_rate, who):
    """``sample_rate`` as a float rate in Hz, refusing a sample interval
    passed by mistake."""
    fs = require_positive_finite_scalar(sample_rate, who, "sample_rate",
                                        " Hz")
    if fs < _MIN_EXPOSURE_SAMPLE_RATE:
        raise ConfigurationError(
            f"{who}: sample_rate={fs:g} Hz reads as a sample "
            f"INTERVAL; the argument is the rate.",
            remediation=f"Pass sample_rate={1.0 / fs:g} (1/dt).")
    return fs


def cumulative_sound_exposure_level(pressure, sample_rate: float,
                                    ref: float = REFERENCE_PRESSURE_WATER, *,
                                    step: float = 1.0,
                                    reset: Optional[float] = None,
                                    weighting=None, axis: int = -1,
                                    complex_record: Optional[str] = None):
    """Return the sound exposure level accumulated over a record, every ``step`` seconds.

    It ends at :func:`sound_exposure_level` of the record; a ``np.memmap``
    is read in blocks.

    Parameters
    ----------
    pressure : array_like
        Pressure record, Pa, time along ``axis``.
    sample_rate : float
        Sample rate, Hz, at least 1.
    ref : float, optional
        Reference pressure, Pa, one µPa in water; ``20e-6`` in air. Default is
        1e-06.
    step : float, optional
        Seconds between values, at least a sample; the last may be partial.
        Default is 1.0.
    reset : float, optional
        Accumulation period, s, a whole number of ``step``, after which the
        sum restarts. Default is None: no reset.
    weighting : str, callable or (array_like, array_like), optional
        A hearing group of :data:`~uacpy.noise.HEARING_GROUPS`, a function
        ``W(frequency) -> dB`` or a ``(frequencies, W_dB)`` table. Default is
        None: unweighted.
    axis : int, optional
        Time axis; the curve replaces it. Default is -1.
    complex_record : {'analytic', 'baseband'}, optional
        Required for a complex record, ignored for a real one: an analytic
        signal (pressure its real part) or a complex envelope. Default is
        None.

    Returns
    -------
    CumulativeExposure
        Step end times, s from the first sample, and the accumulated level
        there, dB re ref²·s.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``sample_rate``);
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``;
        ``signal.not_finite`` (a NaN or inf sample); ``weighting.not_a_gain``
        (a weighting of NaN or ``+inf`` dB). Without a code: a ``sample_rate``
        below 1 Hz (an interval passed as a rate), an empty record, a
        complex record without ``complex_record``, an unknown hearing group or
        malformed weighting, a weighted baseband record. Also ``value.not_positive`` (``step``, ``reset``);
        a ``step`` under a sample, a ``reset`` not whole steps.

    Warns
    -----
    ValidityWarning
        An in-air hearing group (``'PCA'``, ``'OCA'``) on the underwater
        reference; a weighting table that leaves more than half of the energy
        outside its span.

    See Also
    --------
    sound_exposure_level : The level of the whole record.
    uacpy.plot.plot_cumulative_exposure : Draws the curve.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import cumulative_sound_exposure_level
    >>> p = np.sqrt(2) * np.sin(2 * np.pi * 100.0 * np.arange(8000) / 8000)
    >>> t, sel = cumulative_sound_exposure_level(p, 8000.0, step=0.25)
    >>> [round(float(v), 2) for v in sel]
    [113.98, 116.99, 118.75, 120.0]
    """
    who = 'cumulative_sound_exposure_level'
    fs = _exposure_rate(sample_rate, who)
    warn_in_air_group_in_water(weighting, ref, who)
    step = require_positive_finite_scalar(step, who, "step", " s")
    x = np.asarray(pressure)
    time_axis = normalize_axis(x, axis, who)
    _refuse_an_empty_record(x, who, time_axis)
    x = np.moveaxis(x, time_axis, -1)
    n = x.shape[-1]
    per_step = step * fs
    if per_step < 1.0:
        raise ConfigurationError(
            f"{who}: step={step:g} s is shorter than one sample at "
            f"{fs:g} Hz.")
    n_steps = int((n - 1) // per_step) + 1
    if weighting is None:
        rows = x.reshape(-1, n)
        blocks = ((slice(None), start, _squared_pressure(
            rows[:, start:start + _UNWEIGHTED_BLOCK], complex_record, who))
                  for start in range(0, n, _UNWEIGHTED_BLOCK))
    else:
        rows = _real_pressure(x, complex_record, who).reshape(-1, n)
        blocks = ((channels, start, y ** 2) for channels, start, y
                  in _weighted_blocks(rows, fs, weighting, who=who))
    energy = np.zeros((rows.shape[0], n_steps))
    for channels, start, p2 in blocks:
        k = np.clip((start + np.arange(p2.shape[-1])) // per_step, 0,
                    n_steps - 1).astype(int)
        first = np.flatnonzero(np.diff(k, prepend=-1))
        energy[channels, k[first]] += np.add.reduceat(p2, first, axis=-1)
    _refuse_a_non_finite_record(energy, x, who, -1)
    running = np.cumsum(energy.reshape(x.shape[:-1] + (n_steps,)) / fs,
                        axis=-1)
    if reset is not None:
        reset = require_positive_finite_scalar(reset, who, "reset", " s")
        per_period = round(reset / step)
        if per_period < 1 or abs(reset / step - per_period) > 1e-9 * per_period:
            raise ConfigurationError(
                f"{who}: reset={reset:g} s must be a whole number of "
                f"steps (step={step:g} s), so each period ends on a curve "
                f"value.")
        k = np.arange(n_steps)
        before = np.concatenate((np.zeros(running.shape[:-1] + (1,)),
                                 running[..., :-1]), axis=-1)
        running = running - before[..., (k // per_period) * per_period]
    times = np.minimum((np.arange(n_steps) + 1) * step, n / fs)
    return CumulativeExposure(
        times=times,
        levels_dB=np.moveaxis(power_to_dB(running, ref), -1,
                              time_axis),
        ref=float(ref), axis=int(axis))


@dataclass(frozen=True, eq=False)
class CumulativeExposure(ExportRecord):
    """The sound exposure level accumulated over a record, as a curve.

    What :func:`cumulative_sound_exposure_level` returns;
    ``times, levels_dB = curve`` unpacks it.

    Parameters
    ----------
    times : numpy.ndarray
        End of each step, s from the first sample.
    levels_dB : numpy.ndarray
        Accumulated level, dB re ref²·s, the curve on ``axis``.
    ref : float
        Reference pressure, Pa.
    axis : int, optional
        The axis of ``levels_dB`` the curve runs along. Default is -1.

    See Also
    --------
    cumulative_sound_exposure_level : Builds it.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import cumulative_sound_exposure_level
    >>> curve = cumulative_sound_exposure_level(np.ones(16000), 8000.0)
    >>> curve.times.tolist()
    [1.0, 2.0]
    """

    times: np.ndarray
    levels_dB: np.ndarray
    ref: float
    axis: int = -1

    _ARRAY_FIELDS = ('times', 'levels_dB')
    _REPR_UNITS = {'levels_dB': 'dB'}

    def __iter__(self):
        return iter((self.times, self.levels_dB))

    def _payload(self):
        dims = ['channel_dim%d' % i for i in range(self.levels_dB.ndim)]
        dims[self.axis] = 'time'
        return {'levels_dB': (self.levels_dB, tuple(dims), 'dB')}

    def _coords(self):
        return {'time': (self.times, 's')}

    def plot(self, **kwargs):
        """Draw the accumulated level against time.

        Parameters
        ----------
        **kwargs
            Passed to :func:`uacpy.plot.plot_cumulative_exposure`.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        ax : matplotlib.axes.Axes
            Its axes.
        """
        return plotter('plot_cumulative_exposure')(self, **kwargs)


#: Samples per channel the unweighted cumulative sum reads at a time.
_UNWEIGHTED_BLOCK = 2 ** 20


def track_exposure(sel_dB, ranges, positions, *, closest_approach,
                   along=None, axis: int = -1, event_duration=None,
                   per_event: bool = False):
    """Return the cumulative SEL a receiver takes from events along a straight track.

    The energy sum over every event of one event's SEL at its distance from the
    receiver, interpolated in range; the environment is the same along the
    track.

    Parameters
    ----------
    sel_dB : array_like
        Single-event SEL, dB re 1 µPa²·s, one value per range along ``axis``;
        with ``event_duration``, a received level (dB re 1 µPa²) instead.
    ranges : array_like
        The horizontal ranges of ``sel_dB``, m, strictly increasing.
    positions : array_like
        Along-track position of each event, m, 1-D.
    closest_approach : float or array_like
        Horizontal distance of the receiver from the track, m, non-negative.
    along : float or array_like, optional
        Along-track coordinate of the receiver, m, in the frame of
        ``positions``. Default is None: 0.
    axis : int, optional
        The range axis of ``sel_dB``, replaced by the ``along`` and
        ``closest_approach`` axes of array arguments. Default is -1.
    event_duration : float, optional
        Seconds each event of a continuous source lasts; ``sel_dB`` is then a
        received level. Default is None: ``sel_dB`` holds SELs.
    per_event : bool, optional
        Return each event's SEL at the receiver on a trailing event axis
        instead of their sum. Default is False.

    Returns
    -------
    float or ndarray
        Cumulative SEL, dB re 1 µPa²·s; ``-inf`` where no event delivers
        energy. With ``per_event``, each event's SEL.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``event_duration``).
        Without a code: ``ranges`` not 1-D with one value per sample or not
        increasing, malformed or non-finite ``positions``,
        ``closest_approach`` or ``along``, a negative ``closest_approach``, an
        event closer or farther than ``ranges`` reaches.

    See Also
    --------
    sum_levels_dB : Several events at one place.
    sound_exposure_level : One event's SEL from its record.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import track_exposure
    >>> r = np.geomspace(1.0, 20e3, 4000)
    >>> x = np.arange(-10e3, 10e3 + 1, 10.0)
    >>> round(float(track_exposure(200 - 20 * np.log10(r), r, x,
    ...                            closest_approach=100.0)), 2)
    174.94
    """
    who = 'track_exposure'
    sel = np.moveaxis(np.asarray(sel_dB, dtype=float), axis, -1)
    r = np.asarray(ranges, dtype=float)
    if r.ndim != 1 or r.size < 2 or r.size != sel.shape[-1]:
        raise ConfigurationError(
            f"{who}: ranges must be 1-D with one value per sel_dB sample "
            f"along axis={axis} (at least two); got {r.size} range(s) for "
            f"{sel.shape[-1]} sample(s).")
    if not np.all(np.diff(r) > 0):
        raise ConfigurationError(f"{who}: ranges must strictly increase.")
    x = np.atleast_1d(np.asarray(positions, dtype=float))
    d = np.asarray(closest_approach, dtype=float)
    a = np.asarray(0.0 if along is None else along, dtype=float)
    if (x.ndim != 1 or d.ndim > 1 or a.ndim > 1
            or not all(np.all(np.isfinite(v)) for v in (x, d, a))):
        raise ConfigurationError(
            f"{who}: positions is a 1-D array, and closest_approach and "
            f"along are scalars or 1-D arrays, all finite.")
    if np.any(d < 0):
        raise ConfigurationError(
            f"{who}: closest_approach is a distance, >= 0.")
    if event_duration is not None:
        held = require_positive_finite_scalar(event_duration, who,
                                              "event_duration", " s")
        # SEL of a constant level held over the interval (Ainslie Eq. 3.155);
        # a no-energy cell (-inf) stays -inf.
        sel = sel + 10.0 * np.log10(held)
    # One receiver row of the plan view at a time: the whole
    # (..., along, closest_approach, event) block can outgrow memory.
    rows = []
    for a_k in np.atleast_1d(a):
        dist = np.hypot(np.atleast_1d(d)[:, None], x[None, :] - a_k)
        if dist.min() < r[0] * (1 - BAND_EDGE_RTOL):
            raise ConfigurationError(
                f"{who}: an event passes {dist.min():g} m from a receiver, "
                f"closer than the {r[0]:g} m the exposure starts at.",
                remediation=f"Start closest_approach at {r[0]:g} m or more, "
                            f"or give the exposure from a shorter range.")
        if dist.max() > r[-1] * (1 + BAND_EDGE_RTOL):
            raise ConfigurationError(
                f"{who}: an event lies {dist.max():g} m from a receiver, "
                f"past the {r[-1]:g} m the exposure reaches; its share of "
                f"the sum is unknown, and dropping it would understate it.",
                remediation="Give the exposure out to the farthest event "
                            "(run the model further), or shorten the track "
                            "or the along-track span.")
        j = np.clip(np.searchsorted(r, dist, side='right') - 1, 0,
                    r.size - 2)
        t = np.clip((dist - r[j]) / (r[j + 1] - r[j]), 0.0, 1.0)
        levels = interpolate_dB(
            sel, lambda v: v[..., j] * (1.0 - t) + v[..., j + 1] * t,
            method='linear', who=who)
        rows.append(levels if per_event
                    else np.asarray(sum_levels_dB(levels, axis=-1)))
    # (..., along, approach), with per_event a trailing event axis.
    events = int(bool(per_event))
    total = np.stack(rows, axis=-2 - events)
    lead = total.ndim - 2 - events                   # the along axis
    if d.ndim == 0:
        total = np.take(total, 0, axis=lead + 1)
    if a.ndim == 0:
        total = np.take(total, 0, axis=lead)
    if total.ndim == 0:
        return float(total)
    added = a.ndim + d.ndim + events
    position = axis % sel.ndim
    return np.moveaxis(total, list(range(total.ndim - added, total.ndim)),
                       list(range(position, position + added)))


def transmission_loss_dB(pressure):
    """Return the transmission loss (dB) of a complex pressure.

    The conversion every TL view of the package uses: a loss, so a quiet cell
    is a large number. A zero pressure reads ``+inf``, a NaN stays NaN.

    Parameters
    ----------
    pressure : array_like
        Complex or real pressure, re the 1 m reference it carries.

    Returns
    -------
    ndarray
        Loss, dB, the shape of ``pressure``.

    See Also
    --------
    uacpy.Field.to_dB : The same view of a Field.
    received_level_dB : The level a source sets through it.

    Examples
    --------
    >>> from uacpy.acoustics import transmission_loss_dB
    >>> float(transmission_loss_dB(0.001))
    60.0
    """
    with np.errstate(divide='ignore'):
        return -20.0 * np.log10(np.abs(pressure))


def sum_levels_dB(*levels_dB, axis=None):
    """Return the incoherent (power) sum of dB levels.

    Without overflow, a ``-inf`` level adding nothing. Each argument is one
    level, so one array argument is summed only along ``axis``.

    Parameters
    ----------
    *levels_dB : float or array_like
        One or more levels of one reference, broadcast together.
    axis : int, optional
        With exactly one argument, sum its levels along this axis. Default is
        None.

    Returns
    -------
    float or ndarray
        The summed level in the arguments' reference, the broadcast shape; a
        float for scalars.

    Raises
    ------
    ConfigurationError
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``. Without a
        code: no level, ``axis`` beside several arguments, levels that do not
        broadcast.

    See Also
    --------
    received_level_dB : One level through a loss.

    Examples
    --------
    >>> from uacpy.acoustics import sum_levels_dB
    >>> round(sum_levels_dB(60.0, 60.0), 2)
    63.01
    >>> round(sum_levels_dB([100.0, 100.0, 100.0], axis=0), 2)
    104.77
    """
    if not levels_dB:
        raise ConfigurationError("sum_levels_dB: need at least one level.")
    if axis is not None:
        if len(levels_dB) != 1:
            raise ConfigurationError(
                f"sum_levels_dB: axis= sums the levels of ONE array along an "
                f"axis; got {len(levels_dB)} arguments.",
                remediation="Pass the levels stacked in one array with "
                            "axis=, or as separate arguments without it.")
        levels = np.asarray(levels_dB[0], dtype=float)
        stack = np.moveaxis(levels,
                            normalize_axis(levels, axis, "sum_levels_dB"), 0)
    else:
        arrs = [np.asarray(x, dtype=float) for x in levels_dB]
        try:
            arrs = np.broadcast_arrays(*arrs)
        except ValueError:
            raise ConfigurationError(
                f"sum_levels_dB: the levels do not broadcast together; got "
                f"shapes {[a.shape for a in arrs]}.",
                remediation="Pass levels of one shape, or scalars with "
                            "arrays.") from None
        stack = np.stack(arrs, axis=0)
    ln10 = np.log(10.0)
    # A NaN level is a cell with no value; it stays NaN, and numpy's reduce
    # would warn about it on every call that carries one.
    with np.errstate(invalid='ignore'):
        total = (10.0 / ln10) * np.logaddexp.reduce(stack * (ln10 / 10.0),
                                                     axis=0)
    return float(total) if np.ndim(total) == 0 else total


def integrate_psd(psd, frequencies, freq_min=None, freq_max=None, *,
                  axis: int = -1):
    """Return the power a one-sided PSD carries in the band ``[freq_min, freq_max]``.

    Each sample is a bin of constant density between the midpoints to its
    neighbours; the band takes each bin by the part of it inside. The
    package's one rule for integrating a spectral density.

    Parameters
    ----------
    psd : array_like
        One-sided power spectral density, non-negative: one spectrum, or one
        per cell of the other axes.
    frequencies : array_like
        Frequencies, Hz, strictly increasing, one per sample along ``axis``.
    freq_min : float, optional
        Lower edge of the band, Hz. Default is None: the lower edge of the
        first bin, clipped at 0 Hz.
    freq_max : float, optional
        Upper edge of the band, Hz. Default is None: the upper edge of the
        last bin.
    axis : int, optional
        The frequency axis. Default is -1.

    Returns
    -------
    float or ndarray
        Band power in ``psd`` units × Hz (Pa²/Hz gives Pa²): a float for one
        spectrum, else ``psd``'s shape without ``axis``.

    Raises
    ------
    ConfigurationError
        ``psd.shape_mismatch`` (a spectrum and an axis that do not fit),
        ``frequencies.no_band`` (fewer than two samples, none above 0 Hz),
        ``axis.not_increasing``, ``value.negative`` (a negative density),
        ``freq_min.not_below_freq_max``, ``band.not_covered`` (a band past the
        bins, or inside the 0 Hz bin alone), ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``.

    See Also
    --------
    band_level : The same band sum on a level density.
    uacpy.acoustic_signal.band_levels : Standard bands of a record.

    Examples
    --------
    >>> from uacpy.acoustics import integrate_psd
    >>> integrate_psd([1.0, 1.0, 1.0, 1.0], [10.0, 20.0, 30.0, 40.0])
    40.0
    >>> integrate_psd([1.0, 1.0, 1.0, 1.0], [10.0, 20.0, 30.0, 40.0], 15.0, 35.0)
    20.0
    """
    return _integrate_psd(psd, frequencies, freq_min, freq_max, axis,
                          who="integrate_psd")


def _integrate_psd(psd, frequencies, freq_min, freq_max, axis, *, who,
                   psd_name='psd', frequencies_name='frequencies'):
    """:func:`integrate_psd` reporting its refusals as ``who``, the public
    function the caller called (``band_level``, ``weighted_level``), with
    ``psd_name`` and ``frequencies_name`` the names of its arguments."""
    psd = np.asarray(psd, dtype=float)
    f = np.asarray(frequencies, dtype=float)
    if psd.ndim == 0 or f.ndim != 1:
        raise ConfigurationError(
            f"{who}: {psd_name} holds spectra along axis= and "
            f"{frequencies_name} is one 1-D axis; got shapes {psd.shape} and "
            f"{f.shape}.",
            code='psd.shape_mismatch',
            parameter=frequencies_name if psd.ndim else psd_name)
    axis = normalize_axis(psd, axis, who)
    if psd.shape[axis] != f.size:
        raise ConfigurationError(
            f"{who}: {psd_name} has {psd.shape[axis]} samples along "
            f"axis={axis} (shape {psd.shape}) but {frequencies_name} has "
            f"{f.size}; one value of {psd_name} per frequency along axis=.",
            code='psd.shape_mismatch', parameter=frequencies_name)
    if f.size < 2:
        raise ConfigurationError(
            f"{who}: {frequencies_name} must hold at least two samples to "
            f"span a band; got {f.size}.",
            code='frequencies.no_band', parameter=frequencies_name)
    if not f[-1] > 0:
        raise ConfigurationError(
            f"{who}: {frequencies_name} must reach above 0 Hz to span a band "
            f"(a sample at or below 0 Hz is in no band); the last is "
            f"{f[-1]:g} Hz.",
            code='frequencies.no_band', parameter=frequencies_name)
    if np.any(np.diff(f) <= 0):
        raise ConfigurationError(
            f"{who}: {frequencies_name} must be strictly increasing; got "
            f"{int(np.count_nonzero(np.diff(f) <= 0))} non-increasing "
            f"step(s).",
            code='axis.not_increasing', parameter=frequencies_name)
    if np.any(psd < 0):
        raise ConfigurationError(
            f"{who}: {psd_name} holds {int(np.count_nonzero(psd < 0))} "
            f"negative value(s); a power spectral density is non-negative.",
            code='value.negative', parameter=psd_name)
    bin_lo, bin_hi = bin_edges(f)
    covered_min, covered_max = covered_extent(f)
    lo = covered_min if freq_min is None else float(freq_min)
    hi = covered_max if freq_max is None else float(freq_max)
    if not lo < hi:
        raise ConfigurationError(
            f"{who}: need freq_min < freq_max; got [{lo:g}, {hi:g}] Hz.",
            code='freq_min.not_below_freq_max', parameter='freq_min')
    (idx, share), = fractional_bin_weights(f, [(lo, None, hi)])
    below = lo < covered_min * (1.0 - BAND_EDGE_RTOL)
    if below or hi > covered_max * (1.0 + BAND_EDGE_RTOL):
        raise ConfigurationError(
            f"{who}: the band [{lo:g}, {hi:g}] Hz reaches past the "
            f"bins of the spectrum, [{covered_min:g}, {covered_max:g}] Hz; "
            f"the covered part alone is not the band's power.",
            remediation="Pass a spectrum that spans the band, or a band "
                        "inside it.",
            code='band.not_covered',
            parameter='freq_min' if below else 'freq_max')
    if not overlaps_a_counted_bin((idx, share)):
        raise ConfigurationError(
            f"{who}: the band [{lo:g}, {hi:g}] Hz lies wholly inside the "
            f"0 Hz sample's bin, which holds the record's mean and no band's "
            f"power: no bin that counts states its power.",
            remediation="Pass a band reaching above the first positive "
                        "bin's lower edge, or a spectrum with finer bins.",
            code='band.not_covered', parameter='freq_max')
    # Only the bins the band overlaps are read, so a sample outside it
    # (a NaN, say) does not reach the sum.
    x = np.moveaxis(psd, axis, -1)[..., idx]
    power = (x * (share * (bin_hi - bin_lo)[idx])).sum(axis=-1)
    return float(power) if power.ndim == 0 else power


def band_level(level_density_dB, frequencies, freq_min=None,
               freq_max=None, *, axis: int = -1):
    """Return the band level (dB re ref²) of a level density (dB re ref²/Hz).

    The bin sum of :func:`integrate_psd` on the linear density; a band whose
    every level is ``-inf`` is ``-inf``.

    Parameters
    ----------
    level_density_dB : array_like
        Level density, dB re ref²/Hz: one spectrum, or one per cell of the
        other axes.
    frequencies : array_like
        Frequencies, Hz, strictly increasing, one per sample along ``axis``.
    freq_min : float, optional
        Lower edge of the band, Hz. Default is None: the lower edge of the
        first bin, clipped at 0 Hz.
    freq_max : float, optional
        Upper edge of the band, Hz. Default is None: the upper edge of the
        last bin.
    axis : int, optional
        The frequency axis. Default is -1.

    Returns
    -------
    float or ndarray
        Band level, dB re ref²: a float for one spectrum, else the input's
        shape without ``axis``.

    Raises
    ------
    ConfigurationError
        ``psd.shape_mismatch`` (a spectrum and an axis that do not fit),
        ``frequencies.no_band`` (fewer than two samples, none above 0 Hz),
        ``axis.not_increasing``, ``value.negative`` (a negative density),
        ``freq_min.not_below_freq_max``, ``band.not_covered`` (a band past the
        bins, or inside the 0 Hz bin alone), ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``.

    See Also
    --------
    integrate_psd : The band sum on a linear density.

    Examples
    --------
    >>> from uacpy.acoustics import band_level
    >>> round(band_level([60.0, 60.0, 60.0, 60.0], [10.0, 20.0, 30.0, 40.0]), 2)
    76.02
    """
    return _band_level(level_density_dB, frequencies, freq_min, freq_max,
                       axis, who="band_level")


def _band_level(level_density_dB, frequencies, freq_min, freq_max, axis, *,
                who, density_name='level_density_dB',
                frequencies_name='frequencies'):
    """:func:`band_level` reporting its refusals as ``who`` with its
    arguments' names (:func:`_integrate_psd`)."""
    names = dict(who=who, psd_name=density_name,
                 frequencies_name=frequencies_name)
    density = np.asarray(level_density_dB, dtype=float)
    linear = 10.0 ** (density / 10.0)
    power = _integrate_psd(linear, frequencies, freq_min, freq_max, axis,
                           **names)
    with np.errstate(divide='ignore'):
        level = 10.0 * np.log10(power)
    return float(level) if np.ndim(level) == 0 else level


def received_level_dB(source_level_dB, tl_dB):
    """Return the received level ``SL - TL`` (dB re 1 µPa²).

    A loss of ``+inf`` receives ``-inf``; a NaN stays NaN.

    Parameters
    ----------
    source_level_dB : float or array_like
        Source level, dB re 1 µPa² m².
    tl_dB : float or array_like
        Transmission loss, dB re 1 m, broadcast against the source level.

    Returns
    -------
    float or ndarray
        Received level, dB re 1 µPa², in the broadcast shape; a float for
        scalars.

    See Also
    --------
    transmission_loss_dB : The loss of a complex pressure.

    Examples
    --------
    >>> from uacpy.acoustics import received_level_dB
    >>> received_level_dB(180.0, 60.0)
    120.0
    """
    sl = np.asarray(source_level_dB, dtype=float)
    tl = np.asarray(tl_dB, dtype=float)
    level = sl - tl
    return float(level) if level.ndim == 0 else level
