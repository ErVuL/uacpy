"""Time-averaged spectral and level estimates of a recorded signal.

:func:`welch`, :func:`constant_q` and :func:`sound_exposure` say what a
record holds on average, each as a :class:`SpectralEstimate`; their
``probabilistic_`` twins give the distribution of the level over the
record's segments as a :class:`ProbabilisticSpectralEstimate`. The
constant-Q machinery is in :mod:`~uacpy.acoustic_signal.cqt`, the
standard band ladders in :mod:`~uacpy.acoustic_signal.bands`.
"""

from __future__ import annotations

import warnings
from collections import namedtuple
import numpy as np
import scipy.signal as _sig
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning, ValidityWarning,
)
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core.acoustics import power_to_dB
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import (
    _MAX_CHANNELS_GUESSED, normalize_axis, refuse_non_finite_samples,
    require_finite_signal, require_non_negative,
    require_positive_finite_scalar,
)
from uacpy.acoustic_signal._windows import (
    _DEFAULT_NPERSEG, _welch_noverlap, _welch_nperseg,
)
from uacpy.acoustic_signal._results import (
    POWER_UNITS, PlottedResult, level_unit,
)


# ──────────────────────────────────────────────────────────────────────
# Spectral estimators
#
# The six — welch, constant_q and
# sound_exposure, each with a probabilistic twin — and their two result types.
# ──────────────────────────────────────────────────────────────────────

def _warn_two_sided(who: str, data):
    """Warn that complex input yields a two-sided, unsorted frequency axis.

    scipy's Welch/spectrogram switch to ``return_onesided=False`` for complex
    input: the axis then runs ``0 .. fs/2`` and continues at ``-fs/2 .. 0``,
    which is neither one-sided nor monotonic, so anything that assumes an
    ascending axis (interpolation, band selection, a plot) reads it wrong.
    The estimate itself is correct — only the docstrings' one-sided promise
    does not hold — so this is a warning, not the rejection the real-pressure
    estimators (``sound_exposure``, ``cwt``, ``analytic_signal``) issue.
    """
    if np.iscomplexobj(data):
        warnings.warn(
            f"{who}: complex input gives a TWO-SIDED spectrum — "
            f"'frequencies' runs 0..fs/2 then -fs/2..0 and is not sorted, and "
            f"the density is not the one-sided Pa²/Hz this function "
            f"documents. Sort both arrays together (i = np.argsort(f)) or "
            f"np.fft.fftshift them, or pass a real pressure series.",
            ValidityWarning, skip_file_prefixes=USER_FRAME_SKIP)


#: The three normalisations every spectral estimator here offers.
#:
#: ``'density'`` divides by the window's noise-equivalent bandwidth, giving
#: power per hertz (Pa²/Hz). The result is then independent of ``window`` and
#: ``nperseg``, which is what makes it the statistic for NOISE.
#:
#: ``'spectrum'`` does not, giving the power in each band (Pa²). An on-bin tone
#: reads its full A²/2, which is what makes it the statistic for TONES and for
#: band levels.
#:
#: ``'exposure'`` multiplies the band power by the record's duration, giving
#: the energy in each band (Pa²·s) — the quantity ISO 18405 calls sound
#: exposure, and with a ``band_type`` the sound exposure level per standard
#: band. It is the one scaling that depends on how long the record
#: is, which is the point: an event is measured by the energy it delivers,
#: not by the power it averages.
#: It also pins the window (:data:`_BAND_WINDOW`, boxcar with no overlap),
#: because only an energy-preserving window keeps the sum over bins equal to
#: the signal's own energy.
#:
#: Density and spectrum differ by that bandwidth — 70.3 Hz, or 18.5 dB, for a
#: 1024-point Hann at 48 kHz — and spectrum and exposure by the duration, so
#: which one a number is cannot be read off its value.
_SPECTRAL_SCALINGS = ("density", "spectrum", "exposure")


#: What a BIN estimator offers: the two normalisations that are one
#: divide apart. An energy is :func:`sound_exposure`'s, for the reason
#: :func:`_require_bin_scaling` gives.
_BIN_SCALINGS = ("density", "spectrum")


#: Standard ladders :func:`sound_exposure` can integrate its bins into.
#:
#: ``'decidecade'`` (centres ``1000*10**(n/10)``, ISO 18405) and ``'octave'``
#: (every third decidecade) are the IEC 61260-1 base-10 ladders, and
#: ``'linear'`` is ``n_bands`` equal-width bands. ``None``, the
#: default, reports the method's own bins.
#:
#: Only the Welch bins can be integrated: they are orthogonal, so each bin's
#: energy is shared out once over the bands its interval overlaps and the
#: weighted sum is the band's power. Constant-Q
#: kernels overlap by construction, so summing them would count the same
#: energy more than once — asking for both raises.
BAND_TYPES = ("decidecade", "octave", "linear")


#: Options that belong to the banding rather than to either method, so they
#: are refused when no ``band_type`` was asked for: there is nothing for them
#: to describe.
_BAND_OPTIONS = ("n_bands", "batch_size", "weighting")


#: How much of a record the band method reads at a time when ``batch_size`` is
#: left unset, rounded to whole segments. Large enough that the per-batch
#: overhead is negligible, small enough that a multi-hour record never
#: materialises as one segment matrix.
_TARGET_BATCH_SAMPLES = 262144


def _scipy_segment(window, nperseg, n):
    """Samples per segment :func:`scipy.signal.welch` uses on an ``n``-sample
    record: ``nperseg`` when given, else the length of an array window, or
    256 for a named one. A named window's segment is clamped to the record;
    an array window is never clamped (scipy refuses one longer than the
    record)."""
    if not isinstance(window, (str, tuple)):
        return len(window) if nperseg is None else int(nperseg)
    return min(256 if nperseg is None else int(nperseg), n)


def _welch_in_batches(data, sample_rate, *, window, nperseg, noverlap,
                      average, **welch_options):
    """:func:`scipy.signal.welch`, reading a long record in batches of whole
    segments when ``average='mean'``.

    The mean of every segment's periodogram is the segment-count-weighted
    mean of the batch means, so the answer is welch's own; what changes is
    that scipy builds the segment matrix of one batch (near
    :data:`_TARGET_BATCH_SAMPLES` samples) at a time instead of the whole
    record's, which for a 10-min 96 kHz file is ~1.7 GiB. ``'median'`` needs
    every segment at once and a record of one batch or less gains nothing,
    so both go to scipy unchanged — including its warning for a segment
    longer than the record."""
    def welch(chunk, segment):
        return _sig.welch(chunk, sample_rate, window=window, nperseg=segment,
                          noverlap=noverlap, average=average, **welch_options)

    n = np.shape(data)[-1]
    segment = _scipy_segment(window, nperseg, n)
    step = segment - int(noverlap)
    n_segments = (n - segment) // step + 1 if step > 0 else 0
    per_batch = max(1, _TARGET_BATCH_SAMPLES // max(step, 1))
    if average != "mean" or step <= 0 or n_segments <= per_batch:
        return welch(data, nperseg)
    data = np.asarray(data)
    total = 0.0
    for first in range(0, n_segments, per_batch):
        count = min(per_batch, n_segments - first)
        start = first * step
        freqs, mean = welch(data[..., start:start + (count - 1) * step
                                 + segment], segment)
        total = total + mean * count
    return freqs, total / n_segments


#: Window each scaling uses when the caller names none, because the two are
#: measuring different things and the best window differs with the question.
#:
#: A density averages noise, where a narrow main lobe matters and scalloping
#: does not: ``hann``, 1.50-bin noise-equivalent bandwidth.
#:
#: A spectrum reads a tone's level, where scalloping IS the error: a tone half
#: a bin off centre reads 1.42 dB low under ``hann`` and about 0.01 dB low
#: under ``flattop``. The cost is resolution — flat-top's noise-equivalent
#: bandwidth is 3.77 bins against hann's 1.50, and its main lobe 10 bins
#: against hann's 4 — so two tones closer than that merge. Pass
#: ``window='hann'`` to a spectrum when resolving neighbours matters more than
#: reading their exact level.
#: Constant-Q keeps hann under both scalings: a kernel's length sets its
#: bin's bandwidth, so swapping in flattop would widen every bin by 2.5x and
#: change the Q the method is named for. Welch has no such coupling.
_DEFAULT_WINDOW = {
    "welch": {"density": "hann", "spectrum": "flattop"},
    "constant_q": {"density": "hann", "spectrum": "hann"},
}


#: Integrating bins into bands needs every bin counted once and whole, which
#: only a rectangular window with no overlap gives, so banding pins the window
#: whatever the scaling is.
_BAND_WINDOW = "boxcar"


# The time-axis guard reads a trailing axis of at most _MAX_CHANNELS_GUESSED
# (core._validate, shared with write_wav) as a channel count rather than a
# record: ``read_wav`` (and soundfile) return ``(n_samples, n_channels)``, and
# a transform along that last axis is 2-3 "samples" long.


def _time_axis_last(data, axis, who, *, name="data", verb="transformed"):
    """``data`` with its time axis moved last, ready for an estimator.

    ``axis=None`` means the last axis, as in scipy, but an input shaped like a
    multichannel record — ``(n_samples, n_channels)``, the layout
    :func:`uacpy.io.read_wav` returns — is refused rather than transformed
    along its channels: a Welch estimate of a (48000, 3) array along its last
    axis is 48 000 two-bin "spectra", with no error. Pass ``axis=0`` for that
    layout, or ``axis=-1`` to confirm the last axis is time.

    The refusals of a ragged input and of the layout name the caller's
    argument ``name``, and the layout one says what the caller would have
    done along the channels, ``verb`` (a past participle); an ``axis`` the
    array does not have is refused by :func:`normalize_axis`.
    """
    try:
        arr = np.asarray(data)
    except ValueError as exc:
        raise ConfigurationError(
            f"{who}: {name} is not a rectangular array ({exc}).",
            remediation="Pass one record as a 1-D array, or channels of "
                        "equal length as a 2-D array.",
            code='signal.not_an_array', parameter=name) from exc
    if arr.dtype == object:
        # Not numeric (a Field, say): the signal validator downstream names
        # what was passed and the bridge to its data.
        return data
    if axis is None:
        if (arr.ndim == 2 and arr.shape[-1] <= _MAX_CHANNELS_GUESSED
                and arr.shape[0] > arr.shape[-1]):
            raise ConfigurationError(
                f"{who}: {name} is shaped {arr.shape}, which reads as "
                f"(n_samples, n_channels) — read_wav's layout — so the last "
                f"axis would be {verb} across the channels.",
                remediation="Pass axis=0 for (n_samples, n_channels), or "
                            "axis=-1 if the last axis really is time.",
                code='axis.ambiguous', parameter='axis')
        return arr
    return np.moveaxis(arr, normalize_axis(arr, axis, who), -1)


def _is_record_list(data):
    """Whether ``data`` is a list of records (the probabilistic estimators'
    form for records of different lengths) rather than one record's samples.

    A list whose first element is itself a sequence is a list of records; a
    list of numbers is a plain signal.
    """
    return isinstance(data, list) and len(data) > 0 and np.ndim(data[0]) >= 1


def _split_records(data, who):
    """The 1-D records a probabilistic estimator pools into one histogram.

    A list of records is taken as it is; an array has its time axis last
    already, and every other axis is a channel contributing its own record.
    """
    if isinstance(data, list):
        records = [np.asarray(s) for s in data]
        for i, s in enumerate(records):
            if s.ndim != 1:
                raise ConfigurationError(
                    f"{who}: a list of records must hold 1-D arrays; "
                    f"list element {i} has ndim={s.ndim}.")
        return records
    data = np.asarray(data)
    return list(data.reshape(-1, data.shape[-1])) if data.ndim > 1 else [data]


def _trim_record(data, sample_rate, integration_time, who):
    """The first ``integration_time`` seconds of ``data``, or all of it.

    ISO 18405's integration time, and the same idea for the other statistics:
    the stretch of record the estimate is taken over. Guarded before it
    reaches the slice, because a negative one is a Python end-slice — -1.0 s
    of a 5 s record would return bit-identically what +4.0 s returns — and
    NaN / Inf raise an untyped ValueError out of ``int()``.
    """
    if integration_time is None:
        return data
    # Records of different lengths share no last axis to slice.
    if _is_record_list(data):
        shapes = [np.shape(s) for s in data]
        if len(set(shapes)) > 1:
            raise ConfigurationError(
                f"{who}: integration_time= takes the first seconds of one "
                f"record, and the {len(shapes)} records given have different "
                f"shapes {sorted(set(shapes))}.",
                remediation="Trim each record to the stretch wanted before "
                            "passing the list, or leave integration_time "
                            "unset to use every record whole.")
    # Before the arithmetic below divides by it: a zero or non-finite rate
    # reaches this function ahead of the estimator's own check (the trim
    # happens first), and 1/0 is a ZeroDivisionError with no name on it.
    sample_rate = require_positive_finite_scalar(
        sample_rate, who, "sample_rate", " Hz")
    integration_time = require_positive_finite_scalar(
        integration_time, who, "integration_time", " s")
    n = min(int(integration_time * sample_rate), np.shape(data)[-1])
    if n < 1:
        raise ConfigurationError(
            f"{who}: no samples to integrate — integration_time="
            f"{integration_time:g} s is shorter than one sample at "
            f"{sample_rate:g} Hz.",
            remediation=f"Pass integration_time >= "
                        f"{1.0 / float(sample_rate):g} s, or leave it unset "
                        f"to use the whole record.")
    return np.asarray(data)[..., :n]


def _crop_to_range(frequencies, values, freq_min, freq_max):
    """The bins inside ``[freq_min, freq_max]``, for a method that computes them all.

    Welch resolves the whole spectrum whatever range is asked for, so the
    range is a crop of what came back rather than a saving — the estimate in
    the bins that remain is the one it would have been either way.
    """
    if freq_min is None and freq_max is None:
        return frequencies, values
    keep = np.ones(np.shape(frequencies), dtype=bool)
    if freq_min is not None:
        keep &= frequencies >= freq_min
    if freq_max is not None:
        keep &= frequencies <= freq_max
    return frequencies[keep], values[..., keep]


class SpectralEstimate(PlottedResult,
                       namedtuple("SpectralEstimate", "frequencies power")):
    """An averaged power estimate: ``frequencies`` and linear ``power``.

    Unpacks as ``frequencies, power``; what the values mean rides on
    attributes, kept through pickling and copying, not part of equality.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis or band centres, Hz.
    power : ndarray
        Linear power, frequency last.
    scaling : {'density', 'spectrum', 'exposure'}, optional
        Pa²/Hz, Pa² per bin, or Pa²·s per band. Default is ``'density'``.
    method : {'welch', 'constant_q'}, optional
        Equal-width or geometric bins. Default is ``'welch'``.
    bands : tuple of ndarray, optional
        ``(low, center, high)`` edges when the values sit on standard bands.
        Default is None.
    band_type : str, optional
        The ladder of ``bands``. Default is None.

    See Also
    --------
    welch : The equal-width estimate.
    sound_exposure : The band exposure.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(10000) / fs)
    >>> est = sig.welch(x, fs, nperseg=1000)
    >>> est.scaling, est.method, est.power.shape
    ('density', 'welch', (501,))
    """

    _attrs = ("scaling", "method", "bands", "band_type")

    def __new__(cls, frequencies, power, scaling="density", method="welch",
                bands=None, band_type=None):
        self = super().__new__(cls, frequencies, power)
        self.scaling = str(scaling)
        self.method = str(method)
        self.bands = bands
        self.band_type = band_type
        return self

    def _plotter_name(self):
        # A banded estimate is drawn as bars over its standard bands
        # (plot_band_levels), since its values belong to whole bands rather
        # than to points on a frequency axis; a bin estimate as a line
        # (plot_psd). The unit and the title come from the estimate's own
        # scaling and method, so the call cannot mislabel it.
        return "plot_band_levels" if self.bands is not None else "plot_psd"

    def level_dB(self, ref=REFERENCE_PRESSURE_WATER):
        """Return ``power`` as a level in dB re ``ref``, the level ``plot()`` draws.

        dB re ``ref**2``/Hz for a density, ``ref**2`` for a spectrum, ``ref**2``·s per
        band for an exposure.

        Parameters
        ----------
        ref : float, optional
            Reference pressure, Pa; ``REFERENCE_PRESSURE_AIR`` for air. Default is
            1e-06.

        Returns
        -------
        numpy.ndarray
            The levels, the shape of ``power``.
        """
        return power_to_dB(self.power, ref)

    def band_levels(self, *, band_type="decidecade", freq_min=None,
                    freq_max=None, ref=REFERENCE_PRESSURE_WATER):
        """Return the estimate's bins summed into a standard ladder's band levels.

        :func:`~uacpy.acoustic_signal.band_levels` of ``power``; one band row per
        channel.

        Parameters
        ----------
        band_type : {'decidecade', 'octave'}, optional
            The ladder. Default is ``'decidecade'``.
        freq_min : float, optional
            Bottom of the band span, Hz. Default is None: the grid's.
        freq_max : float, optional
            Top of the band span, Hz. Default is None: the grid's.
        ref : float, optional
            Reference pressure, Pa. Default is 1e-06.

        Returns
        -------
        BandLevels
            The band levels, dB re ``ref**2``.

        Raises
        ------
        ConfigurationError
            ``choice.unknown``; without a code: a ``scaling`` other than
            ``'density'``, values already on bands, and the refusals of
            :func:`~uacpy.acoustic_signal.band_levels`.

        Warns
        -----
        NumericsWarning
            Bands holding fewer than two bins.
        """
        who = "SpectralEstimate.band_levels"
        if self.bands is not None:
            raise ConfigurationError(
                f"{who}: this estimate's values already sit on "
                f"{self.band_type} bands.",
                remediation="Read its levels with level_dB(), or estimate "
                            "on bins (welch) to sum them into another "
                            "ladder.")
        if self.scaling != "density":
            raise ConfigurationError(
                f"{who}: band levels sum the bins of a density (Pa²/Hz), "
                f"and this estimate holds scaling={self.scaling!r}.",
                remediation="Estimate with scaling='density' (welch's "
                            "default).")
        # Deferred: bands imports this module at load time.
        from uacpy.acoustic_signal.bands import band_levels
        return band_levels(self.power, self.frequencies, band_type=band_type,
                           freq_min=freq_min, freq_max=freq_max, ref=ref)

    def _field_units(self):
        return {"frequencies": "Hz", "power": POWER_UNITS[self.scaling]}


class ProbabilisticSpectralEstimate(
        PlottedResult,
        namedtuple("ProbabilisticSpectralEstimate",
                   "frequencies level_edges_dB pdf")):
    """A histogram of spectral levels, one probability column per frequency.

    What the ``probabilistic_*`` estimators return. Unpacks as
    ``frequencies, level_edges_dB, pdf``; the rest are attributes, named as on
    :class:`SpectralEstimate`.

    Parameters
    ----------
    frequencies : ndarray
        Frequency axis (or band centres), Hz.
    level_edges_dB : ndarray
        Level bin edges, dB.
    pdf : ndarray
        Density ``(n_levels, n_frequencies)``, integrating to 1 over the window.
    mean_dB : ndarray, optional
        Mean level per frequency over every segment with energy. Default is None.
    std_dB : ndarray, optional
        Its standard deviation. Default is None.
    level_step_dB : float, optional
        Height of one level bin, dB. Default is None.
    segment_duration : float, optional
        Seconds each sample describes, None for constant Q. Default is None.
    ref : float, optional
        Reference pressure of the levels, Pa. Default is 1e-06.
    scaling : str, optional
        ``'density'``, ``'spectrum'`` or ``'exposure'``. Default is ``'density'``.
    method : str, optional
        ``'welch'`` or ``'constant_q'``. Default is ``'welch'``.
    bands : tuple of ndarray, optional
        ``(low, center, high)`` band edges, Hz, on standard bands. Default is None.
    band_type : str, optional
        The ladder of ``bands``. Default is None.
    segment_levels_dB : ndarray, optional
        Level of every segment, ``(n_segments, n_frequencies)``, records pooled
        in turn; None for constant Q. Default is None.
    segment_times : ndarray, optional
        Centre time of each segment in its record, s. Default is None.

    See Also
    --------
    probabilistic_welch : The Welch histogram.
    level_histogram : The histogram rule.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> noise = np.random.default_rng(0).standard_normal(20000)
    >>> p = sig.probabilistic_welch(noise, fs, nperseg=256)
    >>> p.pdf.shape, p.segment_levels_dB.shape
    ((150, 129), (39, 129))
    """

    _attrs = ("mean_dB", "std_dB", "level_step_dB", "segment_duration", "ref",
              "scaling", "method", "bands", "band_type",
              "segment_levels_dB", "segment_times")

    def _declared_dims(self):
        # pdf's level axis has no field of its own length (level_edges_dB is
        # one longer), and level_edges_dB itself is no axis of pdf, so a length
        # match could name either after frequencies.
        return {"pdf": ("level", "frequencies"),
                "level_edges_dB": ("level_edges_dB_dim0",)}

    def __new__(cls, frequencies, level_edges_dB, pdf, *, mean_dB=None,
                std_dB=None, level_step_dB=None, segment_duration=None,
                ref=REFERENCE_PRESSURE_WATER, scaling="density",
                method="welch", bands=None, band_type=None,
                segment_levels_dB=None, segment_times=None):
        self = super().__new__(cls, frequencies, level_edges_dB, pdf)
        self.segment_levels_dB = segment_levels_dB
        self.segment_times = segment_times
        self.mean_dB = mean_dB
        self.std_dB = std_dB
        self.level_step_dB = level_step_dB
        self.segment_duration = segment_duration
        self.ref = float(ref)
        self.scaling = str(scaling)
        self.method = str(method)
        self.bands = bands
        self.band_type = band_type
        return self

    def percentiles(self, q):
        """Return level percentiles (dB) per frequency over every segment.

        Read off ``segment_levels_dB``, not clipped by the histogram window.

        Parameters
        ----------
        q : float or array_like
            Percentiles, 0 to 100.

        Returns
        -------
        ndarray
            ``(len(q), n_frequencies)``, or ``(n_frequencies,)`` for a scalar ``q``.

        Raises
        ------
        ConfigurationError
            Without a code: a constant-Q estimate, which keeps no per-segment
            levels; ``q`` outside 0 to 100.
        """
        if self.segment_levels_dB is None:
            raise ConfigurationError(
                "ProbabilisticSpectralEstimate.percentiles: this "
                f"{self.method!r} estimate keeps no per-segment levels (its "
                f"frames per bin differ in number), so there is no "
                f"population to take percentiles of.",
                remediation="Use probabilistic_welch or "
                            "probabilistic_sound_exposure, whose estimates "
                            "keep segment_levels_dB.")
        return level_percentiles(self.segment_levels_dB, q)

    def _plotter_name(self):
        # One plotter for every estimator: it reads ref, scaling and the
        # method off the result, so the level axis names the reference the
        # estimate was computed against and claims "/Hz" only over a density.
        return "plot_ppsd"

    def _field_units(self):
        return {"frequencies": "Hz",
                "level_edges_dB": level_unit(self.ref, self.scaling),
                "pdf": "1/dB"}


def _require_bin_scaling(scaling, who):
    """A bin estimator returns a power, never an energy.

    ``'exposure'`` is the third member of :data:`_SPECTRAL_SCALINGS`, but only
    :func:`sound_exposure` reaches it: an energy needs a rectangular window,
    no overlap and no detrending, and those are not arguments there — which
    is the whole point of it being its own function. Reaching it through a bin
    estimator would honour that estimator's own window and overlap instead,
    and return a number 0.9 % out at the default settings and 54 % out under
    ``window='hann'``, with nothing in it to say so.
    """
    if scaling not in _BIN_SCALINGS:
        raise ConfigurationError(
            f"{who}: unknown scaling {scaling!r}.",
            remediation=f"Use one of {_BIN_SCALINGS}: 'density' for power per "
                        f"hertz (noise), 'spectrum' for power per band "
                        f"(tones). For the energy a record delivered, call "
                        f"sound_exposure(), which pins the window and overlap "
                        f"that identity needs.")


def _check_band_type(band_type, who):
    """The ladder a caller named has to be one the package builds.

    The other ways a banding request could go wrong — a ladder over
    constant-Q kernels, a Welch knob that breaks the bin sum, a banding
    option with no banding — cannot be reached: no function's
    signature offers that combination, which is the point of a function per
    statistic.
    """
    if band_type not in BAND_TYPES:
        raise ConfigurationError(
            f"{who}: unknown band_type {band_type!r}.",
            remediation=f"Use one of {BAND_TYPES}.")


def _check_n_bands(band_type, n_bands, who):
    """``n_bands`` is the band count of ``band_type='linear'`` alone: that
    ladder has no count of its own, so an unset one is refused; the
    geometric ladders' bands are fixed by IEC 61260-1, so a given one is not
    used, and a notice says so."""
    if band_type == "linear" and n_bands is None:
        raise ConfigurationError(
            f"{who}: band_type='linear' cuts the range into n_bands "
            f"equal-width bands, and n_bands was not given.",
            remediation="Pass n_bands, the number of bands, or use "
                        "band_type='decidecade' or 'octave', whose bands "
                        "the standard fixes.")
    if band_type in ("decidecade", "octave") and n_bands is not None:
        warnings.warn(
            f"{who}: n_bands={n_bands!r} is not used: band_type="
            f"{band_type!r} is a standard ladder whose bands IEC 61260-1 "
            f"fixes; n_bands is the band count of band_type='linear'.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)


def _estimate(data, sample_rate, *, method="welch", scaling="density",
                      window=None, freq_min=None, freq_max=None, band_type=None,
                      integration_time=None, who="welch", axis=None,
                      **options):
    """Power estimate over frequency, under any method and any scaling.

    Returns a :class:`SpectralEstimate` carrying both choices, so a consumer
    never has to be told what it holds.

    ``method`` resolves the frequency axis: ``'welch'`` averages uniform
    segments into equal-width bins and takes ``nperseg`` / ``noverlap`` /
    ``nfft``; ``'constant_q'`` correlates one Q-cycle kernel per geometric
    bin and takes ``bins_per_octave``. The option IS the method, so an
    option belonging to the other method raises rather than being ignored.
    Reporting on standard bands is not a third method: it is the Welch bins
    summed into the bands of ``band_type``.

    ``band_type`` (:data:`BAND_TYPES`) reports on standard frequency bands
    instead of on the method's own bins: the Welch bins summed into each
    band, which is exact because they are orthogonal. It takes ``n_bands``
    (for ``'linear'``) and ``batch_size``, pins the window to ``boxcar`` so
    every bin is counted once and whole, and is refused over constant-Q,
    whose kernels overlap. Unset, the estimate is per bin.

    ``scaling`` (:data:`_SPECTRAL_SCALINGS`) sets the normalisation, and it is
    orthogonal to the method: ``'density'`` divides each bin's power by that
    bin's own noise-equivalent bandwidth — one number for Welch, a different
    one per bin for constant-Q, since its bins widen with frequency —
    ``'spectrum'`` leaves the power in the band, and ``'exposure'`` multiplies
    it by the duration of the record, giving the energy per band (Pa²·s).

    ``freq_min`` / ``freq_max`` are the frequency range of the estimate under every
    method, and ``integration_time`` the stretch of record it is taken over
    (seconds from the start). What an unset one means is the method's own
    answer: Welch resolves the whole spectrum and the range crops what comes
    back, constant-Q starts at 20 Hz and stops below the near-Nyquist bins
    whose image leaks into a tone's level, and the band ladder
    spans the 10 Hz to 20 kHz reporting range.

    ``window=None`` takes the default that scaling measures best under that
    method (:data:`_DEFAULT_WINDOW`), which is ``flattop`` for a Welch
    spectrum, ``boxcar`` wherever the sum has to equal the record's energy,
    and ``hann`` otherwise; see :func:`welch` for why.

    :func:`welch`, :func:`constant_q` and :func:`sound_exposure` are the public
    doors onto this; each names one statistic and takes only the arguments
    that statistic can honour.

    Reference-free (linear). Convert to dB at plot time with
    :func:`uacpy.plot.plot_psd` (which takes ``ref=``).
    """
    # Deferred: bands and cqt import this module at load
    # time, so the two cannot be imported back at the top.
    from uacpy.acoustic_signal.bands import _band_estimate
    from uacpy.acoustic_signal.cqt import _constant_q_estimate
    if scaling not in _SPECTRAL_SCALINGS:
        raise ConfigurationError(
            f"{who}: unknown scaling {scaling!r}.",
            remediation=f"Use one of {_BIN_SCALINGS}, or sound_exposure() "
                        f"for the energy a record delivered.",
        )
    band_options = {k: options.pop(k) for k in _BAND_OPTIONS if k in options}
    data = _time_axis_last(data, axis, who)
    window = (_BAND_WINDOW if band_type is not None else
              _DEFAULT_WINDOW[method][scaling]) if window is None else window
    data = _trim_record(data, sample_rate, integration_time, who)
    if band_type is not None:
        # Not a third way of resolving frequency: the Welch bins this same
        # function returns, summed into the ladder. ``_band_estimate`` calls
        # back into it, so there is one estimator underneath.
        band_range = {k: v for k, v in (("freq_min", freq_min), ("freq_max", freq_max))
                      if v is not None}
        # A ladder is reached only by the exposure doors (sound_exposure and
        # its histogram twin), so the band values are exposures.
        centers, values, bands = _band_estimate(
            data, sample_rate, band_type=band_type,
            window=window, who=who, **band_range, **band_options,
            **options)
        return SpectralEstimate(centers, values, scaling, method, bands,
                                band_type)
    if method == "constant_q":
        kernel_range = {k: v for k, v in (("freq_min", freq_min), ("freq_max", freq_max))
                        if v is not None}
        arr = np.asarray(data)
        if arr.ndim > 1 and arr.dtype != object:
            # One kernel bank, run per channel: time is the last axis here
            # (moved there above) and power carries frequency last, one
            # spectrum per channel, as welch returns it.
            rows = [_constant_q_estimate(
                row, sample_rate, window=window, scaling=scaling,
                who=who, **kernel_range, **options)
                for row in arr.reshape(-1, arr.shape[-1])]
            freqs = rows[0][0]
            power = np.stack([p for _, p in rows]).reshape(
                arr.shape[:-1] + (freqs.size,))
            return SpectralEstimate(freqs, power, scaling, method)
        freqs, power = _constant_q_estimate(
            data, sample_rate, window=window,
            scaling=scaling, who=who, **kernel_range, **options)
        return SpectralEstimate(freqs, power, scaling, method)
    # Guards name the function the CALLER used, not this one: a message
    # reading "_estimate: ..." for a bad argument to ``welch`` sends the
    # reader to a function they did not call.
    data = require_finite_signal(data, who)
    sample_rate = require_positive_finite_scalar(
        sample_rate, who, "sample_rate", " Hz")
    _warn_two_sided(who, data)
    duration = np.shape(data)[-1] / float(sample_rate)
    if scaling == "exposure":
        # Welch averages whole segments and DROPS the samples that do not
        # fill one, so a plain average times the record length would quietly
        # lose the tail (0.19 % of a 4 s record at nperseg=1024). Padding to a
        # whole number of segments adds no energy, and the padded duration is
        # then what turns the average back into the energy that passed the
        # sensor — exactly, for any nperseg. It is the same trick the band
        # method uses on its chunks.
        nps = int(options.get("nperseg", _DEFAULT_NPERSEG))
        n = np.shape(data)[-1]
        n_seg = max(1, -(-n // nps))
        pad = n_seg * nps - n
        if pad:
            data = np.pad(np.asarray(data),
                          [(0, 0)] * (np.ndim(data) - 1) + [(0, pad)])
        duration = n_seg * nps / float(sample_rate)
    nperseg = _welch_nperseg(options.get("nperseg"), window,
                             np.shape(data)[-1], who)
    noverlap = options.get("noverlap")
    # The overlap is sized on the segment scipy will use.
    segment = _scipy_segment(window, nperseg, np.shape(data)[-1])
    noverlap = (0 if noverlap is None and scaling == "exposure"
                else _welch_noverlap(noverlap, window, segment, who))
    freqs, Pxx = _welch_in_batches(
        data, sample_rate, window=window, nperseg=nperseg, noverlap=noverlap,
        nfft=options.get("nfft"),
        detrend=options.get("detrend", False if scaling == "exposure"
                            else "constant"),
        average=options.get("average", "mean"),
        scaling="spectrum" if scaling == "exposure" else scaling)
    if scaling == "exposure":
        # Parseval: with a boxcar window, no overlap and no detrending the
        # bin powers sum to the signal's mean square, so multiplying by the
        # duration gives the energy that passed the sensor, split over the
        # bins. Overlap and detrending are defaulted off here for the same
        # reason the window is boxcar, and an explicit one is honoured — that
        # is the caller saying they want the windowed estimate, and it is no
        # longer the record's energy.
        Pxx = Pxx * duration
    # Welch resolves every bin whatever range was asked for, so the range is
    # a crop of the answer rather than a cheaper answer.
    freqs, Pxx = _crop_to_range(freqs, Pxx, freq_min, freq_max)
    return SpectralEstimate(freqs, Pxx, scaling, method)


def welch(data, sample_rate, *, scaling="density", nperseg=None,
          noverlap=None, nfft=None, detrend="constant", average="mean",
          window=None, freq_min=None, freq_max=None, integration_time=None,
          axis=None):
    """Return the Welch estimate on equal-width bins: Pa²/Hz or Pa² per bin.

    Parameters
    ----------
    data : array_like
        Pressure record, Pa, time along ``axis``.
    sample_rate : float
        Sample rate, Hz.
    scaling : {'density', 'spectrum'}, optional
        ``'density'`` (Pa²/Hz, noise) or ``'spectrum'`` (Pa² per bin, an
        on-bin tone reading ``A**2/2``). Default is ``'density'``.
    nperseg : int, optional
        Segment length, no longer than the record. Default is None: 8192, the
        record if shorter, an array window's length.
    noverlap : int, optional
        Segment overlap, 0 to ``nperseg - 1``. Default is None: 78.3 % for
        flat-top, half a segment for every other window.
    nfft : int, optional
        Zero-padded FFT length. Default is None: ``nperseg``.
    detrend : str, callable or bool, optional
        Per-segment detrend: ``'constant'``, ``'linear'``, a callable, or
        False. Default is ``'constant'``.
    average : {'mean', 'median'}, optional
        Periodogram average; ``'median'`` resists transients. Default is ``'mean'``.
    window : str, optional
        Segment taper. Default is None: ``'hann'`` for a density, ``'flattop'``
        for a spectrum.
    freq_min : float, optional
        Lowest frequency reported, Hz (a crop). Default is None: 0.
    freq_max : float, optional
        Highest frequency reported, Hz. Default is None: Nyquist.
    integration_time : float, optional
        Record seconds used, from the start. Default is None: all.
    axis : int, optional
        Time axis; a 2-D ``(n_samples, n_channels)`` array is refused without
        ``axis=0``. Default is None: the last axis.

    Returns
    -------
    SpectralEstimate
        ``(frequencies, power)``, linear, frequency last, with ``scaling``.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code: an unknown ``scaling``, ``nperseg`` longer than the
        record (or segment), an array window of another length, ``noverlap``
        out of range, an ``integration_time`` under one sample.

    Warns
    -----
    ValidityWarning
        Complex input: a two-sided spectrum on an unsorted axis.

    See Also
    --------
    constant_q : Geometric bins.
    probabilistic_welch : The distribution over time segments.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(10000) / fs)
    >>> est = sig.welch(x, fs, scaling='spectrum', nperseg=1000)
    >>> peak = int(np.argmax(est.power))
    >>> float(est.frequencies[peak]), round(float(est.power[peak]), 6)
    (100.0, 0.5)
    """
    _require_bin_scaling(scaling, "welch")
    return _estimate(data, sample_rate, scaling=scaling, window=window,
                     freq_min=freq_min, freq_max=freq_max, integration_time=integration_time,
                     nperseg=nperseg, noverlap=noverlap, nfft=nfft,
                     detrend=detrend, average=average, who="welch",
                     axis=axis)


def constant_q(data, sample_rate, *, scaling="density", freq_min=20.0, freq_max=None,
               bins_per_octave=24, window="hann",
               integration_time=None, axis=None):
    """Return the constant-Q estimate on geometric bins: Pa²/Hz or Pa² per bin.

    One kernel per bin, Q cycles long, stepping a quarter kernel; frames past
    the record are dropped, so low bins average fewer frames.

    Parameters
    ----------
    data : array_like
        Pressure record, Pa, time along ``axis``.
    sample_rate : float
        Sample rate, Hz.
    scaling : {'density', 'spectrum'}, optional
        As on :func:`welch`, the density bandwidth differing per bin. Default
        is ``'density'``.
    freq_min : float, optional
        First bin centre, Hz. Default is 20.0.
    freq_max : float, optional
        Last bin centre, Hz, at most Nyquist. Default is None: the last bin
        whose image leaks under 0.01 dB into a tone.
    bins_per_octave : int, optional
        Bins per octave, which fixes Q. Default is 24.
    window : str, optional
        Kernel taper; None is ``'hann'``. Default is ``'hann'``.
    integration_time : float, optional
        Record seconds used, from the start. Default is None: all.
    axis : int, optional
        Time axis; a 2-D ``(n_samples, n_channels)`` array is refused without
        ``axis=0``. Default is None: the last axis.

    Returns
    -------
    SpectralEstimate
        ``(frequencies, power)`` with ``method='constant_q'``.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``,
        ``frequency.above_nyquist``, ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code: ``freq_min`` not above 0 or
        not below ``freq_max``, an unknown ``scaling``.

    Warns
    -----
    NumericsWarning
        Bins near Nyquist whose image raises a tone's level, named; low bins
        longer than the record, dropped or read short.

    See Also
    --------
    welch : Equal-width bins.
    constant_q_spectrogram : The same bins over time.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> x = np.sin(2 * np.pi * 100.0 * np.arange(10000) / fs)
    >>> est = sig.constant_q(x, fs, freq_min=50.0)
    >>> est.method, float(est.frequencies[0])
    ('constant_q', 50.0)
    """
    _require_bin_scaling(scaling, "constant_q")
    return _estimate(data, sample_rate, method="constant_q", scaling=scaling,
                     window=window, freq_min=freq_min, freq_max=freq_max,
                     integration_time=integration_time,
                     bins_per_octave=bins_per_octave,
                     who="constant_q", axis=axis)


def sound_exposure(data, sample_rate, *, band_type="decidecade",
                   n_bands=None, nperseg=None, batch_size=None, freq_min=8.9125,
                   freq_max=22387, integration_time=None, weighting=None,
                   axis=None):
    """Return the sound exposure per standard band, Pa²·s: ISO 18405's SEL, linear.

    A boxcar window, no overlap, no detrend and padding to whole segments
    count every bin's energy once.

    Parameters
    ----------
    data : array_like
        Pressure record, Pa, time along ``axis``.
    sample_rate : float
        Sample rate, Hz.
    band_type : {'decidecade', 'octave', 'linear'}, optional
        The ladder, IEC 61260-1 base-10 for the first two. Default is
        ``'decidecade'``.
    n_bands : int, optional
        Band count of ``'linear'``, required there, positive. Default is None.
    nperseg : int, optional
        FFT segment length, samples. Default is None: ``sample_rate``, 1 Hz bins.
    batch_size : int, optional
        Samples read at a time. Default is None: whole segments.
    freq_min : float, optional
        Bottom of the band span, Hz, positive. Default is 8.9125.
    freq_max : float, optional
        Top of the band span, Hz. Default is 22387.
    integration_time : float, optional
        Record seconds used, from the start. Default is None: all.
    weighting : str, callable or (array_like, array_like), optional
        Per bin: a ``uacpy.noise.HEARING_GROUPS`` name, ``W(frequency) -> dB``
        or a ``(frequencies, W_dB)`` table. Default is None: unweighted.
    axis : int, optional
        Time axis; a 2-D ``(n_samples, n_channels)`` array is refused without
        ``axis=0``. Default is None: the last axis.

    Returns
    -------
    SpectralEstimate
        ``(centers, exposure)``, bands last, with ``bands`` and
        ``scaling='exposure'``; a linear band past Nyquist, or inside the 0 Hz
        bin, is NaN.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code: complex data, a scalar, an unknown ``band_type``, ``'linear'``
        without ``n_bands``, a band span out of order or with no band under
        Nyquist.

    Warns
    -----
    FallbackWarning
        ``n_bands`` given with a standard ladder, and not used.
    NumericsWarning
        Linear bands past Nyquist (NaN); a ``batch_size`` not whole segments.

    See Also
    --------
    probabilistic_sound_exposure : Its distribution over segments.
    band_levels : Band levels of a PSD.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> noise = np.random.default_rng(0).standard_normal(20000)
    >>> e = sig.sound_exposure(noise, fs)
    >>> e.scaling, e.band_type, e.power.shape
    ('exposure', 'decidecade', (17,))
    """
    # An exposure is reported per band, so the ladder is not optional here;
    # for the energy in one FFT bin, multiply a welch spectrum by the
    # record's duration.
    _check_band_type(band_type, "sound_exposure")
    _check_n_bands(band_type, n_bands, "sound_exposure")
    if np.ndim(data) == 0:
        raise ConfigurationError(
            "sound_exposure: data is a single number, not a record.",
            remediation="Pass the pressure record as an array with time "
                        "along axis.")
    return _estimate(data, sample_rate, scaling="exposure",
                     band_type=band_type, n_bands=n_bands,
                     nperseg=nperseg, batch_size=batch_size, freq_min=freq_min,
                     freq_max=freq_max, integration_time=integration_time,
                     weighting=weighting, who="sound_exposure", axis=axis)


def _probabilistic_estimate(
        data, sample_rate, *, method="welch", scaling="density",
        segment_duration=1.0, segment_overlap_percent=50, level_step_dB=1.0, level_min_dB=0, level_max_dB=150,
        window=None, freq_min=None, freq_max=None, band_type=None,
        integration_time=None, ref=REFERENCE_PRESSURE_WATER,
        who="probabilistic_welch", axis=None, **options):
    """Probability density of spectral levels over time segments.

    Segments the signal(s), estimates a spectrum per segment and histograms
    the dB levels per frequency. Returns a
    :class:`ProbabilisticSpectralEstimate`. Multichannel input names its
    time axis with ``axis``, under :func:`welch`'s rule: ``None`` is the last
    axis, and a ``(n_samples, n_channels)`` array — ``read_wav``'s layout —
    is refused rather than guessed at. Every channel's segments go into the
    one histogram. A list of 1-D arrays (records of different lengths) is
    taken as it is.

    ``method='constant_q'`` puts the levels on a geometric frequency axis and
    histograms a different population: each sample here is a *Welch average*
    over a ``segment_duration`` chunk (variance shrinks as the chunk holds more
    Welch segments), where constant-Q histograms single unaveraged frames, so
    its level spread is wider for the same signal. It takes the kernel
    options (``freq_min``, ``freq_max``, ``bins_per_octave``) in place of the
    segment ones.

    ``freq_min`` / ``freq_max`` are the frequency range and ``integration_time`` the
    stretch of record the histogram is built from, as on
    :func:`welch`.

    ``segment_overlap_percent`` steps the *time segments*; ``nperseg``/``noverlap`` are the
    Welch parameters *within* a segment, resolved as on :func:`welch` with
    the time segment in place of the record: unset, ``nperseg`` is 8192
    samples or the whole time segment when that is shorter, and a given one
    longer than the time segment is refused, naming ``segment_duration``.
    ``noverlap=None`` (default) derives the window's overlap on that
    ``nperseg``, as on :func:`welch`; a given ``noverlap`` is used as given,
    and refused when it is not shorter than ``nperseg``.

    ``pdf`` is a probability *density*: each frequency column integrates to 1
    over the level axis (``col.sum() * level_step_dB == 1``), and a level
    never observed is 0. A column whose frequency has no level inside the
    window is ``NaN`` throughout. The plotter draws a 0 bin blank rather
    than as the lowest colour.

    ``mean_dB`` and ``std_dB`` are taken over every segment that carries
    energy, so they are not
    clipped by ``level_min_dB`` / ``level_max_dB`` the way the histogram is; if levels fall
    outside that window the two stop describing the same population. A
    silent segment's no-energy level (``-inf``) is left out of the histogram
    and of both, with one notice counting them (:func:`level_histogram`).

    Every level in the result is dB re ``ref**2`` (per Hz, since the default
    ``scaling='density'``), and the result carries ``ref`` back so a consumer
    does not have to assume it. A plot axis or a report that hardcodes the
    package default instead is 120 dB out whenever the caller works in µPa.

    **Complex input** is accepted but returns a two-sided spectrum on an
    unsorted frequency axis, as in :func:`welch`; a
    ``ValidityWarning`` says so.
    """
    # Deferred: bands and cqt import this module at load
    # time, so the two cannot be imported back at the top.
    from uacpy.acoustic_signal.bands import _band_estimate
    from uacpy.acoustic_signal.cqt import _probabilistic_constant_q
    # No ``method`` guard: every caller of this private core passes a literal
    # ('constant_q', or nothing). ``scaling`` is guarded because the band
    # route passes 'exposure' through it, and the doors have already refused
    # that spelling for a bin estimate.
    if scaling not in _SPECTRAL_SCALINGS:
        raise ConfigurationError(
            f"{who}: unknown scaling {scaling!r}.",
            remediation=f"Use one of {_BIN_SCALINGS}, or sound_exposure() "
                        f"for the energy a record delivered.")
    band_options = {k: options.pop(k) for k in _BAND_OPTIONS if k in options}
    level_step_dB = require_positive_finite_scalar(level_step_dB, who, "level_step_dB", " dB")
    if not (np.isfinite(level_min_dB) and np.isfinite(level_max_dB) and level_max_dB > level_min_dB):
        raise ConfigurationError(
            f"{who}: the level window needs finite level_min_dB < level_max_dB (dB); "
            f"got level_min_dB={level_min_dB!r}, level_max_dB={level_max_dB!r}.")
    if not _is_record_list(data):
        data = _time_axis_last(data, axis, who)
    data = _trim_record(data, sample_rate, integration_time, who)
    frequency_range = {k: v for k, v in (("freq_min", freq_min), ("freq_max", freq_max))
                       if v is not None}
    if method == "constant_q":
        # The constant-Q histogram populates from single unaveraged frames
        # rather than from Welch averages over a segment_duration chunk, so it
        # takes the kernel options and not the segment ones. See its own
        # docstring for what that does to the level spread.
        window = _DEFAULT_WINDOW[method][scaling] if window is None else window
        return _probabilistic_constant_q(
            data, sample_rate, window=window, scaling=scaling, who=who,
            level_step_dB=level_step_dB, level_min_dB=level_min_dB, level_max_dB=level_max_dB, ref=ref,
            **frequency_range, **options)
    nperseg = options.get("nperseg")
    noverlap = options.get("noverlap")
    detrend = options.pop("detrend", "constant")
    records = _split_records(data, who)
    if scaling == "exposure":
        # An exposure refuses a non-finite sample as the level functions
        # do, naming the first one and its record.
        for i, record in enumerate(records):
            record = np.asarray(record)
            if record.size and np.issubdtype(record.dtype, np.number):
                refuse_non_finite_samples(record.reshape(1, -1), who,
                                          first_channel=i,
                                          n_channels=len(records))
    signals = [require_finite_signal(s, who) for s in records]
    sample_rate = require_positive_finite_scalar(
        sample_rate, who, "sample_rate", " Hz")
    complex_signal = next((s for s in signals if np.iscomplexobj(s)), None)
    if complex_signal is not None:
        _warn_two_sided(who, complex_signal)

    # Samples in one time segment — the interval each histogram sample
    # describes. Not the band method's ``batch_size``, which is how much
    # of the record is read at a time.
    segment_duration = require_positive_finite_scalar(
        segment_duration, who, "segment_duration", " s")
    segment_samples = int(segment_duration * sample_rate)
    if segment_samples < 1:
        raise ConfigurationError(
            f"{who}: segment_duration ({segment_duration} s) x sample_rate "
            f"({sample_rate} Hz) is {segment_duration * sample_rate:g} samples, "
            "which truncates to an empty time segment; require segment_duration "
            f">= 1/sample_rate ({1.0 / sample_rate:g} s).")
    if not 0.0 <= float(segment_overlap_percent) < 100.0:
        raise ConfigurationError(
            f"{who}: segment_overlap_percent={segment_overlap_percent} must "
            f"be from 0 up to, not including, 100: a negative overlap leaves "
            f"gaps between the time segments, and 100 or more never "
            f"advances.")
    overlap_samples = int(segment_samples * segment_overlap_percent / 100)
    step = segment_samples - overlap_samples

    window = (_BAND_WINDOW if band_type is not None else
              _DEFAULT_WINDOW[method][scaling]) if window is None else window
    level_edges_dB = _level_edges(level_min_dB, level_max_dB, level_step_dB)
    # The Welch segmentation inside each time segment. A banded histogram
    # resolves its own (the band route takes nperseg through, defaulting to
    # one-hertz bins), so this one is the bin path's alone.
    nps = nov = None
    if band_type is None:
        nps = _welch_nperseg(
            nperseg, window, segment_samples, who,
            span=f"one time segment (segment_duration={segment_duration} s)")
        nov = _welch_noverlap(noverlap, window, nps, who)
    psd_list = []
    segment_times = []
    bands = None                 # set by the band method, whose values sit
    for sig in signals:          # on standard bands rather than on bins
        for i in range(0, len(sig) - segment_samples + 1, step):
            chunk = sig[i: i + segment_samples]
            segment_times.append((i + segment_samples / 2.0) / sample_rate)
            if band_type is not None:
                # One value per standard band per time segment, so the
                # histogram is over band levels rather than bin levels. The
                # segment is the record the exposure integrates over, which
                # is what makes ``scaling='exposure'`` here a per-segment
                # exposure rather than the whole record's.
                freqs, p, bands = _band_estimate(
                    chunk, sample_rate, band_type=band_type,
                    window=window, who=who, **frequency_range,
                    **band_options, **options)
            else:
                freqs, p = _sig.welch(chunk, sample_rate, window=window,
                                      nperseg=nps, noverlap=nov,
                                      detrend=detrend, scaling=scaling)
            psd_list.append(p)

    if len(psd_list) == 0:
        raise ConfigurationError(
            f"{who}: no PSD segments computed; segment_duration="
            f"{segment_duration}s vs signal length="
            f"{len(signals[-1])/sample_rate:.2f}s.")

    psd_array = np.array(psd_list)
    if method == "welch" and band_type is None:
        # Welch resolves every bin whatever range was asked for, so the range
        # crops the answer; the band and kernel methods were built inside it.
        freqs, psd_array = _crop_to_range(freqs, psd_array, freq_min, freq_max)
    psd_segments_dB = power_to_dB(psd_array, ref)
    pdf_matrix, mean_psd, std_psd, n_left_out, n_levels = _level_statistics(
        who, psd_segments_dB, level_edges_dB)
    _warn_no_energy_levels(who, n_left_out, n_levels)
    energetic = psd_segments_dB[~np.isinf(psd_segments_dB)]
    if energetic.size == 0:
        warnings.warn(
            f"{who}: every segment carries no energy (a silent record), so "
            f"pdf is all-NaN and mean_dB is -inf. Check that the record "
            f"holds signal.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    elif np.all(np.isnan(pdf_matrix)):
        warnings.warn(
            f"{who}: no PSD level falls inside the histogram window "
            f"[level_min_dB={level_min_dB:g}, level_max_dB={level_max_dB:g}] dB — the segments span "
            f"{float(np.min(energetic)):.1f} to "
            f"{float(np.max(energetic)):.1f} dB re ref² — so pdf is "
            f"all-NaN (mean_dB/std_dB cover every segment that carries "
            f"energy). Widen "
            f"level_min_dB/level_max_dB to cover that span, or pass ref in the data's "
            f"own pressure unit (µPa-scaled samples against the default "
            f"Pa-based ref read 120 dB high).",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    else:
        _warn_levels_outside_window(
            who, list(psd_segments_dB.T), freqs, level_edges_dB)

    # ``ref`` and ``scaling`` ride along because the levels mean nothing
    # without them: the same signal read against a Pascal reference sits
    # 120 dB from these numbers, and 'spectrum' levels are per band where
    # 'density' levels are per hertz. A consumer that has to be told them
    # separately is a consumer that can be told the wrong ones.
    return ProbabilisticSpectralEstimate(
        freqs, level_edges_dB, pdf_matrix, mean_dB=mean_psd, std_dB=std_psd,
        level_step_dB=level_step_dB, segment_duration=segment_duration, ref=float(ref),
        scaling=str(scaling), method=str(method), bands=bands,
        band_type=band_type, segment_levels_dB=psd_segments_dB,
        segment_times=np.asarray(segment_times))


def spectral_centroid(frequencies, weights, *, axis=-1):
    """Return the ``weights``-weighted mean frequency ``sum(w*f) / sum(w)``, Hz.

    The plain mean of ``frequencies`` when the weights sum to zero.

    Parameters
    ----------
    frequencies : array_like
        Frequencies, Hz, 1-D.
    weights : array_like
        Non-negative finite weight per frequency along ``axis`` (an energy
        spectrum); other axes are channels.
    axis : int, optional
        The frequency axis of ``weights``. Default is -1.

    Returns
    -------
    float or ndarray
        The centroid, one per channel.

    Raises
    ------
    ConfigurationError
        ``value.negative``, ``value.not_finite``, ``value.not_a_number``;
        without a code: weights not one per frequency.

    See Also
    --------
    welch : An energy spectrum to weight by.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import spectral_centroid
    >>> float(spectral_centroid(np.array([100.0, 200.0, 300.0]), np.array([0.0, 1.0, 1.0])))
    250.0
    """
    band = np.atleast_1d(np.asarray(frequencies, dtype=float))
    w = np.atleast_1d(np.asarray(weights, dtype=float))
    require_non_negative(w, "spectral_centroid: weights",
                         hint="one finite, non-negative weight per frequency")
    w = np.moveaxis(w, normalize_axis(w, axis, "spectral_centroid"), -1)
    if band.ndim != 1 or w.shape[-1] != band.size:
        raise ConfigurationError(
            f"spectral_centroid: weights must hold one value per frequency "
            f"along axis={axis}; got frequencies {np.shape(frequencies)} "
            f"and weights {np.shape(weights)}.",
            remediation="Pass the 1-D frequency axis, and axis= naming the "
                        "frequency axis of weights (the last by default).")
    total = np.sum(w, axis=-1)
    centroid = np.where(total > 0.0,
                        np.sum(w * band, axis=-1)
                        / np.where(total > 0.0, total, 1.0),
                        float(np.mean(band)))
    return float(centroid) if centroid.ndim == 0 else centroid


def _level_edges(level_min_dB, level_max_dB, level_step_dB):
    """The level-bin edges (dB) of a probabilistic estimate, the one rule
    both histogram cores use: ``level_step_dB`` apart from ``level_min_dB``,
    as few as reach ``level_max_dB``. Built from the bin count rather than a
    float ``np.arange``, whose rounding can add an edge past
    ``level_max_dB`` (step 0.3 dB over 0-150 dB: 502 edges ending at
    150.3)."""
    ratio = (level_max_dB - level_min_dB) / level_step_dB
    # The relative slack absorbs the division's rounding (500.00000000000006
    # bins is 500), scaled with the count it protects.
    n_bins = int(np.ceil(ratio * (1.0 - 1e-9)))
    return level_min_dB + level_step_dB * np.arange(n_bins + 1)


def level_histogram(levels_dB, level_edges_dB, *, axis=0):
    """Return the probability density of dB levels with their mean and standard deviation.

    Each slice along ``axis`` is one population, ``np.histogram(...,
    density=True)``. No-energy levels (``-inf``) are left out of all three.

    Parameters
    ----------
    levels_dB : array_like
        Levels, dB; the populations run along ``axis``.
    level_edges_dB : array_like
        Bin edges, dB, 1-D, at least 2, increasing.
    axis : int, optional
        The axis each population runs along. Default is 0.

    Returns
    -------
    pdf : ndarray
        ``(len(level_edges_dB) - 1, *other axes)``; a population with no level
        in the window is a NaN column.
    mean_dB, std_dB : ndarray
        Over every level with energy, inside the window or not; ``-inf`` and 0
        for an all-silent population.

    Raises
    ------
    ConfigurationError
        Without a code: edges not 1-D, short or increasing; a scalar.

    Warns
    -----
    FallbackWarning
        No-energy levels left out, counted.

    See Also
    --------
    level_percentiles : Order statistics of the same levels.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import level_histogram
    >>> pdf, mean, std = level_histogram(np.array([60.0, 61.0, 61.5, 70.0]),
    ...                                  np.arange(60.0, 64.0, 1.0))
    >>> pdf.tolist()
    [0.3333333333333333, 0.6666666666666666, 0.0]
    >>> float(mean), round(float(std), 3)
    (63.125, 4.006)
    """
    pdf, mean_dB, std_dB, n_left_out, n_levels = _level_statistics(
        "level_histogram", levels_dB, level_edges_dB, axis)
    _warn_no_energy_levels("level_histogram", n_left_out, n_levels)
    return pdf, mean_dB, std_dB


def _level_statistics(who, levels_dB, level_edges_dB, axis=0):
    """:func:`level_histogram`'s computation, without its notice:
    ``(pdf, mean_dB, std_dB, n_left_out, n_levels)``, ``n_left_out`` the
    no-energy levels left out of populations that carry energy, so an
    estimator that calls it per bin can give one notice for all of them."""
    levels = np.asarray(levels_dB, dtype=float)
    edges = np.asarray(level_edges_dB, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ConfigurationError(
            f"{who}: level_edges_dB must be 1-D, at least 2 long and "
            f"increasing; got shape {edges.shape}.")
    if levels.ndim == 0:
        raise ConfigurationError(
            f"{who}: levels_dB must have an axis to histogram "
            "along; got a scalar.")
    axis = normalize_axis(levels, axis, who)
    moved = np.moveaxis(levels, axis, 0)
    columns = moved.reshape(moved.shape[0], -1)
    no_energy = np.isinf(columns)
    # A population of no-energy levels alone carries no energy and keeps
    # them: its mean is -inf and its spread 0. Elsewhere they are not
    # levels.
    silent = no_energy.all(axis=0)
    left_out = no_energy & ~silent
    pdf = np.zeros((edges.size - 1, columns.shape[1]))
    for i in range(columns.shape[1]):
        # density=True over a population with no level inside the window
        # normalises an all-zero count by its zero sum (0/0): the NaN column
        # is the intended "nothing observed" answer, so numpy's
        # RuntimeWarning is suppressed and the estimators name the case.
        with np.errstate(invalid="ignore", divide="ignore"):
            hist, _ = np.histogram(columns[~left_out[:, i], i], bins=edges,
                                   density=True)
        pdf[:, i] = hist
    out_shape = moved.shape[1:]
    # A silent population's spread is set below: its levels less their mean
    # are -inf - -inf, NaN, there.
    with np.errstate(invalid='ignore'):
        if left_out.any():
            kept = ~left_out
            n_kept = kept.sum(axis=0)
            mean = np.where(kept, columns, 0.0).sum(axis=0) / n_kept
            std = np.sqrt(np.where(kept, (columns - mean) ** 2,
                                   0.0).sum(axis=0) / n_kept)
            mean, std = mean.reshape(out_shape), std.reshape(out_shape)
        else:
            mean, std = np.mean(levels, axis=axis), np.std(levels, axis=axis)
    if silent.any():
        std = np.where(silent.reshape(out_shape), 0.0, std)[()]
    return (pdf.reshape((edges.size - 1,) + out_shape), mean, std,
            int(left_out.sum()), int(columns.size))


def _warn_no_energy_levels(who, n_left_out, n_levels):
    """Say how many no-energy levels a histogram left out of its
    statistics, so ``mean_dB`` is never silently over fewer segments than
    the caller counted."""
    if n_left_out:
        warnings.warn(
            f"{who}: {n_left_out} of {n_levels} levels carry no energy "
            f"(-inf dB, silence) and are left out of pdf, mean_dB and "
            f"std_dB, which describe the levels that carry energy.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)


def level_percentiles(levels_dB, q, *, axis=0):
    """Return percentiles ``q`` (0-100) of dB levels along ``axis``.

    ``numpy.percentile``; a no-energy level (``-inf``) sorts below every level
    and is kept.

    Parameters
    ----------
    levels_dB : array_like
        Levels, dB.
    q : float or array_like
        Percentiles, 0 to 100.
    axis : int, optional
        The axis the percentiles run along. Default is 0.

    Returns
    -------
    ndarray
        The percentiles, ``q``'s axis first.

    Raises
    ------
    ConfigurationError
        Without a code: ``q`` outside 0 to 100.

    See Also
    --------
    level_histogram : The density of the same levels.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustic_signal import level_percentiles
    >>> level_percentiles(np.array([[60.0], [62.0], [70.0]]), [50, 100]).tolist()
    [[62.0], [70.0]]
    """
    qs = np.asarray(q, dtype=float)
    if not (np.all(np.isfinite(qs)) and np.all((qs >= 0) & (qs <= 100))):
        raise ConfigurationError(
            f"level_percentiles: q must be percentiles in [0, 100]; got "
            f"{q!r}.")
    levels = np.asarray(levels_dB, dtype=float)
    axis = normalize_axis(levels, axis, "level_percentiles")
    # A percentile interpolates between its two order statistics, and
    # beside a no-energy level (-inf) that interpolation is NaN: the
    # percentile is -inf where the lower one is.
    with np.errstate(invalid='ignore'):
        out = np.percentile(levels, qs, axis=axis)
    lower = np.percentile(levels, qs, axis=axis, method='lower')
    return np.where(np.isneginf(lower), -np.inf, out)[()]


#: Share of a frequency column's levels that may fall outside the histogram
#: window before the estimators warn: each ``pdf`` column is normalised over
#: the levels inside the window, so past this its quantiles describe a
#: visibly truncated population.
_LEVELS_OUTSIDE_WARN_FRACTION = 0.05


def _warn_levels_outside_window(who, columns, freqs, level_edges_dB):
    """Warn when a column loses more than
    :data:`_LEVELS_OUTSIDE_WARN_FRACTION` of its levels to the window.

    ``columns`` holds each frequency's dB levels (one 1-D array per
    frequency). ``np.histogram(density=True)`` normalises a column over the
    levels inside ``[level_edges_dB[0], level_edges_dB[-1]]`` alone, so a column
    that lost 90 % of them still integrates to 1 and every quantile read off
    it describes the surviving 10 %. No-energy levels are not levels (see
    :func:`level_histogram`) and are not counted: a silent column has
    nothing the window could lose.
    """
    lo, hi = float(level_edges_dB[0]), float(level_edges_dB[-1])
    outside = np.full(len(columns), np.nan)
    for i, col in enumerate(columns):
        col = np.asarray(col)
        col = col[np.isfinite(col)]
        if col.size:
            outside[i] = np.mean((col < lo) | (col > hi))
    lossy = np.flatnonzero(outside > _LEVELS_OUTSIDE_WARN_FRACTION)
    if lossy.size == 0:
        return
    worst = int(lossy[np.argmax(outside[lossy])])
    warnings.warn(
        f"{who}: {lossy.size} of {len(columns)} frequency column(s) have "
        f"more than {100 * _LEVELS_OUTSIDE_WARN_FRACTION:g} % of their levels "
        f"outside the histogram window [{lo:g}, {hi:g}] dB (worst: "
        f"{100 * outside[worst]:.0f} % at {float(freqs[worst]):.4g} Hz). Each "
        f"pdf column is normalised over the levels inside the window only, "
        f"so its quantiles describe that part alone; mean_dB and std_dB "
        f"cover every level that carries energy, in the window or not. Widen "
        f"level_min_dB/level_max_dB to keep them all.",
        NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)


def probabilistic_welch(
        data, sample_rate, *, scaling="density", segment_duration=1.0,
        segment_overlap_percent=50, level_step_dB=1.0, level_min_dB=0, level_max_dB=150,
        nperseg=None,
        noverlap=None, detrend="constant", window=None, freq_min=None, freq_max=None,
        integration_time=None, ref=REFERENCE_PRESSURE_WATER, axis=None):
    """Return the probability density of Welch levels per frequency, dB re ``ref**2``/Hz or ``ref**2``.

    Welch estimates per time segment (``nfft = nperseg``, mean),
    histogrammed (McNamara & Buland 2004).

    Parameters
    ----------
    data : array_like or list of array_like
        Pressure, Pa, time along ``axis``, or a list of 1-D records, pooled.
    sample_rate : float
        Sample rate, Hz.
    scaling : {'density', 'spectrum'}, optional
        As on :func:`welch`. Default is ``'density'``.
    segment_duration : float, optional
        Time segment, s, at least one sample. Default is 1.0.
    segment_overlap_percent : float, optional
        Segment overlap, percent, 0 to under 100. Default is 50.
    level_step_dB : float, optional
        Level bin height, dB. Default is 1.0.
    level_min_dB : float, optional
        Histogram floor, dB, finite, below ``level_max_dB``. Default is 0.
    level_max_dB : float, optional
        Histogram ceiling, dB. Default is 150.
    nperseg : int, optional
        Welch segment length. Default is None: 8192, capped at a time
        segment.
    noverlap : int, optional
        As on :func:`welch`. Default is None.
    detrend : str, callable or bool, optional
        As on :func:`welch`. Default is ``'constant'``.
    window : str, optional
        As on :func:`welch`. Default is None: per ``scaling``.
    freq_min, freq_max : float, optional
        Frequencies reported, Hz. Default is None: 0 and Nyquist.
    integration_time : float, optional
        Record seconds used, from the start. Default is None: all.
    ref : float, optional
        Level reference pressure, Pa. Default is 1e-06.
    axis : int, optional
        Time axis; a 2-D ``(n_samples, n_channels)`` array is refused without
        ``axis=0``. Default is None: the last axis.

    Returns
    -------
    ProbabilisticSpectralEstimate
        ``(frequencies, level_edges_dB, pdf)`` with ``mean_dB``, ``std_dB``
        and the descriptors.

    Raises
    ------
    ConfigurationError
        ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code: those of
        :func:`welch`, a bad level window, segment or overlap, a record shorter
        than a segment, a list element not 1-D.

    Warns
    -----
    NumericsWarning
        A silent record; no level in the window; over 5 % of a frequency's
        levels outside it.
    FallbackWarning
        No-energy levels left out, counted.

    See Also
    --------
    welch : The averaged estimate.
    probabilistic_constant_q : Single constant-Q frames.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> noise = np.random.default_rng(0).standard_normal(20000)
    >>> sig.probabilistic_welch(noise, 1000.0, nperseg=256).pdf.shape
    (150, 129)
    """
    _require_bin_scaling(scaling, "probabilistic_welch")
    return _probabilistic_estimate(
        data, sample_rate, scaling=scaling, segment_duration=segment_duration,
        segment_overlap_percent=segment_overlap_percent, level_step_dB=level_step_dB, level_min_dB=level_min_dB, level_max_dB=level_max_dB,
        window=window, freq_min=freq_min, freq_max=freq_max,
        integration_time=integration_time, ref=ref, nperseg=nperseg,
        noverlap=noverlap, detrend=detrend, who="probabilistic_welch",
        axis=axis)


def probabilistic_constant_q(
        data, sample_rate, *, scaling="density", freq_min=20.0, freq_max=None,
        bins_per_octave=24, window="hann", level_step_dB=1.0, level_min_dB=0,
        level_max_dB=150, integration_time=None, ref=REFERENCE_PRESSURE_WATER,
        axis=None):
    """Return the probability density of constant-Q levels, dB re ``ref**2``/Hz or ``ref**2``.

    Each sample is one unaveraged kernel frame, a quarter kernel apart.

    Parameters
    ----------
    data : array_like or list of array_like
        Pressure, Pa, time along ``axis``, or a list of 1-D records, pooled.
    sample_rate : float
        Sample rate, Hz.
    scaling : {'density', 'spectrum'}, optional
        As on :func:`constant_q`. Default is ``'density'``.
    freq_min : float, optional
        First bin centre, Hz. Default is 20.0.
    freq_max : float, optional
        Last bin centre, Hz, at most Nyquist. Default is None: the last bin
        whose image leaks under 0.01 dB into a tone.
    bins_per_octave : int, optional
        Bins per octave, which fixes Q. Default is 24.
    window : str, optional
        Kernel taper; None is ``'hann'``. Default is ``'hann'``.
    level_step_dB : float, optional
        Level bin height, dB. Default is 1.0.
    level_min_dB : float, optional
        Histogram floor, dB, finite, below ``level_max_dB``. Default is 0.
    level_max_dB : float, optional
        Histogram ceiling, dB. Default is 150.
    integration_time : float, optional
        Record seconds used, from the start. Default is None: all.
    ref : float, optional
        Level reference pressure, Pa. Default is 1e-06.
    axis : int, optional
        Time axis; a 2-D ``(n_samples, n_channels)`` array is refused without
        ``axis=0``. Default is None: the last axis.

    Returns
    -------
    ProbabilisticSpectralEstimate
        ``(frequencies, level_edges_dB, pdf)`` with ``mean_dB``, ``std_dB``
        and the descriptors. ``segment_duration`` and ``segment_levels_dB`` are None.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.wrong_dimension``,
        ``frequency.above_nyquist``, ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code: the refusals of
        :func:`constant_q`, the level window not finite and increasing.

    Warns
    -----
    NumericsWarning
        Bins near Nyquist whose image raises a tone's level, named; low bins
        longer than the record, dropped or read short.
    NumericsWarning
        A silent record; no level in the window; over 5 % of a frequency's
        levels outside it.
    FallbackWarning
        No-energy levels left out, counted.

    See Also
    --------
    constant_q : The averaged estimate.
    probabilistic_welch : Averaged time segments.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> fs = 1000.0
    >>> noise = np.random.default_rng(0).standard_normal(20000)
    >>> p = sig.probabilistic_constant_q(noise, fs, freq_min=50.0)
    >>> p.method, p.segment_duration
    ('constant_q', None)
    """
    _require_bin_scaling(scaling, "probabilistic_constant_q")
    return _probabilistic_estimate(
        data, sample_rate, method="constant_q", scaling=scaling,
        window=window, freq_min=freq_min, freq_max=freq_max, bins_per_octave=bins_per_octave,
        level_step_dB=level_step_dB, level_min_dB=level_min_dB, level_max_dB=level_max_dB,
        integration_time=integration_time, ref=ref,
        who="probabilistic_constant_q", axis=axis)


def probabilistic_sound_exposure(
        data, sample_rate, *, segment_duration=1.0, segment_overlap_percent=50, level_step_dB=1.0,
        level_min_dB=0, level_max_dB=150, band_type="decidecade", n_bands=None,
        nperseg=None, batch_size=None, freq_min=8.9125, freq_max=22387,
        integration_time=None, ref=REFERENCE_PRESSURE_WATER, axis=None,
        weighting=None):
    """Return the probability density of band exposure levels, dB re ``ref**2``·s per band.

    Each sample is one segment's energy: levels rise 3.01 dB per doubling
    of ``segment_duration``.

    Parameters
    ----------
    data : array_like or list of array_like
        Pressure, Pa, time along ``axis``, or a list of 1-D records, pooled.
    sample_rate : float
        Sample rate, Hz.
    segment_duration : float, optional
        Time segment, s, at least one sample. Default is 1.0.
    segment_overlap_percent : float, optional
        Segment overlap, percent, 0 to under 100. Default is 50.
    level_step_dB : float, optional
        Level bin height, dB. Default is 1.0.
    level_min_dB : float, optional
        Histogram floor, dB, finite, below ``level_max_dB``. Default is 0.
    level_max_dB : float, optional
        Histogram ceiling, dB. Default is 150.
    band_type : {'decidecade', 'octave', 'linear'}, optional
        As on :func:`sound_exposure`. Default is ``'decidecade'``.
    n_bands : int, optional
        As on :func:`sound_exposure`. Default is None.
    nperseg : int, optional
        As on :func:`sound_exposure`. Default is None: ``sample_rate``.
    batch_size : int, optional
        As on :func:`sound_exposure`. Default is None: whole segments.
    freq_min : float, optional
        As on :func:`sound_exposure`. Default is 8.9125.
    freq_max : float, optional
        As on :func:`sound_exposure`. Default is 22387.
    integration_time : float, optional
        Record seconds used, from the start. Default is None: all.
    ref : float, optional
        Level reference pressure, Pa. Default is 1e-06.
    axis : int, optional
        Time axis; a 2-D ``(n_samples, n_channels)`` array is refused without
        ``axis=0``. Default is None: the last axis.
    weighting : str, callable or (array_like, array_like), optional
        As on :func:`sound_exposure`. Default is None: unweighted.

    Returns
    -------
    ProbabilisticSpectralEstimate
        ``(frequencies, level_edges_dB, pdf)`` with ``mean_dB``, ``std_dB``
        and the descriptors.

    Raises
    ------
    ConfigurationError
        ``signal.complex``, ``signal.not_an_array``, ``signal.empty``, ``signal.not_finite``,
        ``axis.ambiguous``, ``array_axis.not_an_integer``,
        ``array_axis.out_of_range``, ``value.not_positive``,
        ``value.not_finite``, ``value.not_a_number``; without a code:
        those of :func:`sound_exposure`;
        a bad level window, segment or overlap, a record shorter
        than a segment, a list element not 1-D.

    Warns
    -----
    FallbackWarning
        As on :func:`sound_exposure` and :func:`probabilistic_welch`.
    NumericsWarning
        As on :func:`sound_exposure` and :func:`probabilistic_welch`.

    See Also
    --------
    sound_exposure : The total exposure.
    probabilistic_welch : The same for a PSD.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy import acoustic_signal as sig
    >>> noise = np.random.default_rng(0).standard_normal(20000)
    >>> sig.probabilistic_sound_exposure(noise, 1000.0).pdf.shape
    (150, 17)
    """
    _check_band_type(band_type, "probabilistic_sound_exposure")
    _check_n_bands(band_type, n_bands, "probabilistic_sound_exposure")
    return _probabilistic_estimate(
        data, sample_rate, scaling="exposure", band_type=band_type,
        n_bands=n_bands, nperseg=nperseg, batch_size=batch_size,
        segment_duration=segment_duration, segment_overlap_percent=segment_overlap_percent, level_step_dB=level_step_dB,
        level_min_dB=level_min_dB, level_max_dB=level_max_dB, freq_min=freq_min, freq_max=freq_max,
        integration_time=integration_time, ref=ref, weighting=weighting,
        who="probabilistic_sound_exposure", axis=axis)
