"""The standard band ladders a level is reported on.

:func:`octave_bands` and :func:`decidecade_bands` (IEC 61260-1 base-10)
give the edges of each ladder;
:func:`standard_bands` selects the bands a range is reported on and
:func:`band_levels` integrates a spectral density over them. The same ladders
are the bands :func:`~uacpy.acoustic_signal.sound_exposure` is written on.
"""

from __future__ import annotations

import math
import warnings
from collections import namedtuple

import numpy as np
from uacpy.core.acoustics import frequency_weighting, integrate_psd
from uacpy.core.acoustics.levels import BAND_EDGE_RTOL
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import (
    refuse_non_finite_samples, require_finite_signal,
    require_positive_finite_scalar,
)
from uacpy.acoustic_signal._results import PlottedResult, level_unit
from uacpy.acoustic_signal.spectral import (
    _BAND_WINDOW, _TARGET_BATCH_SAMPLES, _check_n_bands, _estimate,
)


#: Reference frequency every ladder is anchored at [Hz]. It is a band centre
#: in the base-2 and the base-10 systems alike, which is what makes a band
#: table comparable with anyone else's: "1, 10, 100, 1000, 10,000 Hz … are
#: also standard 1/3-octave-band f_o's" (Pierce, *Acoustics*, §2.2.1;
#: IEC 61260-1).
_REF_FREQ = 1000.0


#: The ladder each :data:`~uacpy.acoustic_signal.spectral.BAND_TYPES` name
#: stands for, as ``(bands per octave, base)``: both base 10, the one base
#: IEC 61260-1:2014 specifies (octave ratio ``G = 10**(3/10)``). The base-10
#: third-octave is the decidecade, a tenth of a decade (the term of ISO
#: 18405), "the nearly equivalent and preferred decidecade" to the
#: third-octave in Abraham's words (*Underwater Acoustic Signal Processing*,
#: §3.3.1.1) — so it has that one name, and one octave is exactly three
#: decidecades.
_LADDERS = {"octave": (1, 10), "decidecade": (3, 10)}

#: Slack, in band steps, under which a frequency counts as ON a band edge.
#: The edges are irrational (``10**2.85`` = 707.9458 Hz), so a typed edge is
#: a rounded one: written to 4 significant digits, every octave edge lands
#: within 4.7e-4 steps of its half-integer ladder position (1413 for
#: 1412.54 Hz is the farthest), and a computed one within ~1e-12. Without the
#: slack the direction the digits were rounded in decides which of the two
#: bands the edge opens or closes. 1e-3 steps is 0.07 % of the frequency; a
#: range end farther than that from an edge selects the band it falls in.
_EDGE_TOLERANCE = 1e-3

#: The bases :func:`octave_bands` builds: 10 (IEC 61260-1), or 2 for exact
#: octaves.
_OCTAVE_BASES = (10, 2)


def _ladder(indices, fraction, base):
    """``(lower, centers, upper)`` of the bands ``indices`` of the
    1/``fraction``-octave ladder of ``base`` anchored at 1 kHz.

    Base 2: centres ``1000 * 2**(k/b)`` and edges ``centre * 2**(±1/(2b))``,
    the exact fractional octaves (Pierce, *Acoustics*, §2.2: ``f1 =
    2^(-1/2N) f0``, ``f2 = 2^(1/2N) f0``). Base 10: the octave ratio is
    ``G = 10**(3/10)`` (IEC 61260-1), so centres ``1000 * 10**(3k/(10b))``
    and edges ``centre * 10**(±3/(20b))``. Each base-10 exponent is one
    quotient of integers held exactly in a double, hence the correctly
    rounded value: for ``b = 3`` it is the same double as ``k/10`` and
    ``1/20``, the decidecade exponents.
    """
    k = np.asarray(indices, dtype=float)
    if base == 10:
        centers = _REF_FREQ * 10.0 ** (3.0 * k / (10.0 * fraction))
        half = 3.0 / (20.0 * fraction)
    else:
        centers = _REF_FREQ * 2.0 ** (k / fraction)
        half = 1.0 / (2.0 * fraction)
    radix = float(base)
    return centers * radix ** (-half), centers, centers * radix ** half


def _ladder_position(f, fraction, base):
    """Where ``f`` sits on a ladder, in band indices from the 1 kHz band."""
    if base == 10:
        return 10.0 * fraction / 3.0 * math.log10(f / _REF_FREQ)
    return fraction * math.log2(f / _REF_FREQ)


def _overlapping_bands(freq_min, freq_max, fraction, base, who):
    """Every band of the 1/``fraction``-octave ladder of ``base`` that
    overlaps ``[freq_min, freq_max]``, as ``(lower, centers, upper)``. A
    one-point range (``freq_min == freq_max``) gives the band holding that
    frequency, or every band bounded by it when it is a band edge."""
    if not 0 < freq_min <= freq_max:
        raise ConfigurationError(
            f"{who}: need 0 < freq_min <= freq_max; "
            f"got freq_min={freq_min!r}, freq_max={freq_max!r}.")
    # One band of margin each side of the log position; the overlap test
    # below is what selects.
    first = math.floor(_ladder_position(freq_min, fraction, base)) - 1
    last = math.ceil(_ladder_position(freq_max, fraction, base)) + 1
    lower, centers, upper = _ladder(np.arange(first, last + 1), fraction, base)
    keep = (upper >= freq_min) & (lower <= freq_max)
    return lower[keep], centers[keep], upper[keep]


def octave_bands(freq_min, freq_max, *, base=10):
    """Octave band ``(lower, centers, upper)`` edges overlapping
    ``[freq_min, freq_max]``, anchored at 1 kHz.

    ``base=10`` (the default) is the IEC 61260-1:2014 octave: centres
    ``1000 * 10**(3k/10)``, edges ``centre * 10**(±3/20)`` — every third
    decidecade, and the ladder ``band_type='octave'`` names on
    :func:`sound_exposure`, :func:`standard_bands` and :func:`band_levels`.
    ``base=2`` gives exact octaves: centres ``1000 * 2**k``, edges
    ``centre * 2**(±1/2)`` (Pierce, *Acoustics*, §2.2); the two part by
    0.24 % a step, 15.85 kHz against 16 kHz four octaves up. Returns three
    arrays of equal length covering every band that overlaps the requested
    range; ``octave_bands(f, f)`` is the band holding ``f`` (every band
    bounded by ``f`` when ``f`` is a band edge).

    Parameters
    ----------
    freq_min, freq_max : float
        The frequency range (Hz), ``0 < freq_min <= freq_max``.
    base : {10, 2}, optional
        IEC base-10 octaves or exact octaves (see above). Default 10.
    """
    if base not in _OCTAVE_BASES:
        raise ConfigurationError(
            f"octave_bands: base must be 10 (IEC 61260-1, the default) or 2 "
            f"(exact octaves); got base={base!r}.")
    return _overlapping_bands(freq_min, freq_max, 1, base, "octave_bands")


def decidecade_bands(freq_min, freq_max):
    """Decidecade band ``(lower, centers, upper)`` edges spanning ``[freq_min, freq_max]``.

    Centre frequencies are ``1000 * 10^(n/10)`` (IEC 61260-1 base-10); band edges
    are ``center * 10^(±1/20)``. Returns three arrays of equal length covering
    every band that overlaps the requested range; ``decidecade_bands(f, f)``
    is the band holding ``f`` (every band bounded by ``f`` when ``f`` is a
    band edge).

    Parameters
    ----------
    freq_min, freq_max : float
        The frequency range (Hz), ``0 < freq_min <= freq_max``.
    """
    return _overlapping_bands(freq_min, freq_max, *_LADDERS["decidecade"],
                              "decidecade_bands")


def _standard_bands(freq_min, freq_max, *, band_type, sample_rate, n_bands,
                    who, range_names=("freq_min", "freq_max")):
    """:func:`standard_bands` for ``who``, whose messages name the range
    by ``range_names``."""
    low, high = range_names
    if freq_min <= 0 or freq_max <= freq_min:
        raise ConfigurationError(
            f"{who}: require {low} > 0 and {high} > {low}; got "
            f"{low}={freq_min}, {high}={freq_max}.",
            remediation=(f"Pass a positive {low} (Hz) below {high}: a band "
                         f"has a positive lower edge, and DC carries no "
                         f"band; sound_exposure's default range is "
                         f"8.9125-22387 Hz."))
    nyquist = None if sample_rate is None else sample_rate / 2.0
    if band_type == "decidecade":
        # A band is kept when its CENTRE is in the requested range and its
        # whole width is sampled. Selecting on the centre rather than on the
        # edges is what makes the range robust to how it was written: the
        # nominal edges are irrational (10**4.35 = 22387.21...), so the
        # rounded 22387 anyone types drops the 20 kHz band by a hundredth of
        # a hertz, while its centre is 387 Hz clear of the limit. A band cut
        # by Nyquist is excluded outright: it would report the part that was
        # sampled as if it were the band.
        lower, centers, upper = decidecade_bands(freq_min, freq_max)
        keep = (centers >= freq_min) & (centers <= freq_max)
        if nyquist is not None:
            keep &= upper <= nyquist
        return lower[keep], centers[keep], upper[keep]
    if band_type == "octave":
        # From the band holding ``freq_min`` to the band holding ``freq_max``,
        # clamped to the highest band whose whole width is sampled. A band k
        # spans ladder positions [k - 1/2, k + 1/2], so a range end ON an
        # edge (within _EDGE_TOLERANCE) selects the band on the range's side
        # of it: freq_min opens the band above, freq_max closes the band
        # below. Clamping the upper EDGE rather than the centre keeps a band
        # that is fully below Nyquist.
        fraction, base = _LADDERS[band_type]
        first = math.floor(_ladder_position(freq_min, fraction, base) + 0.5
                           + _EDGE_TOLERANCE)
        last = math.ceil(_ladder_position(freq_max, fraction, base) - 0.5
                         - _EDGE_TOLERANCE)
        if nyquist is not None:
            last = min(last, math.floor(
                _ladder_position(nyquist, fraction, base) - 0.5))
        return _ladder(np.arange(first, last + 1), fraction, base)
    if band_type == "linear":
        if n_bands is None or n_bands <= 0:
            raise ConfigurationError(
                f"{who}: n_bands must be positive for linear bands; got "
                f"{n_bands}.")
        edges = freq_min + (freq_max - freq_min) * np.arange(n_bands + 1) / n_bands
        # The last edge is freq_max itself, so a bin sitting exactly on it (the
        # Nyquist bin of a full-span request) is inside the top band.
        edges[-1] = freq_max
        return edges[:-1], (edges[:-1] + edges[1:]) / 2, edges[1:]
    raise ConfigurationError(
        f"{who}: unknown band_type={band_type!r}; valid: "
        "'decidecade' (the default) and 'octave' (IEC 61260-1 base-10), "
        "'linear'")


def standard_bands(freq_min, freq_max, *, band_type="decidecade",
                   sample_rate=None, n_bands=None):
    """The ``(lower, centers, upper)`` bands :func:`sound_exposure` reports a
    range ``[freq_min, freq_max]`` on.

    ``band_type`` is one of
    :data:`~uacpy.acoustic_signal.spectral.BAND_TYPES`:

    - ``'decidecade'`` (IEC 61260-1 / ISO 18405 base-10, the default): the
      bands whose centre lies in the range. Selecting on the centre makes
      the range robust to rounded edges — ``freq_max=22387`` keeps the 20 kHz
      band, whose exact upper edge is 22387.21 Hz.
    - ``'octave'`` (IEC 61260-1 base-10): from the band holding ``freq_min`` to
      the band holding ``freq_max``. An octave is three decidecades wide, so
      selecting on the centre would drop up to half an octave of the range
      at each end (measured: 15 % of a 100-400 Hz request). A range end
      within 0.07 % of a band edge counts as on it, so a typed edge
      (``707.9``, ``1413``) starts the range at the band above it and ends
      it at the band below.
    - ``'linear'``: ``n_bands`` equal-width bands spanning the range.

    Given ``sample_rate``, a band of a standard ladder whose upper edge lies
    above Nyquist is dropped: a band cut by Nyquist would report the part
    that was sampled as if it were the band. The arrays can then be empty.
    Every ladder is anchored at 1 kHz, so the bands do not move with the
    range asked for.

    Parameters
    ----------
    freq_min, freq_max : float
        The frequency range (Hz).
    band_type : str, optional
        The ladder (see above). Default ``'decidecade'``.
    sample_rate : float, optional
        Drop standard bands whose upper edge is above its Nyquist.
    n_bands : int, optional
        Band count of ``band_type='linear'``, required there; given with a
        geometric ladder, it is not used and a ``FallbackWarning`` says so.
    """
    _check_n_bands(band_type, n_bands, "standard_bands")
    return _standard_bands(freq_min, freq_max, band_type=band_type,
                           sample_rate=sample_rate, n_bands=n_bands,
                           who="standard_bands",
                           range_names=("freq_min", "freq_max"))


def _fractional_bin_weights(nperseg, sample_rate, bands):
    """Per band, the rfft bins it overlaps and the fraction of each it takes.

    Bin ``k > 0`` stands for the interval ``[f_k - df/2, f_k + df/2]``, the
    Nyquist bin for its lower half ``[fs/2 - df/2, fs/2]``, and a band takes
    each bin in proportion to the part of that interval inside
    ``[low, high]``. The DC bin is the record's mean, energy AT 0 Hz rather
    than spread over a half-bin, so it belongs to no band (band edges are
    > 0). The fractions of one bin over adjacent bands sum to 1, so
    energy is still counted once: the total over the bands is the energy
    between the first band's lower edge and the last band's upper edge, the
    edge bins counted by the part inside. Whole-bin sums instead measure
    each band over the width of the bins whose centres fall in it — on a
    flat spectrum at 1 Hz bins the 10 Hz decidecade band (2.31 Hz wide)
    counted 3 bins, +1.14 dB, and the 16 Hz band -0.86 dB.
    """
    df = sample_rate / nperseg
    f = np.fft.rfftfreq(nperseg, d=1 / sample_rate)
    lo = np.maximum(f - df / 2.0, 0.0)
    hi = np.minimum(f + df / 2.0, sample_rate / 2.0)
    width = hi - lo
    out = []
    for low, _, high in bands:
        overlap = np.minimum(hi, high) - np.maximum(lo, low)
        overlap[0] = 0.0                  # DC: a point at 0 Hz, in no band
        idx = np.flatnonzero(overlap > 0.0)
        out.append((idx, overlap[idx] / width[idx]))
    return out


def _band_estimate(data, sample_rate, *,
                   freq_min=8.9125, freq_max=22387, band_type="decidecade",
                   n_bands=None, nperseg=None, window=_BAND_WINDOW,
                   batch_size=None, weighting=None, who="sound_exposure",
                   **welch_kwargs):
    """Standard-band estimate: one value per IEC 61260-1 / ISO 18405 band.

    Returns ``(centers, exposure, bands)``, reference-free and linear: the
    sound exposure in each band (Pa²·s), on the ``(low, center, high)``
    edges ``bands``. ``data`` has time on its last axis and every other
    axis is a channel: ``exposure`` then holds one band row per channel,
    bands last, every channel summed with the same band weights.

    Uses a rectangular (boxcar) window with ``noverlap=0`` and no detrending so
    the summed PSD equals the band exposure exactly (Parseval). A tapering
    window would corrupt that identity, which is why the public door offers
    none: :func:`sound_exposure` has no ``window``, ``noverlap``, ``detrend``
    or ``average`` argument, and the bin estimators refuse
    ``scaling='exposure'`` outright.

    The default ``freq_min``/``freq_max`` are the base-10 band edges of the nominal
    10 Hz — 20 kHz reporting range: ``10^0.95 = 8.9125`` Hz is the lower edge of
    the 10 Hz band and ``10^4.35 = 22387`` Hz the upper edge of the 10^4.3 =
    19953 Hz ("20 kHz") band. For ``band_type='octave'``
    they select from the band holding ``freq_min`` to the band holding ``freq_max``
    under Nyquist (:func:`standard_bands`); ``'linear'`` uses them as given.
    ``nperseg`` is the FFT segment length, the same quantity Welch calls
    ``nperseg``, and defaults to ``sample_rate`` — 1 Hz wide bins.

    **Band selectivity:** the *total* exposure (sum over all bands) is
    Parseval-exact **over the covered band** — it equals ``sum(data**2) /
    sample_rate`` restricted to ``[bands[0][0], bands[-1][2]]``, each FFT bin
    split between the bands its interval overlaps in proportion to the
    overlap (:func:`_fractional_bin_weights`) so that it is counted once.
    Energy outside that span is dropped, which always includes DC (band
    edges must be > 0). So the total
    is *not* the whole signal's exposure whenever the bands do not span the
    full spectrum: for white noise sampled at 2 kHz the default decidecade
    request covers 8.9-891 Hz (the highest whole band under Nyquist) and
    returns about 88 % of it, and even a DC-to-Nyquist ``'linear'`` request
    falls short by the DC bin alone. Compare a total against the band span it
    covers, not against ``sum(data**2) / sample_rate``.

    Each band is a fractionally weighted sum of rectangular FFT bins, not an
    IEC 61260 fractional-octave filter. A tone that does not fall on a bin
    centre leaks into each adjacent band at a floor of roughly -33 dB relative
    to its own band (IEC 61260 class-1 filters provide 60-75 dB of stopband
    rejection), and a tone whose bin straddles a band edge is split between
    the two bands in proportion. Band levels of broadband signals are
    accurate; strong tonals bleed into neighbouring bands at about that
    level.

    **Batch alignment:** ``batch_size`` is how many samples are read at a
    time, so a multi-hour record never materialises as one segment matrix.
    Unset, it is a whole number of segments near
    :data:`_TARGET_BATCH_SAMPLES`, so the default never pays the penalty
    below. It is a memory knob, not an estimator one — but only while each
    batch holds whole segments. Each batch is zero-padded up to a whole number of
    ``nperseg`` segments; the padding adds no energy — the total stays
    exact — but a tone truncated by the padded partial segment leaks part of
    its power into neighbouring bands. With ``batch_size`` not a multiple of
    ``nperseg`` *every* batch ends in such a partial segment and
    neighbouring-band levels wobble by a few tenths of a dB (a warning is
    issued when the signal is actually batched); with a multiple, only the
    signal's final partial batch does.
    """
    rows = np.asarray(data)
    if rows.size and np.issubdtype(rows.dtype, np.number):
        # An exposure refuses a non-finite sample as the level functions
        # do, naming the first one.
        rows = rows.reshape(-1, rows.shape[-1])
        refuse_non_finite_samples(rows, who, n_channels=rows.shape[0])
    data = require_finite_signal(data, who)
    if np.iscomplexobj(data):
        raise ConfigurationError(
            f"{who}: data must be real (got complex input); band "
            "exposure is "
            "defined for a real pressure time series. Demodulate to a real "
            "signal first.")
    sample_rate = require_positive_finite_scalar(
        sample_rate, who, "sample_rate", " Hz")
    bands = np.column_stack(_standard_bands(
        freq_min, freq_max, band_type=band_type, sample_rate=sample_rate,
        n_bands=n_bands, who=who))
    n_samples = np.shape(data)[-1]
    if n_samples <= 0:
        raise ConfigurationError(
            f"{who}: no samples to integrate. Provide a non-empty "
            f"signal; got {n_samples} sample(s) at "
            f"sample_rate={sample_rate:g} Hz.")
    if nperseg is None:
        # One-hertz bins: the resolution a band ladder is read at, which
        # puts two or more lines in even the narrowest low band.
        nperseg = sample_rate
    nperseg = int(nperseg)
    if batch_size is None:
        # Whole segments, about a quarter-million samples of them: a batch
        # that ends mid-segment pays the zero-padding penalty on EVERY batch,
        # and a fixed sample count would never divide the default nperseg
        # (the sample rate). Written in segments, the default never does.
        batch_size = max(1, round(_TARGET_BATCH_SAMPLES / nperseg)) * nperseg
    batch_size = min(int(batch_size), max(1, n_samples))

    if len(bands) == 0:
        raise ConfigurationError(
            f"{who}: no {band_type} band fits below Nyquist "
            f"({sample_rate / 2:g} Hz) with the requested freq_min/freq_max — the "
            f"snapped lower edge sits above the Nyquist-clamped upper edge; "
            f"got freq_min={freq_min!r}, freq_max={freq_max!r}.",
            remediation="Raise sample_rate, or pass a lower freq_min explicitly.")
    if n_samples > batch_size and batch_size % nperseg:
        warnings.warn(
            f"{who}: batch_size ({batch_size}) is not a multiple of "
            f"nperseg ({nperseg}), so every batch ends in a zero-padded "
            "partial segment; tonal energy truncated there leaks into "
            "neighbouring bands (band wobble of a few tenths of a dB). Pass "
            "a batch_size that is a multiple of nperseg.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    band_bins = _fractional_bin_weights(nperseg, sample_rate, bands)
    if weighting is not None:
        # The weighting scales each bin's energy at the bin's own frequency,
        # so a band's sum is its weighted exposure.
        gain = 10.0 ** (frequency_weighting(
            np.fft.rfftfreq(nperseg, 1.0 / sample_rate), weighting) / 10.0)
        band_bins = [(idx, weight * gain[idx]) for idx, weight in band_bins]
    # 'linear' bands are used as given (the standard ladders drop a band cut
    # by Nyquist), so a freq_max above Nyquist gives bands the record never
    # sampled: wholly above it (no bin reaches them, a sum of exactly 0 that
    # would read as a measured silence) or across it (the sampled part alone,
    # which would read as the band). Neither is a measurement: NaN, outside
    # the record's domain, with one warning naming them.
    nyquist = sample_rate / 2.0
    unmeasured = [k for k, (idx, _) in enumerate(band_bins)
                  if idx.size == 0 or bands[k][2] > nyquist]
    if unmeasured:
        named = ', '.join(f"{bands[k][0]:.4g}-{bands[k][2]:.4g}"
                          for k in unmeasured[:4])
        if len(unmeasured) > 4:
            named += f", ... ({len(unmeasured)} in all)"
        warnings.warn(
            f"{who}: {len(unmeasured)} of {len(bands)} bands reach above "
            f"Nyquist ({nyquist:g} Hz), where the record holds no data, and "
            f"are returned as NaN, not as a measurement: {named} Hz. Lower "
            f"freq_max to {nyquist:g} Hz or below, or raise sample_rate.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP)
    out = np.zeros(np.shape(data)[:-1] + (len(bands),))

    for i in range(0, n_samples, batch_size):
        chunk = data[..., i: min(i + batch_size, n_samples)]
        # One estimator, not two: the per-bin exposure of this batch is what
        # the Welch route returns under ``scaling='exposure'`` — boxcar, no
        # overlap, no detrending, and the batch padded to whole segments so
        # no sample is dropped — and a band's exposure is the bins it covers.
        # Summing (rather than averaging) over segments is what makes it an
        # energy, and that sum is already inside that route: it multiplies
        # the mean by the padded duration.
        #
        # The batching is memory, not method: a multi-hour record never
        # materialises as one segment matrix. Each batch's own exposure adds,
        # because energy does.
        #
        # Time is the last axis of every chunk (axis=-1), whatever its
        # length: a short final batch of many channels is not a
        # (n_samples, n_channels) record.
        per_bin = _estimate(
            chunk, sample_rate, method="welch", scaling="exposure",
            window=window, nperseg=nperseg, who=who, axis=-1,
            **welch_kwargs).power
        for k, (idx, weight) in enumerate(band_bins):
            out[..., k] += per_bin[..., idx] @ weight

    out[..., unmeasured] = np.nan
    centers = np.array([b[1] for b in bands], dtype=float)
    return centers, out, np.asarray(bands, dtype=float)


# ──────────────────────────────────────────────────────────────────────
# Band levels
#
# A PSD integrated onto a standard ladder. ``sound_exposure`` is written on
# the same edges.
# ──────────────────────────────────────────────────────────────────────

class BandLevels(PlottedResult, namedtuple("BandLevels", "centers levels_dB")):
    """Band levels on a standard ladder: the band ``centers`` (Hz) and one
    ``levels_dB`` value each (dB re ``ref²``, the band power), so
    ``centers, levels_dB = ...`` unpacks it; :meth:`plot` draws it with
    :func:`~uacpy.plot.plot_band_levels` against its own ``ref``.

    ``levels_dB`` carries the bands on its LAST axis: one value per band for one
    spectrum, one band row per channel for a multichannel one (the layout
    :func:`welch` returns spectra in).

    What the levels are stated on rides on attributes: ``lower`` and
    ``upper``, the band edges (Hz); ``band_type``, the ladder
    (``'decidecade'`` or ``'octave'``); and ``ref``, the
    reference pressure (Pa) the levels are in dB re the square of.
    """

    _attrs = ("lower", "upper", "band_type", "ref")
    _plotter = "plot_band_levels"
    _plot_fields = ("centers", "levels_dB")
    _plot_defaults = ("ref", "band_type", "lower", "upper")

    def __new__(cls, centers, levels_dB, *, lower, upper, band_type, ref):
        self = super().__new__(cls, centers, levels_dB)
        self.lower = lower
        self.upper = upper
        self.band_type = str(band_type)
        self.ref = float(ref)
        return self

    def _field_units(self):
        return {"centers": "Hz", "levels_dB": level_unit(self.ref, "spectrum")}

    def _declared_dims(self):
        # The bands are the last axis whatever the channel count, so a
        # channel axis as long as the band axis is not read as the bands.
        ndim = np.ndim(self.levels_dB)
        return {"levels_dB": tuple(f"levels_dB_dim{i}" for i in range(ndim - 1))
                + ("centers",)}

    def plot(self, *, channel=None, **kwargs):
        """Draw the band levels with :func:`~uacpy.plot.plot_band_levels`.
        For a multichannel result, ``channel`` (an index, or a tuple of
        indices, into the axes before the bands) picks the row drawn.
        ``kwargs`` reach the plotter. Returns ``(fig, ax)``."""
        levels_dB = np.asarray(self.levels_dB)
        if channel is None and levels_dB.ndim > 1:
            raise ConfigurationError(
                f"BandLevels.plot: levels_dB holds one band row per channel "
                f"(shape {levels_dB.shape}, bands last), and one row is drawn.",
                remediation="Pass channel=i (a tuple of indices for more "
                            "than one channel axis) to draw row i.")
        if channel is not None:
            if levels_dB.ndim < 2:
                raise ConfigurationError(
                    f"BandLevels.plot: channel={channel!r} selects a row of "
                    f"a multichannel result, and these levels are one band "
                    f"row (shape {levels_dB.shape}).",
                    remediation="Drop channel=.")
            try:
                row = levels_dB[channel]
            except (IndexError, TypeError) as exc:
                raise ConfigurationError(
                    f"BandLevels.plot: channel={channel!r} is not a row of "
                    f"levels_dB shaped {levels_dB.shape} (bands last).") from exc
            if np.ndim(row) != 1:
                raise ConfigurationError(
                    f"BandLevels.plot: channel={channel!r} leaves levels_dB of "
                    f"shape {np.shape(row)}; index every axis before the "
                    f"bands (levels_dB shape {levels_dB.shape}).")
            return self._replace(levels_dB=row).plot(**kwargs)
        return super().plot(**kwargs)


def _band_levels(psd, frequencies, band_type, ref, axis, who, *,
                 freq_min=None, freq_max=None):
    """:func:`band_levels` for ``who``, which its messages name."""
    if band_type not in _LADDERS:
        raise ConfigurationError(
            f"{who}: band_type={band_type!r} has no standard band edges; "
            f"valid: {', '.join(repr(t) for t in _LADDERS)}. Integrate any "
            f"other band with uacpy.acoustics.integrate_psd.")
    word = band_type
    psd = np.asarray(psd, dtype=float)
    frequencies = np.asarray(frequencies, dtype=float)
    ref = require_positive_finite_scalar(ref, who, "ref", " Pa")
    if psd.ndim == 0:
        raise ConfigurationError(
            f"{who}: psd is a scalar; pass one value per frequency.")
    try:
        psd = np.moveaxis(psd, int(axis), -1)
    except (np.exceptions.AxisError, TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"{who}: axis={axis!r} is not an axis of psd shaped "
            f"{np.shape(psd)}.") from exc
    if np.any(psd < 0):
        raise ConfigurationError(
            f"{who}: psd contains negative values; a power "
            "spectral density is non-negative, so this input is a dB level "
            "or a signed spectrum, whose band integral is not a band level. "
            f"Got {int(np.count_nonzero(psd < 0))} negative value(s), "
            f"minimum {psd.min():g}.")
    if frequencies.ndim != 1 or frequencies.size != psd.shape[-1]:
        raise ConfigurationError(
            f"{who}: frequencies (shape {frequencies.shape}) must be one "
            f"axis as long as psd along axis={axis} ({psd.shape[-1]} "
            f"values).",
            remediation="Pass the 1-D frequency axis, and axis= naming the "
                        "frequency axis of psd (the last one by default, as "
                        "welch returns spectra).")
    if frequencies.size > 1 and np.any(np.diff(frequencies) <= 0):
        raise ConfigurationError(
            f"{who}: frequencies must be strictly increasing. "
            "A two-sided np.fft.fftfreq grid is not — take the one-sided "
            "np.fft.rfftfreq half (and the matching half of the PSD). Got "
            f"{int(np.count_nonzero(np.diff(frequencies) <= 0))} "
            f"non-increasing step(s), first at index "
            f"{int(np.argmax(np.diff(frequencies) <= 0))}.")
    if frequencies.size < 2:
        # A one-point axis has no width, so there is no band to integrate
        # over, however the ladder would place the point.
        raise ConfigurationError(
            f"{who}: frequencies needs at least 2 samples to "
            f"span a band; got {frequencies.size}. A single point has no "
            f"width, so no {word} band covers it.")
    pos = frequencies > 0
    # Tested after the DC bin is dropped: a two-sample rfftfreq grid passes
    # the size guard above yet leaves a single positive frequency, which has
    # no width for a band.
    if int(np.count_nonzero(pos)) < 2:
        raise ConfigurationError(
            f"{who}: frequencies "
            f"[{frequencies[0]:g}, {frequencies[-1]:g}] Hz holds "
            f"{int(np.count_nonzero(pos))} positive sample(s) once the DC "
            f"bin is dropped, so the grid spans no {word} band. Use a "
            f"longer FFT so the one-sided grid holds at least two positive "
            f"frequencies.")
    grid_min = frequencies[pos].min()
    grid_max = frequencies[pos].max()
    if freq_min is None and freq_max is None:
        lower, centers, upper = _overlapping_bands(grid_min, grid_max,
                                                   *_LADDERS[band_type], who)
    else:
        lower, centers, upper = _standard_bands(
            grid_min if freq_min is None else float(freq_min),
            grid_max if freq_max is None else float(freq_max),
            band_type=band_type, sample_rate=None, n_bands=None, who=who)
    rows = psd.reshape(-1, frequencies.size)
    levels = np.full((rows.shape[0], centers.size), np.nan)
    n_coarse = 0
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        # Integrate over [lo, hi] itself: splice the edges into the in-band
        # grid points and interpolate the PSD onto them.
        #
        # A band the supplied grid does not fully cover is left ``nan``:
        # clipping the nodes to the support would give the integral over the
        # covered part, which is not that band's level — measured 3.8 dB
        # (first band) and 3.2 dB (last) off their own trend on a flat PSD,
        # and 5.5 dB low on the realistic psd -> band_levels path.
        if (lo < grid_min * (1.0 - BAND_EDGE_RTOL)
                or hi > grid_max * (1.0 + BAND_EDGE_RTOL)):
            continue
        interior = frequencies[(frequencies > lo) & (frequencies < hi)]
        if interior.size < 2:
            n_coarse += 1
        power = np.array([integrate_psd(row, frequencies, lo, hi)
                          for row in rows])
        # A covered band with no power is -inf, as every empty band is.
        with np.errstate(divide='ignore'):
            levels[:, i] = 10.0 * np.log10(power / ref ** 2)
    if n_coarse:
        warnings.warn(
            f"{who}: {n_coarse} band(s) hold fewer than two "
            "interior PSD grid points and rest almost entirely on interpolated "
            "band edges; the PSD grid is too coarse to resolve them. Use a "
            "finer-resolution PSD for a fully integrated level.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
    return BandLevels(centers, levels.reshape(psd.shape[:-1] + (centers.size,)),
                      lower=lower, upper=upper, band_type=band_type, ref=ref)


def band_levels(psd, frequencies, *, band_type="decidecade", freq_min=None,
                freq_max=None, ref=REFERENCE_PRESSURE_WATER, axis=-1):
    """Integrate a one-sided PSD into the band levels of a standard ladder.

    Parameters
    ----------
    psd : array_like
        One-sided power spectral density [pressure²/Hz, e.g. Pa²/Hz], one
        spectrum or one per channel, frequency along ``axis``.
    frequencies : array_like
        The 1-D frequency axis [Hz] of ``psd`` (strictly increasing).
    band_type : {'decidecade', 'octave'}
        The ladder: :func:`decidecade_bands` (the default) or
        :func:`octave_bands`, both IEC 61260-1 base-10.
    freq_min, freq_max : float, optional
        The band span (Hz). Unset, every band of the ladder overlapping the
        grid's positive frequencies. Given (either or both, the unset end at
        the grid's), the bands :func:`standard_bands` selects on
        ``[freq_min, freq_max]`` — the bands :func:`sound_exposure` reports
        that span on, where the record's Nyquist frequency does not cut them;
        a band reaching past the grid is ``nan`` either way.
    ref : float
        Reference pressure (default ``1e-6`` Pa = 1 µPa, the water standard).
    axis : int, optional
        The frequency axis of ``psd``; default ``-1``, the last, where
        :func:`welch` puts it.

    Returns
    -------
    BandLevels
        ``centers`` [Hz] and ``levels_dB`` [dB re ``ref²``] of every band of
        the span, with the band edges, ``band_type`` and ``ref``; bands with
        no spectral support are ``nan``, and a covered band that carries no
        power is ``-inf``. ``levels_dB`` carries the bands LAST: shape
        ``(n_bands,)`` for one spectrum, the other axes of ``psd`` followed
        by the bands for several.

    Notes
    -----
    Each band is integrated over its full support ``[lo, hi]`` by
    :func:`uacpy.core.acoustics.integrate_psd`: the band edges are spliced
    into the in-band grid points and the PSD is interpolated onto them, so the
    edge intervals carry their true width. A band reaching past
    the ends of ``frequencies`` is returned as ``nan`` — a partial integral is
    not a band level.

    **Unset, the first and last band are normally ``nan``, and that is
    structural.** The band set is then every band of the ladder
    *overlapping* ``[min(frequencies), max(frequencies)]``, so the band
    holding the first frequency starts below it and the band holding the
    last ends above it unless both land exactly on band edges — which no
    ``rfftfreq`` grid does. Those two ``nan`` levels are the diagnostic; they
    are not warned about, because a warning that fires on every well-formed
    call cannot distinguish "the grid is too short" from "the function was
    called". The returned arrays stay parallel to the ladder function on the
    same span, so a caller masks with ``np.isfinite(levels_dB)``; or passes
    ``freq_min`` / ``freq_max`` inside the grid to ask for the covered bands
    alone.

    A band holding fewer than two interior grid points rests almost entirely on
    its interpolated edges; a ``NumericsWarning`` names how many such bands
    the grid produced. That one *is* a warning: it qualifies levels that came
    back finite.

    The integral runs over the exact band width, as :func:`sound_exposure`'s
    overlap-weighted bin sums do, so the two carry the same band widths on
    the same ladder.
    """
    return _band_levels(psd, frequencies, band_type, ref, axis, "band_levels",
                        freq_min=freq_min, freq_max=freq_max)
