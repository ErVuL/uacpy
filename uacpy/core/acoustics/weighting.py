"""Frequency weighting of pressure: how much each frequency counts toward a
level.

A weighting is a gain ``W(f)`` in dB applied to the pressure before a level
is taken. The level of the weighted pressure is then the part of the sound a
listener, an instrument or an exposure criterion counts. Southall et al.
(2019) define their exposure metric this way, as the time integral of "the
square of the instantaneous frequency-weighted sound pressure".

Everywhere uacpy takes ``weighting=`` it accepts one of three forms:

* a hearing-group name of :data:`HEARING_GROUPS` (``'LF'``, ``'VHF'``, …):
  the Southall et al. (2019) auditory weighting, :func:`auditory_weighting`;
* a callable ``W(frequency) -> dB``: any weighting of your own, evaluated
  at positive frequencies only;
* a ``(frequencies, W_dB)`` table: interpolated linearly in
  log-frequency; frequencies outside the table carry no weight, and a table
  that leaves more than half of a record's energy outside its span warns
  (:func:`~uacpy.core._weighting_inputs.warn_table_leaves_energy_out`: a table typed
  in kHz).

The in-air groups ``'PCA'`` and ``'OCA'`` weight a level at the underwater
reference (1 µPa) with a warning (:func:`~uacpy.core._weighting_inputs.warn_in_air_group_in_water`).

DC carries no weight in any form.

A weighting is a magnitude, with no phase. :func:`weighted_pressure`
applies it as a zero-phase filter, multiplying the record's spectrum by
``10**(W/20)`` itself. It is not approximated by a truncated FIR, whose
leakage floor would sit above the 70-110 dB of attenuation the hearing
groups reach at 10-50 Hz. A record too long for one FFT is filtered in
overlapping blocks (overlap-save).
:func:`frequency_weighting` evaluates any weighting on any grid.

The Southall auditory weighting (Eq. 2) is::

    W(f) = C + 10·log10[ (f/f1)^(2a) / ( (1+(f/f1)^2)^a · (1+(f/f2)^2)^b ) ]

with ``f, f1, f2`` in kHz; the low- and high-frequency roll-off slopes are
``+20a`` and ``-20b`` dB/decade, and ``C`` sets the function peak to 0 dB.

References
----------
Southall, B. L., Finneran, J. J., Reichmuth, C., et al. (2019). "Marine Mammal
    Noise Exposure Criteria: Updated Scientific Recommendations for Residual
    Hearing Effects." *Aquatic Mammals* 45(2), 125-232 — Table 5. The
    parameters agree with NMFS (2018) Technical Guidance (NMFS-OPR-59) where
    the two overlap, but Southall renamed the cetacean groups, so the labels
    move one step: NMFS LF / MF / HF / PW / OW are Southall LF / HF / VHF /
    PCW / OCW here. NMFS "HF" (harbour porpoise) is this module's ``"VHF"``;
    this module's ``"HF"`` is NMFS "MF" (most dolphins): Southall et al.
    (2019) draw "the distinction between HF and VHF cetacean groups (as
    opposed to mid- and high-frequency)", and their HF group "represents
    most of the same species identified as MF cetaceans by ... NMFS".
"""

import numpy as np

from uacpy.core.exceptions import ConfigurationError
from uacpy.core._validate import (
    normalize_axis, refuse_non_finite_samples, require_positive_finite_scalar)
from uacpy.core._weighting_inputs import warn_table_leaves_energy_out

__all__ = ['EXPOSURE_THRESHOLDS', 'HEARING_GROUPS', 'WEIGHTING_PARAMS',
           'auditory_weighting', 'frequency_weighting', 'weighted_pressure']



class _SouthallGroups(dict):
    """A table keyed by Southall et al. (2019) hearing groups whose lookup of
    an NMFS (2018) name that is no Southall group (``'MF'``, ``'PW'``,
    ``'OW'``) raises a ``KeyError`` naming the Southall group it is, as
    :func:`auditory_weighting` refuses it. NMFS ``'HF'`` is a Southall name
    too (a different group), which no lookup can catch: the module docstring
    and the guide say it."""

    def __missing__(self, key):
        note = _nmfs_group_note(key)
        raise KeyError(key if note is None else note)


def _nmfs_group_note(group):
    """The sentence naming the Southall et al. (2019) group an NMFS (2018)
    name with no Southall namesake is, or ``None`` for any other name."""
    g = str(group).upper()
    if g not in _NMFS_ONLY_GROUPS:
        return None
    return (f"{group!r} is an NMFS (2018) group name; this module uses "
            f"Southall et al. (2019)'s, where NMFS {g} is "
            f"{_NMFS_ONLY_GROUPS[g]!r}. Note that NMFS 'HF' is Southall "
            f"'VHF', and Southall 'HF' is NMFS 'MF'.")


# Southall et al. (2019) Table 5: a, b, f1 [kHz], f2 [kHz], C [dB] (weighting)
# and K [dB]. Only a/b/f1/f2/C enter :func:`auditory_weighting`.
#
# K positions the **non-impulsive TTS** exposure function only — Table 5 is
# titled "auditory weighting function and TTS exposure function parameters".
# Since C sets the weighting's peak to 0 dB and K sets the exposure
# function's minimum to the weighted TTS threshold Tw, Southall shows
# Tw = C + K (the discussion of their Eqs. 2-3); C + K rounds to Table 6's
# TTS column in all eight groups (HF: 1.20 + 177 = 178.2, Table 6: 178).
# The thresholds themselves are :data:`EXPOSURE_THRESHOLDS`.
#: Southall et al. (2019) Table 5 parameters per hearing group
#: (:data:`HEARING_GROUPS`): ``a``, ``b``, ``f1`` and ``f2`` (kHz), ``C``
#: and ``K`` (dB); :func:`~uacpy.acoustics.auditory_weighting` reads all
#: but ``K``.
WEIGHTING_PARAMS = _SouthallGroups({
    "LF":  {"a": 1.0, "b": 2, "f1": 0.20, "f2": 19.0,  "C": 0.13, "K": 179},
    "HF":  {"a": 1.6, "b": 2, "f1": 8.8,  "f2": 110.0, "C": 1.20, "K": 177},
    "VHF": {"a": 1.8, "b": 2, "f1": 12.0, "f2": 140.0, "C": 1.36, "K": 152},
    "SI":  {"a": 1.8, "b": 2, "f1": 4.3,  "f2": 25.0,  "C": 2.62, "K": 183},
    "PCW": {"a": 1.0, "b": 2, "f1": 1.9,  "f2": 30.0,  "C": 0.75, "K": 180},
    "OCW": {"a": 2.0, "b": 2, "f1": 0.94, "f2": 25.0,  "C": 0.64, "K": 198},
    "PCA": {"a": 2.0, "b": 2, "f1": 0.75, "f2": 8.3,   "C": 1.50, "K": 132},
    "OCA": {"a": 1.4, "b": 2, "f1": 2.0,  "f2": 20.0,  "C": 1.39, "K": 156},
})

#: Southall et al. (2019) hearing groups. The cetacean labels are NOT NMFS
#: (2018)'s: NMFS MF is ``"HF"`` here and NMFS HF is ``"VHF"`` (see the module
#: docstring); NMFS PW / OW are ``"PCW"`` / ``"OCW"``.
HEARING_GROUPS = {
    "LF": "Low-frequency cetaceans",
    "HF": "High-frequency cetaceans",
    "VHF": "Very-high-frequency cetaceans",
    "SI": "Sirenians",
    "PCW": "Phocid carnivores in water",
    "OCW": "Other marine carnivores in water",
    "PCA": "Phocid carnivores in air",
    "OCA": "Other marine carnivores in air",
}

#: Southall et al. (2019) TTS- and PTS-onset exposure criteria per hearing
#: group, keyed by Southall's group names (``"HF"`` is NMFS (2018)'s MF,
#: ``"VHF"`` NMFS's HF; :data:`HEARING_GROUPS`): Table 6 (``'non_impulsive'`` noise, weighted SEL) and Table 7
#: (``'impulsive'`` noise, weighted SEL and unweighted ``'peak'`` SPL), as
#: ``EXPOSURE_THRESHOLDS[group][kind][onset][metric]`` in dB. SEL is re
#: 1 µPa²·s and peak re 1 µPa² under water (Southall et al. 2019 write the
#: peak re 1 µPa: the same number); the in-air groups ``'PCA'`` and
#: ``'OCA'`` are re (20 µPa)²·s and re (20 µPa)². A SEL is compared after the
#: group's own weighting (``weighting=group``); a peak with none. Their
#: rules: non-impulsive PTS = TTS + 20 dB; impulsive PTS = TTS + 15 dB
#: (SEL) and + 6 dB (peak).
EXPOSURE_THRESHOLDS = _SouthallGroups({
    group: {
        'non_impulsive': {'TTS': {'SEL': tts}, 'PTS': {'SEL': pts}},
        'impulsive': {'TTS': {'SEL': i_tts, 'peak': pk_tts},
                      'PTS': {'SEL': i_pts, 'peak': pk_pts}},
    }
    for group, (tts, pts, i_tts, pk_tts, i_pts, pk_pts) in {
        # Table 6 TTS, PTS; Table 7 TTS SEL, TTS peak, PTS SEL, PTS peak
        "LF":  (179, 199, 168, 213, 183, 219),
        "HF":  (178, 198, 170, 224, 185, 230),
        "VHF": (153, 173, 140, 196, 155, 202),
        "SI":  (186, 206, 175, 220, 190, 226),
        "PCW": (181, 201, 170, 212, 185, 218),
        "OCW": (199, 219, 188, 226, 203, 232),
        "PCA": (134, 154, 123, 138, 138, 144),
        "OCA": (157, 177, 146, 161, 161, 167),
    }.items()
})


#: NMFS (2018) group names with no Southall (2019) group of the same name,
#: and the Southall group each one is.
_NMFS_ONLY_GROUPS = {"MF": "HF", "PW": "PCW", "OW": "OCW"}

#: Seconds of record a block reads past each of its edges when a record is
#: too long to weight in one FFT. Past 1 s every Southall weighting's impulse
#: response holds less than -66 dB (LF) of amplitude, at most -85 dB for the
#: other in-water groups. That residue is the response below about 1 Hz, so a
#: join is exact above a few hertz.
_MARGIN_SECONDS = 1.0

#: Complex FFT bins held at once across the channels of one block: 2**23
#: bins of complex128, 128 MB.
_FFT_BINS = 2 ** 23

#: Shortest FFT span, in seconds: ``W`` is sampled at 1 Hz or finer. A
#: weighting with sharp edges (a table of your own) has a long impulse
#: response, and a short record's own grid would blur them: a 1 ms click
#: in a 2 ms record read 0.12 dB high through a 2-4 kHz brick wall.
_MIN_FFT_SECONDS = 1.0


def _hearing_group(group, who):
    """``group`` as an upper-case key of :data:`WEIGHTING_PARAMS`, or a
    refusal naming ``who``."""
    g = str(group).upper()
    note = _nmfs_group_note(group)
    if note is not None:
        raise ConfigurationError(f"{who}: {note}")
    if g not in WEIGHTING_PARAMS:
        raise ConfigurationError(
            f"{who}: unknown group {group!r}; choose from "
            f"{sorted(WEIGHTING_PARAMS)}.")
    return g


def auditory_weighting(frequency, group):
    """Return the Southall et al. (2019) auditory weighting (dB) of a hearing group.

    Peaks at 0 dB to within 0.006 dB. Names are Southall's: NMFS (2018) "HF",
    the harbour porpoise, is ``'VHF'`` here.

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz, above 0.
    group : str
        A hearing group of :data:`~uacpy.noise.HEARING_GROUPS`, in any case.

    Returns
    -------
    ndarray
        The weighting, dB, the shape of ``frequency``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown group, an NMFS-only group name (the
        message names its Southall group), a frequency not above 0 or not
        finite, no frequency.

    See Also
    --------
    frequency_weighting : Any weighting form the package accepts.
    weighted_pressure : A record filtered by a weighting.

    Examples
    --------
    >>> from uacpy.acoustics import auditory_weighting
    >>> round(float(auditory_weighting(2000.0, 'VHF')), 1)
    -26.9
    """
    p = WEIGHTING_PARAMS[_hearing_group(group, "auditory_weighting")]
    f = np.asarray(frequency, dtype=float) / 1000.0        # Hz -> kHz
    # Eq. (2) is even in f, so a negative frequency squares away and comes back
    # as a plausible finite weighting; f = 0 gives -inf behind a bare numpy
    # divide-by-zero warning. Both are input errors, rejected here the way
    # WenzNoise rejects a non-positive frequency grid.
    # ``~(f > 0)`` rather than ``f <= 0``: NaN passes every comparison and would
    # return a NaN weighting silently.
    if f.size == 0 or np.any(~(f > 0.0)):
        raise ConfigurationError(
            "auditory_weighting: frequency must be > 0 Hz and finite (the "
            "weighting is a log10 of (f/f1)^2a); drop the DC bin, e.g. "
            "f[f > 0].")
    r1 = (f / p["f1"]) ** 2
    r2 = (f / p["f2"]) ** 2
    return p["C"] + 10.0 * np.log10(
        r1 ** p["a"] / ((1 + r1) ** p["a"] * (1 + r2) ** p["b"]))


def frequency_weighting(frequency, weighting):
    """Return the weighting (dB) at ``frequency`` of any weighting form the package accepts.

    A hearing group, a function or a table interpolated linearly in
    log-frequency; ``-inf`` where it carries no weight (at and below 0 Hz,
    outside a table).

    Parameters
    ----------
    frequency : float or array_like
        Frequency, Hz.
    weighting : str, callable or (array_like, array_like)
        A hearing group of :data:`~uacpy.noise.HEARING_GROUPS`, a function
        ``W(frequency) -> dB`` or a ``(frequencies, W_dB)`` table.

    Returns
    -------
    ndarray
        The weighting, dB, shaped like ``frequency``.

    Raises
    ------
    ConfigurationError
        ``weighting.not_a_gain`` (NaN or ``+inf`` dB). Without a code: an
        unknown group, a function that fails on an array, a table that is not
        two 1-D arrays of positive increasing frequencies, any other type.

    See Also
    --------
    auditory_weighting : The hearing-group curves.

    Examples
    --------
    >>> from uacpy.acoustics import frequency_weighting
    >>> table = ([100.0, 1000.0], [-20.0, 0.0])
    >>> frequency_weighting([50.0, 316.2, 1000.0], table).round(1).tolist()
    [-inf, -10.0, 0.0]
    """
    f = np.asarray(frequency, dtype=float)
    w = np.full(f.shape, -np.inf)
    positive = f > 0.0
    if np.any(positive):
        w[positive] = _weighting_dB(weighting, f[positive],
                                    "frequency_weighting")
    return w


def _weighting_dB(weighting, frequency, who):
    """``W(f)`` in dB of any accepted ``weighting`` at positive
    ``frequency`` (Hz); ``-inf`` where it carries no weight. NaN and
    ``+inf`` are no weighting and are refused here, the one place a
    weighting is evaluated, so no caller meets them."""
    w = _evaluate_weighting(weighting, frequency, who)
    not_a_gain = np.isnan(w) | (w == np.inf)
    if np.any(not_a_gain):
        raise ConfigurationError(
            f"{who}: the weighting returned NaN or +inf dB at "
            f"{int(np.count_nonzero(not_a_gain))} frequencies; a weighting "
            f"is a finite gain in dB, or -inf where a frequency does not "
            f"count.", code='weighting.not_a_gain', parameter='weighting')
    return w


def _evaluate_weighting(weighting, frequency, who):
    """The values of ``weighting`` at positive ``frequency`` (Hz), as
    given: a hearing group's curve, a function's output or a table
    interpolated in log-frequency (``-inf`` outside it)."""
    if isinstance(weighting, str):
        _hearing_group(weighting, who)
        return auditory_weighting(frequency, weighting)
    if callable(weighting):
        try:
            w = np.broadcast_to(np.asarray(weighting(frequency), dtype=float),
                                frequency.shape)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"{who}: a weighting function must take an array of "
                f"frequencies (Hz) and return one W(f) in dB per frequency; "
                f"calling it on {frequency.size} frequencies failed: {exc}."
            ) from exc
        return w
    if isinstance(weighting, (tuple, list)) and len(weighting) == 2:
        table_f, table_w = (np.asarray(v, dtype=float) for v in weighting)
        if (table_f.ndim != 1 or table_f.shape != table_w.shape
                or table_f.size < 2):
            raise ConfigurationError(
                f"{who}: a weighting table is (frequencies, W_dB), two "
                f"1-D arrays of equal length >= 2; got shapes "
                f"{table_f.shape} and {table_w.shape}.")
        if not (np.all(table_f > 0) and np.all(np.diff(table_f) > 0)):
            raise ConfigurationError(
                f"{who}: the weighting table's frequencies must be positive "
                f"and strictly increasing (it is interpolated in "
                f"log-frequency).")
        w = np.full(frequency.shape, -np.inf)
        inside = (frequency >= table_f[0]) & (frequency <= table_f[-1])
        w[inside] = np.interp(np.log10(frequency[inside]), np.log10(table_f),
                              table_w)
        return w
    raise ConfigurationError(
        f"{who}: weighting must be a hearing group name "
        f"({sorted(WEIGHTING_PARAMS)}), a function W(f) -> dB, or a "
        f"(frequencies, W_dB) table; got {type(weighting).__name__}.")


def _weighting_gain(weighting, frequency, who):
    """Power gain ``10**(W/10)`` of ``weighting`` at ``frequency`` (Hz):
    0 at DC and wherever the weighting carries no weight."""
    f = np.asarray(frequency, dtype=float)
    gain = np.zeros(f.shape)
    positive = f > 0.0
    if not np.any(positive):
        return gain
    gain[positive] = 10.0 ** (_weighting_dB(weighting, f[positive], who)
                              / 10.0)
    return gain


def _weighted_blocks(x, sample_rate, weighting, *, who):
    """``(channels, start, y)`` triples: ``x``, shaped ``(channels, time)``,
    weighted by ``weighting`` as a zero-phase filter, a block at a time.
    ``y`` runs from sample ``start``. The first block starts before sample 0,
    and the last ends past the record, so the weighting's spread past both
    ends is included.

    Each block is multiplied by the ideal response ``10**(W/20)`` on its own
    FFT grid. That grid is at least twice the block, so the circular wrap
    only reaches lags past the block's length. It also spans at least
    :data:`_MIN_FFT_SECONDS`, so ``W`` is sampled at 1 Hz or finer however
    short the record. A record that fits is one block per group of
    channels, filtered exactly. A longer one is cut into blocks that read
    :data:`_MARGIN_SECONDS` past each edge (overlap-save), with zeros
    beyond the record. ``x`` is read one slice at a time, so a ``np.memmap``
    is never loaded whole. A non-finite sample is refused in the block that
    holds it (:func:`~uacpy.core._validate.refuse_non_finite_samples`)."""
    # Deferred: importing scipy here would load it with every core.acoustics
    # import, which uacpy.io and the data layer keep lean.
    from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
    n_channels, n = x.shape
    shortest = int(np.ceil(_MIN_FFT_SECONDS * sample_rate))
    nfft = next_fast_len(max(2 * n, shortest))
    # The record's energy per bin, read for a table only: what the table's
    # span leaves out (warn_table_leaves_energy_out).
    table = isinstance(weighting, (tuple, list))
    if nfft // 2 + 1 <= _FFT_BINS:
        freqs = rfftfreq(nfft, 1.0 / sample_rate)
        amplitude = np.sqrt(_weighting_gain(weighting, freqs, who))
        spectrum = np.zeros(freqs.size)
        group = max(1, _FFT_BINS // (nfft // 2 + 1))
        # The padding past the record holds the spread past its end, then
        # (wrapped) the spread before its start; half each.
        after = (nfft - n) // 2
        for c0 in range(0, n_channels, group):
            channels = slice(c0, min(c0 + group, n_channels))
            segment = _finite_block(x[channels, :], 0, n, who,
                                    first_channel=c0,
                                    n_channels=n_channels)
            X = rfft(segment, nfft, axis=-1)
            if table:
                spectrum += np.sum(np.abs(X) ** 2, axis=0)
            y = irfft(X * amplitude, nfft, axis=-1)
            yield (channels, n + after - nfft,
                   np.concatenate((y[:, n + after:], y[:, :n + after]),
                                  axis=-1))
        warn_table_leaves_energy_out(weighting, freqs, spectrum, who)
        return
    margin = int(round(_MARGIN_SECONDS * sample_rate))
    block = max(_FFT_BINS - 2 * margin, margin)
    nfft = next_fast_len(2 * (block + 2 * margin))
    freqs = rfftfreq(nfft, 1.0 / sample_rate)
    amplitude = np.sqrt(_weighting_gain(weighting, freqs, who))
    spectrum = np.zeros(freqs.size)
    for c in range(n_channels):
        channels = slice(c, c + 1)
        for start in range(0, n, block):
            stop = min(start + block, n)
            lo, hi = start - margin, stop + margin
            a, b = max(lo, 0), min(hi, n)
            segment = np.zeros((1, hi - lo))
            segment[:, a - lo: b - lo] = _finite_block(
                x[channels, a:b], a, b, who, first_channel=c,
                n_channels=n_channels)
            X = rfft(segment, nfft, axis=-1)
            if table:
                spectrum += np.abs(X[0]) ** 2
            y = irfft(X * amplitude, nfft, axis=-1)
            keep_lo = 0 if start == 0 else margin
            keep_hi = (stop - lo) + (margin if stop == n else 0)
            yield channels, lo + keep_lo, y[:, keep_lo:keep_hi]
    warn_table_leaves_energy_out(weighting, freqs, spectrum, who)


def _finite_block(values, a, b, who, *, first_channel=0, n_channels=1):
    """``values`` (samples ``a`` to ``b`` of channels ``first_channel`` on,
    of a record of ``n_channels``) as a float array, refused at its first
    NaN or inf (:func:`~uacpy.core._validate.refuse_non_finite_samples`)."""
    values = np.asarray(values, dtype=float)
    refuse_non_finite_samples(values, who, start=a,
                              first_channel=first_channel,
                              n_channels=n_channels)
    return values


def _real_pressure(x, complex_record, who):
    """The real pressure a weighting filters: ``x`` itself, or the real part
    of an analytic record. A baseband record is refused, since its
    frequencies are offsets from a carrier it does not carry."""
    if not np.iscomplexobj(x):
        return x
    if complex_record == 'analytic':
        return x.real
    raise ConfigurationError(
        f"{who}: a weighting is a function of the true acoustic frequency, "
        f"which a complex record states only as an analytic signal; got "
        f"complex_record={complex_record!r}.",
        remediation="Pass the real pressure, or an analytic record with "
                    "complex_record='analytic'. Remodulate a baseband "
                    "record onto its carrier first.")


def weighted_pressure(pressure, sample_rate, weighting, *, axis=-1,
                      complex_record=None):
    """Return the frequency-weighted pressure of a record.

    A zero-phase filter, time-aligned with ``pressure``; its exposure is the
    weighted exposure. A long record or a ``np.memmap`` is filtered in blocks.

    Parameters
    ----------
    pressure : array_like
        Pressure record, Pa, time along ``axis``: real, or analytic with
        ``complex_record='analytic'``.
    sample_rate : float
        Sample rate, Hz.
    weighting : str, callable or (array_like, array_like)
        A hearing group of :data:`~uacpy.noise.HEARING_GROUPS`, a function
        ``W(frequency) -> dB`` or a ``(frequencies, W_dB)`` table; 0 Hz
        carries no weight.
    axis : int, optional
        The time axis. Default is -1.
    complex_record : {'analytic'}, optional
        Required for a complex record; a baseband one is refused. Default is
        None.

    Returns
    -------
    ndarray
        The weighted pressure, Pa, real, shaped like ``pressure``.

    Raises
    ------
    ConfigurationError
        ``value.not_positive``, ``value.not_finite`` (``sample_rate``);
        ``array_axis.not_an_integer``, ``array_axis.out_of_range``;
        ``weighting.not_a_gain``. Without a code: an empty record, a complex
        record that is not analytic, an unknown group or malformed weighting.

    Warns
    -----
    ValidityWarning
        A weighting table that leaves more than half of the energy outside
        its span.

    See Also
    --------
    sound_exposure_level : The weighted exposure without holding the result.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import weighted_pressure
    >>> fs = 48000.0
    >>> t = np.arange(int(fs)) / fs
    >>> p = np.sin(2 * np.pi * 2000.0 * t) * np.hanning(t.size)
    >>> pw = weighted_pressure(p, fs, 'VHF')
    >>> round(float(10 * np.log10(np.sum(pw ** 2) / np.sum(p ** 2))), 1)
    -26.9
    """
    who = "weighted_pressure"
    fs = require_positive_finite_scalar(sample_rate, who, "sample_rate",
                                        " Hz")
    x = np.asarray(pressure)
    axis = normalize_axis(x, axis, who)
    x = np.moveaxis(_real_pressure(x, complex_record, who), axis, -1)
    if x.size == 0:
        raise ConfigurationError(f"{who}: the record is empty.")
    rows = x.reshape(-1, x.shape[-1])
    n = rows.shape[-1]
    out = np.empty(rows.shape)
    for channels, start, y in _weighted_blocks(rows, fs, weighting, who=who):
        a, b = max(start, 0), min(start + y.shape[-1], n)
        out[channels, a:b] = y[:, a - start: b - start]
    return np.moveaxis(out.reshape(x.shape), -1, axis)
