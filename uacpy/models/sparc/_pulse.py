"""The pulse one SPARC deck marches: the ``pulse_type`` alphabet and which
pulse a run resolves to, the pulse band ``[freq_min, freq_max]`` and where each edge
came from, the notices about that band and the source frequencies, and the
rows of the ``STSFIL`` series a pulse read from file is written with."""

from typing import NamedTuple, Optional, Tuple

import numpy as np

from uacpy.core.exceptions import (
    ConfigurationError, NumericsWarning,
)
from uacpy.models._band import (
    _time_series_grid, _TIME_SERIES_THRESHOLD_DB, _TimeSeriesGrid,
    BROADBAND_THEN_SYNTHESIS, pad_waveform_to_duration, time_series_band,
    weigh_band_measurement,
)
from uacpy.core.run_settings import Notice

# The pulse a TIME_SERIES run marches when ``pulse_type`` is unpinned: the
# run's own waveform, staged as STSFIL, or the canned wavelet without one.
# 'PN+B' is the pulse of the toolbox's tests/iso.env; 'FN+B' is uacpy guidance
# — the same suffix on the file-read shape 'F' (doc/sparc.htm: "'F' From a
# '.STS' (Source Time Series) file"), which no toolbox deck uses.
_WAVEFORM_PULSE = 'FN+B'
_CANNED_PULSE = 'PN+B'


# SPARC pulse_type alphabets (per Scooter/sparc.f90:126-148 GetPar SELECT CASE).
# Pos 1: pulse shape — the 10 letters accepted by sparc.f90's parser, with
# the name GetPar prints for each. ``T`` and ``C`` exist in tslib/cans.f90
# (the pulse evaluator) but sparc.f90's GetPar rejects them with "Unknown
# source type" before cans.f90 is reached.
_PULSE_SHAPES = {
    'P': 'pseudo-Gaussian', 'R': 'Ricker wavelet',
    'A': 'approximate Ricker wavelet', 'S': 'single sine',
    'H': 'Hanning-weighted four sines', 'N': 'N-wave', 'M': 'miracle wave',
    'G': 'Gaussian', 'F': 'source time series from file',
    'B': 'source time series reversed from file',
}
_PULSE_TYPE_POS1 = set(_PULSE_SHAPES)
# Pos 2: post-processing applied to the pulse samples
# (tslib/sourceMod.f90:69-70).
#   'H' = pre-envelope (|analytic signal|), 'Q' = Hilbert transform.
#   Any other character (including ' ' or 'N') means "no transform".
_PULSE_TYPE_POS2 = {' ', 'N', 'H', 'Q'}
# Pos 3: sign flag. '-' inverts the pulse (tslib/sourceMod.f90:178); any
# other character keeps it.
_PULSE_TYPE_POS3 = {' ', '+', '-'}
# Pos 4: per-wavenumber band-pass of the source pulse, set in sparc.f90's
# MARCH (Scooter/sparc.f90:391-401, mirrored in Matlab/Sparc/march.m:93-102).
#   'L' cuts below k·cLow/2π, 'H' cuts above k·cHigh/2π, 'B' does both.
#   'N' skips the filter entirely (tslib/sourceMod.f90:68); any other
#   character (including ' ') leaves the full band [0, 10·fMax] in place.
_PULSE_TYPE_POS4 = {' ', 'N', 'L', 'H', 'B'}

#: ``tslib/sourceMod.f90:7`` — the most samples STSFIL may hold in
#: total (rows × source depths, ``MaxNST``); ``:116`` stops the read past
#: it. The row count has its own bound, ``MaxNt``, of the same value: the
#: read loop ``DO it = 1, MaxNt`` (:105) ends normally only on end-of-file,
#: and falling out of it is the same fatal (:120), so the rows must stay
#: strictly below ``MaxNt``.
_MAX_STS_POINTS = 10_000_000
_MAX_STS_ROWS = 10_000_000


def _validate_pulse_type(pulse_type: str) -> str:
    """
    Validate a 4-character SPARC pulse_type string.

    Parameters
    ----------
    pulse_type : str
        The raw string the user passed. Short strings are right-padded
        with spaces to length 4 (matching sparcM.m's handling).

    Returns
    -------
    pulse_type : str
        The normalized 4-character string.

    Raises
    ------
    ConfigurationError
        If any character falls outside the alphabets read from
        ``Scooter/sparc.f90:126-148`` (shape) and ``:391-401`` (filter), and
        from ``tslib/sourceMod.f90:68-70,178`` (post-process, sign, filter).
    """
    if not isinstance(pulse_type, str):
        raise ConfigurationError(
            f"pulse_type must be a string, got {type(pulse_type).__name__}."
        )
    if len(pulse_type) > 4:
        shapes = ', '.join(f"{letter!r} {name}"
                           for letter, name in _PULSE_SHAPES.items())
        raise ConfigurationError(
            f"pulse_type must be at most 4 characters, got {pulse_type!r}: "
            f"a shape letter ({shapes}; 'F' / 'B' march the run's "
            f"source_waveform), then optionally a post-process "
            f"{sorted(_PULSE_TYPE_POS2)}, a sign {sorted(_PULSE_TYPE_POS3)} "
            f"and a filter {sorted(_PULSE_TYPE_POS4)} letter, e.g. 'R' or "
            f"'PN+B'. See Acoustics-Toolbox/Scooter/sparc.f90."
        )
    pulse_type = pulse_type.ljust(4)

    def _bad(pos, char, allowed):
        return ConfigurationError(
            f"Invalid pulse_type character {char!r} at position {pos} "
            f"(must be one of {sorted(allowed)!r}). "
            f"See Acoustics-Toolbox/Scooter/sparc.f90."
        )

    if pulse_type[0] not in _PULSE_TYPE_POS1:
        raise _bad(1, pulse_type[0], _PULSE_TYPE_POS1)
    if pulse_type[1] not in _PULSE_TYPE_POS2:
        raise _bad(2, pulse_type[1], _PULSE_TYPE_POS2)
    if pulse_type[2] not in _PULSE_TYPE_POS3:
        raise _bad(3, pulse_type[2], _PULSE_TYPE_POS3)
    if pulse_type[3] not in _PULSE_TYPE_POS4:
        raise _bad(4, pulse_type[3], _PULSE_TYPE_POS4)
    return pulse_type


class _PulseBand(NamedTuple):
    """The pulse band ``[freq_min, freq_max]`` (Hz) a run marches, with where
    each edge came from, and, when the band was derived from the run's
    waveform, the base rule's grid and the memory notice of its measurement
    (``None`` otherwise)."""
    freq_min: float
    freq_max: float
    freq_min_origin: str
    freq_max_origin: str
    grid: Optional[_TimeSeriesGrid] = None
    memory_notice: Optional[Notice] = None


#: The spectral support ``[0, m·F]`` ``tslib/cans.f90`` states for a canned
#: pulse shape built on the deck frequency ``F``, as the multiple ``m``:
#: 'P' :27 "(peak at 0, support [0, 3F]", 'R' :32 "(peak at F, support
#: [0, 2F]", 'A' :38 "(peak at F, support [0, 2.5F]", 'N' :57 "(peak at 1 F,
#: support [0, 4F], [0,3F] OK". The other canned shapes ('S', 'H', 'M',
#: 'G') are stated "support [0, infinity]" and take
#: :data:`_CANNED_SUPPORT_UNSTATED`.
_CANNED_SUPPORT = {'P': 3.0, 'R': 2.0, 'A': 2.5, 'N': 3.0}
#: The band multiple of a canned shape ``cans.f90`` gives no finite support
#: for: uacpy guidance, the band of the toolbox's SPARC decks
#: (``doc/sparc.htm``'s sample ``0.0 15.0`` for 5 Hz, ``tests/iso.env``
#: ``0.0 300.0`` for 100 Hz).
_CANNED_SUPPORT_UNSTATED = 3.0

# Where a derived band edge came from, as SparcSettings records it. A
# waveform's edge names the base rule's own origin of it
# (:func:`~uacpy.models._band._time_series_grid`, the band every synthesising
# engine derives for the same pulse and record).
_BAND_FROM_WAVEFORM = (
    "{edge}, the run's source_waveform padded to the {time_max:g} s record")
_BAND_FROM_FREQUENCIES = "the span of the Source's frequencies"


def resolve_fc(source, *, carrier=None,
               band: Optional['_PulseBand'] = None) -> Tuple[float, str]:
    """``(frequency, origin)``: the one frequency (Hz) the SPARC deck
    carries and where it came from. It is ``carrier``, the
    ``SPARC(fc=…)`` knob, when set; else the centre of the
    Source's frequencies, its one frequency or the midpoint of the band it
    lists, as Bellhop traces a band at its centre; else, for a Source
    without frequencies, the midpoint of ``band``, the pulse band the
    source waveform implies (:func:`resolve_pulse_band`). The deck converts
    the seabed and volume attenuation at it (``sparc.f90:96-97``) and
    builds a canned pulse on it (``sparc.f90:525``, ``tslib/cans.f90``)."""
    if carrier is not None:
        return float(carrier), 'SPARC(fc=…)'
    if source.frequencies is None:
        return (float(0.5 * (band.freq_min + band.freq_max)),
                "the centre of the pulse band the source waveform implies")
    freqs = np.atleast_1d(np.asarray(source.frequencies, dtype=float))
    if freqs.size == 1:
        return float(freqs[0]), 'the source frequency'
    return (float(0.5 * (freqs.min() + freqs.max())),
            "the centre of the Source's frequencies")


def canned_band_origin(pulse: str,
                       deck_name: str = 'source.frequencies[0]') -> str:
    """Where both edges of a canned pulse's derived band came from: the
    support ``tslib/cans.f90`` states for its shape, or the toolbox decks'
    ``[0, 3F]`` for a shape stated unbounded, on the deck frequency
    ``F``, named ``deck_name`` (``fc`` when that knob sets
    it)."""
    shape = pulse[0]
    if shape in _CANNED_SUPPORT:
        return (f"[0, {_CANNED_SUPPORT[shape]:g} × {deck_name}], "
                f"the canned {shape!r} pulse's spectral support "
                f"(tslib/cans.f90)")
    return (f"[0, {_CANNED_SUPPORT_UNSTATED:g} × {deck_name}], "
            f"the toolbox's SPARC decks (tslib/cans.f90 states the canned "
            f"{shape!r} pulse's support as [0, infinity])")


def resolve_pulse_type(source_waveform, *, pulse_type) -> Tuple[str, str]:
    """``(pulse_type, origin)`` of the pulse the deck is written with:
    the pinned ``pulse_type``; else the run's ``source_waveform``
    marched from STSFIL (``'FN+B'``); else the canned ``'PN+B'``
    wavelet."""
    if pulse_type is not None:
        return pulse_type, 'SPARC(pulse_type=…)'
    if source_waveform is not None:
        return (_WAVEFORM_PULSE,
                "the run's source_waveform, marched from STSFIL")
    return (_CANNED_PULSE,
            "the canned wavelet (the run was handed no source_waveform)")


def derived_band(deck: Optional[float], time, time_max: float, *,
                 pulse_type, model_name: str,
                 deck_name: str = 'source.frequencies[0]'
                 ) -> Optional[_PulseBand]:
    """The band SPARC derives when no Source listing several frequencies
    sets it: for a pulse read from STSFIL, the
    band the base rule (:func:`_time_series_grid`) derives from the
    waveform zero-padded to SPARC's own ``time_max`` record, weighed against
    the free memory before the pad (:func:`weigh_band_measurement`, naming
    ``model_name``); for a canned
    pulse, ``[0, m·F]`` on the deck frequency ``F = deck``
    (:func:`resolve_fc`, named ``deck_name`` in the origin) with ``m`` the
    support ``tslib/cans.f90`` states for its shape
    (:data:`_CANNED_SUPPORT`, else :data:`_CANNED_SUPPORT_UNSTATED`).
    ``None`` for a waveform the base rule derives no band from."""
    waveform = None if time is None else time.source_waveform
    pulse, _origin = resolve_pulse_type(waveform, pulse_type=pulse_type)
    if pulse[0] in 'FB':
        memory_notice = weigh_band_measurement(
            waveform, time.sample_rate, time_max, model_name=model_name)
        grid = _time_series_grid(
            pad_waveform_to_duration(
                waveform, time.sample_rate, time_max),
            time.sample_rate, _TIME_SERIES_THRESHOLD_DB)
        if isinstance(grid, str):
            return None
        return _PulseBand(
            float(grid.freq_min), float(grid.freq_max),
            _BAND_FROM_WAVEFORM.format(edge=grid.freq_min_origin,
                                       time_max=time_max),
            _BAND_FROM_WAVEFORM.format(edge=grid.freq_max_origin,
                                       time_max=time_max),
            grid, memory_notice)
    multiple = _CANNED_SUPPORT.get(pulse[0], _CANNED_SUPPORT_UNSTATED)
    origin = canned_band_origin(pulse, deck_name)
    return _PulseBand(0.0, multiple * float(deck), origin, origin)


def resolve_pulse_band(deck: Optional[float], frequencies, time,
                       time_max: float, *, pulse_type, model_name,
                       deck_name: str = 'source.frequencies[0]'
                       ) -> _PulseBand:
    """The pulse band the deck carries, with each edge's origin: the span
    of ``frequencies``, the band a Source listing several frequencies names
    (``None`` for a Source listing one or none); else the band
    :func:`derived_band` derives with the ``time_max`` record (a canned
    pulse's on the deck frequency ``deck``, named ``deck_name``; a pulse
    read from STSFIL does not read ``deck``).

    Refuses a waveform the base rule derives no band from (the
    synthesising engines' refusal).
    """
    if frequencies is not None:
        grid = np.atleast_1d(np.asarray(frequencies, dtype=float))
        return _PulseBand(float(grid.min()), float(grid.max()),
                          _BAND_FROM_FREQUENCIES, _BAND_FROM_FREQUENCIES)
    derived = derived_band(deck, time, time_max, pulse_type=pulse_type,
                           model_name=model_name, deck_name=deck_name)
    if derived is None:
        # The base rule's own refusal, with its reason.
        time_series_band(
            pad_waveform_to_duration(
                time.source_waveform, time.sample_rate, time_max),
            time.sample_rate, model_name=model_name)
    return derived


def band_limit_notice(band: _PulseBand):
    """``(note, warning)`` when the band derived from the waveform was
    cut short of the pulse's -40 dB support by the base rule's cost limit
    (:data:`~uacpy.models._band._TIME_SERIES_CORE_DB`) on an edge the
    deck uses, else ``None``. States the band, the energy it leaves out
    and what the full support would cost: the march grows about as
    ``freq_max**3`` — Nk with ``freq_max`` (``sparc.f90:112-116``), the
    Courant step count of each wavenumber with ``k`` (``:265``,
    ``:271``) and the mesh with ``freq_max`` (20 points per wavelength) —
    measured 208.6 s at 991 Hz against 0.92 s at 160 Hz on a 4.2-cycle
    rectangular burst, 225x for a (991/160)**3 = 237.6x prediction."""
    grid = band.grid
    limited = [origin for origin in (band.freq_min_origin,
                                     band.freq_max_origin)
               if origin.startswith('the -20 dB')]
    if grid is None or not limited:
        return None
    factor = (grid.support_max / band.freq_max) ** 3
    return Notice(
        f"pulse band limited to {band.freq_min:g}-{band.freq_max:g} Hz (the "
        f"-40 dB support reaches {grid.support_max:g} Hz)",
        f"SPARC: the pulse's -40 dB support spans "
        f"{grid.support_min:.4g}-{grid.support_max:.4g} Hz — its "
        f"spectrum falls slowly (a hard edge in the pulse) — so the "
        f"marched band stops at {band.freq_min:.4g}-{band.freq_max:.4g} Hz, one "
        f"-20 dB band-width beyond the -20 dB band, leaving "
        f"{100.0 * grid.energy_outside:.2g} % of the pulse's energy "
        f"outside it. Marching the full support costs about "
        f"(freq_max ratio)^3 = {factor:.3g} times this run (Nk, the time "
        f"steps of each wavenumber and the mesh all grow with freq_max). "
        f"For the full support, run {BROADBAND_THEN_SYNTHESIS} on an engine "
        f"that has BROADBAND (Scooter solves the same equations frequency "
        f"by frequency).", NumericsWarning)


def source_series_rows(pulse: str, waveform,
                       n_depths: int) -> Tuple[int, int]:
    """``(samples, rows)`` of the STSFIL series ``waveform`` is written
    with when ``pulse`` is read from file, ``(0, 0)`` for a canned
    pulse; refused when the binary cannot read it.

    Unless ``pulse_type[3] == 'N'`` the binary band-passes the series
    once per wavenumber (``tslib/sourceMod.f90:68``,
    ``tslib/bandpassc.f90``), which stops on any length that is not a
    power of two (``bandpassc.f90:24-25``), so the series is zero-padded
    up to one. The rows are bounded by :data:`_MAX_STS_POINTS` /
    :data:`_MAX_STS_ROWS` over the ``n_depths`` source depths each row
    carries.
    """
    if pulse[0] not in 'FB':
        return 0, 0
    n = int(np.asarray(waveform).size)
    filtered = pulse[3] != 'N'
    n_write = (1 << max(1, int(np.ceil(np.log2(n))))) if filtered else n
    if (n_write * n_depths > _MAX_STS_POINTS
            or n_write >= _MAX_STS_ROWS):
        raise ConfigurationError(
            f"SPARC: STSFIL would hold {n_write} rows x {n_depths} "
            f"source depth(s) = {n_write * n_depths} points, over the "
            f"{_MAX_STS_POINTS} the binary reads "
            f"(tslib/sourceMod.f90:7,105-120).",
            remediation=(
                f"Shorten or decimate source_waveform to at most "
                f"{min(_MAX_STS_POINTS // n_depths, _MAX_STS_ROWS - 1)} samples "
                f"(after zero-padding to a power of two when the pulse "
                f"is band-passed)."
            ),
        )
    return n, n_write
