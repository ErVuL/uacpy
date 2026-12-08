"""The pulse one SPARC deck marches: the ``pulse_type`` alphabet and which
pulse a run resolves to, the pulse band ``[freq_min, freq_max]`` and where each edge
came from, the notices about that band and the source frequencies, and the
rows of the ``STSFIL`` series a pulse read from file is written with."""

from typing import NamedTuple, Optional, Tuple

import numpy as np

from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
)
from uacpy.models._band import (
    _time_series_grid, _TIME_SERIES_THRESHOLD_DB, _TimeSeriesGrid,
    pad_waveform_to_duration, time_series_band,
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
# Pos 1: pulse shape — the 10 letters accepted by sparc.f90's parser.
# ``T`` and ``C`` exist in tslib/cans.f90 (the pulse evaluator) but
# sparc.f90's GetPar rejects them with "Unknown source type" before
# cans.f90 is reached.
_PULSE_TYPE_POS1 = set('PRASHNGFBM')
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
        raise ConfigurationError(
            f"pulse_type must be at most 4 characters, got {pulse_type!r}."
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
    each edge came from, and the base rule's grid when the band was derived
    from the run's waveform (``None`` otherwise)."""
    freq_min: float
    freq_max: float
    freq_min_origin: str
    freq_max_origin: str
    grid: Optional[_TimeSeriesGrid] = None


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


def deck_frequency(source, *, carrier=None) -> Tuple[float, str]:
    """``(frequency, origin)``: the one frequency (Hz) the SPARC deck
    carries and where it came from. It is ``carrier``, the
    ``SPARC(carrier_frequency=…)`` knob, when set; else the centre of the
    Source's frequencies, its one frequency or the midpoint of the band it
    lists, as Bellhop traces a band at its centre. The deck converts the
    seabed and volume attenuation at it (``sparc.f90:96-97``) and builds a
    canned pulse on it (``sparc.f90:525``, ``tslib/cans.f90``)."""
    if carrier is not None:
        return float(carrier), 'SPARC(carrier_frequency=…)'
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
    ``F``, named ``deck_name`` (``carrier_frequency`` when that knob sets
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


def derived_band(deck: float, time, time_max: float, *,
                 pulse_type,
                 deck_name: str = 'source.frequencies[0]'
                 ) -> Optional[_PulseBand]:
    """The band SPARC derives when neither ``SPARC(freq_min=, freq_max=)`` nor
    a Source listing several frequencies sets it: for a pulse read from STSFIL, the
    band the base rule (:func:`_time_series_grid`) derives from the
    waveform zero-padded to SPARC's own ``time_max`` record; for a canned
    pulse, ``[0, m·F]`` on the deck frequency ``F = deck``
    (:func:`deck_frequency`, named ``deck_name`` in the origin) with ``m`` the
    support ``tslib/cans.f90`` states for its shape
    (:data:`_CANNED_SUPPORT`, else :data:`_CANNED_SUPPORT_UNSTATED`).
    ``None`` for a waveform the base rule derives no band from."""
    waveform = None if time is None else time.source_waveform
    pulse, _origin = resolve_pulse_type(waveform, pulse_type=pulse_type)
    if pulse[0] in 'FB':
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
            grid)
    multiple = _CANNED_SUPPORT.get(pulse[0], _CANNED_SUPPORT_UNSTATED)
    origin = canned_band_origin(pulse, deck_name)
    return _PulseBand(0.0, multiple * float(deck), origin, origin)


def resolve_pulse_band(deck: float, frequencies, time, time_max: float, *,
                       pinned_f_min, pinned_f_max, pulse_type,
                       model_name,
                       deck_name: str = 'source.frequencies[0]'
                       ) -> _PulseBand:
    """The pulse band the deck carries, with each edge's origin: the span
    of ``frequencies``, the band a Source listing several frequencies names
    (``None`` for a one-frequency Source), beside which a run has refused a
    pinned edge in stage 2
    (:func:`~uacpy.models._band.refuse_band_knobs_beside_a_source_band`);
    else edge by edge, the pinned ``freq_min`` / ``freq_max`` and, for an
    edge left unset, the band :func:`derived_band` derives with the
    ``time_max`` record (a canned pulse's on the deck frequency ``deck``,
    named ``deck_name``).

    Refuses a waveform the base rule derives no band from (the
    synthesising engines' refusal) and a pinned edge on the wrong side of
    the derived one (``freq_min >= freq_max``).
    """
    if frequencies is not None:
        grid = np.atleast_1d(np.asarray(frequencies, dtype=float))
        return _PulseBand(float(grid.min()), float(grid.max()),
                          _BAND_FROM_FREQUENCIES, _BAND_FROM_FREQUENCIES)
    derived = None
    if pinned_f_min is None or pinned_f_max is None:
        derived = derived_band(deck, time, time_max,
                               pulse_type=pulse_type, deck_name=deck_name)
        if derived is None:
            # The base rule's own refusal, with its reason.
            time_series_band(
                pad_waveform_to_duration(
                    time.source_waveform, time.sample_rate, time_max),
                time.sample_rate, model_name=model_name)
    if pinned_f_min is not None:
        freq_min, freq_min_origin = float(pinned_f_min), 'SPARC(freq_min=…)'
    else:
        freq_min, freq_min_origin = derived.freq_min, derived.freq_min_origin
    if pinned_f_max is not None:
        freq_max, freq_max_origin = float(pinned_f_max), 'SPARC(freq_max=…)'
    else:
        freq_max, freq_max_origin = derived.freq_max, derived.freq_max_origin
    if not freq_min < freq_max:
        # Two pinned edges were refused at construction
        # (models._knobs.band_edges), so one edge is pinned here, the
        # other derived: the pinned one is the one to move.
        raise ConfigurationError(
            f"{model_name}: freq_min={freq_min:g} Hz ({freq_min_origin}) is "
            f"not below freq_max={freq_max:g} Hz ({freq_max_origin}). The "
            f"deck's pulse-band line carries the two as fMin fMax "
            f"(sparc.f90:107).",
            remediation=(
                "Move the pinned edge past the derived one, or pin both "
                "edges with SPARC(freq_min=..., freq_max=...)."),
            code='freq_min.not_below_freq_max',
            parameter=('freq_min' if pinned_f_min is not None
                       else 'freq_max' if pinned_f_max is not None
                       else None))
    return _PulseBand(freq_min, freq_max, freq_min_origin, freq_max_origin,
                      None if derived is None else derived.grid)


def frequencies_span_notice(band: _PulseBand, frequencies, deck: float,
                            deck_origin: str) -> Optional[Notice]:
    """A notice when the Source's frequencies set the pulse band (both its
    edges: :func:`resolve_pulse_band`), else ``None``. SPARC marches one
    pulse in time (doc/sparc.htm), so the values set only the band edges
    they span, not a grid of solves, and
    the result's frequency axis is the deck frequency ``deck``
    (:func:`deck_frequency`, from ``deck_origin``), which the deck converts the
    attenuation at and builds a canned pulse on, with the band as its
    :attr:`~uacpy.core.results.Field.band`."""
    if band.freq_min_origin != _BAND_FROM_FREQUENCIES:
        return None
    grid = np.atleast_1d(np.asarray(frequencies, dtype=float))
    return Notice(
        "the Source's frequencies set the pulse band edges only",
        f"SPARC marches one pulse in time (doc/sparc.htm), so the "
        f"{grid.size} frequencies of the Source set only the pulse band, "
        f"their span: freq_min = {band.freq_min:g} Hz, "
        f"freq_max = {band.freq_max:g} Hz. The "
        f"result's frequency axis is the deck frequency "
        f"{deck:g} Hz, {deck_origin}, which the deck "
        f"converts the attenuation at and builds a canned pulse on, and the "
        f"band is result.band.",
        FallbackWarning)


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
        f"SPARC(freq_min=..., freq_max=...) or a Source listing the band "
        f"sets it.", NumericsWarning)


def source_series_rows(pulse: str, waveform,
                       n_depths: int) -> Tuple[int, int]:
    """``(samples, rows)`` of the STSFIL series ``waveform`` is written
    with when ``pulse`` is read from file, ``(0, 0)`` for a canned
    pulse; refused when the binary cannot read it.

    Unless ``pulse_type[3] == 'N'`` the binary band-passes the series
    once per wavenumber (``tslib/sourceMod.f90:68``,
    ``tslib/bandpassc.f90``), which stops on any length that is not a
    power of two (``bandpassc.f90:24-25``), so the series is zero-padded
    up to one (:func:`short_series_notice` states what a short one
    resolves). The rows are bounded by :data:`_MAX_STS_POINTS` /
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


def short_series_notice(pulse: str, waveform, sample_rate,
                        freq_min: float, freq_max: float) -> Optional[Notice]:
    """A notice when the band-passed STSFIL series is shorter than
    ``1/(freq_max - freq_min)``, else ``None``.

    Unless ``pulse_type[3] == 'N'`` the binary band-passes the series
    (zero-padded to a power of two, :func:`source_series_rows`) once per
    wavenumber between the cuts ``sparc.f90:391-401`` sets for that
    wavenumber — ``k·cLow/2π`` under ``'L'``/``'B'``, ``k·cHigh/2π`` under
    ``'H'``/``'B'``, else 0 and ``10·fMax`` — and truncates each cut to an
    integer FFT bin of width ``1/(Nt·Δt)`` (``bandpassc.f90:14-16``). The
    wavenumber loop sweeps those cuts across the deck's pulse band
    ``[freq_min, freq_max]``, so a shorter series gives every wavenumber's
    cut the same one or two bins; the notice names the sample count that
    keeps them apart.
    """
    if pulse[0] not in 'FB' or pulse[3] == 'N':
        return None
    n = int(np.asarray(waveform).size)
    sample_rate = float(sample_rate)
    n_write = 1 << max(1, int(np.ceil(np.log2(n))))
    duration = n_write / sample_rate
    needed = 1.0 / (freq_max - freq_min)
    if duration >= needed * (1.0 - 1e-9):
        return None
    n_needed = int(np.ceil(needed * sample_rate))
    return Notice(
        f"STSFIL series {duration:.6g} s < 1/(freq_max - freq_min) "
        f"= {needed:.6g} s",
        f"SPARC: source_waveform spans {duration:.6g} s ({n_write} "
        f"samples at {sample_rate:.6g} Hz, after zero-padding to a power "
        f"of two for the band-pass), shorter than 1/(freq_max - freq_min) "
        f"= {needed:.6g} s. The binary band-passes the series once per "
        f"wavenumber between cuts it sweeps across the "
        f"{freq_min:.6g}-{freq_max:.6g} Hz pulse band (sparc.f90:391-401) "
        f"and truncates each cut to an FFT bin of width 1/duration "
        f"(tslib/bandpassc.f90:14-16), so this record gives every "
        f"wavenumber the same bins. np.pad(source_waveform, "
        f"(0, {n_needed - n})) (at least {n_needed} samples) keeps the "
        f"cuts apart; SPARC(pulse_type='{pulse[:3]}N') skips the band-pass.",
        NumericsWarning)
