"""The frequency grid a run propagates by the base rules, resolved once with
the notice that states it (:func:`resolve_band`): the band a single
BROADBAND carrier expands to, the grid a TIME_SERIES pulse implies, and the
checks on the pulse the grid is derived from."""

import dataclasses
from typing import NamedTuple, Optional, Tuple

import numpy as np

from uacpy.acoustic_signal._synthesis import (
    record_lead, refuse_record_shorter_than_waveform, source_waveform_problem,
)
from uacpy.core._validate import is_uniform_ascending
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.run_settings import RunMode, TimeSettings
from uacpy.models._budget import memory_budget
from uacpy.models._knobs import is_positive_finite
from uacpy.models._defaults import (
    DEFAULT_BROADBAND_BANDWIDTH_FACTOR, DEFAULT_BROADBAND_N_FREQUENCIES,
)


# Fewest frequencies an auto-derived TIME_SERIES grid may carry, uacpy
# guidance (no source gives a minimum). Δf is
# 1/waveform-duration, so a short pulse over a narrow band can derive 2-3 bins
# — below what a band-edge taper (``window='hann'``) can act on, and too
# few to represent an arrival. Costs one model run per extra bin.
# Odd on purpose: RAM re-parameterises a uniform grid as an (fc, Q, T) sweep
# that is symmetric about a bin, so an odd count round-trips exactly while an
# even one marches a superset (ram/_band.py resolve_broadband_grid).
_MIN_TIMESERIES_FREQS = 9

#: The frequency arrays a band engine's settings record: the bins the binary
#: marched and the bins the run asked for.
FREQUENCY_ARRAY_FIELDS = ('marched_frequencies', 'requested_frequencies')

#: The run modes that compute a band of frequencies: BROADBAND returns the
#: transfer function H(f), TIME_SERIES synthesises it with the source pulse.
BAND_MODES = frozenset({RunMode.BROADBAND, RunMode.TIME_SERIES})


#: Spectral support (dB below the peak) of the pulse that sets the band of an
#: auto-derived TIME_SERIES grid. uacpy guidance: no engine manual or
#: textbook names a spectral threshold for the band a pulse needs; this and
#: the band constants below are uacpy's, measured where stated.
_TIME_SERIES_THRESHOLD_DB = -40.0

#: The core band (dB below the peak) that bounds how far the -40 dB support
#: may reach: at most one core-band width beyond each core edge. A pulse
#: with a hard edge (a rectangular tone burst, an untapered chirp) has a
#: spectrum that falls 6-12 dB per octave, so its -40 dB support runs tens
#: of main lobes out — a 4.2-cycle rectangular 80 Hz burst at 2 kHz reaches
#: 991 Hz, where SPARC marched 208.6 s against 0.92 s over 40-160 Hz — while
#: the energy past the limit is small: 0.69 % for that burst (the band-limited
#: pulse correlates 0.998 with the pulse, -0.06 dB), 0.11 % for a 4.0-cycle
#: one, 0.007 % for an 8 kHz untapered 1-2 kHz chirp. The -40 dB support of
#: a Gaussian burst, a Ricker or a Hann-tapered tone lies inside the limit,
#: so it never binds on them.
_TIME_SERIES_CORE_DB = -20.0

#: The band is measured on the pulse zero-padded to at least this many
#: times its own length, so the DFT lattice cannot sit on the nulls of the
#: pulse's spectrum: unpadded, an integer-cycle burst's DFT is one line (a
#: 4.0-cycle 80 Hz burst gave the band [80, 100] Hz, SPARC -1.10 dB, corr
#: 0.90) and a 40-sample Hann-tapered tone lost its main lobe's skirts
#: ([90, 110] Hz, 8.8 % of its energy, -0.80 dB).
_BAND_OVERSAMPLING = 16

#: Peak bytes the band derivation holds per point of its zero-padded FFT
#: (:func:`_fine_fft_length`): measured 16.8-17.0 B on 16 000-64 000-sample
#: noise records and 21.2 B on a short pulse in a long record, with the
#: record's own arrays; rounded up, it is what the derivation is weighed at
#: before it allocates (:func:`time_series_band`).
_BAND_DERIVATION_BYTES_PER_POINT = 24

#: Model frequencies past which the notice of a grid derived from the pulse
#: names its cost, one solve each. The derivation is sized for a pulse:
#: Δf = 1/record, so a recording passed as the pulse derives record ×
#: bandwidth bins (a 21.85 s 6-14 kHz recording: 144 060), where the
#: cheaper route is the channel's impulse response once and a convolution.
_MANY_TIMESERIES_FREQS = 10_000

# Where an auto-derived band edge came from, as the grid records it.
_BAND_EDGE_SUPPORT = "the -40 dB support of the pulse's spectrum"
_BAND_EDGE_LIMIT = ("the -20 dB band widened by its own width (the -40 dB "
                    "support reaches {support:.4g} Hz)")
_BAND_EDGE_DC = "Δf, the lowest bin above DC"


def frequencies_text(frequencies, *, head: int = 3) -> str:
    """``frequencies`` as a message prints them, in Hz: every value to four
    significant digits when there are at most ``2 * head``, else the first
    and last ``head`` around an ellipsis."""
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    shown = [f"{v:.4g}" for v in f]
    if f.size > 2 * head:
        shown = shown[:head] + ['…'] + shown[-head:]
    return f"[{', '.join(shown)}] Hz"


class _TimeSeriesGrid(NamedTuple):
    """A TIME_SERIES grid derived from a pulse, with what the notice
    quotes: the band's own bin count before subdivision, the pulse's
    ``Δf = 1/duration``, the grid's spacing and its edges, where each edge
    came from, the band the -40 dB support alone would have set (on the
    same lattice) and the fraction of the pulse's energy outside the band.
    """
    frequencies: np.ndarray
    n_band: int
    df_waveform: float
    df_grid: float
    freq_min: float
    freq_max: float
    freq_min_origin: str
    freq_max_origin: str
    support_min: float
    support_max: float
    energy_outside: float

    @property
    def limited(self) -> bool:
        """Whether the core-band limit cut the -40 dB support."""
        return (self.freq_min_origin.startswith('the -20 dB')
                or self.freq_max_origin.startswith('the -20 dB'))


def _fine_fft_length(wf: np.ndarray) -> int:
    """Length of the zero-padded FFT the band of the pulse ``wf`` is
    measured on: :data:`_BAND_OVERSAMPLING` times the pulse up to its last
    non-zero sample, in whole records (0 for an all-zero pulse)."""
    n = wf.size
    nonzero = np.flatnonzero(wf)
    if nonzero.size == 0:
        return 0
    return max(1, -(-_BAND_OVERSAMPLING * (int(nonzero[-1]) + 1) // n)) * n


def _time_series_grid(source_waveform, sample_rate, threshold_dB):
    """The TIME_SERIES frequency grid a pulse implies, or the reason (a
    string) there is none.

    ``source_waveform`` is the pulse as the record holds it (zero-padded to
    the record), so Δf is ``sample_rate / n_samples`` = 1 / record. The band
    is measured on the pulse zero-padded to :data:`_BAND_OVERSAMPLING`
    times its length: the spectral support above ``threshold_dB`` below the
    peak, limited to one :data:`_TIME_SERIES_CORE_DB` band-width beyond each
    edge of that core band. Its edges are the record's bins inside that
    band (a pulse whose support the record's lattice samples well gets the
    same bins as when measured on the lattice itself). A pulse with DC
    content starts the band at Δf, not 0 Hz. A band of fewer than
    :data:`_MIN_TIMESERIES_FREQS` bins is subdivided (equivalent to
    zero-padding the pulse), because a short pulse over a narrow band can
    derive only 2-3 bins — too few for the band-edge taper to leave an
    interior, and too few to represent an arrival at all.
    """
    wf = np.asarray(source_waveform, dtype=float).ravel()
    n = wf.size
    if n < 2:
        return "source_waveform has fewer than two samples."
    fs = float(sample_rate)
    df = fs / n
    nonzero = np.flatnonzero(wf)
    if nonzero.size == 0:
        return "source_waveform is identically zero."
    # The fine lattice holds the record's: every m-th fine bin is a record
    # bin, so a record bin is fine bin m*i.
    m = _fine_fft_length(wf) // n
    spectrum = np.abs(np.fft.rfft(wf, m * n))
    peak = spectrum.max()
    if peak <= 0:
        return "source_waveform is identically zero."

    def support(level_dB):
        above = np.flatnonzero(spectrum >= peak * 10.0 ** (level_dB / 20.0))
        return (int(above[0]), int(above[-1])) if above.size else None

    wide = support(threshold_dB)
    if wide is None:
        return (f"source_waveform has no spectral content above "
                f"{threshold_dB} dB.")
    core_lo, core_hi = support(_TIME_SERIES_CORE_DB) or wide
    width = core_hi - core_lo
    k_lo, k_hi = max(wide[0], core_lo - width), min(wide[1], core_hi + width)
    fine_df = fs / (m * n)
    record_freqs = np.fft.rfftfreq(n, 1.0 / fs)
    edge_origin = [_BAND_EDGE_SUPPORT, _BAND_EDGE_SUPPORT]
    if k_lo > wide[0]:
        edge_origin[0] = _BAND_EDGE_LIMIT.format(support=wide[0] * fine_df)
    if k_hi < wide[1]:
        edge_origin[1] = _BAND_EDGE_LIMIT.format(support=wide[1] * fine_df)

    def record_band(lo, hi):
        """The record's bins inside fine bins ``[lo, hi]``."""
        i_lo, i_hi = -(-lo // m), hi // m
        if i_hi < i_lo:                  # narrower than one record bin
            i_lo, i_hi = lo // m, -(-hi // m)
        f_lo = max(float(record_freqs[i_lo]), df)
        f_hi = float(record_freqs[i_hi])
        if f_hi <= f_lo:
            f_hi = f_lo + df
        return f_lo, f_hi

    freq_min, freq_max = record_band(k_lo, k_hi)
    # A support edge is the outermost record bin still inside the support,
    # where the pulse stands above the threshold, so a band ending there cuts
    # it above it; the next bin out lies past the support, below it.
    if edge_origin[0] == _BAND_EDGE_SUPPORT and freq_min - df >= df:
        freq_min -= df
    if edge_origin[1] == _BAND_EDGE_SUPPORT and freq_max + df <= 0.5 * fs:
        freq_max += df
    if freq_min == df and k_lo < m:
        edge_origin[0] = _BAND_EDGE_DC
    support_min, support_max = record_band(*wide)
    energy = spectrum ** 2
    fine = np.arange(energy.size) * fine_df
    inside = (fine >= freq_min - 0.5 * fine_df) & (fine <= freq_max + 0.5 * fine_df)
    energy_outside = float(1.0 - energy[inside].sum() / energy.sum())
    n_band = int(round((freq_max - freq_min) / df)) + 1
    refined = max(n_band, _MIN_TIMESERIES_FREQS)
    return _TimeSeriesGrid(
        frequencies=np.linspace(freq_min, freq_max, refined), n_band=n_band,
        df_waveform=df, df_grid=(freq_max - freq_min) / (refined - 1),
        freq_min=freq_min, freq_max=freq_max,
        freq_min_origin=edge_origin[0], freq_max_origin=edge_origin[1],
        support_min=support_min, support_max=support_max,
        energy_outside=max(energy_outside, 0.0))


def _real_pulse(source_waveform):
    """``(pulse, None)`` for a usable TIME_SERIES pulse, as a float64 1-D
    array, else ``(None, reason)``: the one waveform rule every entry point
    that takes a source waveform applies
    (:func:`~uacpy.acoustic_signal._synthesis.source_waveform_problem`)."""
    problem = source_waveform_problem(source_waveform)
    if problem is not None:
        return None, problem
    return np.asarray(source_waveform, dtype=float), None


class BandResolution(NamedTuple):
    """The frequency grid (Hz) a call asks for by the base rules, or
    ``None`` where the engine's own settings choose it, with the notice that
    states how it was derived (``None`` when there is nothing to say). The
    notice is text: stage 3 gives it as a warning on the modes an engine
    announces (``spec.traits.announced_band_modes``)."""
    frequencies: Optional[np.ndarray]
    notice: Optional[str] = None


def source_with_ascending_band(source):
    """The ``Source`` the stages of a run read: ``source`` itself when its
    frequencies ascend (a lone one included), else a copy listing them in
    ascending order. A ``Source`` takes its frequencies in any order and
    keeps them as given; a run reads them as a set, so the order carries no
    meaning, and stage 1 of the run protocol sorts them here, once
    (:meth:`PropagationModel._check_call
    <uacpy.models.base.PropagationModel._check_call>`). Every engine then
    marches an ascending band, the frequency axis of every result ascends,
    and ``source.frequencies[0]`` is the band's lowest frequency in every
    stage. Ascending is the order one binary requires: Scooter sizes its
    wavenumber grid once, from ``freqVec( Nfreq )``, the deck's last
    frequency, and solves every frequency on that grid
    (``Scooter/scooter.f90:67-69``), so a deck whose last frequency is not
    its highest is sampled too coarsely at the frequencies above it. Kraken
    solves each frequency on a mesh of its own, scaled by ``freq / freq0``
    (``Kraken/kraken.f90:75``), and needs no order. Nothing else of a
    Source is aligned with its frequencies (the weights follow the depths),
    so the copy differs in that one field."""
    frequencies = np.atleast_1d(np.asarray(source.frequencies, dtype=float))
    if frequencies.size < 2 or np.all(np.diff(frequencies) > 0.0):
        return source
    return dataclasses.replace(source, frequencies=np.sort(frequencies))


#: The band knobs of an engine whose deck carries the band as its two edges
#: (SPARC's pulse band, the sweep of OASP and of OASSP's mean field): its
#: ``PropagationModel._BAND_KNOBS``.
BAND_EDGE_KNOBS = ('freq_min', 'freq_max')


def refuse_band_knobs_beside_a_source_band(model_name: str, source,
                                           **knobs) -> None:
    """Stage 2 of a run on an engine that has band knobs (its
    ``PropagationModel._BAND_KNOBS``: the ``freq_min`` / ``freq_max`` of
    SPARC, OASP and OASSP): refuse one of them set beside a ``Source``
    listing several frequencies. Those frequencies are the band of the run, the one place a
    band is given, so a knob that states the band too gives it twice; it is
    refused whatever its value, one that agrees with the Source's band
    included. ``knobs`` are the engine's band knobs by name, ``None`` when
    unset; the refusal's ``parameter`` is the first one set. A mode that
    takes one frequency has refused such a Source before this
    (``spec.traits.single_frequency_modes``), so the rule needs no run
    mode."""
    n_frequencies = int(np.atleast_1d(source.frequencies).size)
    pinned = {name: value for name, value in knobs.items()
              if value is not None}
    if n_frequencies < 2 or not pinned:
        return
    pins = ', '.join(f"{name}={value:g}" for name, value in pinned.items())
    names = ' and '.join(knobs)
    raise ConfigurationError(
        f"{model_name}.run(): {model_name}({pins}) "
        f"state{'s' if len(pinned) == 1 else ''} the band of the run, and "
        f"the Source lists {n_frequencies} frequencies, which are the band "
        f"itself; a band is given once.",
        remediation=(f"Leave {names} unset to run the Source's "
                     f"frequencies, or pass a one-frequency Source to run "
                     f"the band the knobs describe."),
        code='band_knob.beside_source_band', parameter=next(iter(pinned)))


def refuse_a_band_not_uniform_ascending(mode, frequencies, *,
                                        model_name: str) -> None:
    """Stage 3 of a run in ``mode`` whose TIME_SERIES trace is synthesised
    from the transfer function on the band: refuse a requested band
    ``frequencies`` (Hz, ``None`` when the engine's settings choose it) of
    two or more frequencies that is not uniform and ascending
    (:func:`~uacpy.core._validate.is_uniform_ascending`, the test the
    synthesis applies to its axis), before the engine resolves its own
    settings on it. The inverse FFT places bin ``k`` at ``k·Δf``, so off
    one ladder the frequencies land in the wrong bins. A run lists a
    Source's band ascending (:func:`source_with_ascending_band`), so what
    is refused here is an uneven band, in whatever order the Source gave
    it. A band of fewer than two frequencies is left to the synthesis."""
    freqs = frequencies
    if mode != RunMode.TIME_SERIES or freqs is None:
        return
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    if f.ndim != 1 or f.size < 2 or is_uniform_ascending(f):
        return
    spacings = np.diff(f)
    raise ConfigurationError(
        f"{model_name}.run(run_mode=TIME_SERIES): the band is not uniformly "
        f"spaced (spacing runs from {spacings.min():.6g} Hz "
        f"to {spacings.max():.6g} Hz). {model_name} synthesises the trace "
        f"by an inverse FFT of the transfer function on the band, which "
        f"places bin k at k·Δf.",
        remediation="Pass a Source listing equispaced frequencies, or one "
                    "frequency for the band the pulse implies.",
        code='frequencies.not_equispaced', parameter='frequencies')


def refuse_a_record_shorter_than_the_pulse(settings, *,
                                           model_name: str) -> None:
    """Stage 3 of a TIME_SERIES run whose trace is synthesised from the
    transfer function on ``settings.frequencies``: the refusal that
    synthesis gives a record ``1/Δf`` shorter than the pulse
    (:func:`~uacpy.acoustic_signal._synthesis.refuse_record_shorter_than_waveform`,
    the same function, so one rule), raised before the engine runs. A grid
    that is not uniform has no one record
    (:func:`refuse_a_band_not_uniform_ascending` refuses it first)."""
    time, freqs = settings.time, settings.frequencies
    if (settings.run_mode != RunMode.TIME_SERIES or time is None
            or time.source_waveform is None or freqs is None):
        return
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    if not is_uniform_ascending(f):
        return
    refuse_record_shorter_than_waveform(
        float(f[1] - f[0]), np.asarray(time.source_waveform),
        float(time.sample_rate), f"{model_name}.run")


def refuse_a_record_stated_twice(model_name: str, output_duration,
                                 setting: str, *, grid=None,
                                 duration_route: str = ("output_duration= "
                                                        "alone")) -> None:
    """Stages 1-2 of a TIME_SERIES run whose trace is synthesised from the
    transfer function (the base's stage-1 call check; the stage-2
    ``_check_time_series_request`` of OASP and OASSP, for a pinned
    ``n_time_samples``, OASSP's own or its mean field's): refuse
    ``output_duration=`` (s) beside ``setting``, a setting that fixes the
    band — a multi-element ``Source.frequencies``, OASP's and OASSP's
    ``n_time_samples`` — and
    with it the record the inverse FFT makes, ``1/Δf``:
    ``output_duration=`` only zero-pads the pulse before the band is
    sampled, so the two state one record. The spacing of a uniform
    ``grid`` (Hz) gives that record in the message.
    ``duration_route`` is the call that keeps ``output_duration=``, for
    the remedy (a Source listing several frequencies needs a
    single-frequency one beside it)."""
    f = (None if grid is None
         else np.atleast_1d(np.asarray(grid, dtype=float)))
    record = (1.0 / float(f[1] - f[0])
              if f is not None and is_uniform_ascending(f) else None)
    head = (f"{model_name}.run(run_mode=TIME_SERIES): "
            f"output_duration={float(output_duration):g} s and {setting} ")
    keep_duration = (f"{duration_route} (the band is then derived from "
                     f"the pulse on that record)")
    whose = ("" if record is None
             else f", whose record is 1/Δf = {record:.6g} s")
    raise ConfigurationError(
        f"{head}both set the record. The trace is the inverse FFT of the "
        f"band {setting} fixes{whose}; output_duration= only zero-pads the "
        f"pulse.",
        remediation=(f"Pass one of the two: {setting} alone (the record is "
                     f"its band's 1/Δf), or {keep_duration}."))


def time_settings(kwargs, *, pads_pulse: bool) -> TimeSettings:
    """The TIME_SERIES request of a checked call's keywords ``kwargs``. The
    pulse is stored as the synthesis uses it (real, float64, zero-padded to
    ``output_duration`` when ``pads_pulse``, the engine's
    ``spec.traits.pads_pulse_to_output_duration``) when it is a usable
    pulse, the float64 1-D array :func:`_real_pulse` admits. A pulse the
    engine will refuse is stored as ``None`` and the refusal is the
    engine's (``PropagationModel._check_time_series_request``)."""
    sample_rate = kwargs['sample_rate']
    output_duration = kwargs['output_duration']
    pulse = None
    if kwargs['source_waveform'] is not None:
        clean, problem = _real_pulse(kwargs['source_waveform'])
        if problem is None:
            pulse = np.asarray(clean, dtype=float).ravel()
            if is_positive_finite(sample_rate) and pads_pulse:
                pulse = np.asarray(pad_waveform_to_duration(
                    pulse, float(sample_rate), output_duration),
                    dtype=float)
    return TimeSettings(
        source_waveform=pulse,
        sample_rate=(float(sample_rate) if is_positive_finite(sample_rate)
                     else None),
        output_duration=(None if output_duration is None
                         else float(output_duration)),
        t_start=kwargs['t_start'])


def pad_waveform_to_duration(source_waveform, sample_rate, output_duration):
    """Zero-pad ``source_waveform`` so its duration is at least
    ``output_duration`` seconds. Returns the (possibly padded) array
    unchanged when ``output_duration`` is ``None`` or already met.

    Used by every IFFT-based TIME_SERIES wrapper so the user can
    request a longer output than the source pulse without having to
    pre-pad: ``Field.synthesize_time_series`` sets output duration
    = waveform duration, and the auto-derived broadband grid uses
    ``Δf = 1 / waveform_duration``.
    """
    if (
        output_duration is None
        or source_waveform is None
        or sample_rate is None
        or sample_rate <= 0
    ):
        return source_waveform
    wf = np.asarray(source_waveform, dtype=float).ravel()
    n_needed = int(np.ceil(float(output_duration) * float(sample_rate)))
    if wf.size >= n_needed:
        return source_waveform
    pad = np.zeros(n_needed - wf.size, dtype=wf.dtype)
    return np.concatenate([wf, pad])


#: The record a TIME_SERIES run on an IFFT engine uses when
#: ``output_duration`` is unset, in units of the record that holds the
#: arrivals the inputs bound (:func:`arrivals_record`). Jensen et al.,
#: *Computational Ocean Acoustics*, sect. 8.2.1.3, size the window by the
#: minimum modal group velocity (eq. 8.16), known only after the mode
#: computation, and find it at short range "by trial and error"; the factor
#: is uacpy guidance, measured: one run on three times that record held the
#: response (no fold warning, :func:`~uacpy.models._extract.
#: warn_if_circular_record_rings`) in 58 of 63 cases — Kraken, Scooter, RAM
#: and OASP; 100 m of water over sand (fluid and elastic), clay, silt,
#: gravel, limestone and granite, a 200 m shelf and 1000 m of water over
#: sand; 1-20 km; Ricker pulses at 50, 200 and 1000 Hz. The five it did not
#: hold, where the fold warning names a longer ``output_duration``, are on
#: Scooter, RAM and OASP: 1 km and 5 km in 1000 m of water at 50 Hz, and 1 km
#: on the shelf at 200 Hz.
ARRIVALS_RECORD_FACTOR = 3.0

#: ``TimeSettings.output_duration_origin`` of a record the run estimated
#: from its inputs (``output_duration`` unset).
ESTIMATED_RECORD_ORIGIN = (
    f"estimated from the inputs: {ARRIVALS_RECORD_FACTOR:g} times the record "
    f"that holds the arrivals they bound (models._band.arrivals_record: its "
    f"start is Jensen et al., sect. 8.2.1.3, eq. 8.15; the factor is uacpy "
    f"guidance)")


class ArrivalsRecord(NamedTuple):
    """The TIME_SERIES record that holds the arrivals the inputs bound
    (:func:`arrivals_record`): its length, first and last time (s after
    emission), and what bounds them — the nearest and farthest receiver
    ranges (m), the fastest and slowest compressional speeds (m/s), the
    pulse length (s) and whether the start was pinned by ``t_start=``."""
    duration: float
    start: float
    end: float
    r_min: float
    r_max: float
    c_max: float
    c_min: float
    pulse: float
    start_pinned: bool

    @property
    def estimated_record(self) -> float:
        """The record (s) a TIME_SERIES run uses with ``output_duration``
        unset: :data:`ARRIVALS_RECORD_FACTOR` times :attr:`duration`."""
        return ARRIVALS_RECORD_FACTOR * self.duration


def pulse_length(source_waveform, sample_rate: float) -> float:
    """How long (s) the pulse ``source_waveform`` sampled at
    ``sample_rate`` lasts: up to its last non-zero sample, so the zeros a
    record is padded with do not count."""
    nonzero = np.flatnonzero(np.asarray(source_waveform, dtype=float))
    return (int(nonzero[-1]) + 1 if nonzero.size else 0) / float(sample_rate)


def arrivals_record(ranges, pulse_duration: float, bandwidth: float, *,
                    c_max: float, c_min: float,
                    t_start: Optional[float] = None
                    ) -> Optional[ArrivalsRecord]:
    """The shortest synthesis record that holds every arrival the inputs
    bound at the receiver ranges ``ranges`` (m): from the earliest,
    ``r_min / c_max`` (Jensen et al., *Computational Ocean Acoustics*,
    sect. 8.2.1.3, eq. 8.15: ``t_min ≤ r / c_max``, "the highest wave speed
    in the problem"), to the latest the slowest speed carries,
    ``r_max / c_min`` plus the ``pulse_duration`` the source lasts. Sect. 8.2.1.3:
    the window "must be selected large enough that it contains the entire
    transient response at each receiver"; its eq. 8.16 sizes it by the
    minimum modal group velocity, which only a mode computation gives, so
    this is an estimate from the inputs (late steep-angle multiples and an
    Airy phase slower than ``c_min`` can outlast it; at short range the
    section finds the window "by trial and error").

    The record opens where the synthesis places it,
    :func:`~uacpy.acoustic_signal._synthesis.record_lead` before
    ``r_min / c_max`` (no earlier than emission), the lead being a share of
    the record over a band ``bandwidth`` Hz wide, so the length is the
    least ``T`` whose placed record reaches the latest arrival (bisected:
    its end grows with ``T``). A pinned ``t_start`` opens it there instead.
    ``None`` when no positive record follows (no receiver range, a speed
    that is not positive, a ``t_start`` after the latest arrival)."""
    r = np.abs(np.atleast_1d(np.asarray(ranges, dtype=float)))
    r = r[np.isfinite(r)]
    if r.size == 0 or not (c_max > 0.0 and c_min > 0.0):
        return None
    r_min, r_max = float(r.min()), float(r.max())
    first = r_min / c_max
    last = r_max / c_min + float(pulse_duration)
    if t_start is not None:
        duration = last - float(t_start)
        if not duration > 0.0:
            return None
        return ArrivalsRecord(duration, float(t_start), last, r_min, r_max,
                              c_max, c_min, float(pulse_duration), True)

    def start(T):
        return max(0.0, first - record_lead(T, bandwidth))

    lo, hi = 0.0, last
    while hi - lo > 1e-12 * last:
        mid = 0.5 * (lo + hi)
        if start(mid) + mid >= last:
            hi = mid
        else:
            lo = mid
    return ArrivalsRecord(hi, start(hi), start(hi) + hi, r_min, r_max,
                          c_max, c_min, float(pulse_duration), False)


def arrivals_record_notice(model_name: str, record: ArrivalsRecord,
                           frequencies) -> str:
    """The notice of a TIME_SERIES run whose record was estimated from its
    inputs (``output_duration`` unset): :data:`ARRIVALS_RECORD_FACTOR` times
    the record that holds the arrivals the inputs bound (``record``, what
    bounds it), the record the grid ``frequencies`` (Hz, uniform) gives,
    ``1/Δf`` long and placed as the synthesis places it, and the solves that
    grid costs, with a pointer to the results guide's section on turning a
    band into a received signal for why a later
    arrival can outlast it: the bound comes from the input speeds, while
    Jensen et al.'s eq. 8.16 sizes the
    record by the slowest modal group velocity, known only after the mode
    computation, and late bottom- and surface-bounce paths and the modal
    Airy-phase tail (sect. 2.4.5.2) arrive after the bound."""
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    df = float(f[1] - f[0]) if f.size > 1 else 0.0
    duration = 1.0 / df if df > 0.0 else record.estimated_record
    if record.start_pinned:
        start = record.start
        opening = f"t_start = {start:.4g} s (pinned)"
        bound_from = "t_start"
    else:
        start = max(0.0, record.r_min / record.c_max
                    - record_lead(duration, float(np.ptp(f))))
        opening = f"{start:.4g} s"
        bound_from = (f"just before {record.r_min:.0f} m at the fastest "
                      f"speed, {record.c_max:g} m/s (eq. 8.15),")
    return (
        f"{model_name}.run(run_mode=TIME_SERIES): no `output_duration=` "
        f"passed, so the record is estimated from the inputs: "
        f"{duration:.4g} s, from {opening} to {start + duration:.4g} s, "
        f"Δf = {df:.4g} Hz — {f.size} model frequencies auto-derived over "
        f"{f.min():.2f}-{f.max():.2f} Hz, the band of the source waveform, "
        f"one solve each. Pass `output_duration=` to set the record, or "
        f"a Source listing the frequencies to set the grid yourself and "
        f"silence this. The "
        f"estimate is {ARRIVALS_RECORD_FACTOR:g} times the record that holds "
        f"the arrivals they bound, from {bound_from} to "
        f"{record.r_max:.0f} m at the slowest speed ({record.c_min:g} m/s) "
        f"plus the {record.pulse:.4g} s pulse, {record.end:.4g} s (Jensen et "
        f"al., Computational Ocean Acoustics, sect. 8.2.1.3: the window must "
        f"contain \"the entire transient response at each receiver\"); the "
        f"factor {ARRIVALS_RECORD_FACTOR:g} is uacpy guidance (one run on it "
        f"held the response in 58 of 63 measured cases; why later arrivals "
        f"can outlast it: results guide, section 'Turn a band into a "
        f"received signal'), and the fold warning measured "
        f"on the trace says when the record is short and which "
        f"`output_duration=` to pass.")


def default_band_shape() -> Tuple[float, int]:
    """``(h, n)`` of the default band a lone centre frequency ``fc`` expands
    to: ``n`` =
    :data:`~uacpy.models._defaults.DEFAULT_BROADBAND_N_FREQUENCIES` bins
    spanning ``fc·(1 ± h)``, ``h`` half of the full fractional width
    :data:`~uacpy.models._defaults.DEFAULT_BROADBAND_BANDWIDTH_FACTOR`.
    The one statement of that band: :func:`broadband_band` lists its bins,
    from which RAM derives its sweep as from any band
    (:func:`~uacpy.models.ram._band.resolve_broadband_grid`)."""
    return (0.5 * DEFAULT_BROADBAND_BANDWIDTH_FACTOR,
            DEFAULT_BROADBAND_N_FREQUENCIES)


def broadband_band(source) -> BandResolution:
    """The BROADBAND grid of ``source``: a multi-element
    ``source.frequencies`` *is* the band; a single centre frequency ``fc``
    expands to the default band (:func:`default_band_shape`), built as
    given (a sub-1 Hz centre included). Any other band is a Source
    listing it."""
    src_f = np.atleast_1d(np.asarray(source.frequencies, dtype=float))
    if src_f.size > 1:
        return BandResolution(src_f)
    half_bw, n_bins = default_band_shape()
    return BandResolution(np.linspace(float(src_f[0]) * (1.0 - half_bw),
                                      float(src_f[0]) * (1.0 + half_bw),
                                      n_bins))


def time_series_band(source_waveform, sample_rate, *,
                     model_name: str,
                     record_chosen: bool = False,
                     record_estimated: bool = False,
                     record_knob: Optional[str] = None,
                     solves_each_bin: bool = True) -> BandResolution:
    """The TIME_SERIES grid a pulse implies (:func:`_time_series_grid`):
    Δf = ``sample_rate / n_samples`` (= 1 / waveform duration), band edges
    from the spectral support above :data:`_TIME_SERIES_THRESHOLD_DB` below
    the peak, limited to one -20 dB band-width beyond the -20 dB band; the
    notice names the band, the spacing and the record it makes (and, when
    the limit cut the support, the energy left out and the solves the full
    support would cost). ``record_chosen`` (the caller passed
    ``output_duration=``) drops the record-length part of the notice, since
    the record is then the caller's choice; whether it holds the channel is
    measured on the synthesised trace, as on every IFFT record
    (:func:`~uacpy.models._extract.warn_if_circular_record_rings`).
    ``record_estimated`` (that record was estimated from the inputs,
    :data:`ESTIMATED_RECORD_ORIGIN`) names it as the estimate and leaves the
    notice's head to the estimate's own notice it is appended to.
    ``record_knob`` (the engine knob that fixes the record the run returns,
    :meth:`~uacpy.models.base.PropagationModel._record_knob`: OASP's and
    OASSP's ``n_time_samples``) is named in
    place of the record this Δf would make, which is not the run's, and
    no ``output_duration=`` remedy is named, which does not change such a
    record. ``None`` frequencies, and no notice, for a pulse of fewer than
    two samples or a non-positive rate. Raises
    :class:`ConfigurationError` for a pulse with no usable band, and for one
    whose band measurement would not fit in the host's free memory (weighed
    from its length before it allocates, :func:`memory_budget`). A grid of
    more than :data:`_MANY_TIMESERIES_FREQS` frequencies on an engine that
    solves each one (``solves_each_bin``; False for Bellhop, whose
    delay-and-sum traces the rays once and only labels its trace with the
    grid) is returned, and its notice names the solves and the cheaper
    route: a recording passed as the pulse, or an ``output_duration=`` the
    pulse is padded to that is far longer than the channel needs."""
    if source_waveform is None or sample_rate is None:
        return BandResolution(None)
    wf = np.asarray(source_waveform, dtype=float).ravel()
    if wf.size < 2 or sample_rate <= 0:
        return BandResolution(None)
    who = f"{model_name}.run(run_mode=TIME_SERIES)"
    n_fine = _fine_fft_length(wf)
    memory_notice = memory_budget(
        _BAND_DERIVATION_BYTES_PER_POINT * n_fine, model_name=who,
        what='TIME_SERIES band measurement',
        detail=(f"measuring the band of the {wf.size}-sample source "
                f"waveform takes a {n_fine}-point FFT, about "
                f"{_BAND_DERIVATION_BYTES_PER_POINT * n_fine / 1024 ** 3:.2g} "
                f"GiB."),
        remediation=("Compute the channel once and convolve: a TIME_SERIES "
                     "run with a short pulse spanning the band (or a "
                     "BROADBAND H(f) on a Source listing the band), then "
                     "convolve the recording with its impulse response; or "
                     "pass a Source listing the frequencies to set the "
                     "grid."))
    threshold_dB = _TIME_SERIES_THRESHOLD_DB
    grid = _time_series_grid(wf, sample_rate, threshold_dB)
    if isinstance(grid, str):
        raise ConfigurationError(f"{who}: {grid}.")
    cost = ""
    if solves_each_bin and grid.frequencies.size > _MANY_TIMESERIES_FREQS:
        duration = wf.size / float(sample_rate)
        derived = (f"derives {grid.frequencies.size} model frequencies "
                   f"({grid.freq_min:.4g}-{grid.freq_max:.4g} Hz at Δf = "
                   f"{grid.df_grid:.4g} Hz), one solve each, over the "
                   f"{_MANY_TIMESERIES_FREQS} a pulse's grid is sized for")
        # The grid scales with the record's length (Δf = 1/record), so the
        # waveform before its zero-padding would derive this share of it:
        # a shorter output_duration= helps only while that share fits.
        nonzero = np.flatnonzero(wf)
        signal = int(nonzero[-1]) + 1 if nonzero.size else wf.size
        alone = grid.frequencies.size * signal / wf.size
        if record_chosen and alone <= _MANY_TIMESERIES_FREQS:
            padded_to = ("the record estimated from the inputs"
                         if record_estimated else "output_duration=")
            cost = (f" The {duration:.4g} s record (the source waveform "
                    f"zero-padded to {padded_to}) {derived}. A shorter "
                    f"output_duration= (the record needs to outlast the "
                    f"channel's spread of arrivals, not more), or a "
                    f"Source listing the frequencies, sets a smaller "
                    f"grid.")
        else:
            padded = (f" ({signal / float(sample_rate):.4g} s of signal, "
                      f"which alone derives about {alone:.0f}, so no "
                      f"output_duration= brings it under)"
                      if record_chosen else "")
            cost = (f" The {duration:.4g} s source waveform{padded} "
                    f"{derived}. Computing the channel once and convolving "
                    f"costs fewer solves: a TIME_SERIES run with a short "
                    f"pulse spanning the band (or a BROADBAND H(f) on a "
                    f"Source listing the band), then the recording convolved "
                    f"with its impulse response.")
    note = ""
    if grid.frequencies.size != grid.n_band:
        note = (f" (waveform Δf = {grid.df_waveform:.4g} Hz subdivided "
                f"so the {grid.n_band}-bin band resolves an arrival)")
    limit = ""
    if grid.limited:
        n_full = max(int(round((grid.support_max - grid.support_min)
                               / grid.df_waveform)) + 1,
                     _MIN_TIMESERIES_FREQS)
        limit = (
            f" The pulse's -40 dB support spans "
            f"{grid.support_min:.4g}-{grid.support_max:.4g} Hz: its "
            f"spectrum falls slowly (a hard edge in the pulse), so the "
            f"band stops one -20 dB band-width beyond the -20 dB band, "
            f"leaving {100.0 * grid.energy_outside:.2g} % of the pulse's "
            f"energy outside it. A Source listing frequencies over the "
            f"full support includes it, at {n_full} solves instead of "
            f"{grid.frequencies.size}.")
    # Name the record as well as the spacing. They are one number written
    # two ways — a synthesised trace is 1/Δf long — but the spacing alone
    # leaves the consequence to be derived: this Δf comes from the SOURCE
    # pulse, and a channel whose multipath outlasts it folds the tail onto
    # the early trace, where it reads as extra early arrivals rather than as
    # a mistake.
    record = (1.0 / grid.df_grid if grid.df_grid > 0 else float('inf'))
    if record_knob is not None:
        # The knob's record is the trace's; this Δf's is not.
        record_text = (
            f"The record the run returns is the one {record_knob} fixes, "
            f"not this Δf's (the trace's time axis holds it); pass a "
            f"Source listing the frequencies to set the grid yourself and "
            f"silence this.")
    else:
        record_text = (
            f"That Δf makes the record {record:.4g} s long, set by the "
            f"pulse, not by the channel; the run warns if the response "
            f"outlasts it. Pass `output_duration=` to buy a longer record, "
            f"or a Source listing the frequencies to set the grid yourself "
            f"and silence this.")
    notice = (
        f"{model_name}.run(run_mode=TIME_SERIES): a one-frequency "
        f"Source; auto-derived "
        f"{grid.frequencies.size} freqs from "
        f"the source waveform ({grid.freq_min:.2f}-{grid.freq_max:.2f} Hz, "
        f"Δf={grid.df_grid:.4g} Hz, threshold {threshold_dB:.0f} dB)"
        f"{note}. {record_text}{limit}{cost}")
    if record_chosen:
        head = ("" if record_estimated
                else f"{model_name}.run(run_mode=TIME_SERIES):")
        notice = (f"{head}{limit}{cost}".strip()
                  if limit or cost else None)
    if memory_notice is not None:
        notice = (memory_notice.message if notice is None
                  else f"{notice} {memory_notice.message}")
    return BandResolution(grid.frequencies, notice)


def resolve_band(mode, source, time, *, model_name: str,
                 solves_each_bin: bool = True,
                 record_knob: Optional[str] = None) -> BandResolution:
    """The frequency grid (Hz) a call asks for, by the base rules, once,
    with its notice: for ``BROADBAND``,
    :func:`broadband_band` of the source; for ``TIME_SERIES``, a multi-element
    ``source.frequencies`` (it names the band), else
    :func:`time_series_band` of the pulse of
    the time settings ``time`` (``None`` without a usable pulse; its notice
    names the solves of a large grid when the engine ``solves_each_bin``,
    and states no record of its own when an engine knob pins the record,
    ``record_knob``, the knob it names); in every other mode,
    ``source.frequencies``."""
    if mode == RunMode.BROADBAND:
        return broadband_band(source)
    if mode == RunMode.TIME_SERIES:
        src_f = np.atleast_1d(np.asarray(source.frequencies, dtype=float))
        if src_f.size > 1:
            return BandResolution(src_f)
        if (time is None or time.source_waveform is None
                or time.sample_rate is None):
            return BandResolution(None)
        return time_series_band(time.source_waveform, time.sample_rate,
                                model_name=model_name,
                                record_chosen=time.output_duration
                                is not None,
                                record_estimated=(
                                    time.output_duration_origin
                                    == ESTIMATED_RECORD_ORIGIN),
                                record_knob=record_knob,
                                solves_each_bin=solves_each_bin)
    return BandResolution(
        np.atleast_1d(np.asarray(source.frequencies, dtype=float)))
