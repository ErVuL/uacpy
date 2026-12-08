"""OASP: the OASES broadband (pulse) transfer-function program."""

import warnings
import dataclasses
from dataclasses import dataclass
from types import MappingProxyType
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple, Union

import numpy as np

from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.models._extract import (
    _restore_requested_axis, attach_output_paths, finish_broadband,
    mask_source_axis, result_kwargs,
)
from uacpy.models._band import (
    BAND_EDGE_KNOBS, BAND_MODES, FREQUENCY_ARRAY_FIELDS, BandResolution,
    refuse_a_record_stated_twice)
from uacpy.models._spec import ModelSpec
from uacpy.core._validate import whole_count
from uacpy.models._knobs import band_edges
from uacpy.models._window import (
    c_low_floor_notice, check_pinned_window, scholte_wave_notice,
)
from uacpy.core.run_settings import EngineSettings, OutputSpec, RunMode
from uacpy.core.results import Field, PhaseReference
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, NumericsWarning,
)
from uacpy.io.oases_writer import (
    OASP_FREQ_MAX_PER_CENTER, oasp_centre_frequency, write_oasp_input,
    oases_frequency_sweep,
    refuse_unusable_integration_window,
    oases_layer_records, check_oasp_deck_inputs,
    check_n_time_samples, check_n_wavenumbers,
)
from uacpy.io.oalib_writer import water_ac_anchor_frequency
from uacpy.io._parsers import oasp_trf_pressure, parse_oasp_trf
from uacpy.models.base import DEFAULT_RUN_TIMEOUT, _host_options
from uacpy.models.oases._programs import (
    _OASES_TRAITS, _SCTOUT_BARE_FORT46, _geometry_options,
    _oases_binary, _reject_plane_geometry_letter_on_a_point_source,
    _reject_wavenumber_overrun, _warn_if_water_ac_extrapolates,
    _offset_ignored_notice, _pinned_count_note,
    _reject_unreadable_trf_options, resolve_integration_window,
    resolve_phase_speed_window,
)
from uacpy.models.oases._sampling import (
    _oasp_fft_grid, _oasp_marched_frequencies, _oasp_wavenumber_top,
)
from uacpy.models.oases._base import OASES
from uacpy.models._notices import message_notice
from uacpy.core.engine_defaults import (
    OASES_PRESSURE_LETTER, OASP_FREQ_MIN, OASP_INTEGRATION_OFFSET,
    OASP_N_TIME_SAMPLES,
)
from uacpy.models._launch import require_output


#: OASP's option line when no raw ``options`` is given: the bulk pressure
#: (:data:`~uacpy.core.engine_defaults.OASES_PRESSURE_LETTER`) and ``'J'``,
#: the manual's OASP TL deck ``N J`` (oasp.tex:764) with the bulk pressure in
#: place of the normal stress; ``'J'`` keeps a real frequency axis under
#: automatic sampling (oasp.tex:45-46).
_OASP_DEFAULT_OPTIONS = f"{OASES_PRESSURE_LETTER} J"


def _warn_if_trf_grid_replaced_request(requested, produced, *,
                                       time_series: bool = False) -> None:
    """Warn when OASP's ``.trf`` grid is not the frequency the caller asked.

    OASP is a *pulse* model: its frequency axis is the FFT ladder implied by
    the time window and sample rate, not the bins the caller listed. The
    ``(freq_min, freq_max, N)`` triple in the deck bounds the computation, but the
    ``.trf`` comes back on the ladder — measured, a Source band of
    ``[150, 200, 250]`` Hz returns 820 bins spanning 149.902-249.878 Hz. ``Kraken`` on the
    identical call returns exactly the three requested, so a caller who has
    used one has no reason to expect the other.

    Not an error: the ladder is what OASP computes and it is usable. But the
    caller asked for specific bins and silently got a different axis, so the
    substitution has to be visible. Every OASP run mode calls this:
    BROADBAND with the whole ladder, the axis on its Field
    (``Field.at(frequency=…)`` picks the nearest ladder bin); TIME_SERIES
    (``time_series``) with the whole ladder its trace is synthesised from,
    a Field on a time axis — and so does the BROADBAND mean field of an
    OASSP TIME_SERIES run, whose ladder OASSP's trace is synthesised from
    (``OASP._trace_synthesised_by_owner``); COHERENT_TL with the single
    nearest bin its Field is stamped with — hence the three phrasings
    below.
    """
    if requested is None:
        return
    req = np.atleast_1d(np.asarray(requested, dtype=float))
    got = np.atleast_1d(np.asarray(produced, dtype=float))
    if req.size == got.size and np.allclose(req, got, rtol=1e-6, atol=1e-9):
        return
    if req.size == 1 and got.size == 1:
        warnings.warn(
            f"OASP: the run asked for {req[0]:g} Hz, but OASP's internal FFT "
            f"ladder has no bin there; the Field carries the nearest bin, "
            f"{got[0]:.5f} Hz. OASP is a pulse model — its frequency axis "
            f"follows the time window — and the phase error of the "
            f"substituted bin grows with range. Use Kraken/Scooter for "
            f"exactly the frequency named, or pick n_time_samples/freq_max "
            f"so a ladder bin lands on it.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
        )
        return
    if time_series:
        consequence = (
            "and the trace is synthesised from that ladder, so its record "
            "is the ladder's 1/Δf. OASP is a pulse model — its frequency "
            "axis follows the time window, not the run's band.")
    else:
        consequence = (
            "which is the axis on the Field. OASP is a pulse model — its "
            "frequency axis follows the time window, not the requested "
            "list. Use Field.at(frequency=…) to take the nearest bin, or "
            "Kraken/Scooter if you need exactly the frequencies you name.")
    warnings.warn(
        f"OASP: the run's band (the Source's frequencies or the grid the "
        f"TIME_SERIES pulse implies) asks for {req.size} bin(s) "
        f"spanning {req.min():g}-{req.max():g} Hz; the .trf returns OASP's "
        f"own FFT "
        f"ladder of {got.size} bin(s) spanning {got.min():g}-{got.max():g} Hz, "
        f"{consequence}",
        FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
    )


#: File root of every deck and output one OASP run writes. OASSP's mean-field
#: producer leaves its ``.045``/``.046`` under this stem.
_OASP_BASE_NAME = 'oasp_run'


#: Relative precision of the range axis a ``.trf`` gives back: TRFHEAD
#: stores ``R0`` and ``RSPACE`` (km) as REAL*4 (``oasiun23.f:836``,
#: ``:878-880``), so
#: ``R0 + i*RSPACE`` carries both roundings, each at most 2**-24 of a range
#: no larger than the axis's largest.
_TRF_RANGE_RTOL = 2.0 ** -23


def _read_trf_on_requested_ranges(output_file: Path, receiver) -> dict:
    """The ``.trf`` of an OASP or OASSP run as
    :func:`~uacpy.io._parsers.parse_oasp_trf` reads it, on the receiver's
    depths and — when the file's REAL*4 axis agrees with them to
    :data:`_TRF_RANGE_RTOL` — on the receiver's ranges (read as they are, a
    200 m range comes back 200.000003 m)."""
    trf = parse_oasp_trf(output_file, receiver_depths=receiver.depths)
    trf['ranges'] = _restore_requested_axis(
        trf['ranges'], np.atleast_1d(np.asarray(receiver.ranges, dtype=float)),
        _TRF_RANGE_RTOL)
    return trf


class _OaspSweep(NamedTuple):
    """Block III/VIII of one OASP deck as :func:`_oasp_sweep`
    resolves it (see :class:`OASPSettings` for the fields)."""
    requested: Optional[np.ndarray]
    n_time_samples: int
    n_time_samples_origin: str
    freq_min: float
    freq_max: float
    freq_max_origin: str
    fc: float
    fc_origin: str
    ladder: np.ndarray
    notices: Tuple[str, ...]


@dataclass(frozen=True, eq=False)
class OASPSettings(EngineSettings):
    """The settings one :class:`OASP` run resolved, before launching:
    ``OASP().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the field it produced.

    Attributes
    ----------
    options : str
        The option line the deck carries (Block II), ``'P'`` included for a
        line Source.
    requested_frequencies : ndarray or None
        The frequencies (Hz) the call asked for: the
        grid a TIME_SERIES pulse implies, a multi-element
        ``source.frequencies``, or the source frequency of a COHERENT_TL
        run; ``None`` for the default sweep of a one-carrier BROADBAND run.
    n_time_samples : int
        Block VIII's ``NX``.
    n_time_samples_origin : str
        Where ``NX`` came from.
    freq_min, freq_max : float
        Block VIII's ``FR1 FR2`` (Hz).
    freq_max_origin : str
        Where ``FR2`` came from.
    time_step : float
        Block VIII's ``DT`` (s), the Nyquist step of ``FR2``.
    fc : float
        Block III's ``FREQS`` (Hz), the pulse carrier.
    fc_origin : str
        Where ``FREQS`` came from.
    marched_frequencies : ndarray
        The bins (Hz) the ``.trf`` carries (:func:`_oasp_marched_frequencies`).
    c_low, c_high : float
        Block VII's phase-speed window ``CMIN CMAX`` (m/s).
    c_low_origin, c_high_origin : str
        Where ``c_low`` and ``c_high`` came from: the constructor, or
        :func:`~uacpy.io.oases_writer.oases_wavenumber_bounds` — the
        sentence :func:`~uacpy.core.engine_defaults.default_c_low` states for
        ``c_low``, OASES' "no upper limit" 1e8 for ``c_high``.
    n_wavenumbers : int or None
        Block VII's ``NW``; ``None`` is OASES' automatic sampling.
    integration_window : tuple of (int, int) or None
        Block VII's ``IC1 IC2``: the given window, the whole ``(1, NW)``
        under a pinned ``n_wavenumbers``, ``None`` under automatic sampling
        (where OASES sets them).
    integration_offset : float
        The contour offset (dB/wavelength) on the frequency line.
    integrand_plot_step : int or None
        Block VII's ``INTF``; ``None`` writes the writer's 0, the manual's
        worked deck (oasp.tex:582).
    dip_angle_deg : float or None
        The dip-slip source's dip (degrees), read only under ``'4'``.
    notices : tuple of Notice
        What the run says about the sweep it resolved (a constructor edge
        overridden, a pinned ``NX`` coarser than the requested spacing).
    """

    options: str
    requested_frequencies: Optional[np.ndarray]
    n_time_samples: int
    n_time_samples_origin: str
    freq_min: float
    freq_max: float
    freq_max_origin: str
    time_step: float
    fc: float
    fc_origin: str
    marched_frequencies: np.ndarray
    c_low: float
    c_low_origin: str
    c_high: float
    c_high_origin: str
    n_wavenumbers: Optional[int]
    integration_window: Optional[Tuple[int, int]]
    integration_offset: float
    integrand_plot_step: Optional[int]
    dip_angle_deg: Optional[float]

    _ARRAY_FIELDS = FREQUENCY_ARRAY_FIELDS

    def __post_init__(self):
        # A list (the to_dict form) is stored as the tuple a frozen record
        # holds.
        if self.integration_window is not None:
            object.__setattr__(self, 'integration_window',
                               tuple(int(v) for v in self.integration_window))
        super().__post_init__()


def _check_band_edges(model_name: str, freq_min, freq_max) -> None:
    """Refuse a pinned edge of the band an OASP deck sweeps, OASP's own or
    the one OASSP hands its mean field
    (:func:`~uacpy.models._knobs.band_edges`): a ``freq_min`` that is
    negative or not below ``freq_max``, a non-positive ``freq_max``, a
    value that is not finite.

    An inverted pair reaches the deck unvalidated (the writer formats
    whatever it is given) and OASP then computes LX > MX, so the
    frequency loop never executes and the .trf comes back empty rather
    than wrong. The band check of a run compares freq_max against the
    band top only, never against freq_min, so this is the one place the
    ordering is tested."""
    band_edges(
        model_name, freq_min, freq_max, unset_freq_min=OASP_FREQ_MIN,
        why=("Block VIII writes the two as FR1 FR2 (unoasp22.f:176) and "
             "the kernel indexes them as LX = FR1/DLFREQ + 1 .. "
             "MX = FR2/DLFREQ + 2 (unoasp22.f:238-239), so an inverted "
             "pair gives LX > MX and the frequency loop runs zero times"))


def _check_oasp_knobs(freq_min, freq_max, n_time_samples) -> None:
    """Refuse an OASP band edge no deck can carry
    (:func:`_check_band_edges`), and an ``n_time_samples`` that is not a
    power of two of at least 2
    (:func:`~uacpy.io.oases_writer.check_n_time_samples`): it is the FFT
    length NX, which a fraction would reach truncated."""
    _check_band_edges('OASP', freq_min, freq_max)
    check_n_time_samples('OASP', n_time_samples)


def _nearest_bin(ladder, frequency: float) -> int:
    """Index of the ladder bin nearest ``frequency`` (the first of a
    tie)."""
    if len(ladder) <= 1:
        return 0
    return int(np.argmin(np.abs(np.asarray(ladder) - frequency)))


def _oasp_sweep(mode, source, requested, *, knob_fc,
                knob_freq_min, knob_freq_max,
                knob_n_time_samples) -> _OaspSweep:
    """Block III/VIII of the deck — the carrier, ``NX``, ``FR1``, ``FR2``
    — and the ladder of bins they give, resolved once for a call.

    A requested band (:meth:`OASP._requested_frequencies`) sets the
    sweep:
    ``FR1``/``FR2`` its edges and ``NX`` the smallest power of two whose
    bins ``DLFREQ = 2·FR2/NX`` are as fine as the requested spacing (a
    pinned ``n_time_samples`` as given, with a notice when its bins are
    coarser), with the Nyquist lifted by
    ``NX/(NX - 2)`` so the top bin lands on the band's upper edge. With
    no request (the default sweep of a one-carrier BROADBAND run) the
    sweep is ``freq_min .. freq_max`` (``2.5·fc`` when unpinned) on
    ``n_time_samples`` (4096 when unpinned). Pure: what the run says
    about it is returned in ``notices``. The ``knob_*`` arguments are
    the model's constructor values (``None`` when unpinned).
    """
    notices = []
    if requested is not None:
        # The (freq_min, freq_max, N) triple is OASP's internal language; a
        # non-equispaced request is refused.
        fmin_user, freq_max, n_user = oases_frequency_sweep(
            requested, 'OASP')
        # Deck fc: the centre of the requested band — the same centre
        # convention the sibling broadband models use (RAM's (fc, Q, T)
        # sweep is parameterised around the band midpoint). A pinned
        # ``fc`` wins.
        if knob_fc is not None:
            fc_run = knob_fc
            fc_origin = 'OASP(fc=…)'
            notices.append(message_notice(
                f"OASP(fc={knob_fc:g}) changes nothing computed: OASP only "
                f"writes FRC to the transfer-function file (oasp.tex:278-280), "
                f"and this run sweeps {fmin_user:g}-{freq_max:g} Hz, the band "
                f"it was asked for.", FallbackWarning))
        else:
            fc_run = oasp_centre_frequency(requested)
            fc_origin = 'centre of the requested band'
        # A pinned edge the requested band does not share: the deck
        # carries one sweep (FR1 FR2, unoasp22.f:176), the requested one.
        # The band is one the run derives (a TIME_SERIES pulse,
        # COHERENT_TL's source frequency), so the pinned edge is not used;
        # beside a band the Source names, stage 2 has refused the knob
        # (:func:`~uacpy.models._band.refuse_band_knobs_beside_a_source_band`).
        unused = [f"{name}={value:g}" for name, value, edge in
                  (('freq_min', knob_freq_min, fmin_user),
                   ('freq_max', knob_freq_max, freq_max))
                  if value is not None and abs(value - edge) > 1e-9]
        if unused:
            notices.append(message_notice(
                f"OASP({', '.join(unused)}) is not used: this "
                f"{getattr(mode, 'name', mode)} run sweeps "
                f"{fmin_user:g}-{freq_max:g} Hz, the band the run derives "
                f"(the source waveform's, or the bin at the source "
                f"frequency).",
                FallbackWarning))
        freq_min = fmin_user
        freq_max_origin = 'top of the requested band'
        n_time_samples = knob_n_time_samples
        n_time_origin = ('OASP(n_time_samples=…)'
                         if n_time_samples is not None else
                         f'default {OASP_N_TIME_SAMPLES}')
        if n_user > 1:
            # df implied by the equispaced (freq_min, freq_max, N) grid that
            # OASES will actually run.
            df_user = (freq_max - fmin_user) / (n_user - 1)
        else:
            df_user = float(requested[0])
        if df_user > 0:
            # OASP's bin spacing is DLFREQ = 1/(DT*NX) (unoasp22.f:237)
            # and the deck sets DT at Nyquist, 1/(2*freq_max), so
            # NX = 2*freq_max/DLFREQ samples are needed to land bins as
            # fine as the requested df. OASP requires NT = 2^M
            # (oasp.tex:129), so an unpinned NX is that count rounded up to
            # a power of two, two samples more than it so the Nyquist lift
            # below keeps DLFREQ = 2*freq_max/(NX - 2) no coarser than df.
            # A pinned NX is written as given.
            target = int(np.ceil(2.0 * freq_max / df_user)) + 2
            spacing_nx = 1 << (target - 1).bit_length()
            if knob_n_time_samples is None:
                n_time_samples = spacing_nx
                n_time_origin = (
                    f"the power of two reaching the requested spacing "
                    f"{df_user:g} Hz")
            # OASP's top bin is DLFREQ*(NX/2 - 1): MX = FR2/DLFREQ + 2 is
            # clamped to NX/2 (unoasp22.f:237-246), so with the Nyquist at
            # the band's top the last bin falls one DLFREQ short of it
            # (measured: a 90-110 Hz band tops out at 109.95 Hz, a
            # 100-300 Hz Source band at 298.8 Hz). Lifting the Nyquist by
            # NX/(NX - 2) puts that bin on the band's upper edge; for a
            # band, the 1e-6 keeps the .trf's REAL*4 axis (measured
            # 299.9999916 for a 300 Hz edge at 1e-9) from landing it just
            # below. One requested frequency is the ladder's one bin,
            # DLFREQ itself (MX is clamped to NX/2 = 2), so it takes no
            # guard: the bin then lands on the request to REAL*4 (<= 1.2e-7
            # relative from 20 Hz to 2 kHz), where the guard would put it
            # 1e-6 above — 5 deg of phase at 2 kHz and 10 km, and past the
            # substituted-bin notice's rtol=1e-6 at 214 of 397 frequencies.
            guard = 1.0 + 1e-6 if n_user > 1 else 1.0
            if n_time_samples > 2:
                freq_max = (freq_max * n_time_samples
                            / (n_time_samples - 2) * guard)
                freq_max_origin = ('top of the requested band, the '
                                   'Nyquist lifted by NX/(NX - 2)')
            dlfreq = 2.0 * freq_max / n_time_samples
            if (knob_n_time_samples is not None
                    and dlfreq > df_user * (1.0 + 1e-6)):
                notices.append(message_notice(
                    f"OASP(n_time_samples={n_time_samples}) gives bins "
                    f"DLFREQ = 1/(DT*NX) = {dlfreq:.6g} Hz apart "
                    f"(unoasp22.f:237), coarser than the requested spacing "
                    f"{df_user:.6g} Hz; the result carries that ladder. "
                    f"n_time_samples={spacing_nx} or more reaches the "
                    f"requested spacing.",
                    NumericsWarning))
        elif n_time_samples is None:
            n_time_samples = OASP_N_TIME_SAMPLES
    else:
        # Centre convention shared with the sibling broadband models
        # (RAM's (fc, Q, T) sweep centres on the band midpoint).
        src_freqs = np.atleast_1d(
            np.asarray(source.frequencies, dtype=float))
        if knob_fc is not None:
            fc_run = knob_fc
            fc_origin = 'OASP(fc=…)'
        else:
            fc_run = oasp_centre_frequency(src_freqs)
            fc_origin = 'source.frequencies'
        f_top = max(fc_run, float(src_freqs.max()))
        freq_max = knob_freq_max
        derived_freq_max = freq_max is None
        if derived_freq_max:
            # Band headroom above the carrier (the writer's own rule).
            freq_max = OASP_FREQ_MAX_PER_CENTER * fc_run
            freq_max_origin = (f'{OASP_FREQ_MAX_PER_CENTER:g} x centre '
                               f'frequency')
        else:
            freq_max_origin = 'OASP(freq_max=…)'
        # The derived edge needs the same test as a pinned one. It is
        # 2.5x the band centre, so it clears the band by construction —
        # unless a pinned ``fc`` sits below it, and then a
        # 1000 Hz source with fc=10 writes FR2=25 Hz and
        # comes back labelled with a 25 Hz bin.
        if f_top > freq_max:
            origin = (f"the derived sweep edge freq_max="
                      f"{OASP_FREQ_MAX_PER_CENTER:g}×fc="
                      f"{freq_max:.1f} Hz" if derived_freq_max
                      else f"the pinned sweep edge "
                           f"freq_max={freq_max:.1f} Hz")
            fix = ("Raise fc to the band's own centre (or "
                   "leave it None), pin freq_max above the band, or pass "
                   "a Source listing the band."
                   if derived_freq_max else
                   f"Raise freq_max (or leave it None to derive "
                   f"{OASP_FREQ_MAX_PER_CENTER:g}×fc), or pass a Source "
                   f"listing the band.")
            raise ConfigurationError(
                f"OASP: the requested band reaches {f_top:.1f} Hz "
                f"(centre {fc_run:.1f} Hz), above {origin} — the sweep "
                f"would never compute the top of the band. {fix}"
            )
        freq_min = (OASP_FREQ_MIN if knob_freq_min is None
                    else knob_freq_min)
        if knob_n_time_samples is not None:
            n_time_samples = knob_n_time_samples
            n_time_origin = 'OASP(n_time_samples=…)'
        else:
            n_time_samples = OASP_N_TIME_SAMPLES
            n_time_origin = f'default {OASP_N_TIME_SAMPLES}'
    # DT at Nyquist against FR2 (see write_oasp_input).
    ladder = _oasp_marched_frequencies(n_time_samples, freq_min, freq_max,
                                    1.0 / (2.0 * freq_max))
    return _OaspSweep(
        requested=requested, n_time_samples=int(n_time_samples),
        n_time_samples_origin=n_time_origin, freq_min=float(freq_min),
        freq_max=float(freq_max), freq_max_origin=freq_max_origin,
        fc=float(fc_run),
        fc_origin=fc_origin, ladder=ladder,
        notices=tuple(notices))


def _oasp_settings(mode, requested, *, options, c_low_pinned,
                   c_high_pinned, n_wavenumbers, integration_offset,
                   integration_window,
                   integrand_plot_step, dip_angle_deg,
                   knob_fc, knob_freq_min,
                   knob_freq_max, knob_n_time_samples, env,
                   source, receiver,
                   offset_notice=True, scholte_notice=True,
                   floor_notice=True) -> OASPSettings:
    """Every value the OASP deck is written from, resolved once on the
    projected ``env`` for a call in ``mode`` asking for ``requested``:
    the option line (with ``'P'`` for a line Source), the sweep
    (:func:`_oasp_sweep`), Block VII's phase-speed window and
    wavenumber count. A window whose edge
    (:func:`_oasp_scholte_notice`) leaves out a Scholte wave the geometry
    can see is noticed, unless the run is the mean field OASSP builds
    (``scholte_notice`` False), whose own fitted-``c_low`` rule speaks; a
    ``c_low`` above the propagation floor of the source and receivers is
    noticed (:func:`_oasp_floor_notice`), unless the run is that mean field
    (``floor_notice`` False), whose ``c_low`` is OASSP's and is noticed
    there.
    What the writer refuses on the option line, the range axis and the
    receiver depths is refused here
    (:func:`~uacpy.io.oases_writer.check_oasp_deck_inputs`), so
    ``run_settings()`` and ``validate_inputs()`` refuse it too."""
    sweep = _oasp_sweep(mode, source, requested,
                        knob_fc=knob_fc,
                        knob_freq_min=knob_freq_min,
                        knob_freq_max=knob_freq_max,
                        knob_n_time_samples=knob_n_time_samples)
    options = _geometry_options(
        options if options is not None else _OASP_DEFAULT_OPTIONS, source)
    check_oasp_deck_inputs('write_oasp_input', options, receiver,
                           dip_angle_deg=dip_angle_deg)
    c_low, c_low_origin, c_high, c_high_origin = resolve_phase_speed_window(
        'OASP', env, c_low_pinned=c_low_pinned, c_high_pinned=c_high_pinned)
    notices = list(sweep.notices)
    # OASP reads the offset token under 'J' or 'd' (unoasp22.f:126-133) and
    # otherwise sets OFFDB = OFFDBIN = 0 at :365. The producer OASSP builds
    # takes OASSP's offset, whose own notice says it (offset_notice False).
    if offset_notice:
        notices.append(_offset_ignored_notice(
            'OASP', integration_offset, n_wavenumbers, options,
            offset_letters='Jd'))
    window, window_notice = resolve_integration_window(
        'OASP', integration_window, n_wavenumbers, 'oasp.tex:677-678')
    notices.append(window_notice)
    if scholte_notice:
        notices.append(_oasp_scholte_notice(
            env, source, receiver, options=options, c_low=float(c_low),
            c_high=float(c_high), n_wavenumbers=n_wavenumbers,
            n_time_samples=sweep.n_time_samples, freq_min=sweep.freq_min,
            freq_max=sweep.freq_max))
    if floor_notice:
        notices.append(_oasp_floor_notice(
            env, source, receiver, mode, options=options, c_low=float(c_low),
            c_high=float(c_high), n_wavenumbers=n_wavenumbers,
            n_time_samples=sweep.n_time_samples, freq_min=sweep.freq_min,
            freq_max=sweep.freq_max))
    return OASPSettings(
        options=options,
        requested_frequencies=sweep.requested,
        n_time_samples=sweep.n_time_samples,
        n_time_samples_origin=sweep.n_time_samples_origin,
        freq_min=sweep.freq_min,
        freq_max=sweep.freq_max,
        freq_max_origin=sweep.freq_max_origin,
        time_step=1.0 / (2.0 * sweep.freq_max),
        fc=sweep.fc,
        fc_origin=sweep.fc_origin,
        marched_frequencies=sweep.ladder,
        c_low=float(c_low),
        c_low_origin=c_low_origin,
        c_high=float(c_high),
        c_high_origin=c_high_origin,
        n_wavenumbers=n_wavenumbers,
        integration_window=window,
        integration_offset=integration_offset,
        integrand_plot_step=integrand_plot_step,
        dip_angle_deg=dip_angle_deg,
        notices=tuple(n for n in notices if n is not None),
    )


def _oasp_deck_tops(env, source, receiver, *, options, c_low, c_high,
                    n_wavenumbers, n_time_samples, freq_min, freq_max):
    """``(one, top)`` for each source depth of an OASP run: the one-depth
    Source its deck carries, and where that deck's wavenumber integral
    stops at the band's top frequency FREQM
    (:func:`~uacpy.models.oases._sampling._oasp_wavenumber_top`)."""
    grid = _oasp_fft_grid(n_time_samples, freq_min, freq_max,
                          1.0 / (2.0 * freq_max))
    freq_top = (grid.last_bin - 1) / (grid.time_step * grid.n_time_samples)
    layers = oases_layer_records(env)
    for i in range(np.atleast_1d(source.depths).size):
        one = source.at_depth(i)
        yield one, _oasp_wavenumber_top(
            layer_speeds=layers, c_low=c_low, c_high=c_high,
            source_depth=float(np.atleast_1d(one.depths)[0]),
            receiver_depths=receiver.depths,
            receiver_ranges=receiver.ranges,
            n_time=grid.n_time_samples, dt=grid.time_step,
            freq_top=freq_top, options=options,
            n_wavenumbers=n_wavenumbers)


def _oasp_floor_notice(env, source, receiver, run_mode, *, options, c_low,
                       c_high, n_wavenumbers, n_time_samples, freq_min,
                       freq_max):
    """The notice of an OASP run whose integral reaches a phase speed above
    the propagation floor of a deck's source and the receivers
    (:func:`~uacpy.models._window.c_low_floor_notice`), on the edge that
    deck reaches at FREQM (:func:`_oasp_deck_tops`), one deck per source
    depth; ``None`` when no deck does. A pinned count stops at ``WKMAX =
    2π·FREQM/c_low`` (``unoasp22.f:394``); automatic sampling runs past it
    by AUTSAM's taper interval (``wnmax = WN2 + taperk``,
    ``unoasp22.f:1125``) under a Hann taper to zero (CALIN3,
    ``oaseun31.f:2157-2158``), which weakens what lies in it
    (:func:`~uacpy.models._window.taper_weight`), the taper starting at
    AUTSAM's ``WN2``, 1.2 times ``2π·FREQM/c_low`` under option ``'A'``
    (``unoasp22.f:1114-1115``; ``_OaspWavenumberTop.taper_start``):
    measured on the 100 m Pekeris guide at 100 Hz, a source at 50 m and
    receivers at 10 and 90 m over a 1500 m/s floor, 0.24 dB at ``c_low =
    1550``, 0.89 dB at 1580, 4.5 dB at 1650 and 22.5 dB at 2000 m/s.
    In wavenumber integration the
    window is fixed for the whole band, so the cut holds above a
    frequency, which the notice states; slowness integration (option
    ``'A'`` or ``'B'``) takes the edge at each frequency."""
    for one, top in _oasp_deck_tops(
            env, source, receiver, options=options, c_low=c_low,
            c_high=c_high, n_wavenumbers=n_wavenumbers,
            n_time_samples=n_time_samples, freq_min=freq_min,
            freq_max=freq_max):
        if n_wavenumbers is None:
            taper_end, edge_text = top.edge, (
                f"AUTSAM's CMIN at FREQM = {top.freq_top:.2f} Hz: "
                f"unoasp22.f:1125, :1136; CALIN3, oaseun31.f:2157-2158")
        else:
            taper_end, edge_text = None, (
                f"the top of the wavenumber integral under a pinned "
                f"n_wavenumbers, WKMAX = 2π·FREQM/c_low at FREQM = "
                f"{top.freq_top:.2f} Hz (unoasp22.f:394)" if top.fixed else
                "the slowest phase speed of the slowness integral at every "
                "frequency (option 'A' or 'B')")
        notice = c_low_floor_notice(
            env, one, receiver, c_low, run_mode=run_mode, model_name='OASP',
            spectrum='wavenumbers', taper_end=taper_end,
            taper_start=top.taper_start, edge_text=edge_text,
            wavenumber_edge=top.k_max if top.fixed else None,
            unset_text=" (0.90 × the slowest wave of the problem)")
        if notice is not None:
            return notice
    return None


def _oasp_scholte_notice(env, source, receiver, *, options, c_low, c_high,
                         n_wavenumbers, n_time_samples, freq_min,
                         freq_max):
    """The Scholte-wave notice of one OASP run
    (:func:`~uacpy.models._window.scholte_wave_notice`), on the edge its
    deck reaches at the band's top frequency FREQM
    (:func:`~uacpy.models.oases._sampling._oasp_wavenumber_top`), one deck
    per source depth, its taper starting at AUTSAM's ``WN2`` under
    automatic sampling (``_OaspWavenumberTop.taper_start``); ``None`` when
    no deck leaves a wave out or tapers it under
    :data:`~uacpy.models._window.TAPER_WEIGHT_FLOOR`."""
    for one, top in _oasp_deck_tops(
            env, source, receiver, options=options, c_low=c_low,
            c_high=c_high, n_wavenumbers=n_wavenumbers,
            n_time_samples=n_time_samples, freq_min=freq_min,
            freq_max=freq_max):
        start = ("2π·FREQM/c_low" if top.taper_start is None
                 or top.taper_start == c_low else
                 "2π·1.2·FREQM/c_low under option 'A' (unoasp22.f:1114-1115)")
        how = (f"c_low = {c_low:.1f} m/s with a pinned n_wavenumbers "
               f"(unoasp22.f:394)" if n_wavenumbers is not None else
               f"AUTSAM's CMIN for c_low = {c_low:.1f} m/s, the window "
               f"{start} plus its taper (unoasp22.f:1125, :1136)")
        notice = scholte_wave_notice(
            env, one, receiver, top.edge, top.freq_top, model_name='OASP',
            edge_text=(f"{top.edge:.1f} m/s at the {top.freq_top:.2f} Hz "
                       f"band top: {how}"),
            remediation="Leave c_low unset (its derived value sits under "
                        "every Scholte wave) or pass c_low below the wave "
                        "speed to include it.",
            wavenumber_edge=top.k_max if top.fixed else None,
            taper_start=top.taper_start)
        if notice is not None:
            return notice
    return None


def _write_oasp_deck(deck: Path, inputs, name: str) -> None:
    """The OASP deck at ``deck``, written by
    :func:`~uacpy.io.oases_writer.write_oasp_input` from the settings
    ``inputs`` carries; ``name`` is the model the water-absorption
    notice names."""
    engine = inputs.settings.engine
    writer_kwargs: dict = {
        'integration_offset': engine.integration_offset,
        'n_wavenumbers': engine.n_wavenumbers,
        'integration_window': engine.integration_window,
        'freq_min': engine.freq_min,
        'fc': engine.fc,
        'time_step': engine.time_step,
        'c_low': engine.c_low,
        'c_high': engine.c_high,
    }
    if engine.integrand_plot_step is not None:
        writer_kwargs['integrand_plot_step'] = \
            engine.integrand_plot_step
    if engine.dip_angle_deg is not None:
        writer_kwargs['dip_angle_deg'] = engine.dip_angle_deg
    _warn_if_water_ac_extrapolates(
        name, inputs.env, engine.marched_frequencies,
        water_ac_anchor_frequency(inputs.env, engine.freq_min,
                                  engine.freq_max))
    write_oasp_input(
        filepath=deck,
        env=inputs.env,
        source=inputs.source,
        receiver=inputs.receiver,
        options=engine.options,
        n_time_samples=engine.n_time_samples,
        freq_max=engine.freq_max,
        **writer_kwargs,
    )


class OASP(OASES):
    """Complex pressure, transfer functions and pulses: the OASES program OASP.

    ``run`` returns a :class:`~uacpy.Field` of complex pressure in Pa at the
    source frequency (``COHERENT_TL``), on OASP's own frequency ladder
    (``BROADBAND``), or synthesised from it in time (``TIME_SERIES``).

    Parameters
    ----------
    executable : str or Path, optional
        The ``oasp`` binary, made absolute at construction. Default is None: the
        installed one.
    n_time_samples : int, optional
        FFT length ``NX``, a power of two up to 131072; it fixes the
        ``TIME_SERIES`` record. Default is None: 4096 for one carrier's band,
        else the least power of two reaching the requested spacing.
    freq_min : float, optional
        Lower sweep edge, Hz, at least 0, below ``freq_max``; refused beside a
        Source listing a band. Default is None: 0, or the band the run derives.
    freq_max : float, optional
        Upper sweep edge, Hz, not below the requested band; refused beside a
        Source listing a band. Default is None: 2.5 x the centre frequency.
    fc : float, optional
        Carrier frequency, Hz, written as ``FRC`` and setting the derived
        ``freq_max``. Default is None: the centre of the run's band.
    integrand_plot_step : int, optional
        ``INTF``, how often OASES plots the wavenumber integrand, at least 0;
        the frequency axis is never decimated. Default is None: 0, no plot.
    options : str, optional
        Raw option line; ``'J'`` keeps the frequency axis real, and a line
        Source adds ``'P'``. Default is None: ``'K J'``.
    integration_offset : float, optional
        Contour offset, dB per wavelength; below 1e-10 OASES applies its own,
        ``60 c (1/c_min - 1/c_max) / N_k`` (40 for Bessel integration). Default
        is 0.0.
    n_wavenumbers : int, optional
        Wavenumber samples, at most 65536. Default is None: OASES's automatic
        sampling (``NW = -1``).
    integration_window : (int, int), optional
        ``(IC1, IC2)``, the samples integrated, Hann-windowed outside, ``1 <=
        IC1 <= IC2 <= n_wavenumbers``; no effect under automatic sampling.
        Default is None: the whole window.
    c_low : float, optional
        ``CMIN``, the lowest phase speed integrated, m/s. Default is None: 0.90
        x the slowest wave of the problem, shear and Scholte waves included.
    c_high : float, optional
        ``CMAX``, the highest phase speed integrated, m/s, above ``c_low``.
        Default is None: 1e8.
    dip_angle_deg : float, optional
        Dip angle, degrees, of the dip-slip source option ``'4'``; refused
        without it. Default is None: 0 under ``'4'``.
    use_tmpfs : bool, optional
        Work in a RAM-backed directory; refused beside ``work_dir``. Default is
        False.
    verbose : bool or str, optional
        Log level: ``True`` or ``'info'``, or ``'debug'``. Default is False:
        warnings and errors only.
    work_dir : str or Path, optional
        Directory for the run's files. Default is None: a temporary one per
        run.
    cleanup : bool, optional
        Delete the run's files when it returns. Default is None: only a
        directory uacpy created.
    timeout : float or None, optional
        Wall-clock limit per launch, s; None for none. Default is 600.0.
    collapse : dict, optional
        Collapse method per feature the program does not read (range
        dependence, altimetry), over the package defaults. Default is None.

    Raises
    ------
    ConfigurationError
        A knob out of range: ``value.not_a_number``, ``knob.not_finite``,
        ``knob.not_positive``, ``knob.negative``, ``knob.not_a_whole_count``,
        ``knob.not_boolean``, ``c_low.not_below_c_high``,
        ``freq_min.not_below_freq_max``, ``time_samples.not_power_of_two``,
        ``time_samples.above_bound``, ``wavenumbers.above_bound`` (also after a
        run whose automatic sampling passed it),
        ``integration_window.out_of_bounds``; at run,
        ``band_knob.beside_source_band``, ``receiver.ranges_not_uniform``,
        ``receiver.too_many_ranges``, ``receiver.too_many_outputs``,
        ``range_step.not_positive``, ``range_step.does_not_tile``,
        ``dip_angle.without_dip_source``, and the shared deck refusals of
        :class:`OASES`. Without a code, at run: a raw ``options`` asking for a
        field other than the pressure, with ``'O'`` or ``'t'``, or without
        ``'J'`` under automatic sampling; a raw ``'P'`` beside a point Source;
        a ``freq_max`` below the requested band; ``n_time_samples`` beside
        ``output_duration``.
    ExecutableNotFoundError
        ``executable.not_found``: the binary missing or not executable.
    ModelExecutionError
        The binary fails, writes no output or exceeds ``timeout``.

    Warns
    -----
    FallbackWarning
        A feature collapsed; the source frequency off OASP's ladder, the
        nearest bin returned; the ladder or record replacing the one asked;
        ``fc``, ``freq_min`` or ``freq_max`` not used; an
        ``integration_window`` or ``integration_offset`` that has no effect.
    ValidityWarning
        ``c_low``, or the automatic sampling's taper edge, above the slowest
        speed at a source and at a receiver, above a frequency it states.
    NumericsWarning
        ``n_time_samples`` bins coarser than the requested spacing; a window
        edge above a Scholte wave near the geometry; the water absorption held
        linear in frequency across the band.

    See Also
    --------
    OAST : Real transmission loss in dB.
    OASSP : The field a rough interface scatters, from an OASP mean field.
    OASES : The knobs and refusals every program shares.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> env = uacpy.Environment(
    ...     bathymetry=100.0, ssp=1500.0,
    ...     bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
    ...                                     attenuation=0.5))
    >>> source = uacpy.Source(depths=50.0, frequencies=100.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(5, 95, 10),
    ...                           ranges=np.linspace(1000, 5000, 5))
    >>> oasp = uacpy.OASP()
    >>> oasp.run_settings(env, source, receiver).engine.options
    'K J'
    """

    # Declarative metadata (see PropagationModel / ModelSpec). OASP:
    # range-independent broadband wavenumber integration / pulse synthesis;
    # multi-layer fluid + elastic bottom honoured. Single spectral solve per
    # frequency → mean SSP / median bottom column represent the path.
    # The band edges follow a multi-frequency Source when the call passes
    # one, and fc is the centre of the Source's frequencies.
    _UNPINNED_FIELDS = frozenset({'options', 'freq_min', 'freq_max', 'fc'})
    #: The sweep's edges (FR1 FR2): a Source listing several frequencies is
    #: the sweep itself.
    _BAND_KNOBS = BAND_EDGE_KNOBS
    #: True on the mean-field producer OASSP builds itself: it carries
    #: OASSP's ``integration_offset``, whose notice OASSP's own settings
    #: give, so this run's settings do not repeat it.
    _offset_said_by_owner = False
    #: True on that producer too: OASSP's fitted-``c_low`` rule speaks for
    #: the window its mean field carries, so this run gives no Scholte-wave
    #: notice of its own.
    _scholte_said_by_owner = False
    #: True on that producer too: its ``c_low`` is OASSP's, whose own
    #: settings give the propagation-floor notice, so this run does not.
    _floor_said_by_owner = False
    #: True on the BROADBAND mean field of an OASSP TIME_SERIES run
    #: (:meth:`OASSP._producer_for`): its ladder is the one OASSP's trace
    #: is synthesised from, so its band notice speaks of the trace.
    _trace_synthesised_by_owner = False

    # A line Source runs in OASP's plane geometry, option 'P' (ICDR = 1,
    # unoasp22.f:946-948), which _resolve_engine_settings writes for it.
    spec = ModelSpec(
        modes=(RunMode.COHERENT_TL, RunMode.BROADBAND, RunMode.TIME_SERIES),
        # A rough interface is column 7 (RG) of the layer record
        # (oaseun31.f:54).
        supports={'layered_bottom', 'elastic_media',
                  'rough_surface', 'rough_bottom'},
        # A line Source runs in the plane geometry, option 'P'.
        source_types=frozenset({'point', 'line'}),
        traits=dataclasses.replace(
            _OASES_TRAITS,
            consumes_run_t_start=True,
            # BROADBAND runs OASP's own FFT ladder, not the base's
            # ``fc·(1 ± 0.25)`` band.
            announced_band_modes=frozenset({RunMode.TIME_SERIES}),
        ),
    )
    provenance_id = 'oases'
    _BINARIES = MappingProxyType({'oasp': _oases_binary('oasp')})
    outputs = MappingProxyType({
        RunMode.COHERENT_TL: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value,
            coherent=True),
        RunMode.BROADBAND: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value,
            coherent=True),
        RunMode.TIME_SERIES: OutputSpec(
            'Field', kind='pressure', unit='Pa',
            phase_reference=PhaseReference.TIME_DOMAIN_NATIVE.value),
    })

    def __init__(
        self,
        *,
        executable: Optional[Path] = None,
        n_time_samples: Optional[int] = None,
        freq_min: Optional[float] = None,
        freq_max: Optional[float] = None,
        fc: Optional[float] = None,
        integrand_plot_step: Optional[int] = None,
        options: Optional[str] = None,
        integration_offset: float = OASP_INTEGRATION_OFFSET,
        n_wavenumbers: Optional[int] = None,
        integration_window: Optional[Tuple[int, int]] = None,
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
        dip_angle_deg: Optional[float] = None,
        use_tmpfs: bool = False,
        verbose: Union[bool, str] = False,
        work_dir: Optional[Path] = None,
        cleanup: Optional[bool] = None,
        timeout: Optional[float] = DEFAULT_RUN_TIMEOUT,
        collapse: Optional[Dict[str, str]] = None,
    ):
        """Store and check the knobs; the class docstring documents them.
        """
        super().__init__(**_host_options(locals()))
        self.n_time_samples = n_time_samples
        self.freq_min = freq_min
        self.freq_max = freq_max
        self.fc = float(fc) if fc is not None else None
        # INTF is an INTEGER plot decimation (oasp.tex:125, IF >= 0).
        if integrand_plot_step is not None:
            whole_count('OASP: integrand_plot_step', integrand_plot_step, 0)
        self.integrand_plot_step = integrand_plot_step
        self.options = options
        self.integration_offset = float(integration_offset)
        self.n_wavenumbers = n_wavenumbers
        # Block VII's IC1/IC2, stored as given (checked by _check_knobs).
        self.integration_window = integration_window
        # Block VII's CMIN/CMAX; ``None`` keeps the derivation, as on
        # OAST.
        self.c_low = float(c_low) if c_low is not None else None
        self.c_high = float(c_high) if c_high is not None else None
        # DA, the dip angle INSRC reads only under the '4' (dip-slip) option.
        self.dip_angle_deg = float(dip_angle_deg) if dip_angle_deg is not None else None
        self._check_knobs()
        if self.n_wavenumbers is not None:
            self._log(_pinned_count_note('OASP', self.n_wavenumbers))
        if freq_min is not None:
            self.freq_min = float(freq_min)
        if freq_max is not None:
            self.freq_max = float(freq_max)

        # Run modes, capability flags and collapse defaults come from the
        # class-level ``spec`` (applied by PropagationModel.__init__).
        self._exe = self._resolve_executable(
            executable, lambda: self._find_binary('oasp'),
        )

    def _check_knobs(self) -> None:
        """Refuse a band or FFT length no run could use
        (:func:`_check_oasp_knobs`), a wavenumber count no deck can carry
        (:func:`~uacpy.io.oases_writer.check_n_wavenumbers`), and a pinned
        phase-speed window that is not positive or not ordered
        (:func:`~uacpy.models._window.check_pinned_window`). Run at construction and again by every
        run (:meth:`_validate_engine`), since the attributes can be
        reassigned in between."""
        check_n_wavenumbers('OASP', self.n_wavenumbers, power_of_two=False)
        check_pinned_window('OASP', c_low=self.c_low, c_high=self.c_high)
        refuse_unusable_integration_window('OASP', self.integration_window,
                                           self.n_wavenumbers)
        _check_oasp_knobs(self.freq_min, self.freq_max, self.n_time_samples)

    def _validate_engine(self, env, source, receiver, run_mode, *,
                         request=None) -> None:
        """Stage 2: the family's boundary refusals
        (:meth:`OASES._validate_engine`), then the refusals of an option
        line the ``.trf`` reader cannot
        read back (:func:`~uacpy.models.oases._programs._reject_unreadable_trf_options`)
        and of a raw ``'P'`` with a point Source. A pinned ``freq_min`` /
        ``freq_max`` beside a Source listing several frequencies, which are
        the sweep, is refused before this (:attr:`_BAND_KNOBS`)."""
        super()._validate_engine(env, source, receiver, run_mode,
                                 request=request)
        _reject_unreadable_trf_options('OASP', self.options,
                                       self.n_wavenumbers)
        _reject_plane_geometry_letter_on_a_point_source(
            'OASP', (self.options if self.options is not None
                     else _OASP_DEFAULT_OPTIONS),
            self.options, source, 'unoasp22.f:946-948')

    def _check_time_series_request(self, call) -> None:
        """Stage 2 of a TIME_SERIES call: the base's pulse checks, and
        ``output_duration=`` refused beside a pinned ``n_time_samples``,
        which fixes the record (:meth:`_record_knob`): the two would state
        one record (:func:`~uacpy.models._band.refuse_a_record_stated_twice`)."""
        super()._check_time_series_request(call)
        output_duration = call.kwargs['output_duration']
        if self.n_time_samples is not None and output_duration is not None:
            refuse_a_record_stated_twice(
                self.model_name, output_duration,
                f"OASP(n_time_samples={self.n_time_samples})")

    def _record_knob(self) -> Optional[str]:
        """``'n_time_samples'`` when it is pinned, which fixes the
        TIME_SERIES record: OASP's bins are ``DLFREQ = 1/(DT·NX)`` apart
        (``unoasp22.f:237``) with DT at the band's Nyquist
        (:func:`_oasp_sweep`), so the trace spans ``NX·DT`` whatever record
        is asked for, and the run does not size the record to the
        arrivals; else ``None``."""
        return 'n_time_samples' if self.n_time_samples is not None else None

    def _requested_frequencies(self, mode, source, time):
        """The frequencies (Hz) a call asks OASP for, which its sweep is
        resolved from (:func:`_oasp_sweep`), or ``None`` for the default
        sweep: for TIME_SERIES, a multi-element ``source.frequencies`` or
        else the grid the pulse implies; for BROADBAND, a multi-element
        ``source.frequencies`` (it names the band); for
        COHERENT_TL, the source frequency, so its sweep narrows onto the bin
        at that frequency. :meth:`_marched_frequencies` then records the
        bins the sweep gives."""
        if mode == RunMode.TIME_SERIES:
            return super()._requested_frequencies(mode, source, time)
        source_freqs = np.atleast_1d(np.asarray(source.frequencies,
                                                dtype=float))
        if mode == RunMode.BROADBAND:
            return BandResolution(source_freqs if source_freqs.size > 1
                                  else None)
        return BandResolution(source_freqs[:1])

    def _marched_frequencies(self, settings):
        """The bins OASP propagates: the ladder of its sweep
        (``settings.engine.marched_frequencies``), for COHERENT_TL the one bin
        nearest the source frequency, which the Field carries. A one-carrier
        BROADBAND call runs that ladder, not the base's ``fc·(1 ± 0.25)``
        band (``spec.traits.announced_band_modes``).
        """
        ladder = settings.engine.marched_frequencies
        if settings.run_mode == RunMode.COHERENT_TL:
            ladder = ladder[[_nearest_bin(
                ladder, settings.engine.requested_frequencies[0])]]
        return ladder

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None) -> 'OASPSettings':
        """Stage 3: :func:`_oasp_settings` for this model's knobs."""
        return _oasp_settings(
            settings.run_mode, settings.frequencies, options=self.options,
            c_low_pinned=self.c_low, c_high_pinned=self.c_high,
            n_wavenumbers=self.n_wavenumbers,
            integration_offset=self.integration_offset,
            integration_window=self.integration_window,
            integrand_plot_step=self.integrand_plot_step,
            dip_angle_deg=self.dip_angle_deg,
            knob_fc=self.fc,
            knob_freq_min=self.freq_min, knob_freq_max=self.freq_max,
            knob_n_time_samples=self.n_time_samples,
            env=env, source=source, receiver=receiver,
            offset_notice=not self._offset_said_by_owner,
            scholte_notice=not self._scholte_said_by_owner,
            floor_notice=not self._floor_said_by_owner)

    def _write_input(self, inputs) -> Path:
        """Stage 4: the OASP deck (:func:`_write_oasp_deck`)."""
        deck = inputs.work_dir / f'{_OASP_BASE_NAME}.dat'
        self._log(f"Writing OASP input file: {deck}")
        _write_oasp_deck(deck, inputs, self.model_name)
        return deck

    #: The transfer-function files an OASP run may write, in the order they
    #: are looked for: option '8' renames it to <base>.dtrf
    #: (oasiun23.f:837-845 `bufch='d'//trfext`) with the record layout
    #: unchanged, CFFX being declared plain COMPLEX (oasiun23.f:18).
    _TRF_SUFFIXES = ('.trf', '.dtrf')

    def _launch(self, inputs, deck: Path) -> None:
        """Stage 4: run ``oasp`` on the deck; refuse a run that sampled
        past OASES' wavenumber bound or wrote no transfer function, quoting
        the binary's streams (OASES writes no print file)."""
        proc = self._execute(deck.stem, inputs.work_dir)
        _reject_wavenumber_overrun(self.model_name, proc, 1)
        require_output(
            self.model_name,
            [inputs.work_dir / f'{deck.stem}{suffix}'
             for suffix in self._TRF_SUFFIXES],
            what='a transfer-function file', process=proc,
        )

    def _read_output(self, inputs, deck: Path) -> dict:
        """Stage 4: the transfer function on the requested axes
        (:func:`_read_trf_on_requested_ranges`)."""
        output_file = require_output(
            self.model_name,
            [inputs.work_dir / f'{deck.stem}{suffix}'
             for suffix in self._TRF_SUFFIXES],
            what='a transfer-function file',
        )
        self._log(f"Reading OASP output: {output_file}")
        return _read_trf_on_requested_ranges(output_file, inputs.receiver)

    def _to_result(self, inputs, deck: Path, raw: dict) -> Field:
        """Stage 5: the Field the run mode asks for — the whole complex
        H(f) cube for BROADBAND, the one bin at the source frequency for
        COHERENT_TL, or the synthesised trace for TIME_SERIES.

        The raw ``.trf`` payload is read by
        :func:`~uacpy.io._parsers.oasp_trf_pressure`: the bulk pressure
        ``'K'`` as written, the normal stress ``'N'`` ("N  Normal stress
        sigma_zz (= -p in fluids)", oases/doc/oasp.tex:185) negated. OASES
        runs on the same e^{+i omega t} convention as the other engines, so
        that is the whole conversion: measured against Scooter's Hankel path
        on the same Pekeris case, the negated 'N' gives arg(-N/Scooter)
        within 3.2 deg of 0 with the magnitude ratio 0.94-1.02, so the
        'travelling_wave' tag means the convention every coherent engine
        shares (field.exe gets a sign of its own in kraken/_extract.py's
        assemble_field_from_shd).
        """
        settings = inputs.settings
        engine = settings.engine
        source = inputs.source
        # (n_depth, n_range, n_frequencies): the trailing axis is the
        # variable dim.
        pressure = oasp_trf_pressure(raw, 'OASP', deck.with_suffix('.trf'))
        if settings.run_mode in BAND_MODES:
            _warn_if_trf_grid_replaced_request(
                engine.requested_frequencies, raw['freq'],
                time_series=(settings.run_mode == RunMode.TIME_SERIES
                             or self._trace_synthesised_by_owner))
            result = Field(
                data=pressure,
                coords={
                    'depth': raw['depths'],
                    'range': raw['ranges'],
                    'frequency': raw['freq'],
                },
                # OASP's FFT length NX: the synthesis floors its own at it.
                synthesis_floor=engine.n_time_samples,
                **result_kwargs(
                    self.model_name, self.model_source, source,
                    phase_reference=PhaseReference.TRAVELLING_WAVE.value,
                    backend='oasp',
                    frequencies=raw['freq'],
                    source_depth=raw['source_depth'],
                    fc=raw['fc'],
                ),
            )
            result = mask_source_axis(self.model_name, result, source)
            if settings.time is not None:
                result = finish_broadband(
                    self.model_name, result, settings,
                    record_knob=self._record_knob(), own_ladder=True)
        else:
            # COHERENT_TL: the bin at the source frequency, as complex
            # narrowband pressure on (n_depth, n_range). Users get TL via
            # ``field.dB`` or ``.to_dB()``.
            f_req = float(engine.requested_frequencies[0])
            freq_idx = _nearest_bin(raw['freq'], f_req)
            # A ladder bin off the request is announced, as the BROADBAND
            # branch announces its axis.
            _warn_if_trf_grid_replaced_request(f_req, raw['freq'][freq_idx])
            result = Field(
                data=pressure[:, :, freq_idx],
                coords={
                    'depth': raw['depths'],
                    'range': raw['ranges'],
                },
                synthesis_floor=engine.n_time_samples,
                **result_kwargs(
                    self.model_name, self.model_source, source,
                    phase_reference=settings.output.phase_reference,
                    backend='oasp',
                    frequencies=float(raw['freq'][freq_idx]),
                    frequencies_available=raw['freq'],
                    source_depth=raw['source_depth'],
                    fc=raw['fc'],
                ),
            )
            result = mask_source_axis(self.model_name, result, source)

        attach_output_paths(
            result, inputs.work_dir, deck.stem,
            primary_files=(('trf_file', '.trf'),),
            cleanup=self.cleanup,
        )

        self._log("OASP simulation complete")
        return result

    _FOR_FILES = {
        'FOR002': 'src',
    }
    # '.045'/'.046' are the option-'s' kernel files (SCTOUT, unoasp22.f:1039;
    # unit 46 opened at :253). They are OASSP *inputs* — the mean-field
    # check (_mean_field._require_mean_field_files, OASSP's override)
    # requires both from this run's stem — so a pinned work_dir holding a
    # previous sweep's pair would hand oassp2 the wrong kernels, and they are
    # megabytes each.
    _OUTPUT_SUFFIXES = ('.trf', '.dtrf', '.plt', '.plp', '.045', '.046')
    _OUTPUT_FORT_FILES = _SCTOUT_BARE_FORT46
