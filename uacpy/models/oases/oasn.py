"""OASN: the OASES noise, covariance and replica program."""

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace
from types import MappingProxyType
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

from uacpy.core.constants import REFERENCE_PRESSURE_WATER
from uacpy.core._validate import whole_count
from uacpy.models._spec import ModelSpec
from uacpy.models._window import (
    c_low_floor_notice, check_pinned_window, scholte_wave_notice,
)
from uacpy.models.oases._sampling import oasn_discrete_integration_edge
from uacpy.core.run_settings import EngineSettings, OutputSpec, RunMode
from uacpy.core.results import PhaseReference
from uacpy.core.exceptions import (
    ConfigurationError, FallbackWarning, ValidityWarning,
)
from uacpy.io.oases_writer import (
    OASN_LEVEL_DEAD_BAND_DB, OasnNoise, OasnReplicaGrid,
    oasn_deep_source_depth, oasn_replica_ends,
    refuse_unusable_integration_window, write_oasn_input,
    check_n_wavenumbers, _check_oasn_discrete_sources,
    _check_oasn_noise_level, _check_oasn_replica_counts, oases_frequency_sweep,
    check_oasn_deck_inputs, oases_option_letters,
)
from uacpy.io.oalib_writer import water_ac_anchor_frequency
from uacpy.io.oases_reader import read_oasn_covariance, read_oasn_replicas
from uacpy.models.base import DEFAULT_RUN_TIMEOUT, _host_options
from uacpy.models.oases._programs import (
    _OASES_TRAITS, _oases_binary,
    _warn_if_water_ac_extrapolates, _offset_ignored_notice,
    resolve_integration_window, resolve_phase_speed_window,
)
from uacpy.models.oases._base import OASES
from uacpy.models._notices import message_notice
from uacpy.core.engine_defaults import OASN_INTEGRATION_OFFSET
from uacpy.models._extract import attach_output_paths
from uacpy.models._launch import require_output


#: File root of every deck and output one OASN run writes.
_OASN_BASE_NAME = 'oasn_run'


@dataclass(frozen=True, eq=False)
class OASNSettings(EngineSettings):
    """The settings one :class:`OASN` run resolved, before launching:
    ``OASN().run_settings(env, source, receiver, mode).engine``, and
    ``result.run_settings.engine`` on the covariance or replicas it
    produced.

    Attributes
    ----------
    options : str
        The option line the deck carries: the constructor's line as
        written (``'J'`` when none), with ``'N'`` appended for a covariance
        and ``'R'`` for replicas when the line lacks that character.
    frequency_sweep : tuple of (float, float, int)
        Block III's ``FREQ1 FREQ2 NFREQ``.
    integration_offset : float
        The contour offset (dB/wavelength) on the frequency line.
    n_wavenumbers : int or None
        The wavenumber count; ``None`` is OASES' automatic sampling for the
        replica and discrete-source blocks and each noise block's default
        counts (see :class:`OASN`).
    integration_window : tuple of (int, int) or None
        ``IC1 IC2`` of the discrete-source and replica blocks: the given
        window, the whole ``(1, NW)`` under a pinned ``n_wavenumbers``,
        ``None`` under automatic sampling (where OASES sets them).
    surface_noise_level_dB, deep_noise_level_dB : float
        Block VI source levels (dB re 1 µPa²/Hz).
    white_noise_level_dB : float or None
        Block VI white-noise level (dB re 1 µPa²/Hz); ``None`` writes the
        writer's -200 dB.
    deep_source_depth : float or None
        Depth (m) of the deep noise sheet, which the deck carries when the
        deep level is on: the constructor's, else half the water depth
        (:func:`~uacpy.io.oases_writer.oasn_deep_source_depth`); ``None``
        when the deck carries no deep sheet, so a replay pins nothing the
        run did not use.
    discrete_sources : tuple
        One ``((key, value), ...)`` tuple per discrete noise source.
    receiver_gains_dB : ndarray or None
        The array records' ``GAIN`` column, per element (dB); ``None``
        writes 0 dB.
    c_low, c_high : float
        Phase-speed bounds (m/s) of every integration (noise, discrete
        sources, replicas).
    c_low_origin, c_high_origin : str
        Where ``c_low`` and ``c_high`` came from: the constructor, or
        :func:`~uacpy.io.oases_writer.oases_wavenumber_bounds` — the
        sentence :func:`~uacpy.core.engine_defaults.default_c_low` states for
        ``c_low``, OASES' "no upper limit" 1e8 for ``c_high``.
    replica_xmin, replica_xmax, replica_ymin, replica_ymax, replica_zmin, \
replica_zmax : float or None
        Replica grid bounds (m): on a REPLICA run the bounds the deck
        carries (an unset one resolved by
        :func:`~uacpy.io.oases_writer.oasn_replica_ends`), on a COVARIANCE
        run, which reads no replica grid, as given.
    replica_nx, replica_ny, replica_nz : int or None
        Replica grid counts: on a REPLICA run the counts the deck carries
        (an unset count resolved to :class:`~uacpy.io.oases_writer.
        OasnReplicaGrid`'s 50 / 1 / 20), on a COVARIANCE run, which reads no
        replica grid, as given.
    """

    options: str
    frequency_sweep: Tuple[float, float, int]
    integration_offset: float
    n_wavenumbers: Optional[int]
    integration_window: Optional[Tuple[int, int]]
    surface_noise_level_dB: float
    white_noise_level_dB: Optional[float]
    deep_noise_level_dB: float
    deep_source_depth: Optional[float]
    discrete_sources: Tuple[Tuple[Tuple[str, object], ...], ...]
    receiver_gains_dB: Optional[np.ndarray]
    c_low: float
    c_low_origin: str
    c_high: float
    c_high_origin: str
    replica_xmin: Optional[float]
    replica_xmax: Optional[float]
    replica_nx: Optional[int]
    replica_ymin: Optional[float]
    replica_ymax: Optional[float]
    replica_ny: Optional[int]
    replica_zmin: Optional[float]
    replica_zmax: Optional[float]
    replica_nz: Optional[int]

    _ARRAY_FIELDS = ('receiver_gains_dB',)

    def __post_init__(self):
        # Lists (the to_dict form) are stored as the tuples a frozen record
        # holds.
        freq_min, freq_max, n = self.frequency_sweep
        object.__setattr__(self, 'frequency_sweep',
                           (float(freq_min), float(freq_max), int(n)))
        object.__setattr__(self, 'discrete_sources', tuple(
            tuple(tuple(pair) for pair in ds)
            for ds in self.discrete_sources))
        if self.integration_window is not None:
            object.__setattr__(self, 'integration_window',
                               tuple(int(v) for v in self.integration_window))
        super().__post_init__()


def _has_noise_field(*, surface_noise_level_dB, white_noise_level_dB,
                     deep_noise_level_dB, discrete_sources) -> bool:
    """True when these noise knobs configure any Block VI source.

    White noise counts whenever it was set at all: an explicit 0.0 is
    a literal 0 dB diagonal term, not "off", so the test is against
    ``None`` rather than truthiness.
    """
    return bool(surface_noise_level_dB
                or white_noise_level_dB is not None
                or deep_noise_level_dB or discrete_sources)


def _reject_doppler_letter(options) -> None:
    """Refuse a raw option line carrying ``'d'`` or ``'D'``.

    OASN's GETOPT sets ``doppler=.true.`` on either (``unoasn22.f:702-
    704``) while ``vrec`` keeps its 15.0 m/s DATA default (``:762``): no
    deck field sets it. CALIN3, which OASN integrates through
    (``oasnun22.f:604``), then shifts every wavenumber sample's frequency
    by ``real(wvno)*vrec/(2*pi)`` (``oaseun31.f:2030-2041``), so the run
    is a moving-array problem at a speed nobody chose — measured, the
    replicas differ from the static ones by more than their own norm.
    """
    used = sorted(oases_option_letters(options) & {'d', 'D'})
    if not used:
        return
    raise ConfigurationError(
        f"OASN(options={options!r}): {used} set OASN's Doppler flag "
        f"(unoasn22.f:702-704), which shifts every wavenumber sample's "
        f"frequency at the fixed 15 m/s source/receiver speed of the "
        f"binary's DATA statement (unoasn22.f:762, oaseun31.f:2030-2041); "
        f"no deck field sets that speed, so the run would model a moving "
        f"array nobody configured.",
        remediation=("Drop 'd'/'D' from options=. For a moving source "
                     "and receiver use OAST with options containing 'd' "
                     "and vrec=."),
    )


def _oasn_options(options, run_mode: RunMode) -> str:
    """The OASN option line for a run in ``run_mode``.

    The user-supplied line (or the default ``'J'``) is kept as written,
    with ``N`` (covariance) or ``R`` (replica) appended for the run mode
    when the line does not carry that character already. The order is
    kept because GETOPT takes the source directionality order from the
    first digit it meets (``unoasn22.f:719-725``), and the test is on
    characters because GETOPT reads the line character by character.
    A replica run gets no ``N``: NOIPAR — the noise
    covariance integration — runs under ``IF (CALNSE.or.trfout)``
    (``unoasn22.f:172-174``) and CALNSE comes from 'N', so the letter
    would integrate a covariance the run never returns.
    """
    user_options = options or 'J'
    letter = 'N' if run_mode == RunMode.COVARIANCE else 'R'
    if letter in set(user_options):
        return user_options
    return f'{user_options} {letter}'


def _oasn_settings(mode, *, options, integration_offset, n_wavenumbers,
                   integration_window,
                   surface_noise_level_dB, white_noise_level_dB,
                   deep_noise_level_dB, deep_source_depth,
                   discrete_sources, receiver_gains_dB, c_low_pinned,
                   c_high_pinned, replica_xmin, replica_xmax, replica_nx,
                   replica_ymin, replica_ymax, replica_ny, replica_zmin,
                   replica_zmax, replica_nz, source, receiver,
                   env) -> OASNSettings:
    """The option line for the run ``mode``, Block III's frequency
    sweep, and every value the deck is written from, resolved once on the
    projected ``env``: the phase-speed window
    (:func:`~uacpy.io.oases_writer.oases_wavenumber_bounds` for an unset
    side, refused when inverted), the deep sheet's depth
    (:func:`~uacpy.io.oases_writer.oasn_deep_source_depth`) and, on a
    REPLICA run, the replica grid
    (:func:`~uacpy.io.oases_writer.oasn_replica_ends`); with the notices of
    how the run will go: the receiver ranges OASN does not read, a replica
    depth axis scaled to a thin column and a covariance with no noise
    field. A non-uniform ``source.frequencies`` is refused here: the deck
    carries only ``FREQ1 FREQ2 NFREQ``; so is what the writer refuses on
    the deck's option line, noise sources, layers and receiver array
    (:func:`~uacpy.io.oases_writer.check_oasn_deck_inputs`), so
    ``run_settings()`` and ``validate_inputs()`` refuse it too."""
    c_low, c_low_origin, c_high, c_high_origin = resolve_phase_speed_window(
        'OASN', env, c_low_pinned=c_low_pinned, c_high_pinned=c_high_pinned,
        c_high_origin="1e8, OASES' no upper limit (oasn.tex:284-285, :479)")
    noise_field = _has_noise_field(
        surface_noise_level_dB=surface_noise_level_dB,
        white_noise_level_dB=white_noise_level_dB,
        deep_noise_level_dB=deep_noise_level_dB,
        discrete_sources=discrete_sources)
    notices = []
    # The OASN writer places a vertical array at x = y = 0;
    # receiver.ranges never reaches the deck.
    rcv_ranges = np.atleast_1d(np.asarray(receiver.ranges, dtype=float))
    if rcv_ranges.size > 1 or (rcv_ranges.size == 1
                               and rcv_ranges[0] > 0.0):
        notices.append(
            message_notice("OASN: receiver.ranges is ignored — OASN models a vertical "
                        "array at x = y = 0 (depths only). Use the replica grid "
                        "(replica_xmin/replica_xmax/...) for horizontal apertures.",
                        FallbackWarning))
    replica_knobs = [
        f"{name}={value:g}" for name, value in (
            ('replica_xmin', replica_xmin), ('replica_xmax', replica_xmax),
            ('replica_nx', replica_nx),
            ('replica_ymin', replica_ymin), ('replica_ymax', replica_ymax),
            ('replica_ny', replica_ny),
            ('replica_zmin', replica_zmin), ('replica_zmax', replica_zmax),
            ('replica_nz', replica_nz))
        if value is not None]
    if mode == RunMode.COVARIANCE and replica_knobs:
        notices.append(message_notice(
            f"OASN({', '.join(replica_knobs)}) is not used: the replica "
            f"grid is read by REPLICA runs only, and this is a COVARIANCE "
            f"run.", FallbackWarning))
    option_line = _oasn_options(options, mode)
    noise_letters = bool(set(option_line) & {'N', 'n', 'T'})
    # NOIPAR reads the deep sheet's depth DPSD only under DPLEVDB >= 0.01
    # (oasnun22.f:324-325), inside the noise block the noise letters gate.
    deep_level = OasnNoise(
        deep_noise_level_dB=deep_noise_level_dB).deck_levels()[2]
    deep_sheet_read = (noise_letters and deep_level
                       >= float(np.float32(OASN_LEVEL_DEAD_BAND_DB)))
    if deep_source_depth is not None and not deep_sheet_read:
        notices.append(message_notice(
            f"OASN(deep_source_depth={float(deep_source_depth):g}) is not "
            f"used: OASN reads the deep noise sheet's depth only when the "
            f"deep source is on, deep_noise_level_dB of at least 0.01 dB "
            f"(DPLEVDB >= 0.01, oasnun22.f:324-325), in a deck that reads "
            f"the noise block (option 'N', 'n' or 'T', unoasn22.f:173-174).",
            FallbackWarning))
    if mode == RunMode.REPLICA and noise_field and not noise_letters:
        notices.append(message_notice(
            "OASN: the noise field given is not used: a REPLICA run returns "
            "the replicas, and its deck carries no 'N', under which alone "
            "NOIPAR reads the noise block (CALNSE, unoasn22.f:172-174); run "
            "COVARIANCE for the noise covariance.", FallbackWarning))
    if mode == RunMode.REPLICA:
        # The counts the replica block carries: an unset one takes
        # OasnReplicaGrid's (uacpy guidance).
        default_z, default_x, default_y = (OasnReplicaGrid.z[2],
                                           OasnReplicaGrid.x[2],
                                           OasnReplicaGrid.y[2])
        replica_nz = default_z if replica_nz is None else replica_nz
        replica_nx = default_x if replica_nx is None else replica_nx
        replica_ny = default_y if replica_ny is None else replica_ny
        # The bounds it carries, an unset one derived as the writer
        # derives it for a direct caller.
        ((replica_zmin, replica_zmax), (replica_xmin, replica_xmax),
         (replica_ymin, replica_ymax), thin) = oasn_replica_ends(
            env.depth, (replica_zmin, replica_zmax),
            (replica_xmin, replica_xmax), (replica_ymin, replica_ymax),
            who='OASN')
        notices.append(message_notice(thin, FallbackWarning))
    if (mode == RunMode.COVARIANCE
            and not noise_field):
        # With no Block VI source the covariance is just the default
        # white-noise diagonal — 10**(-200/10) = 1e-20 per sensor with
        # zero cross terms (measured) — which reads like a computed
        # noise field but carries none.
        notices.append(
            message_notice("OASN: no noise source is configured, so the covariance "
                        "matrix is only the white-noise floor — a diagonal of 1e-20 "
                        "(the -200 dB default) with zero cross terms. Configure a "
                        "noise field on the constructor: surface_noise_level_dB=, "
                        "deep_noise_level_dB=, discrete_sources=, or an explicit "
                        "white_noise_level_dB=.", ValidityWarning))
    # The line is ``options or 'J'`` plus the run-mode letter, so only a
    # custom string can drop 'J' — and without it (or the 'j' OASN's GETOPT
    # also takes, unoasn22.f:673-675) the binary zeroes the offset and reads
    # a three-token frequency line, the same silent discard every sibling
    # model reports.
    notices.append(_offset_ignored_notice(
        'OASN', integration_offset, n_wavenumbers, option_line,
        offset_letters='Jj', auto_sampling_zeroes_offset=False))
    frequency_sweep = oases_frequency_sweep(source.frequencies, 'OASN')
    window, window_notice = resolve_integration_window(
        'OASN', integration_window, n_wavenumbers,
        'oasn.tex:357-358, :374-375')
    notices.append(window_notice)
    if (integration_window is not None and window_notice is None
            and not ('R' in option_line or 'r' in option_line
                     or (noise_letters and discrete_sources))):
        # The noise blocks read band counts, not a window (oasnun22.f:278,
        # :327); IC1/IC2 sit on the discrete-source and replica lines only
        # (oasnun22.f:421, unoasn22.f:227).
        notices.append(message_notice(
            f"OASN(integration_window={window}) has no effect: this run "
            f"writes no discrete-source or replica integration, the only "
            f"OASN blocks that carry IC1/IC2 (oasn.tex:103-105).",
            FallbackWarning))
    settings = OASNSettings(
        options=option_line,
        frequency_sweep=frequency_sweep,
        integration_offset=integration_offset,
        n_wavenumbers=n_wavenumbers,
        integration_window=window,
        surface_noise_level_dB=surface_noise_level_dB,
        white_noise_level_dB=white_noise_level_dB,
        deep_noise_level_dB=deep_noise_level_dB,
        deep_source_depth=(oasn_deep_source_depth(env.depth,
                                                  deep_source_depth)
                           if deep_sheet_read else None),
        discrete_sources=tuple(tuple(ds.items())
                               for ds in (discrete_sources or ())),
        receiver_gains_dB=receiver_gains_dB,
        c_low=float(c_low),
        c_low_origin=c_low_origin,
        c_high=float(c_high),
        c_high_origin=c_high_origin,
        replica_xmin=replica_xmin,
        replica_xmax=replica_xmax,
        replica_nx=replica_nx,
        replica_ymin=replica_ymin,
        replica_ymax=replica_ymax,
        replica_ny=replica_ny,
        replica_zmin=replica_zmin,
        replica_zmax=replica_zmax,
        replica_nz=replica_nz,
        notices=tuple(n for n in notices if n is not None),
    )
    writer_kwargs = _oasn_writer_kwargs(settings)
    check_oasn_deck_inputs(
        settings.options, env, receiver,
        noise=writer_kwargs['noise'] or OasnNoise(),
        n_wavenumbers=writer_kwargs['n_wavenumbers'],
        receiver_gains_dB=writer_kwargs['receiver_gains_dB'])
    window = tuple(n for n in (
        _oasn_scholte_notice(settings, env, receiver),
        _oasn_floor_notice(settings, env, receiver, mode)) if n is not None)
    if not window:
        return settings
    return dataclasses.replace(settings, notices=settings.notices + window)


def _oasn_source_blocks(engine, env):
    """``(kind, depths, edge, text)`` of each source block the OASN deck of
    ``engine`` integrates, in deck order: under a noise letter (``'N'``,
    ``'n'``, ``'T'``) the ``'surface'`` sheet when its level is past the
    dead band (``λ/30`` under the surface, ``oasnun22.f:513-515``, at depth
    0 here), the ``'deep'`` sheet when its level is past it too (at the
    sheet's depth), the ``'discrete'`` sources (at theirs); under ``'R'`` or
    ``'r'`` the ``'replica'`` points (the replica grid's depths). ``edge``
    is the slowest phase speed (m/s) the block's integral reaches and
    ``text`` its statement:

    * The surface- and deep-noise blocks integrate in slowness up to
      ``1/CMINN`` (``oasnun22.f:284``, ``:333``; a single band, ``:310``,
      ``:355``): their edge is ``c_low`` at every frequency.
    * The discrete-source block's edge is AUTSMN's or a pinned ``c_low``
      (:func:`~uacpy.models.oases._sampling.oasn_discrete_integration_edge`), on
      the first record, the farthest source
      (``_oasn_discrete_sources_farthest_first``).
    * The replica block's edge is ``c_low`` under a pinned count
      (``unoasn22.f:243-244``). Under automatic sampling AUTSMN reads a
      range minimum, ``rmins``, the program never sets before its ``MIN``
      (``unoasn22.f:233-234``), so its edge is not known: ``None``."""
    letters = set(engine.options)
    blocks = []
    noise = (f"c_low = {engine.c_low:.1f} m/s, the slowness edge of the "
             f"{{}}-noise integration (oasnun22.f:{{}})")
    if letters & {'N', 'n', 'T'}:
        dead_band = float(np.float32(OASN_LEVEL_DEAD_BAND_DB))
        surface, _white, deep = _oasn_writer_kwargs(engine)['noise'] \
            .deck_levels()
        if abs(surface) >= dead_band:
            blocks.append(('surface', [0.0], engine.c_low,
                           noise.format('surface', 284)))
        if deep >= dead_band:
            blocks.append(('deep', [engine.deep_source_depth], engine.c_low,
                           noise.format('deep', 333)))
        if engine.discrete_sources:
            sources = [dict(ds) for ds in engine.discrete_sources]
            first = max(sources, key=lambda ds: float(np.hypot(
                float(ds['x']), float(ds.get('y', 0.0)))))
            edge, text = oasn_discrete_integration_edge(
                engine.c_low, engine.c_high,
                automatic=engine.n_wavenumbers is None,
                frequency=0.5 * (engine.frequency_sweep[0]
                                 + engine.frequency_sweep[1]),
                first_range=float(np.hypot(float(first['x']),
                                           float(first.get('y', 0.0)))))
            blocks.append(('discrete', [float(ds['depth']) for ds in sources],
                           edge, text))
    if letters & {'R', 'r'}:
        (zmin, zmax), _x, _y, _thin = oasn_replica_ends(
            env.depth, (engine.replica_zmin, engine.replica_zmax),
            (engine.replica_xmin, engine.replica_xmax),
            (engine.replica_ymin, engine.replica_ymax), who='OASN')
        nz = (OasnReplicaGrid.z[2] if engine.replica_nz is None
              else engine.replica_nz)
        pinned = engine.n_wavenumbers is not None
        blocks.append((
            'replica', list(np.linspace(zmin, zmax, int(nz))),
            engine.c_low if pinned else None,
            f"c_low = {engine.c_low:.1f} m/s with a pinned n_wavenumbers, "
            f"the replica integration (unoasn22.f:243-244)" if pinned
            else None))
    return blocks


#: How the propagation-floor notice names a source of each OASN block, and
#: states the block's edge when it is ``c_low`` itself.
_OASN_SOURCE_NAMES = {'surface': 'the surface-noise sheet',
                      'deep': 'the deep-noise sheet',
                      'discrete': 'a discrete source',
                      'replica': 'a replica point'}
_OASN_C_LOW_EDGES = {
    'surface': "the slowness edge of the surface-noise integration "
               "(oasnun22.f:284)",
    'deep': "the slowness edge of the deep-noise integration "
            "(oasnun22.f:333)",
    'discrete': "the floor of the discrete-source integration under a "
                "pinned n_wavenumbers (oasnun22.f:436-437)",
    'replica': "the floor of the replica integration under a pinned "
               "n_wavenumbers (unoasn22.f:243-244)"}


def _oasn_floor_notice(engine, env, receiver, run_mode):
    """The notice of an OASN run with a source block whose integral reaches
    a phase speed above the propagation floor of the block's sources and
    the receivers (:func:`~uacpy.models._window.c_low_floor_notice`), on
    the edge of each block (:func:`_oasn_source_blocks`), in deck order,
    the first that does; ``None`` when none does, and for a deck with no
    source, whose covariance is the white noise alone. The discrete-source
    block's automatic sampling runs past ``2πf/c_low`` to AUTSMN's ``CMIND``
    under a Hann taper to zero (its ``IC2`` the taper's start, ``ICW2``,
    ``oasnun22.f:767-768``; CALIN3, ``oaseun31.f:2157-2158``), as OAST's
    does, and the notice reads that taper's weight
    (:func:`~uacpy.models._window.taper_weight`); a replica block under
    automatic sampling, whose edge is not known, is not read."""
    for kind, depths, edge, _text in _oasn_source_blocks(engine, env):
        if edge is None:
            continue
        extended = not edge == engine.c_low
        notice = c_low_floor_notice(
            env, SimpleNamespace(depths=np.asarray(depths, dtype=float)),
            receiver, engine.c_low, run_mode=run_mode, model_name='OASN',
            spectrum='wavenumbers',
            source_names=[_OASN_SOURCE_NAMES[kind]] * len(depths),
            taper_end=edge if extended else None,
            edge_text=(
                "AUTSMN's CMIND: oasnun22.f:422-447, :767-768; CALIN3, "
                "oaseun31.f:2157-2158" if extended
                else _OASN_C_LOW_EDGES[kind]),
            unset_text=" (0.90 × the slowest wave of the problem)")
        if notice is not None:
            return notice
    return None


def _oasn_scholte_notice(engine, env, receiver):
    """The Scholte-wave notice of one OASN run
    (:func:`~uacpy.models._window.scholte_wave_notice`), on the edge of each
    wavenumber integration its deck carries (:func:`_oasn_source_blocks`),
    in deck order, the first that leaves a wave out or tapers it under
    :data:`~uacpy.models._window.TAPER_WEIGHT_FLOOR`; ``None`` when none
    does. The noise blocks' sources are the receivers' reach and, for the
    deep block, its sheet; a replica block under automatic sampling, whose
    edge is not known, says nothing. The frequency is the band's lowest,
    FREQ1, the longest wavelength."""
    freq1 = engine.frequency_sweep[0]
    remediation = ("Leave c_low unset (its derived value sits under every "
                   "Scholte wave) or pass c_low below the wave speed to "
                   "include it.")
    for kind, depths, edge, text in _oasn_source_blocks(engine, env):
        if edge is None:
            continue
        notice = scholte_wave_notice(
            env, SimpleNamespace(depths=np.asarray(
                [] if kind == 'surface' else depths, dtype=float)),
            receiver, edge, freq1, model_name='OASN', edge_text=text,
            remediation=remediation,
            taper_start=(engine.c_low if not edge == engine.c_low
                         else None))
        if notice is not None:
            return notice
    return None


def _oasn_writer_kwargs(engine: OASNSettings) -> dict:
    """The writer's keywords from the resolved settings: the noise field
    (when the option line carries a letter under which OASN reads it,
    ``unoasn22.f:172-174``) and the replica grid as the writer's records
    (metres throughout; the writer converts x/y to the km the deck holds;
    the counts of a COVARIANCE run, which no record carries, take the
    grid's defaults). The phase-speed bounds
    apply identically to the noise, discrete-source and replica
    integrations."""
    def floats(*values):
        return tuple(None if v is None else float(v) for v in values)

    def count(value, default):
        return default if value is None else value

    noise_block = bool(set(engine.options) & {'N', 'n', 'T'})
    return {
        'integration_offset': engine.integration_offset,
        'n_wavenumbers': engine.n_wavenumbers,
        'integration_window': engine.integration_window,
        'receiver_gains_dB': engine.receiver_gains_dB,
        'noise': None if not noise_block else OasnNoise(
            surface_noise_level_dB=engine.surface_noise_level_dB,
            white_noise_level_dB=engine.white_noise_level_dB,
            deep_noise_level_dB=engine.deep_noise_level_dB,
            deep_source_depth=engine.deep_source_depth,
            discrete_sources=tuple(dict(ds)
                                   for ds in engine.discrete_sources),
            c_low=engine.c_low, c_high=engine.c_high,
            c_low_discrete=engine.c_low, c_high_discrete=engine.c_high,
        ),
        'replica': OasnReplicaGrid(
            z=(engine.replica_zmin, engine.replica_zmax,
               count(engine.replica_nz, OasnReplicaGrid.z[2])),
            x=floats(engine.replica_xmin, engine.replica_xmax)
            + (count(engine.replica_nx, OasnReplicaGrid.x[2]),),
            y=floats(engine.replica_ymin, engine.replica_ymax)
            + (count(engine.replica_ny, OasnReplicaGrid.y[2]),),
            c_low=engine.c_low, c_high=engine.c_high,
        ),
    }


def _write_oasn_deck(deck: Path, inputs, name: str) -> None:
    """The OASN deck at ``deck``, written by
    :func:`~uacpy.io.oases_writer.write_oasn_input` from the settings
    ``inputs`` carries; ``name`` is the model the water-absorption
    notice names."""
    engine = inputs.settings.engine
    freq_min, freq_max, n_freq = engine.frequency_sweep
    _warn_if_water_ac_extrapolates(
        name, inputs.env, np.linspace(freq_min, freq_max, int(n_freq)),
        water_ac_anchor_frequency(inputs.env, freq_min, freq_max))
    write_oasn_input(
        filepath=deck,
        env=inputs.env,
        source=inputs.source,
        receiver=inputs.receiver,
        options=engine.options,
        **_oasn_writer_kwargs(engine),
    )


class OASN(OASES):
    """Array noise covariance and replica fields: the OASES program OASN.

    ``run`` returns a :class:`~uacpy.Covariance` in Pa^2/Hz (``COVARIANCE``) or
    :class:`~uacpy.Replicas` of complex pressure for a unit source, travelling-wave
    phase convention (``REPLICA``), for a vertical array at ``x = y = 0``.

    Parameters
    ----------
    executable : str or Path, optional
        The ``oasn`` binary, made absolute at construction. Default is None: the
        installed one.
    options : str, optional
        Raw option line, order kept, the run mode's ``'N'`` or ``'R'`` appended
        when missing. Default is None: ``'J'`` and that letter.
    surface_noise_level_dB : float, optional
        Surface noise source level, dB re 1 uPa^2/Hz, off under 0.01 in
        magnitude, negative refused; needs a vacuum or air surface. Default is
        0.0.
    white_noise_level_dB : float, optional
        Uncorrelated noise per hydrophone, dB re 1 uPa^2/Hz, added to the
        diagonal (no gain applied). Default is None: -200 dB, nil.
    deep_noise_level_dB : float, optional
        Deep noise sheet level, dB re 1 uPa^2/Hz; on above 0.01, off at or
        below it. Default is 0.0.
    deep_source_depth : float, optional
        Depth of the deep noise sheet, m; read only with that source on.
        Default is None: half the water depth.
    discrete_sources : list of dict, optional
        Point sources: ``'depth'``, ``'x'`` (m) and ``'level_dB'`` (dB, at
        least 0) required, ``'y'`` (m) 0 when missing. Default is None: none.
    receiver_gains_dB : float or array_like, optional
        Element gain, dB, one for all or one per element; not applied to the
        white noise. Default is None: 0 dB.
    replica_xmin : float, optional
        First x of the replica grid, m. Default is None: 100.
    replica_xmax : float, optional
        Last x of the replica grid, m. Default is None: 10000.
    replica_nx : int, optional
        Replica points in x, at least 1. Default is None: 50.
    replica_ymin : float, optional
        First y of the replica grid, m. Default is None: 0.
    replica_ymax : float, optional
        Last y of the replica grid, m. Default is None: 0.
    replica_ny : int, optional
        Replica points in y, at least 1. Default is None: 1.
    replica_zmin : float, optional
        First depth of the replica grid, m. Default is None: 10, scaled to a
        column of 20 m or less.
    replica_zmax : float, optional
        Last depth of the replica grid, m. Default is None: the water depth
        less 10, scaled likewise.
    replica_nz : int, optional
        Replica points in depth, at least 1. Default is None: 20.
    c_low : float, optional
        Lowest phase speed of the noise and replica integrations, m/s. Default
        is None: 0.90 x the slowest wave, shear and Scholte waves included.
    c_high : float, optional
        Highest phase speed of those integrations, m/s, above ``c_low``.
        Default is None: 1e8.
    integration_offset : float, optional
        Contour offset, dB per wavelength; below 1e-10 OASES applies its own,
        ``60 c (1/c_min - 1/c_max) / N_k``. Default is 0.0.
    n_wavenumbers : int, optional
        Samples of the replica and discrete-source integrations, at most 65536;
        the noise bands take ``n``, ``n``, ``max(1, n // 4)``. Default is None:
        automatic; noise bands 1600/63836/100 (surface), 400/400/100 (deep).
    integration_window : (int, int), optional
        ``(IC1, IC2)`` of the discrete-source and replica integrations, ``1 <=
        IC1 <= IC2 <= n_wavenumbers``. Default is None: the whole window.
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
        ``knob.not_positive``, ``knob.not_a_whole_count``, ``knob.not_boolean``,
        ``c_low.not_below_c_high``, ``wavenumbers.above_bound``,
        ``integration_window.out_of_bounds``, ``noise_level.negative``,
        ``discrete_sources.missing_key``, ``discrete_sources.unknown_key``,
        ``discrete_sources.too_many``, ``replica_grid.too_many_points``; at
        run, ``surface_noise.needs_vacuum_or_air``,
        ``noise.without_noise_option``, ``receiver_gains.wrong_count``,
        ``source.multiple_depths``, and the shared deck refusals of
        :class:`OASES`. Without a code: a raw ``options`` with ``'d'`` or
        ``'D'``, a fixed 15 m/s Doppler.
    UnsupportedFeatureError
        ``feature.unsupported``, at run: a line Source.
    ExecutableNotFoundError
        ``executable.not_found``: the binary missing or not executable.
    ModelExecutionError
        The binary fails, writes no output or exceeds ``timeout``.

    Warns
    -----
    FallbackWarning
        A feature collapsed; ``receiver.ranges`` (not read); replica knobs on a
        ``COVARIANCE`` run, a noise field on a ``REPLICA`` run;
        ``deep_source_depth`` with the deep source off; replica depth ends
        scaled to a thin column; an ``integration_window`` or
        ``integration_offset`` that has no effect.
    ValidityWarning
        No noise source, so the covariance is the white-noise floor; ``c_low``
        above the slowest speed at a source and at a receiver.
    NumericsWarning
        A noise band of fewer than 10 discrete samples; an integration edge
        above a Scholte wave near the geometry; the water absorption held
        linear in frequency across a band.

    See Also
    --------
    OASS : The covariance of a reverberant field.
    OASES : The knobs and refusals every program shares.
    uacpy.Covariance : The ``COVARIANCE`` result.
    uacpy.Replicas : The ``REPLICA`` result.

    Notes
    -----
    Noise levels and discrete-source levels are not on one scale: a surface
    noise field can outweigh a discrete source the numbers suggest is louder.
    A deep-noise run without surface noise reads 10 log10(c/f) dB high.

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
    ...                           ranges=[0.0])
    >>> oasn = uacpy.OASN(surface_noise_level_dB=40.0)
    >>> oasn.run_settings(env, source, receiver).engine.options
    'J N'
    """

    # Declarative metadata (see PropagationModel / ModelSpec). OASN:
    # range-independent covariance / replica field; multi-layer bottom
    # honoured. Single spectral solve per frequency → mean SSP / median column.
    spec = ModelSpec(
        modes=(RunMode.COVARIANCE, RunMode.REPLICA),
        # A rough interface is column 7 (RG) of the layer record
        # (oaseun31.f:54).
        supports={'layered_bottom', 'elastic_media',
                  'rough_surface', 'rough_bottom'},
        # Point sources only: OASN has no line-source geometry, its 'P'
        # option selects noise-intensity plots (unoasn22.f:655).
        source_types=frozenset({'point'}),
        traits=_OASES_TRAITS,
    )
    provenance_id = 'oases'
    _BINARIES = MappingProxyType({'oasn': _oases_binary('oasn2_bin')})
    # The replicas are pressure in the travelling-wave convention once
    # _to_result negates OASN's normal stress; a covariance has no phase.
    outputs = MappingProxyType({
        RunMode.COVARIANCE: OutputSpec('Covariance'),
        RunMode.REPLICA: OutputSpec(
            'Replicas',
            phase_reference=PhaseReference.TRAVELLING_WAVE.value),
    })

    def __init__(
        self,
        *,
        executable: Optional[Path] = None,
        # Output / option control
        options: Optional[str] = None,
        # Noise field (Block VI): broad-area sources expressed as
        # spectral levels (dB re 1 µPa²/Hz) at three depths.
        surface_noise_level_dB: float = 0.0,
        white_noise_level_dB: Optional[float] = None,
        deep_noise_level_dB: float = 0.0,
        deep_source_depth: Optional[float] = None,
        # Discrete (point) sources — list of dicts; each may carry
        # 'depth' (m), 'x' (m), 'y' (m), 'level_dB' (dB).
        discrete_sources: Optional[list] = None,
        # Array element gains (the receiver records' GAIN column), dB.
        receiver_gains_dB: Optional[np.ndarray] = None,
        # Replica candidate-position grid (Block X). x/y/z in metres on
        # the public API, converted to km at write time. ``None`` takes
        # uacpy's defaults, resolved in stage 3 (10 / depth-10 in z, 100 /
        # 10000 in x, 0 / 0 in y; counts 20 / 50 / 1); OASN itself has
        # none.
        replica_xmin: Optional[float] = None,
        replica_xmax: Optional[float] = None,
        replica_nx: Optional[int] = None,
        replica_ymin: Optional[float] = None,
        replica_ymax: Optional[float] = None,
        replica_ny: Optional[int] = None,
        replica_zmin: Optional[float] = None,
        replica_zmax: Optional[float] = None,
        replica_nz: Optional[int] = None,
        # Phase-speed bounds for the wavenumber integrations (m/s).
        # Applied identically to OASN Block VIII (noise / discrete
        # sources) and Block X (replica generator). ``None`` → stage 3
        # derives default_c_low(env) (c_low) and 1e8 (c_high).
        c_low: Optional[float] = None,
        c_high: Optional[float] = None,
        # Wavenumber-axis sampling.
        integration_offset: float = OASN_INTEGRATION_OFFSET,
        n_wavenumbers: Optional[int] = None,
        integration_window: Optional[Tuple[int, int]] = None,
        use_tmpfs: bool = False,
        verbose: Union[bool, str] = False,
        work_dir: Optional[Path] = None,
        cleanup: Optional[bool] = None,
        timeout: Optional[float] = DEFAULT_RUN_TIMEOUT,
        collapse: Optional[Dict[str, str]] = None,
    ):
        super().__init__(**_host_options(locals()))
        self.options = options
        self.surface_noise_level_dB = float(surface_noise_level_dB)
        # None means "no white noise": the writer maps it to the -200 dB
        # level whose linear power is numerically nil (OASES itself has no
        # off switch for the diagonal term).
        self.white_noise_level_dB = (
            float(white_noise_level_dB) if white_noise_level_dB is not None else None
        )
        self.deep_noise_level_dB = float(deep_noise_level_dB)
        self.deep_source_depth = (
            float(deep_source_depth) if deep_source_depth is not None else None
        )
        self.discrete_sources = list(discrete_sources) if discrete_sources else None
        self.receiver_gains_dB = (
            np.asarray(receiver_gains_dB, dtype=float)
            if receiver_gains_dB is not None else None
        )
        # OASN reads the replica grid's counts NSRCZ / NSRCX / NSRCY as
        # INTEGER point counts (unoasn22.f:184-186), so a pinned count is a
        # whole number >= 1; ``None`` takes the default on a REPLICA run.
        for axis, count in (('x', replica_nx), ('y', replica_ny),
                            ('z', replica_nz)):
            if count is not None:
                whole_count(f'OASN: replica_n{axis}', count, 1)
        self.replica_xmin = replica_xmin
        self.replica_xmax = replica_xmax
        self.replica_nx = replica_nx
        self.replica_ymin = replica_ymin
        self.replica_ymax = replica_ymax
        self.replica_ny = replica_ny
        self.replica_zmin = replica_zmin
        self.replica_zmax = replica_zmax
        self.replica_nz = replica_nz
        self.c_low = float(c_low) if c_low is not None else None
        self.c_high = float(c_high) if c_high is not None else None
        self.integration_offset = float(integration_offset)
        self.n_wavenumbers = n_wavenumbers
        # The discrete-source and replica lines' IC1/IC2, stored as given
        # (checked by _check_knobs).
        self.integration_window = integration_window
        if self.n_wavenumbers is not None:
            # On OASN a pinned NW is not just a density knob: it also sets the
            # INTEGRATION WINDOW. Automatic sampling calls AUTSMN
            # (oasnun22.f:432), which takes DK = 2*pi/(3*RMAX) from the replica
            # grid's far edge (:1693) and returns IC1/IC2 bracketing the
            # propagating band [2*pi*f/C2, 2*pi*f/C1] with 10% margins
            # (:1701-1712); the deck writer emits ``NW 1 NW`` for a pinned
            # count, and :438-440 takes ICUT1=1, ICUT2=NW verbatim, so the
            # pinned deck integrates the whole window, its NW samples placed
            # equidistantly between the wavenumbers of CMAX and CMIN
            # (doc/oast.tex:522-526). The manual offers automatic sampling as
            # the way to a correct answer "without the usual convergence
            # testing" (doc/oast.tex:543-546), so a pinned count needs that
            # test. Said at info level, as OAST, OASP and OASSP say it
            # (``_programs._pinned_count_note``): a routine note about the
            # user's choice, which the value reaches the deck as given.
            self._log(
                f"OASN(n_wavenumbers={self.n_wavenumbers}): a pinned wavenumber "
                f"count spreads its samples equidistantly over the whole "
                f"wavenumber window set by c_low and c_high and integrates "
                f"all of it (ICUT1=1, ICUT2=NW), where automatic sampling "
                f"(n_wavenumbers=None) sets the step from the replica grid's "
                f"far edge and tapers at the phase-speed bounds. The OASES "
                f"manual leaves a manual sampling to the usual convergence "
                f"test: double n_wavenumbers until the replica and covariance "
                f"levels stop changing.")
        # OASN's deck has no range-axis or receiver-velocity field: it emits
        # covariance matrices and replicas, not TL-vs-range, so OAST's
        # rmin / rmax / vrec are not knobs here. ``unoasn22.f``
        # recognises a 'D'/'d' option and carries a ``vrec`` variable
        # (:702-704, defaulted to 15.0 m/s at :762) that nothing reads from
        # the input file. The option letter sets ``doppler=.true.``, and
        # CALIN3 — which OASN integrates through (oasnun22.f:604) — then
        # shifts every wavenumber sample's frequency by real(wvno)*vrec/(2*pi)
        # at that fixed 15 m/s (oaseun31.f:2030-2041), a moving-array problem
        # uacpy cannot configure; _reject_doppler_letter refuses it.
        self._check_knobs()

        # Run modes and capability flags come from the
        # class-level ``spec`` (applied by PropagationModel.__init__).
        self._exe = self._resolve_executable(
            executable, lambda: self._find_binary('oasn'),
        )

    def _check_knobs(self) -> None:
        """Refuse a raw option line carrying the Doppler letter
        (:func:`_reject_doppler_letter`), a pinned phase-speed window that is
        not positive or not ordered
        (:func:`~uacpy.models._window.check_pinned_window`), and a noise or
        replica-grid knob the
        deck's records cannot carry, by the knob's own name: a negative
        ``surface_noise_level_dB`` (read as a spectrum-file unit number, past
        the dead band OASN tests at single precision,
        :meth:`OasnNoise.deck_levels`), a ``discrete_sources`` list OASN
        cannot read, and a ``replica_nz``/``replica_nx``/``replica_ny``
        past NSMAX — the writer's
        own rules (:func:`~uacpy.io.oases_writer._check_oasn_noise_level`,
        ``_check_oasn_discrete_sources``, ``_check_oasn_replica_counts``).
        Run at construction and again by every run
        (:meth:`_validate_engine`), since the attributes can be reassigned
        in between."""
        _reject_doppler_letter(self.options)
        check_n_wavenumbers('OASN', self.n_wavenumbers, power_of_two=False)
        check_pinned_window('OASN', c_low=self.c_low, c_high=self.c_high)
        refuse_unusable_integration_window('OASN', self.integration_window,
                                           self.n_wavenumbers)
        _check_oasn_noise_level(
            'surface_noise_level_dB',
            OasnNoise(surface_noise_level_dB=self.surface_noise_level_dB).deck_levels()[0],
            dead_band=OASN_LEVEL_DEAD_BAND_DB, who='OASN')
        _check_oasn_discrete_sources(self.discrete_sources or (), who='OASN')
        _check_oasn_replica_counts(
            {'z': self.replica_nz, 'x': self.replica_nx, 'y': self.replica_ny},
            who='OASN', label='replica_n{axis}={n}',
            parameter='replica_n{axis}')

    def _resolve_engine_settings(self, env, source, receiver, settings, *,
                                 given_env, request=None) -> 'OASNSettings':
        """Stage 3: :func:`_oasn_settings` for this model's knobs."""
        return _oasn_settings(
            settings.run_mode, options=self.options,
            integration_offset=self.integration_offset,
            n_wavenumbers=self.n_wavenumbers,
            integration_window=self.integration_window,
            surface_noise_level_dB=self.surface_noise_level_dB,
            white_noise_level_dB=self.white_noise_level_dB,
            deep_noise_level_dB=self.deep_noise_level_dB,
            deep_source_depth=self.deep_source_depth,
            discrete_sources=self.discrete_sources,
            receiver_gains_dB=self.receiver_gains_dB,
            c_low_pinned=self.c_low, c_high_pinned=self.c_high,
            replica_xmin=self.replica_xmin, replica_xmax=self.replica_xmax,
            replica_nx=self.replica_nx,
            replica_ymin=self.replica_ymin, replica_ymax=self.replica_ymax,
            replica_ny=self.replica_ny,
            replica_zmin=self.replica_zmin, replica_zmax=self.replica_zmax,
            replica_nz=self.replica_nz,
            source=source, receiver=receiver, env=env)

    def _write_input(self, inputs) -> Path:
        """Stage 4: the OASN deck (:func:`_write_oasn_deck`)."""
        deck = inputs.work_dir / f'{_OASN_BASE_NAME}.dat'
        self._log(f"Writing OASN input file: {deck} "
                  f"(options={inputs.settings.engine.options})")
        _write_oasn_deck(deck, inputs, self.model_name)
        return deck

    def _launch(self, inputs, deck: Path) -> None:
        """Stage 4: run ``oasn`` on the deck, and refuse a run that wrote
        no covariance (``.xsm``, COVARIANCE) or no replicas (``.rpo``,
        REPLICA), quoting the binary's streams. FOR016 and FOR014 are always
        set (:func:`_oases_subprocess_env`), so each output can only appear
        under its own name."""
        proc = self._execute(deck.stem, inputs.work_dir)
        if inputs.settings.run_mode == RunMode.COVARIANCE:
            require_output(
                self.model_name, [inputs.work_dir / f'{deck.stem}.xsm'],
                what='a covariance file', process=proc,
            )
            return
        require_output(
            self.model_name, [inputs.work_dir / f'{deck.stem}.rpo'],
            what='a replica file',
            process=proc,
            hint=('Set the replica grid via OASN(replica_xmin=…, replica_xmax=…, replica_nx=…, '
                  'replica_zmin=…, replica_zmax=…, replica_nz=…) on the constructor.'),
        )

    def _read_output(self, inputs, deck: Path):
        """Stage 4: the ``.xsm`` covariance
        (:func:`~uacpy.io.oases_reader.read_oasn_covariance`, the array
        elements placed at the receiver depths) or the ``.rpo`` replicas
        (:func:`~uacpy.io.oases_reader.read_oasn_replicas`, every grid axis
        in metres)."""
        if inputs.settings.run_mode == RunMode.COVARIANCE:
            cov_path = inputs.work_dir / f'{deck.stem}.xsm'
            self._log(f"Reading OASN covariance file: {cov_path}")
            return read_oasn_covariance(
                cov_path, receiver_depths=inputs.receiver.depths)
        rep_path = inputs.work_dir / f'{deck.stem}.rpo'
        self._log(f"Reading OASN replica file: {rep_path}")
        return read_oasn_replicas(rep_path)

    def _to_result(self, inputs, deck: Path, raw):
        """Stage 5: the :class:`Covariance` or :class:`Replicas` as the
        run's own.

        The covariance is the ``.xsm``'s linear power, µPa²/Hz in the
        reference of the deck's noise levels, times
        ``REFERENCE_PRESSURE_WATER**2``: Pa²/Hz, computed in float64 and
        stored in the file's own dtype, with ``Covariance.unit`` stating
        it. The header's noise levels (``surface_noise_level_dB``,
        ``white_noise_level_dB``, dB re 1 µPa²/Hz) stay in its ``metadata``.

        The replicas are OASN's field parameter 'N', the normal stress
        ``σ_zz``, which in a fluid is ``-p``; they are negated here to
        pressure — the sign rule OASP applies to its ``.trf``
        (:func:`~uacpy.io._parsers.oasp_trf_pressure`) — and
        tagged with the travelling-wave phase convention of
        ``inputs.settings.output``. Measured against Scooter at the same
        geometry, the raw replicas sit at arg -180° ± 2° from its pressure.
        """
        settings = inputs.settings
        if settings.run_mode == RunMode.COVARIANCE:
            header = raw.metadata or {}
            levels = {key: header[key]
                      for key in ('surface_noise_level_dB', 'white_noise_level_dB')
                      if key in header}
            raw.covariance = np.multiply(
                raw.covariance, REFERENCE_PRESSURE_WATER ** 2,
                dtype=np.complex128).astype(raw.covariance.dtype)
            raw.unit = 'Pa²/Hz'
            result = self._stamp_file_result(raw, inputs.source,
                                             backend='oasn', **levels)
            primary = (('xsm_file', '.xsm'),)
        else:
            raw.replicas = -raw.replicas
            result = self._stamp_file_result(raw, inputs.source,
                                             backend='oasn')
            result.phase_reference = PhaseReference(
                settings.output.phase_reference)
            primary = (('rpo_file', '.rpo'),)
        attach_output_paths(result, inputs.work_dir, deck.stem,
                            primary_files=primary, cleanup=self.cleanup)
        return result

    # ``compute_covariance`` / ``compute_replicas`` come from the base class
    # (RunMode.COVARIANCE / RunMode.REPLICA dispatch).

    # Mirrors third_party/oases/bin/oasn: replica vectors on unit 14,
    # covariance on unit 16 (oasmun21_bin.f:335 reads FOR016 back), and the
    # unit-26 echo of the array and noise levels INPRCV opens at
    # oasnun22.f:37.
    _FOR_FILES = {
        'FOR014': 'rpo',
        'FOR016': 'xsm',
        'FOR026': 'chk',
    }
    # Every unit above is env-assigned, so the outputs always land on the
    # base_name suffixes (a replica run additionally leaves .021 behind).
    _OUTPUT_SUFFIXES = ('.xsm', '.rpo', '.plt', '.plp', '.chk', '.021')
    # A replica run dumps every replica vector as per-receiver ASCII to
    # unit 92 with a plain WRITE and no OPFILW — a debug block whose guard
    # is commented out (oasmun21_bin.f:157-162) — so a bare fort.92 stays
    # behind in the work dir.
    _OUTPUT_FORT_FILES = ('fort.92',)
