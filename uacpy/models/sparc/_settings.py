"""The settings record one :class:`~uacpy.models.sparc.SPARC` run
resolves before it launches."""

from dataclasses import dataclass
from typing import Optional, Tuple

from uacpy.core.run_settings import EngineSettings


@dataclass(frozen=True, eq=False)
class SparcSettings(EngineSettings):
    """The settings one :class:`SPARC` run resolved, before launching:
    ``SPARC().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the trace it produced.

    Attributes
    ----------
    pulse_type : str
        The deck's 4-character pulse code. Unpinned, ``'FN+B'`` marches the
        run's ``source_waveform`` (staged as ``STSFIL``) and ``'PN+B'`` the
        canned wavelet when the run was handed no waveform.
    pulse_type_origin : str
        Where ``pulse_type`` came from.
    fc : float
        The deck's header frequency (Hz), ``SPARC(fc=…)``
        when set, else the centre of the Source's frequencies, or of the
        pulse band beside a Source without frequencies
        (:func:`~uacpy.models.sparc._pulse.resolve_fc`): the
        frequency the seabed and volume attenuation are converted at
        (``sparc.f90:96-97``) and the frequency ``F`` a canned pulse is
        built on (``sparc.f90:525``, ``tslib/cans.f90``).
    fc_origin : str
        Where ``fc`` came from: the knob, the centre of the
        Source's frequencies, the source frequency, or the centre of the
        pulse band.
    freq_min, freq_max : float
        The pulse band (Hz) the deck carries: ``sparc.f90:111-116`` spans
        the wavenumbers ``[2π freq_min / c_high, 2π freq_max / c_low]`` from it.
    freq_min_origin, freq_max_origin : str
        Where each band edge came from: the Source's frequencies,
        the base rule's band of the marched waveform padded to the ``time_max``
        record (its -40 dB support, its lowest bin above DC, or the cost
        limit of a hard-edged pulse), or a canned pulse's spectral support
        ``[0, m·F]`` as ``tslib/cans.f90`` states it for its shape.
    time_max : float
        The end (s) of the ``[0, time_max]`` output window.
    time_max_origin : str
        Where ``time_max`` came from: ``run(output_duration=)``, or
        ``ARRIVALS_RECORD_FACTOR`` × the record from emission to the
        farthest receiver's arrival at the pinned ``window_sound_speed`` or
        at the slowest SSP speed, plus the pulse.
    window_sound_speed : float or None
        The speed (m/s) the automatic ``time_max`` was sized at: the
        constructor's, else the slowest speed in ``env.ssp``
        (:func:`~uacpy.models.sparc._plan.profile_speed_bounds`); ``None``
        when ``run(output_duration=)`` set ``time_max``.
    n_time_samples : int
        The output time samples over ``[0, time_max]``: the least count with
        more than eight per period at ``freq_max`` (Jensen et al., Sect.
        8.2.1.3).
    rmax : float
        The deck's ``RMax`` (m); it sets the wavenumber step: the farthest
        receiver range times a pinned ``rmax_factor``, else that range plus
        ``1.2 × c_fast × time_max``, which keeps the range replica out of
        the record.
    rmax_factor : float
        ``rmax`` over the farthest receiver range.
    rmax_factor_origin : str
        Where ``rmax`` came from: the constructor or the default rule.
    c_low, c_high : float
        The phase-speed bounds (m/s) the deck carries.
    c_low_origin, c_high_origin : str
        Where each bound came from: the constructor, or the rule that
        derived it from the environment.
    n_wavenumbers : int
        The wavenumbers ``sparc.f90:116`` marches.
    n_mesh : tuple of int
        The mesh the deck asks for, one count per medium: the pinned
        count(s), or each sized at 20 points per wavelength at
        ``freq_max``.
    interp_ssp : str
        The SSP interpolation the deck carries: the constructor's, or for
        ``None`` ``'linear'``, the single-profile decks' rule
        (:func:`~uacpy.io.oalib_writer.single_profile_ssp_interp`).
    output_mode : str
        ``'horizontal'``, ``'vertical'`` or ``'snapshot'`` (the deck carries
        its ``TopOpt(5:5)`` letter).
    run_bases : tuple of str
        The deck root of each binary launch, in launch order: one per
        receiver depth (``'horizontal'``), one per receiver range
        (``'vertical'``), or one (``'snapshot'``).
    march_start, courant_factor : float
        The deck's ``TSTART`` and Courant factor.
    consistent_mass, implicitness, convection_velocity : float
        The deck's ``ALPHA``, ``BETA`` and ``V`` (m/s), ``sparc.f90:161-168``:
        the constructor's, or ``0.0`` each when unset.
    sts_samples : int
        The waveform samples ``STSFIL`` carries (``0``: a canned pulse).
    sts_rows : int
        The rows ``STSFIL`` is written with: the samples, zero-padded to a
        power of two when the pulse is band-passed.
    notices : tuple of Notice
        One per condition of these settings the run warns about: its
        short ``note`` and the ``message`` ``run`` and ``run_settings``
        announce (``validate_inputs`` announces nothing).
    """

    pulse_type: str
    pulse_type_origin: str
    fc: float
    fc_origin: str
    freq_min: float
    freq_max: float
    freq_min_origin: str
    freq_max_origin: str
    time_max: float
    time_max_origin: str
    window_sound_speed: Optional[float]
    n_time_samples: int
    rmax: float
    rmax_factor: float
    rmax_factor_origin: str
    c_low: float
    c_high: float
    c_low_origin: str
    c_high_origin: str
    n_wavenumbers: int
    n_mesh: Tuple[int, ...]
    interp_ssp: str
    output_mode: str
    run_bases: Tuple[str, ...]
    march_start: float
    courant_factor: float
    consistent_mass: float
    implicitness: float
    convection_velocity: float
    sts_samples: int
    sts_rows: int

    def __post_init__(self):
        # A list (the to_dict form) is stored as the tuple a frozen record
        # holds.
        object.__setattr__(self, 'n_mesh',
                           tuple(int(n) for n in self.n_mesh))
        object.__setattr__(self, 'run_bases', tuple(self.run_bases))
        super().__post_init__()
