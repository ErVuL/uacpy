"""The settings record one :class:`~uacpy.models.bellhop.Bellhop` run
resolves before it launches, and the values its ``band_origin`` takes for a
band the caller chose."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from uacpy.core.run_settings import (
    EngineSettings, RunMode, RunSettings, _DerivativeLimits,
)
from uacpy.models.bellhop._tables import _RUN_MODE_TO_INFLUENCE_LETTER

#: ``BellhopSettings.band_origin`` of a BROADBAND grid the caller chose: a
#: multi-frequency Source that is the band. Any other origin is the
#: package's expansion of one carrier.
_BAND_FROM_SOURCE = 'Source.frequencies'

#: The unit roundoff of the arrival delays a ``.arr`` file holds: the
#: binary stores each as a single-precision complex number
#: (``Bellhop/ArrMod.f90:54,64``; bellhopcuda's ``AddArr`` likewise
#: narrows it with ``Cpx2Cpxf``), 2**-24 relative.
_ARRIVAL_DELAY_PRECISION = 2.0 ** -24

#: Why the depth derivative of a Bellhop field is unreliable, as the
#: particle-velocity derivation states it: the beams interpolate the field
#: across the ray fan, a hat beam linearly between neighbouring rays and a
#: Gaussian one over a width the ray spacing sets (Jensen et al.,
#: *Computational Ocean Acoustics*, §3.3.5.5), so the structure across the
#: rays, mostly depth in near-horizontal propagation, is the interpolant's,
#: while along a ray the phase is the travel time's. The figures are the
#: Pekeris benchmark of the engine tests, against the local velocity scale.
_BEAM_DEPTH_STRUCTURE = (
    "Bellhop's beams interpolate the field across the ray fan (a hat beam "
    "linearly between neighbouring rays, a Gaussian one over a width the "
    "ray spacing sets), so its structure across the rays, mostly in depth "
    "for near-horizontal propagation, is the interpolant's and v_z reads "
    "it; along a ray the phase is the travel time's, so v_r carries only "
    "the pressure's own error. In the Pekeris benchmark at 5 km, v_z was "
    "2.5–4.5 dB off the analytic field against the local velocity scale "
    "|p|/(ρc), with hat and Gaussian beams alike and at every stencil "
    "spacing, while v_r stayed within the target. Take v_z from Kraken, "
    "Scooter or OASP")


@dataclass(frozen=True, eq=False)
class BellhopSettings(EngineSettings):
    """The settings one :class:`Bellhop` run resolved, before launching:
    ``Bellhop().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the result it produced.

    Attributes
    ----------
    backend : str
        The binary the run launches: ``'fortran'``, ``'cxx'``, ``'cuda'``,
        or ``'custom'`` for a pinned ``executable=`` whose name matches none.
        An auto-selected bellhopcuda that finds no CUDA device moves to the
        next installed binary at launch; ``result.backend`` names the one
        that ran.
    executable : str or None
        The file name of a pinned binary whose name matches no build
        (``backend`` ``'custom'``); ``None`` for a named build, which
        ``backend`` names. The path is not recorded: it is the machine's,
        as every other engine's binary path is
        (``PropagationModel._BINARY_PATH_KNOBS``).
    run_type : str
        The deck's ``RunType(1:1)``: ``'C'``, ``'I'``, ``'S'`` (TL),
        ``'R'`` (rays), ``'E'`` (eigenrays) or ``'A'`` (arrivals, which the
        BROADBAND and TIME_SERIES syntheses are built from).
    fc : float
        The one frequency (Hz) the rays are traced at: the source frequency,
        or on BROADBAND / TIME_SERIES ``Bellhop(fc=…)`` when
        set, else the centre of a multi-frequency Source's band.
    fc_origin : str
        Where ``fc`` came from: the knob, the centre of the Source's
        frequencies, or the source frequency.
    beam_type, n_beams, launch_angles_deg
        The beam type (a word; the deck carries its ``RunType(2:2)``
        letter), the beam count and the launch-angle limits (deg), as
        written to the deck. ``n_beams`` 0 is the binary's automatic
        count (``angleMod.f90:38-51``: 50 rays on a RAYS run, else the
        larger of ``0.3·r_max·f/c0``, 300 and ``π / atan(D/(10·r_max))``),
        which the binary decides at run time and prints to its ``.prt``
        ("Number of beams in elevation", ``angleMod.f90:70``); this record
        does not hold it, the result's ``run_settings.notes`` does.
    ray_step : float
        The ray step (m) the deck carries.
    ray_step_origin : str
        Where ``ray_step`` came from: the constructor, ``env.depth / 50``,
        or ``2 × r_box / MaxN`` for the selected build.
    z_box, r_box : float
        The ray box (m) the deck carries: a ray is dropped once its depth
        exceeds ``z_box`` or its range exceeds ``r_box``.
    z_box_origin, r_box_origin : str
        Where each came from: the constructor, or ``1.2 ×`` the seafloor
        depth / the receiver range extent (10 km for an all-zero range
        axis).
    interp_ssp : str
        The SSP interpolation the deck carries: the constructor's, or for
        ``None`` the automatic choice, ``'quad'`` for a range-dependent
        profile and ``'linear'`` otherwise.
    interp_bathymetry, interp_altimetry : str or None
        The interpolation the deck's ``.bty`` / ``.ati`` carries: the
        constructor's, or for ``None`` ``'linear'``; ``None`` when the deck
        writes no such file (no range-dependent bathymetry or bottom, no
        altimetry).
    beam_width_type, beam_curvature, eps_multiplier, r_loop, n_image, ib_win
        The Cerveny beam values the deck's two extra beam lines carry for
        ``beam_type`` ``'cerveny'`` or ``'cerveny_raycentered'`` (two
        letters, a float, ``r_loop`` in
        metres, two counts): the constructor's, or for ``None``
        :data:`~uacpy.io.bellhop_writer.CERVENY_DEFAULTS`. ``None`` for
        every other beam type, whose deck carries none of them.
    deck_ranges : ndarray or None
        The receiver ranges (m) the deck carries when they differ from the
        caller's: one extra range at each end for a beam type that never
        fills the first (or, ``'cerveny'``, the last) column.
    range_trim : tuple of int or None
        ``(lo, hi)``: the slice of the deck's range axis that is the
        caller's.
    band_origin : str or None
        BROADBAND only: where the frequency grid came from.
    pulse_samples : int or None
        TIME_SERIES only: the length of the source pulse as handed, before
        the zero padding to ``output_duration``; the delay-and-sum convolves
        these samples.
    bounce : RunSettings or None
        The settings of the BOUNCE run whose reflection table replaces the
        seabed, or ``None`` when the deck carries the seabed itself.
    bounce_origin : str or None
        Why the seabed goes through BOUNCE: ``'run_with_bounce'``, or
        ``'auto_bounce'`` for a layered bottom.
    bounce_c_low, bounce_c_high, bounce_rmax : float or None
        The BOUNCE knobs of that route (``None``: BOUNCE's own default).
    notices : tuple of Notice
        The warnings ``run`` and ``run_settings`` announce about how the
        run will go (``validate_inputs`` announces nothing).
    """

    backend: str
    executable: Optional[str]
    run_type: str
    fc: float
    fc_origin: str
    beam_type: str
    n_beams: int
    launch_angles_deg: Tuple[float, float]
    ray_step: float
    ray_step_origin: str
    z_box: float
    z_box_origin: str
    r_box: float
    r_box_origin: str
    interp_ssp: str
    interp_bathymetry: Optional[str]
    interp_altimetry: Optional[str]
    beam_width_type: Optional[str]
    beam_curvature: Optional[str]
    eps_multiplier: Optional[float]
    r_loop: Optional[float]
    n_image: Optional[int]
    ib_win: Optional[int]
    deck_ranges: Optional[np.ndarray]
    range_trim: Optional[Tuple[int, int]]
    band_origin: Optional[str]
    pulse_samples: Optional[int]
    bounce: Optional[RunSettings]
    bounce_origin: Optional[str]
    bounce_c_low: Optional[float]
    bounce_c_high: Optional[float]
    bounce_rmax: Optional[float]

    _ARRAY_FIELDS = ('deck_ranges',)

    def __post_init__(self):
        # The to_dict form holds lists; the frozen record holds tuples.
        object.__setattr__(self, 'launch_angles_deg',
                           tuple(float(a) for a in self.launch_angles_deg))
        if self.range_trim is not None:
            object.__setattr__(self, 'range_trim',
                               tuple(int(i) for i in self.range_trim))
        super().__post_init__()

    @classmethod
    def from_dict(cls, d) -> 'BellhopSettings':
        d = dict(d)
        if d.get('bounce') is not None:
            d['bounce'] = RunSettings.from_dict(d['bounce'])
        return super().from_dict(d)

    def _derivative_limits(self, env, depths, ranges, frequencies
                           ) -> Optional[_DerivativeLimits]:
        """The beams' depth structure on every run, and the precision of
        the arrival delays a BROADBAND or TIME_SERIES field is synthesised
        from.

        The beams interpolate the field across the ray fan, so its depth
        structure is the interpolant's and ``v_z`` is unreliable
        (:data:`_BEAM_DEPTH_STRUCTURE`, the record's ``unreliable`` depth
        axis). BROADBAND and TIME_SERIES run an arrivals deck (``'A'``)
        whose delays are stored in single precision
        (:data:`_ARRIVAL_DELAY_PRECISION`): the rounding ``ε·τ`` is a phase
        error ``≈ ε·k·R`` at range ``R`` that does not shrink with the
        stencil's spacing, so it sets a minimum spacing. A TL run reads the
        ``.shd`` field itself, whose single precision is harmless to a
        derivative.

        Parameters
        ----------
        env : Environment
            The environment the run used (unused).
        depths : array_like
            Depths (m) of the field (unused).
        ranges : array_like
            Range axis (m) of the field (unused).
        frequencies : array_like
            The field's frequencies (Hz) (unused: the precision is relative,
            the same at every frequency).

        Returns
        -------
        _DerivativeLimits
            The unreliable depth axis, and the delay precision on an
            arrivals run.
        """
        arrivals = (self.run_type
                    == _RUN_MODE_TO_INFLUENCE_LETTER[RunMode.BROADBAND])
        return _DerivativeLimits(
            unreliable={'depth': _BEAM_DEPTH_STRUCTURE},
            delay_precision=_ARRIVAL_DELAY_PRECISION if arrivals else None)

    def _derivative_remedy(self, limit, axis, knob, need, *, frequency,
                           cell=None, unmeshed=None,
                           frequencies=None) -> str:
        """For the precision of the arrival delays: a coherent TL run per
        frequency, whose field Bellhop writes itself rather than synthesise
        from stored delays; ``''`` for any other limit. See
        :meth:`EngineSettings._derivative_remedy`."""
        if limit != 'precision':
            return ''
        return ("or run RunMode.COHERENT_TL at each frequency, whose field "
                "is not synthesised from stored delays")

    def summary_lines(self):
        """The base's lines, ``n_beams`` 0 named as the count the binary
        picks at run time."""
        return [(name, "0 (BELLHOP picks the count at run time, "
                       "angleMod.f90:38-51)"
                 if name == 'n_beams' and self.n_beams == 0 else text)
                for name, text in super().summary_lines()]
