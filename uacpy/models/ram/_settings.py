"""The settings records of a RAM run: :class:`RamGrid` (one launch's
grid) and :class:`RamSettings` (every launch of a run, the backend and how
their outputs make the result)."""

import math

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from uacpy.core._records import FrozenRecord, array_summary
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.run_settings import EngineSettings, _DerivativeLimits
from uacpy.models._band import FREQUENCY_ARRAY_FIELDS


def _mpirams_shortfalls(ranges, dr, tolerance) -> np.ndarray:
    """How far (m) short of each of ``ranges`` mpiramS computes its field,
    replaying in double precision, sum by sum, the march of step ``dr``
    (m) its binary makes through them in order.

    The march starts at 0 (``ram.f90:61``). Toward each range it exits once
    within ``tolerance`` of it (``ram.f90:169``); otherwise, when the
    remainder is under a full step, it shortens the step to land on the
    range (``ram.f90:187-188``), else it takes the full step; it adds each
    step to its position one at a time (``ram.f90:267``), records where it
    stopped (``ram.f90:271``) and marches on from there, so each range's
    shortfall depends on every range before it. Every quantity is
    ``real(kind=wp)``, double precision (``kinds.f90:3``), and uacpy writes
    ``dr`` and the ranges at full precision, so the sums here are the
    binary's bit for bit: a remainder of exactly ``tolerance`` in decimal
    falls on whichever side the accumulated rounding puts it.
    """
    ranges = np.atleast_1d(np.asarray(ranges, dtype=float)).ravel()
    shortfalls = np.empty(ranges.shape)
    rnow = 0.0
    for i, rend in enumerate(ranges):
        rend = float(rend)
        while True:
            gap = abs(rnow - rend)
            if gap < tolerance:
                break
            if gap < abs(dr):
                rnow = rnow + (rend - rnow)
                continue
            # The full steps up to the next stop or shortened step, summed
            # in order as the binary sums them (accumulate is sequential).
            step = math.copysign(dr, rend - rnow)
            n = int(gap / abs(dr)) + 1
            path = np.add.accumulate(np.concatenate(([rnow], np.full(n, step))))
            near = np.flatnonzero(np.abs(path[1:] - rend)
                                  < max(tolerance, abs(dr)))
            rnow = float(path[1:][near[0]] if near.size else path[-1])
        shortfalls[i] = abs(rend - rnow)
    return shortfalls


def _on_axis(values, axis) -> np.ndarray:
    """The index in ``axis`` of each of ``values`` (to a millionth of a
    millimetre and 1e-12 relative, the labels a field carries being the
    ranges the run was given), or -1 for one it does not hold."""
    values = np.ravel(values)
    if axis.size == 0:
        return np.full(values.shape, -1)
    order = np.argsort(axis, kind='stable')
    ordered = axis[order]
    at = np.clip(np.searchsorted(ordered, values), 0, axis.size - 1)
    before = np.clip(at - 1, 0, axis.size - 1)
    nearest = np.where(np.abs(ordered[before] - values)
                       < np.abs(ordered[at] - values), before, at)
    close = np.isclose(ordered[nearest], values, rtol=1e-12, atol=1e-9)
    return np.where(close, order[nearest], -1)


@dataclass(frozen=True, eq=False)
class RamGrid(FrozenRecord):
    """The PE grid of one binary launch of a :class:`RAM` run.

    Attributes
    ----------
    frequency : float
        The frequency (Hz) the launch's deck carries: the TL frequency, the
        centre ``fc`` of an mpiramS ``(fc, Q, T)`` sweep, or one bin of a
        Collins band.
    dr, dz : float
        Range and depth steps (m) written to the deck.
    zmax : float
        Depth (m) of the PE domain floor, absorbing layer included, in the
        geometric frame (mpiramS: on its ``deltaz`` lattice — an automatic
        one snapped onto it, a pinned one with ``dz`` chosen to divide it).
    n_depth_points : int
        Depth points the binary marches over ``zmax``: mpiramS's
        ``icount = floor(zmax/dz - 0.5) + 2`` (``peramx.f90:391``), the
        Collins codes' ``nz = zmax/dz - 0.5`` (``ramgeo1.5.f:130``).
    rams_rotation_angle_deg : float or None
        Padé rotation angle (degrees) a rams0.5 deck carries on row 5.
        ``None`` on the fluid Collins codes, which read their stability
        terms on that row instead, and on mpiramS.
    ndr : int or None
        Collins output stride: the binary writes every ``ndr``-th range step.
    rmax_march : float or None
        The ``rmax`` a Collins deck carries (m): the first written range at
        or beyond the farthest receiver, less half a step
        (:func:`_collins.collins_output_stride`).
    zmplt : float or None
        Collins row-4 ``zmplt`` (m, deck frame): the deepest stored output.
    zr_line : float or None
        Collins ``tl.line`` receiver depth (m, deck frame).
    n_stability : int or None
        The stability terms ``ns`` the deck carries (the pinned
        ``n_stability``, else 1: :data:`_stability.DEFAULT_N_STABILITY`).
        ``None`` on rams0.5, whose row 5 carries its rotation instead.
    rams_rotation : bool or None
        rams0.5's rotation flag ``irot`` the deck carries (the pinned
        ``rams_rotation``, else on). ``None`` on the other backends.
    n_sediment_points : int or None
        mpiramS's sediment control points ``nzs`` the deck carries (the
        pinned ``n_sediment_points``, else
        :func:`_mpirams.mpirams_sediment_points`). ``None`` on the Collins
        codes, which read no such count.
    absorber_attenuation : tuple or None
        The attenuation (dB/wavelength) each sediment profile of the deck
        carries at the domain floor, in range order: the bottom of the
        absorbing ramp (:func:`_domain.absorber_floor_attenuation`; the
        seabed's own value where no ramp fits). On rams0.5 each entry is
        the pair ``(compressional, shear)``, the two blocks it reads
        (``rams0.5.f:195-196``).
    search_accuracy, search_angle_max_deg : float or None
        The accuracy ε and the aperture θ (°) the Lytaev search that chose
        ``dr`` / ``dz`` met, after any relaxation
        (:func:`_grid.compute_grid_lytaev`).
        ``None`` when ``dr`` and ``dz`` are both pinned. Not knob names, so
        a replay (:meth:`RAM.from_run_settings`) takes its grid from
        ``dr`` / ``dz`` and does not re-path through a pinned accuracy.
    """

    frequency: float
    dr: float
    dz: float
    zmax: float
    n_depth_points: int
    rams_rotation_angle_deg: Optional[float] = None
    ndr: Optional[int] = None
    rmax_march: Optional[float] = None
    zmplt: Optional[float] = None
    zr_line: Optional[float] = None
    n_stability: Optional[int] = None
    rams_rotation: Optional[bool] = None
    n_sediment_points: Optional[int] = None
    absorber_attenuation: Optional[tuple] = None
    search_accuracy: Optional[float] = None
    search_angle_max_deg: Optional[float] = None

    _REPR_UNITS = {'frequency': 'Hz', 'dr': 'm', 'dz': 'm', 'zmax': 'm',
                   'rams_rotation_angle_deg': '°', 'rmax_march': 'm',
                   'zmplt': 'm', 'absorber_attenuation': 'dB/λ',
                   'search_angle_max_deg': '°'}

    @classmethod
    def from_dict(cls, d) -> 'RamGrid':
        d = dict(d)
        floors = d.get('absorber_attenuation')
        if floors is not None:
            d['absorber_attenuation'] = tuple(
                tuple(v) if isinstance(v, (list, tuple)) else v
                for v in floors)
        return cls(**d)

    def summary(self) -> str:
        text = (f"{self.frequency:g} Hz: dr {self.dr:.4g} m, dz {self.dz:.4g} "
                f"m, zmax {self.zmax:.5g} m, {self.n_depth_points} depth "
                f"points")
        if self.rams_rotation_angle_deg is not None:
            text += (f", rotation angle {self.rams_rotation_angle_deg:g} "
                     f"deg")
        if self.ndr is not None:
            text += f", ndr {self.ndr}"
        return text


@dataclass(frozen=True, eq=False)
class RamSettings(EngineSettings):
    """The settings one :class:`RAM` run resolved, before launching:
    ``RAM().run_settings(env, source, receiver).engine``, and
    ``result.run_settings.engine`` on the field it produced.

    Attributes
    ----------
    backend : str
        The binary that runs: ``'mpirams'``, ``'ramgeo'``, ``'rams'`` or
        ``'ramsurf'``.
    backend_origin : str
        ``'RAM(backend=…)'`` when pinned, else what :meth:`RAM.select_backend`
        read off the environment.
    c0 : float
        PE reference speed (m/s) every deck carries.
    c0_origin : str
        ``'RAM(c0=…)'`` or Lytaev (2023) Eq. (15).
    fc, q_factor, record_duration : float or None
        The ``(fc, Q, T)`` sweep the band is marched as, derived from the
        band (:func:`~uacpy.models.ram._band.array_sweep`): mpiramS reads it
        from ``in.pe`` and marches its bins, a superset of the band's that
        the result is trimmed back to; the Collins backends march the band's
        own bins, one launch each. ``(fc, 1e6, 1)`` on an mpiramS TL run,
        whose sweep is the one bin at fc. ``None`` on a Collins TL run, and
        ``q_factor`` / ``record_duration`` ``None`` for a non-uniform
        Collins band, which no sweep describes.
    bandwidth, df : float or None
        Width (Hz) of the marched band and its bin spacing; ``df`` is
        ``None`` for a non-uniform band. ``None`` on a TL run.
    marched_frequencies : ndarray
        Every frequency (Hz) a binary marches.
    requested_frequencies : ndarray or None
        The bins the result carries when they are a subset of the marched
        ones (a requested array inside an ``(fc, Q, T)`` superset); ``None``
        keeps every marched bin.
    zmax_frequency : float
        The frequency (Hz) the domain depth and the absorbing layer are
        sized at: the band's lowest (the longest wavelength), or the TL
        frequency.
    stability_range : float or None
        The stability range the deck carries (mpiramS: the pinned value or
        the farthest receiver range; the Collins fluid codes: the pinned
        value or 0, which they expand to ``2 × rmax``). ``None`` on rams0.5,
        whose row 5 carries the rotation instead.
    grids : tuple of RamGrid
        One per binary launch, in launch order: one for mpiramS and a
        Collins TL run, one per bin for a Collins band. A Collins band
        marches one ``dr`` for every bin, sized at the band's top bin on
        every Collins backend (on rams0.5 that ``dr`` meets the ``λ/5`` cap
        and the stability rule at every bin).
    receiver_ranges : ndarray
        The receiver ranges (m) the run was given, in order: the ranges
        mpiramS's march steps through (``ranges.dat``) and the Collins
        backends' output is resampled onto. A field's range axis may be a
        part of it; :meth:`_derivative_limits` replays mpiramS's march over
        the whole of it.
    notices : tuple of Notice
        What resolving these settings found worth saying about the run — a
        grid the budget coarsened, trapped modes it cannot carry, a pinned
        ``dz`` on a node, ... — in the order found; ``run`` and
        ``run_settings`` emit each as a warning of its ``category``,
        ``validate_inputs`` does not.
    """

    backend: str
    backend_origin: str
    c0: float
    c0_origin: str
    fc: Optional[float]
    q_factor: Optional[float]
    record_duration: Optional[float]
    bandwidth: Optional[float]
    df: Optional[float]
    marched_frequencies: np.ndarray
    requested_frequencies: Optional[np.ndarray]
    zmax_frequency: float
    stability_range: Optional[float]
    grids: Tuple[RamGrid, ...]
    receiver_ranges: np.ndarray

    _ARRAY_FIELDS = FREQUENCY_ARRAY_FIELDS + ('receiver_ranges',)
    _TABLE_FIELD = 'grids'

    def __post_init__(self):
        # A list of dicts (the to_dict form) is stored as the tuple of grids
        # a frozen record holds.
        object.__setattr__(self, 'grids', tuple(
            g if isinstance(g, RamGrid) else RamGrid.from_dict(g)
            for g in self.grids))
        super().__post_init__()

    def _derivative_limits(self, env, depths, ranges, frequencies
                           ) -> Optional[_DerivativeLimits]:
        """The PE grid between whose kept samples the field is resampled
        onto the receivers, at each of ``frequencies``, and on mpiramS the
        error of the ranges it labels. Each frequency is read off the
        launch that marched it: the run's one grid, or on a Collins band the
        grid of that bin.

        - Depth, every backend: the field is kept every
          ``depth_decimation``-th depth of the ``dz`` march and its complex
          value interpolated linearly onto the receiver depths in between, a
          cell of ``dz × depth_decimation`` over the PE domain
          ``[0, zmax]``, named for ``depth_decimation`` when it is above 1,
          else ``dz`` (mpiramS:
          :func:`~uacpy.models.ram._mpirams._psif_on_receiver_depths`; the
          Collins backends:
          :func:`~uacpy.models.ram._interp.interp_envelope_to_receiver_grid`).
        - Range, the Collins backends (``ramgeo``, ``rams``, ``ramsurf``):
          the binary writes every ``ndr``-th range step, ``r = k·dr·ndr``
          (:func:`~uacpy.models.ram._collins.collins_output_records`), and
          the envelope left once a carrier is divided out is resampled onto
          the receiver ranges with its modulus and unit phasor interpolated
          apart (the same function), which no bound of the derivation covers
          near a pressure minimum.
          The range axis is ``resampled`` on the lattice of step
          ``dr × ndr``: a range stencil on it reads the binary's own
          samples. The stride ``ndr`` keeps about
          ``_COLLINS_OUTPUT_RANGES_TARGET`` written ranges out to the
          farthest receiver, and divides the receivers' common step when
          every receiver range is a whole number of ``dr``
          (:func:`~uacpy.models.ram._collins.collins_output_stride`), which
          puts them all on the lattice.
        - Range, mpiramS: it marches to each requested range itself, with
          no interpolation, and labels the field with the requested range.
          From where it last landed it steps ``dr`` while the remainder is
          a full step, then shortens the step to land on the range
          (``ram.f90:187-188``), unless the remainder is already under
          ``MPIRAMS_RANGE_TOL`` (0.1 m), where it stops short
          (``ram.f90:169``); the march starts at 0 (``ram.f90:61``). Each
          range's shortfall depends on every range before it, so the march
          is replayed over the run's whole axis, ``receiver_ranges``
          (:func:`_mpirams_shortfalls`), and the position error is the
          largest shortfall among the field's ``ranges``: a field cut in
          range reads the shortfalls of the run it was cut from. A range of
          the field the run did not march to takes the bound,
          ``MPIRAMS_RANGE_TOL``.

        Parameters
        ----------
        env : Environment
            The environment the run used (unused).
        depths : array_like
            Depths (m) of the field (unused).
        ranges : array_like
            The range axis (m) of the field: on mpiramS, the ranges whose
            position error is reported.
        frequencies : array_like
            The field's frequencies (Hz), each one a launch of this run
            marched.

        Returns
        -------
        _DerivativeLimits
            The depth cell at each frequency; on the Collins backends the
            range lattice the field was resampled off; on mpiramS the range
            position error.

        Raises
        ------
        ConfigurationError
            ``code='velocity.frequency_mismatch'`` for a frequency no grid
            of a Collins band marched: the field is not the run's.
        """
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float)).ravel()
        grids = [self._grid_marching(f) for f in freqs]
        decimation = max(1, int(self.knobs.get('depth_decimation') or 1))
        interpolation = [(
            'depth', 0.0, max(g.zmax for g in self.grids),
            tuple(g.dz * decimation for g in grids),
            'depth_decimation' if decimation > 1 else 'dz')]
        if self.backend != 'mpirams':
            return _DerivativeLimits(
                interpolation=tuple(interpolation),
                resampled={'range': (
                    tuple(g.dr * (g.ndr or 1) for g in grids),
                    f"{self.backend} writes the field every dr × ndr in "
                    f"range, and its envelope is resampled onto the receiver "
                    f"ranges with the modulus and the phase interpolated "
                    f"apart, which no bound of the derivation covers near a "
                    f"pressure minimum")})
        from uacpy.models.ram._mpirams import MPIRAMS_RANGE_TOL
        run = np.asarray(self.receiver_ranges, dtype=float)
        shortfalls = np.max([_mpirams_shortfalls(run, g.dr, MPIRAMS_RANGE_TOL)
                             for g in self.grids], axis=0)
        held = _on_axis(np.atleast_1d(np.asarray(ranges, dtype=float)), run)
        found = shortfalls[held[held >= 0]]
        shortfall = max(float(found.max()) if found.size else 0.0,
                        MPIRAMS_RANGE_TOL if np.any(held < 0) else 0.0)
        return _DerivativeLimits(
            interpolation=tuple(interpolation),
            position_error={'range': (shortfall, 'range spacing')})

    def _derivative_remedy(self, limit, axis, knob, need, *, frequency,
                           cell=None, unmeshed=None,
                           frequencies=None) -> str:
        """RAM's knobs for what the derivation found: the depth grid
        ``dz × depth_decimation``; for a Collins range stencil off the
        written ranges, the range spacing and sensor ranges on the lattice
        ``dr × ndr``, or mpiramS, which marches to every requested range;
        the ranges mpiramS's march lands on exactly. See
        :meth:`EngineSettings._derivative_remedy`."""
        if limit == 'position':
            from uacpy.models.ram._mpirams import MPIRAMS_RANGE_TOL
            return (f"mpiramS computes a range exactly when its march lands "
                    f"on it: a whole number of dr steps past the range before "
                    f"it, or less than a step past it but more than "
                    f"MPIRAMS_RANGE_TOL ({MPIRAMS_RANGE_TOL:g} m)")
        if limit == 'resampled':
            return self._resampled_remedy(*need, frequency)
        if limit == 'interpolation' and knob in ('dz', 'depth_decimation'):
            return (f"the PE keeps a depth every dz × depth_decimation: "
                    f"RAM(dz={cell:g}, depth_decimation=1), or a dz and a "
                    f"depth_decimation whose product is at most {cell:g} m")
        return ''

    def _resampled_remedy(self, step, spacing, frequency) -> str:
        """The way round a Collins range resampling: mpiramS, which marches
        to every requested range (with a range spacing of at least
        ``MPIRAMS_RANGE_TOL``); and, where a run can write the field at
        every range of the stencil, the stencil on the march's lattice.

        A Collins run whose receiver ranges are all whole numbers of ``dr``
        writes at a stride that divides their common step
        (:func:`~uacpy.models.ram._collins.collins_output_stride`), so with
        ``dr`` the stencil's spacing ``h`` (or a whole fraction of it) and
        every receiver range on whole multiples of ``h``, each receiver,
        stencil points included, is a written range. The run's ceiling on
        the written ranges (``max_output_ranges``, recorded in
        :attr:`knobs`) bounds that: past it the remedy names the ceiling
        that holds every spacing out to the farthest receiver. ``step`` (the
        written step that was read off) and ``frequency`` do not enter."""
        from uacpy.models.ram._collins import DEFAULT_MAX_OUTPUT_RANGES
        from uacpy.models.ram._mpirams import MPIRAMS_RANGE_TOL
        floor = (f" with a range spacing of at least {MPIRAMS_RANGE_TOL:g} m "
                 f"(MPIRAMS_RANGE_TOL)" if spacing < MPIRAMS_RANGE_TOL
                 else "")
        march = (f"backend='mpirams'{floor}, which marches to every requested "
                 f"range and resamples nothing in range (it runs neither an "
                 f"elastic seabed nor a rough sea surface)")
        farthest = float(np.max(self.receiver_ranges, initial=0.0))
        # A record built by hand may name only the knobs it sets.
        records = int(self.knobs.get('max_output_ranges',
                                     DEFAULT_MAX_OUTPUT_RANGES))
        if not spacing > 0.0:
            return f"run {march}"
        lattice = (f"with every receiver range of the run on whole multiples "
                   f"of {spacing:g} m, writes the field at each of them")
        if farthest <= records * spacing:
            return (f"run {march}, or put the stencil on the march's "
                    f"lattice: RAM(dr={spacing:g}), or a dr that divides "
                    f"{spacing:g} m, {lattice}")
        need = int(np.ceil(farthest / spacing - 1e-9))
        return (f"run {march}, or raise the ceiling on the ranges a Collins "
                f"run writes and put the stencil on the march's lattice: its "
                f"farthest receiver at {farthest:g} m is {need} of the "
                f"stencil's {spacing:g} m spacings, more than the "
                f"max_output_ranges={records} records the run could write; "
                f"RAM(dr={spacing:g}, max_output_ranges={need}), or a dr "
                f"that divides {spacing:g} m with a ceiling as many times "
                f"larger, {lattice}, each record holding the column down to "
                f"the deepest receiver")

    def _grid_marching(self, frequency) -> RamGrid:
        """The grid that marched ``frequency`` (Hz): the run's one grid, or
        on a Collins band the grid of that bin.

        Raises
        ------
        ConfigurationError
            ``code='velocity.frequency_mismatch'`` when no grid did.
        """
        if len(self.grids) == 1:
            return self.grids[0]
        for grid in self.grids:
            if np.isclose(grid.frequency, frequency, rtol=1e-9, atol=0.0):
                return grid
        raise ConfigurationError(
            f"RamSettings: no launch of this run marched {frequency:g} Hz; "
            f"the field is not the one the run produced.",
            remediation="Pass the frequencies of the field the run returned "
                        "(field.frequencies).",
            code='velocity.frequency_mismatch', parameter='frequencies')

    def summary_lines(self):
        """One ``(name, text)`` pair per field, the grids summarised: one
        line per launch up to three, else the range of each step."""
        out = [(name, array_summary(self.receiver_ranges, 'm')
                 if name == 'receiver_ranges' else text)
               for name, text in super().summary_lines()
               if name not in ('grids', 'notices')]
        grids = self.grids
        if len(grids) <= 3:
            out.extend((f"grid {i}", g.summary()) for i, g in enumerate(grids))
        else:
            def span(values, unit):
                lo, hi = min(values), max(values)
                return (f"{lo:.4g} {unit}" if lo == hi
                        else f"{lo:.4g}-{hi:.4g} {unit}")
            out.append(('grids', (
                f"{len(grids)} launches, "
                f"{span([g.frequency for g in grids], 'Hz')}: "
                f"dr {span([g.dr for g in grids], 'm')}, "
                f"dz {span([g.dz for g in grids], 'm')}, "
                f"zmax {span([g.zmax for g in grids], 'm')}, "
                f"{max(g.n_depth_points for g in grids)} depth points")))
        out.extend(('notice', text if len(text) <= 100 else text[:97] + '...')
                   for text in (n.message for n in self.notices))
        return out


@dataclass(frozen=True)
class RamKnobs:
    """The knobs of a :class:`RAM` its resolution reads, as one record
    (``RAM._knob_record``, read afresh per call: the attributes can be
    reassigned between runs). Each field is the model attribute of the
    same name, except ``accuracy`` (the resolved Lytaev accuracy),
    ``accuracy_pinned`` (whether the caller set it), ``dr_pinned`` /
    ``dz_pinned`` (whether the caller set ``dr`` / ``dz``, not a model
    rebuilt from a run's record, ``PropagationModel._caller_set``) and
    ``rams_rotation`` (resolved: ``DEFAULT_RAMS_ROTATION`` when the
    attribute is ``None``)."""
    model_name: str
    backend: Optional[str]
    accuracy: float
    accuracy_pinned: bool
    absorber_attenuation: Optional[float]
    absorber_width_wavelengths: float
    depth_decimation: int
    earth_curvature: bool
    n_pade: int
    n_sediment_points: Optional[int]
    n_stability: Optional[int]
    max_output_ranges: int
    rams_dr_factor: Optional[float]
    rams_rotation: bool
    rams_rotation_angle_deg: Optional[float]
    stability_range: Optional[float]
    angle_max_deg: Optional[float]
    dz: Optional[float]
    dr: Optional[float]
    zmax: Optional[float]
    c0: Optional[float]
    dr_pinned: bool = False
    dz_pinned: bool = False
