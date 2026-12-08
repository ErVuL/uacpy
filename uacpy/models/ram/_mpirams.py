"""The mpiramS backend: its deck (SSP, bathymetry, sediment profiles,
water attenuation), its domain and grid, the memory its field needs, and the
TL and broadband fields read from its output."""

import numpy as np
import os
import warnings
from pathlib import Path
from typing import Optional, List
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.absorption import _absorption_law
from uacpy.models import _budget
from uacpy.models._budget import memory_budget
from uacpy.models._launch import openmp_thread_env
from uacpy.models._notices import give_notice
from uacpy.models.ram._pe_phase import psi_to_travelling_wave
from uacpy.core.environment import (
    Environment,
)
from uacpy.core.receiver import Receiver
from uacpy.core.results import Field, SoundSpeeds
from uacpy.core.exceptions import ConfigurationError, NumericsWarning
from uacpy.io.mpirams_writer import (
    write_mpirams_inpe, write_mpirams_ssp, write_mpirams_bathymetry, write_mpirams_ranges,
    write_mpirams_sediment, write_water_attenuation_file,
)
from uacpy.models.ram._settings import RamGrid
from uacpy.models.ram._seabed import sample_at_depths
from uacpy.models.ram._domain import (
    absorber_floor_attenuation,
    absorber_span,
    check_source_inside_the_domain,
    check_source_row_is_solved,
    compute_zmax,
    deck_depth,
    flat_earth_depth,
    flat_earth_depth_inverse,
    launch_grid,
    mask_absorbing_layer,
    ssp_column,
    ssp_range_axis,
    water_alpha_dB_per_wavelength,
    water_attenuation_active,
    water_attenuation_depths,
)
from uacpy.models.ram._band import (
    broadband_frequencies,
    report_band_grid_cost,
    resolve_broadband_grid,
)
from uacpy.models.ram._stability import (
    stability_terms,
    warn_stability_range_inert_on_a_multi_range_grid,
)
from uacpy.models.ram._grid import (
    SEAFLOOR_CELL_OFFSET,
    SEAFLOOR_QUARTER_TOLERANCE,
    compute_grid_lytaev,
    loosest_search,
    faithful_depth_decimation,
    seafloor_snap_depth,
    warn_if_decimated_depths_undersample,
    warn_if_trapped_modes_unresolved,
)
from uacpy.models._extract import (
    _restore_requested_axis, attach_output_paths, mask_source_axis,
    result_kwargs,
)


#: Floor of the sediment control-point count ``nzs`` an unset
#: ``n_sediment_points`` takes (:func:`prepare_bottom_properties`): uacpy
#: guidance, holding ``profl``'s interpolation interval far below a
#: wavelength on ordinary geometries.
DEFAULT_N_SEDIMENT_POINTS = 1000

# Ceiling on the number of mpiramS sediment profiles written for a
# range-independent bottom whose seafloor water speed varies with range, and
# the speed spread (m/s) below which that range dependence is ignored. Both
# are uacpy guidance.
_MAX_SED_PROFILES = 128
_CWG_RANGE_TOL = 0.01
#: Relative precision of the sweep mpiramS writes to ``psif.dat``
#: (``peramx.f90:471``) against :func:`~uacpy.models.ram._band.
#: broadband_frequencies`: the binary forms each bin as ``fc ± m·df`` in
#: REAL(KIND=8) with ``df = fs/(fs·T)`` (``peramx.f90:353-379``,
#: ``kinds.f90:3``) from the deck's repr-exact ``fc``, ``Q``, ``T``, where
#: the twin takes ``df = 1/T``; the two differ by a few roundings of at
#: most 2**-53 of the axis's largest value (1.4e-14 Hz measured on an
#: 80-120 Hz sweep, under 2**-52 of it). 2**-48 leaves room for 32 of them
#: (uacpy guidance).
_PSIF_FREQUENCY_RTOL = 2.0 ** -48
#: Half the gap (m) of the pair of mpiramS sediment profiles written either
#: side of a bottom column switch that the other profiles would displace
#: (:func:`sediment_profile_ranges`): far below any march step, so the
#: pair moves the switch onto its range and nothing else.
_SWITCH_PAIR_HALF_GAP_M = 0.5


# Copies of the mpiramS field ``psif(nzo, nf, nr)`` (complex(8),
# ``peramx.f90:399``) one run makes: the binary's own and the reader's, the
# buffer of records ``mpirams_reader.py`` reads the field as a view of
# (measured with tracemalloc: 1.05 fields held at its peak). The two are
# counted together: while ``psif.dat`` sits on a memory-backed filesystem
# the file itself is a copy beside either of them.
_MPIRAMS_FIELD_COPIES = 2
_MPIRAMS_FIELD_BYTES_PER_SAMPLE = 16
# Copies of the receiver rows (the field at the receiver depths, ``n_d × nf
# × nr``) the assembly holds beside the field read: the assemblies take the
# receiver depths first (``_psif_on_receiver_depths``) and convert, trim
# and mask those rows alone. Measured with tracemalloc at a peak of 4.7
# rows (``assemble_broadband_field``, 600 depths × 20 bins × 20 ranges
# onto 30 receiver depths); 5 is that measurement rounded up (uacpy
# guidance).
_MPIRAMS_RECEIVER_ROW_COPIES = 5


#: How far an mpiramS output range may legitimately sit from the range it
#: stands for. The march stops stepping toward an output range once it is
#: inside 10 cm of it — ``if (abs(rnow-rend)<0.1_wp) exit`` (``ram.f90:169``,
#: "If we're within 10 cm, call it a day. Avoid rounding issues...") — and then
#: records that ``rnow`` as ``rout(irr)`` (``:271``). So a march that reached
#: every requested range can still report ranges up to this much short of them.
#: Beyond it, ``rout[-1]`` is not the requested range under another name; it is
#: a different position, and reading the field there under the requested
#: label would be a substitution rather than a rounding.
MPIRAMS_RANGE_TOL = 0.1


def mpirams_zmax(env: Environment, freq: float, dz: float, *,
                  max_range: float, source_depth: float = 0.0,
                  notices=None, knobs, log) -> float:
    """PE domain depth for an mpiramS march, on the ``deltaz`` lattice.

    ``peramx.f90:391,404`` sizes the depth grid as
    ``icount = floor(zmax/deltaz - 0.5) + 2`` and then fills it with
    ``linspace(zg, 0, zmax, icount)``, so its actual spacing is
    ``zmax/(icount-1)`` while the depth operator (``ram.f90:51``
    ``cfact = 0.5/deltaz**2``, consumed at ``matrc.f90:60-62``) and the
    seafloor index (``ram.f90:101`` ``iz = floor(1 + zbc/deltaz)``) both
    assume ``deltaz``. The two agree only when ``zmax`` is an exact
    multiple of ``deltaz``.

    The value on the lattice has to be the one ``:388`` actually reads.
    Under ``earth_curvature`` ``:268-274`` rescales the whole depth axis
    *before* ``zmax = maxval(zw)``, so the lattice is the transformed
    frame's, mapped back here.

    An automatic ``zmax`` is snapped onto the lattice. A pinned one is
    returned as given: with ``dz`` automatic, :func:`resolve_mpirams_grid`
    has already chosen a ``dz`` that divides it; with both pinned and
    ``zmax`` off the lattice the binary cannot take the pair, and the run
    is refused naming the nearest ``zmax`` on it.
    """
    zmax = compute_zmax(env, freq, max_range=max_range,
                        source_depth=source_depth, notices=notices,
                        knobs=knobs)
    transformed = (flat_earth_depth(zmax) if knobs.earth_curvature
                   else zmax)
    cells = transformed / float(dz)
    if knobs.zmax is not None:
        if abs(cells - round(cells)) > 1e-9 * max(1.0, cells):
            lattice = [k * float(dz) for k in (max(1, int(np.floor(cells))),
                                               int(np.ceil(cells)))]
            if knobs.earth_curvature:
                lattice = [flat_earth_depth_inverse(z) for z in lattice]
            raise ConfigurationError(
                f"RAM:mpirams: the pinned zmax={float(knobs.zmax):g} m is "
                f"{cells:.6g} cells of the pinned dz={float(dz):g} m, not a "
                f"whole number. mpiramS lays its depth grid out as "
                f"linspace(0, zmax, floor(zmax/dz - 0.5) + 2) "
                f"(peramx.f90:391, :404) while its depth operator and "
                f"seafloor index use dz itself (ram.f90:51, :101), so off "
                f"the dz lattice its output depths and its operator disagree "
                f"by up to half a cell. The nearest zmax on the lattice are "
                f"{lattice[0]:.10g} m and {lattice[1]:.10g} m.",
                remediation=(
                    f"Pin zmax={lattice[0]:.10g} or {lattice[1]:.10g} m, "
                    f"leave zmax unset to have it placed on the lattice, or "
                    f"leave dz unset to have it chosen to divide zmax."),
            )
        return float(knobs.zmax)
    snapped = (int(np.floor(cells - 0.5)) + 1) * float(dz)
    return (flat_earth_depth_inverse(snapped) if knobs.earth_curvature
            else snapped)


def dz_dividing_the_domain(env: Environment, zmax: float, dz: float, *,
                           knobs) -> float:
    """The ``dz`` at or below ``dz`` that divides a pinned ``zmax`` (in the
    deck's frame) a whole number of times, as mpiramS needs
    (:func:`mpirams_zmax`): among the cell counts from the fewest that
    reach ``dz`` up to a quarter more, the first that puts the shallowest
    seafloor within :data:`_grid.SEAFLOOR_QUARTER_TOLERANCE` of the
    quarter-cell placement the automatic grid uses, else the nearest."""
    zmax_deck = float(flat_earth_depth(zmax) if knobs.earth_curvature
                      else zmax)
    h = float(deck_depth(seafloor_snap_depth(env), knobs=knobs))
    first = max(1, int(np.ceil(zmax_deck / float(dz) - 1e-9)))
    best, best_distance = zmax_deck / first, 2.0
    for k in range(first, int(1.25 * first) + 2):
        candidate = zmax_deck / k
        frac = (h / candidate) % 1.0
        offset = abs(frac - SEAFLOOR_CELL_OFFSET)
        distance = min(offset, 1.0 - offset)
        if distance <= SEAFLOOR_QUARTER_TOLERANCE:
            return candidate
        if distance < best_distance:
            best, best_distance = candidate, distance
    return best


def prepare_ssp(env: Environment, work_dir: Path,
                 zmax_pe: float, dz: float, *, log) -> str:
    """
    Write SSP file from environment. Returns filename.

    The SSP is extended to ``zmax_pe`` (:func:`mpirams_zmax`), which is
    what mpiramS reads back as its domain depth (``zmax = maxval(zw)``,
    ``peramx.f90:388``).

    The column carries the user's true profile at every depth, sub-bottom
    included. ``matrc.f90:43-55`` reads ``cwg`` as a water property only
    above the seafloor index, and below it ``cwg`` is merely the reference
    the sediment speed is rebuilt against (``csg = cwg + cs``,
    ``mpiramS/src/ram.f90:345-346``) — which
    :func:`sediment_offsets` cancels per control point. Holding the column
    flat below the seabed instead would corrupt real water: mpiramS picks
    this column by nearest neighbour (``ram.f90:308-309``) while
    interpolating the seafloor continuously (``ram.f90:328-330``), so on a
    slope every range between two written columns takes a flat-start depth
    that is not its own seafloor.

    The range axis is the SSP's own breaks densified by
    :func:`_domain.ssp_range_axis`: the column is not keyed to the seabed, so
    it depends on the bathymetry only through the profiles the caller declared,
    and the intermediate columns make mpiramS's nearest-profile march follow
    the linear gradient between them.

    The depth axis is ``max(50, zmax/(2·dz))`` uniform depths, the same for
    every profile, and the deck format asks for exactly that: ``peramx.f90``
    counts the depths of the first profile (``:225-234``) and reads every
    profile's depths into the one ``zw`` array (``:236-243``), so the
    profiles must share one depth axis; it takes the domain depth as the
    deepest of them (``zmax = maxval(zw)``, ``:388``), so the axis must
    reach ``zmax_pe``; and ``ram.f90:309`` interpolates the column onto the
    march's grid with a cubic spline (``gorp2``), so the column is sampled
    every two depth cells for that spline to follow ``env.ssp``'s own
    interpolation between its declared points rather than overshoot them.
    The two-cell spacing and the 50-point floor are uacpy guidance: mpiramS
    takes any depth list (upstream's ``test.ssp`` is non-uniform).
    """
    n_points = max(50, int(float(zmax_pe) / float(dz) / 2))
    depths = np.linspace(0, zmax_pe, n_points)

    def _column(rng: float) -> np.ndarray:
        return ssp_column(env, rng, depths)

    ssp_filename = 'ssp.dat'
    ranges = ssp_range_axis(env)
    if len(ranges) > 1:
        log(f"Writing {len(ranges)} SSP profiles")
        speeds_2d = np.column_stack([_column(r) for r in ranges])
        write_mpirams_ssp(work_dir / ssp_filename, depths, speeds_2d, ranges)
    else:
        write_mpirams_ssp(work_dir / ssp_filename, depths, _column(0.0))

    return ssp_filename


def prepare_bathymetry(env: Environment, rmax: float,
                        work_dir: Path) -> str:
    """Write the bathymetry file, extended to ``r = 0`` and ``rmax``
    with its end values. Returns the filename.

    The ``rmax`` padding is load-bearing for the profile blocks:
    ``profl`` lays the sediment out from the bathymetry depth at the
    current range (``mpiramS/src/ram.f90:329``), and every ``profl`` call
    sits at ``rnow + dr/2 <= rmax``, so a table that reaches ``rmax``
    keeps each block anchored on the local seafloor rather than on the
    interpolator's out-of-range default. ``ram.f90:329`` falls back to
    the LAST depth past the table's end, so the padding is
    belt-and-braces there; the march's own extension of the table
    (``:92-94``) assumes it covers the track.
    """
    bth_filename = 'bathy.dat'

    bathy = env.bathymetry.to_pairs()
    if bathy[0, 0] > 0.0:
        bathy = np.vstack([[0.0, bathy[0, 1]], bathy])
    if bathy[-1, 0] < rmax:
        bathy = np.vstack([bathy, [rmax, bathy[-1, 1]]])
    write_mpirams_bathymetry(work_dir / bth_filename, bathy[:, 0], bathy[:, 1])
    return bth_filename


def control_point_depths(seafloor: float, sedlayer: float, nzs: int,
                          zmax: float) -> np.ndarray:
    """Absolute depths of ``profl``'s ``nzs`` sediment control points.

    ``zwork = [0, d, d + k·sedlayer/(nzs-3) (k = 1..nzs-3),
    max(zg(n), zwork(nzs-1)+1e-6)]`` (``mpiramS/src/ram.f90:334-342``), so
    points ``2..nzs-1`` are ``linspace(0, sedlayer, nzs-2)`` below the
    local seafloor ``d``, point 1 sits at the sea surface and point ``nzs``
    at the domain floor.
    """
    z = np.empty(int(nzs), dtype=float)
    z[0] = 0.0
    z[1:nzs - 1] = float(seafloor) + np.linspace(0.0, float(sedlayer),
                                                 int(nzs) - 2)
    z[nzs - 1] = max(float(zmax), z[nzs - 2] + 1e-6)
    return z


def sediment_offsets(env, rng, cp_abs, nzs, sedlayer, zmax):
    """``cs`` for one range: the offset that rebuilds ``cp_abs`` from the
    water column mpiramS reads at each control point.

    ``profl`` reconstructs the sediment speed as ``csg = cwg + cs``
    (``ram.f90:345-346``) with ``cwg`` the water profile splined onto the
    *whole* depth grid, sub-bottom included — so a single scalar offset
    only reproduces ``cp_abs`` where ``cwg`` happens to be flat. Taking the
    offset per control point makes the sub-bottom speed exact for any
    water column, which is what lets ``prepare_ssp`` write the true SSP
    instead of holding it flat below the seabed.
    """
    seafloor = float(np.asarray(env.bathymetry.eval(range=rng)).flat[0])
    z_ctrl = control_point_depths(seafloor, sedlayer, nzs, zmax)
    cs = np.asarray(cp_abs, dtype=float) - ssp_column(env, rng,
                                                      z_ctrl)
    # Control point 1 sits at the sea surface, and ``matrc`` reads the
    # sediment arrays only below the seafloor index
    # (``mpiramS/src/matrc.f90:43-55``), so its value never enters the
    # field. It is clamped non-negative because it is also the first
    # token of a ``.sed`` record, which the profile counter tests for
    # ``< 0`` as the ``-1 range`` header sentinel (``peramx.f90:128-131``)
    # — a seabed slower than the surface water would otherwise be
    # unwritable. Points at and below the seafloor keep their signed
    # offsets.
    cs[0] = max(cs[0], 0.0)
    return cs


def water_speed_at_seafloor(env: Environment,
                             range: float = 0.0) -> float:
    """
    Water-column sound speed at the *local* seafloor for range ``range``.

    This is what mpiramS's ``cwg`` is at the water-sediment interface.
    ``profl`` builds the sediment speed as ``csg = cwg + cs``
    (``ram.f90:345-346``) on a depth grid anchored at the seafloor depth
    *at that range*, so the offset that reproduces an absolute bottom
    speed ``cb`` is ``cb - cwg(z_seafloor(range))``. Referencing it to the
    deepest bathymetry point instead leaves the sediment fast wherever the
    seabed rises above it.
    """
    seafloor = float(np.asarray(env.bathymetry.eval(range=range)).flat[0])
    if env.ssp.is_range_dependent:
        ssp = env.ssp.eval(range=range).to_pairs()
    else:
        ssp = env.ssp.to_pairs()
    return float(np.interp(seafloor, ssp[:, 0], ssp[:, 1]))


def seafloor_speed_ranges(env: Environment) -> List[float]:
    """Ranges at which the sediment offsets change.

    ``cs`` is referenced to the water column at control points that sit
    below the *local* seafloor (:func:`sediment_offsets`), so it moves
    with the bathymetry — and it moves **continuously**, because
    ``ram.f90:328-330`` interpolates the seafloor between breakpoints while
    ``:308-309`` selects the nearest written profile. Sampling only the
    declared breaks would therefore leave every range between them
    referenced to a seafloor that is not its own.

    The bathymetry span is sampled uniformly and unioned with the declared
    SSP breaks, then decimated to ``_MAX_SED_PROFILES``.
    """
    breaks = {0.0}
    bathy = env.bathymetry
    if bathy is not None and bathy.n_ranges > 1:
        breaks.update(float(r) for r in bathy.ranges)
        r = np.asarray(bathy.ranges, dtype=float)
        breaks.update(float(v) for v in np.linspace(
            r.min(), r.max(), _MAX_SED_PROFILES))
    if env.ssp.is_range_dependent:
        breaks.update(float(r) for r in ssp_range_axis(env))
    ranges = sorted(breaks)
    if len(ranges) > _MAX_SED_PROFILES:
        keep = np.unique(
            np.linspace(0, len(ranges) - 1, _MAX_SED_PROFILES).astype(int))
        ranges = [ranges[i] for i in keep]
    return ranges


def prepare_bottom_properties(env: Environment, work_dir: Path,
                               absorber_span: float, zmax: float,
                               dz: float, *, knobs, log):
    """
    Extract bottom properties from environment and convert to mpiramS format.

    mpiramS's sediment model (profl in ram.f90) uses an N-point profile
    (``n_sediment_points``) interpolated over depth points
    [0, seafloor, ..interior.., seafloor+sedlayer, zmax]:

    - cs: sediment sound speed *perturbation* relative to water column,
          taken per control point (:func:`sediment_offsets`).
    - rho: sediment density relative to the water's
          (``env.water_density``): ``profl`` fixes the water at 1.
    - attn: sediment attenuation (dB/wavelength).
          The last point is set to absorbing-layer attenuation.

    ``absorber_span`` (:func:`_domain.absorber_span`) is the depth below the
    seafloor where the absorbing layer starts; :func:`sediment_profiles`
    stretches ``sedlayer`` to it, floored by the modelled sediment
    thickness.
    ``zmax`` locates the final control point. ``dz`` is the depth step the
    march will actually use; it sizes ``nzs`` (see below) and floors
    ``sedlayer``.

    Returns (sedlayer, nzs, cs, rho, attn, isedrd, sed_filename) from
    :func:`sediment_profiles`.
    """
    # ``profl`` spreads the interior control points at
    # ``dz_sed = sedlayer/(nzs-3)`` (``mpiramS/src/ram.f90:337``) and
    # interpolates the sediment arrays linearly between them
    # (``gorp``, ``:373-403``), so ``dz_sed`` — not ``nzs`` — is what
    # resolves an interface. With a fixed ``nzs`` that interval grows with
    # ``sedlayer``, which itself grows with the domain depth: measured on a
    # 100 m guide over a 60 m layer at 800 Hz, zmax=700 m against zmax=400 m
    # moved the field by 1.04 dB rms / 4.84 dB max at the default 1000
    # points, and equalising the control-point INTERVAL instead collapsed
    # that to 0.16 / 0.67 — so the interval is the mechanism, not the depth.
    # At 1000 points the interval is already 0.263 m, i.e. 2.2 depth cells,
    # at zmax=400 m. Left unset, ``nzs`` holds it to one depth cell,
    # ``nzs-3 >= sedlayer/dz``, with :data:`DEFAULT_N_SEDIMENT_POINTS` as the
    # floor; a pinned ``n_sediment_points`` is written as given.
    sedlayer, nzs = mpirams_sediment_points(env, absorber_span, dz,
                                            knobs=knobs)
    return sediment_profiles(env, work_dir, nzs, sedlayer, zmax, knobs=knobs,
                             log=log)


def mpirams_sediment_points(env: Environment, absorber_span: float,
                            dz: float, *, knobs) -> 'tuple[float, int]':
    """``(sedlayer, nzs)`` of the mpiramS deck at depth step ``dz``: the
    sediment depth :func:`mpirams_sedlayer` gives and the control-point
    count — the pinned ``n_sediment_points``, else one depth cell per
    interval (``nzs-3 >= sedlayer/dz``) with
    :data:`DEFAULT_N_SEDIMENT_POINTS` as the floor
    (:func:`prepare_bottom_properties` states why)."""
    dz_grid = float(dz)
    sedlayer = mpirams_sedlayer(env, absorber_span, dz_grid)
    nzs = (int(knobs.n_sediment_points)
           if knobs.n_sediment_points is not None else
           max(DEFAULT_N_SEDIMENT_POINTS,
               int(np.ceil(sedlayer / dz_grid)) + 3))
    return sedlayer, nzs


def mpirams_sedlayer(env: Environment, absorber_span: float,
                     dz: float) -> float:
    """``sedlayer`` (m) of the mpiramS deck: the depth under the local
    seafloor of ``profl``'s control point ``nzs-1``, and so the top of the
    absorbing layer (:func:`mpirams_absorber_top`). ``absorber_span``
    (:func:`_domain.absorber_span`) is where the automatic domain puts the
    ramp start (``_domain.adequate_zmax``: the real-seabed pad below the
    stack); one depth cell ``dz`` is the floor that keeps control point
    ``nzs-1`` below the seafloor point; the deepest modelled stack
    (``Bottom.total_thickness_max``) is the floor that keeps every layer
    sampled above the layer."""
    return max(float(dz), float(absorber_span),
               float(env.bottom.total_thickness_max()))


def mpirams_absorber_top(env: Environment, engine, grid, ranges, *,
                         knobs) -> np.ndarray:
    """Geometric depth (m) of the top of the absorbing layer of the
    mpiramS deck for ``engine`` / ``grid`` (the ``sedlayer`` its writer
    takes, :func:`mpirams_sedlayer`) at each of ``ranges`` (m). ``profl`` lays its sediment control points from
    the local seafloor — ``depth`` interpolated off the bathymetry at r —
    to ``depth + sedlayer`` (point ``nzs-1``) and puts the last one on the
    domain floor (``mpiramS/src/ram.f90:328-342``), and uacpy raises only
    that last point to ``absorber_attenuation`` (:func:`sediment_profiles`),
    so the layer is ``[depth + sedlayer, zmax]``. Under
    ``earth_curvature`` that ``depth`` is on the flat-earth axis — peramx
    maps the bathymetry it reads (``peramx.f90:328-333``) and leaves
    ``sedlayer`` (read at ``:95``) as given — so the top is
    ``F(seafloor) + sedlayer`` there, mapped back as the output is."""
    seafloor = np.asarray(env.bathymetry.eval(
        range=np.atleast_1d(np.asarray(ranges, dtype=float))), dtype=float)
    sedlayer = mpirams_sedlayer(
        env, absorber_span(env, engine.zmax_frequency, grid.zmax,
                           knobs=knobs), grid.dz)
    if knobs.earth_curvature:
        return np.asarray(flat_earth_depth_inverse(
            flat_earth_depth(seafloor) + sedlayer), dtype=float)
    return seafloor + sedlayer


def sample_layered_column(col, nzs: int, sedlayer: float):
    """Sample ``col`` onto mpiramS's ``nzs`` sediment control points.

    ``profl`` places them at ``zwork = [0, d, d + k·sedlayer/(nzs-3)
    (k = 1..nzs-3), max(zg(n), zwork(nzs-1)+1e-6)]``
    (``mpiramS/src/ram.f90:334-342``) and interpolates the supplied arrays
    between them linearly (``gorp``, ``ram.f90:345-350`` and ``:373-403``).
    Points ``2..nzs-1`` are therefore ``linspace(0, sedlayer, nzs-2)`` below
    the local seafloor, point 1 sits at the sea surface and point ``nzs`` at
    the domain floor — the same depths :func:`control_point_depths`
    returns, which is what lets :func:`sediment_offsets` subtract the
    water column control point by control point.

    Point ``nzs-1`` carries the half-space, so the layer stack ends in a
    step resolved to ``sedlayer/(nzs-3)`` and every depth from there to the
    domain floor is constant.

    Constant is the physically required profile there, not merely the
    convenient one: everything below the half-space top is the absorbing
    layer, whose purpose is to swallow downgoing energy so it cannot
    reflect off the truncated grid at ``zmax``. Collins states the design
    directly — "the bottom of the computational grid (the depth zmax) is
    placed well below the ocean bottom interface and the attenuation is
    increased over the lower few wavelengths of the grid" (RAM manual;
    Collins & Siegmann, *Parabolic Wave Equations with Applications*,
    §1.2.5 "Lossy Media and Absorbing Layers") — and Jensen, Kuperman, Porter & Schmidt,
    *Computational Ocean Acoustics* §7.3.4.3 (Fig. 7.5; the PE's own
    sponge is set up in §6.5.3) adds the constraint that "the
    sponge layer must be designed such that the internal reflections are
    insignificant". A sound-speed gradient inside the sponge is itself a
    refracting, partially reflecting feature, which is exactly what the
    layer exists to prevent; only the attenuation may vary through it.
    Spreading the layer/half-space contrast linearly to ``zmax`` puts that
    gradient across the whole absorber.

    Point 1 repeats the top-of-sediment value: ``matrc`` reads the bottom
    arrays only below the seafloor index
    (``mpiramS/src/matrc.f90:43-55``), so it never enters the water column
    and the water/sediment interface stays a step.
    """
    cp, rho, attn = sample_at_depths(col, nzs - 2,
                                     max_thickness=sedlayer)
    cp[-1] = col.halfspace.sound_speed
    rho[-1] = col.halfspace.density
    attn[-1] = col.halfspace.attenuation
    return (np.concatenate(([cp[0]], cp, [cp[-1]])),
            np.concatenate(([rho[0]], rho, [rho[-1]])),
            np.concatenate(([attn[0]], attn, [attn[-1]])))


def sediment_profile_ranges(env: Environment, *, log) -> List[float]:
    """Ranges the sediment deck carries a profile at: the bottom's own
    breaks plus every range where the water speed at the seafloor moves
    (:func:`varying_seafloor_speeds`), since ``cs`` is referenced to
    the local water column. ``[0.0]`` when one profile serves the whole
    march.

    mpiramS marches the profile nearest the current range
    (``minloc(abs(rp_sed-rint))``, ``ram.f90:241``), so a column switch
    sits midway between two written profiles, and ``Bottom.at`` switches
    midway between two of the bottom's breaks. Where other profiles fall
    between two bottom breaks the two midpoints differ; the switch is
    then put back on the bottom's own by a pair of profiles
    :data:`_SWITCH_PAIR_HALF_GAP_M` either side of it (each nearest to
    its own column), replacing a profile that sat on the switch itself,
    where ``Bottom.at`` ties."""
    breaks = {0.0}
    if env.bottom.is_range_dependent:
        breaks.update(float(r) for r in env.bottom.ranges)
    varying, _cwg = varying_seafloor_speeds(env, log=log)
    if varying is not None:
        breaks.update(float(r) for r in varying)
    if not env.bottom.is_range_dependent:
        return sorted(breaks)
    b_ranges = sorted(float(r) for r in env.bottom.ranges)
    for switch in (0.5 * (a + c) for a, c in zip(b_ranges, b_ranges[1:])):
        below = [r for r in breaks if r < switch]
        above = [r for r in breaks if r > switch]
        if (switch not in breaks and below and above
                and 0.5 * (max(below) + min(above)) == switch):
            continue
        half = min(_SWITCH_PAIR_HALF_GAP_M,
                   0.25 * (switch - max(below)) if below else np.inf,
                   0.25 * (min(above) - switch) if above else np.inf)
        breaks.discard(switch)
        breaks.update((switch - half, switch + half))
    return sorted(breaks)


def sediment_profiles(env, work_dir, nzs, sedlayer, zmax, *, knobs, log):
    """The 7-tuple :func:`prepare_bottom_properties` returns, for every
    seabed shape.

    One profile per range of :func:`sediment_profile_ranges`, each
    sampling the column nearest its range (``Bottom.column_index_at``, the
    same nearest rule ``ram.f90:316-320`` applies when it marches with
    the nearest written profile — so a column switch sits midway between
    the two written samples straddling the bottom break) and referencing
    ``cs`` to the water column at its own seafloor
    (:func:`sediment_offsets`). ``sedlayer`` (:func:`mpirams_sedlayer`)
    reaches the deepest modelled stack, so every layer is sampled; a pure
    half-space samples to the same value at every point. One range → the
    inline profile (``isedrd = 0``); more → the ``.sed`` deck.
    """
    ranges, cs, rho, attn = sampled_sediment_profiles(
        env, nzs, sedlayer, zmax, knobs=knobs, log=log)
    log(f"Sediment: {len(ranges)} profile(s), nzs={nzs}, "
              f"sedlayer={sedlayer:.1f} m")
    if len(ranges) == 1:
        return sedlayer, nzs, cs[:, 0], rho[:, 0], attn[:, 0], 0, ''
    sed_filename = write_sediment_profiles(work_dir, ranges, cs,
                                           rho, attn)
    return (sedlayer, nzs, cs[:, 0].copy(), rho[:, 0].copy(),
            attn[:, 0].copy(), 1, sed_filename)


def sampled_sediment_profiles(env, nzs, sedlayer, zmax, *, knobs, log):
    """``(ranges, cs, rho, attn)``: the sediment profiles the mpiramS deck
    carries (:func:`sediment_profiles`), one column per range of
    :func:`sediment_profile_ranges`, written nowhere; ``attn``'s last
    point is the absorbing layer's floor."""
    bottom = env.bottom
    ranges = sediment_profile_ranges(env, log=log)
    cs = np.zeros((nzs, len(ranges)))
    rho = np.zeros((nzs, len(ranges)))
    attn = np.zeros((nzs, len(ranges)))
    for i, rng in enumerate(ranges):
        col = bottom.columns[bottom.column_index_at(range=rng)]
        cp_abs, rho[:, i], attn[:, i] = sample_layered_column(
            col, nzs, sedlayer)
        cs[:, i] = sediment_offsets(env, rng, cp_abs, nzs,
                                    sedlayer, zmax)
    # ``gorp`` interpolates linearly between control points
    # (``ram.f90:373-405``), so the last point sets the ramp below
    # ``seafloor + sedlayer``: the default never ramps down into it, a pinned
    # value is written as given (:func:`_domain.absorber_floor_attenuation`).
    attn[-1, :] = absorber_floor_attenuation(attn[-2, :], knobs=knobs)
    # mpiramS fixes the water density at 1 (``profl``: rhob is the
    # seabed's alone), so the absolute g/cm³ become ratios here, as
    # ``_collins.collins_deck_base`` does for the Collins decks.
    rho = rho / float(env.water_density)
    return ranges, cs, rho, attn


def varying_seafloor_speeds(env: Environment, *, log):
    """``(ranges, cwg)`` when the water speed at the seafloor varies with
    range, else ``(None, None)``.

    A range-independent bottom still needs one sediment profile per range
    whenever ``cwg`` moves, because mpiramS reconstructs the sediment
    speed as ``cwg + cs`` against the *local* water column.
    """
    ranges = seafloor_speed_ranges(env)
    if len(ranges) < 2:
        return None, None
    cwg = np.array([water_speed_at_seafloor(env, r) for r in ranges])
    if float(np.ptp(cwg)) <= _CWG_RANGE_TOL:
        return None, None
    log(
        f"Seafloor water speed varies {cwg.min():.1f}-{cwg.max():.1f} m/s "
        f"over range; writing {len(ranges)} sediment profiles so the "
        f"sediment speed stays referenced to the local seafloor."
    )
    return ranges, cwg


def write_sediment_profiles(work_dir, ranges, cs_profiles,
                             rho_profiles, attn_profiles) -> str:
    """Write the mpiramS ``.sed`` deck and return its filename."""
    sed_filename = 'sediment.sed'
    write_mpirams_sediment(work_dir / sed_filename, np.asarray(ranges, float),
                           cs_profiles, rho_profiles, attn_profiles)
    return sed_filename


def resolve_mpirams_tl(env, source, receiver, *,
                        notices=None, knobs, log) -> dict:
    """Stage 3 of an mpiramS COHERENT_TL run: the grid at the source
    frequency, the deck's ``(fc, Q, T)`` sweep collapsed to the one bin
    at fc (Q→∞, T=1), the only bin the TL field keeps."""
    freq = float(source.frequencies[0])
    zsrc = float(np.min(source.depths))
    ranges = receiver.ranges
    rmax = float(np.max(ranges))

    searches = []
    dr, dz = resolve_mpirams_grid(env, freq, rmax, zs=zsrc,
                                  notices=notices, searches=searches,
                                  knobs=knobs, log=log)

    # COHERENT_TL collapses the mpiramS broadband window to one bin
    # (Q→∞, T=1): a band narrower than one bin marches fc alone
    # (``peramx.f90:370``).
    Q_tl = 1e6
    T_tl = 1.0
    # The deck carries (fc, Q, T) and the serial binary derives the
    # marched bins from it with no positivity guard of its own; the
    # same check the broadband path runs refuses the deck here, before
    # any file exists.
    marched = broadband_frequencies(freq, Q_tl, T_tl)
    log(
        f"mpiramS (TL mode): freq={freq:.1f} Hz, zs={zsrc:.1f} m, "
        f"dr={dr:.1f} m, dz={dz:.3f} m, Q={Q_tl:g}, T={T_tl:g}s"
    )
    log(f"Output grid: {len(ranges)} ranges x {len(receiver.depths)} depths")
    grid, rs = resolve_mpirams_deck(
        env, source, receiver, freq, Q_tl, T_tl, dr, dz, zmax_freq=freq,
        search=loosest_search(searches), notices=notices, knobs=knobs,
        log=log)
    return dict(fc=freq, q_factor=Q_tl, record_duration=T_tl, bandwidth=None, df=None,
                marched_frequencies=marched, requested_frequencies=None,
                zmax_frequency=freq, stability_range=rs, grids=(grid,))


def resolve_mpirams_band(env, source, receiver, *,
                          notices=None, knobs, log) -> dict:
    """Stage 3 of an mpiramS BROADBAND / TIME_SERIES run.

    The band (``source.frequencies``) is marched as the ``(fc, Q, T)``
    sweep derived from it (:func:`_band.resolve_broadband_grid`), a
    superset of its bins, and the result carries exactly the band's bins
    (``requested_frequencies``). mpiramS marches every bin of the sweep on
    ONE grid (deltaz/deltar are read once,
    peramx.f90:78-79, and the depth grid is sized at :391 before the
    frequency loop opens at :414-417), so the grid is sized at the band
    EDGES, not at fc: both steps at freq_max, where the wavelength is
    shortest and the Padé error per step largest, and the absorbing
    layer at freq_min, where it is longest.

    This is the same one-grid-for-the-band split as
    :func:`_collins.resolve_collins_band`: both steps at freq_max, the
    absorbing layer at freq_min. Over a 50-350 Hz band a freq_min dr is
    6x coarser and its Lytaev error at 350 Hz is ~19x the freq_max value,
    while the freq_max grid costs only ~15% more range steps than a grid
    sized at fc.

    A band that is not uniform is refused: no ``(fc, Q, T)`` sweep marches
    it (the Collins backends march it bin by bin).
    """
    freq, Q_bb, T_bb = resolve_broadband_grid(source, log=log)
    if Q_bb is None:
        # mpiramS's own rule: its loop marches the (fc, Q, T) sweep, bins
        # at fc + m/T (peramx.f90:353-379). A TIME_SERIES band off one
        # ladder was refused for its synthesis before this
        # (models._band.refuse_a_band_not_uniform_ascending), so the run
        # here is BROADBAND.
        spacings = np.diff(np.atleast_1d(
            np.asarray(source.frequencies, dtype=float)))
        raise ConfigurationError(
            f"RAM.run(run_mode=BROADBAND): the band is not uniformly spaced "
            f"(spacing runs from {spacings.min():.6g} Hz to "
            f"{spacings.max():.6g} Hz), and the mpiramS backend "
            f"(backend='mpirams') marches an (fc, Q, T) sweep, whose bins "
            f"sit at fc + m/T.",
            remediation=("Pass a Source listing equispaced frequencies, or "
                         "a Collins backend (backend='ramgeo' / 'rams' / "
                         "'ramsurf'), which marches any list of frequencies "
                         "on BROADBAND, one launch per bin."),
            code='frequencies.not_equispaced', parameter='frequencies')
    rmax = float(np.max(receiver.ranges))
    target = np.atleast_1d(np.asarray(source.frequencies, dtype=float))
    marched = broadband_frequencies(freq, Q_bb, T_bb)
    freq_min = float(np.min(target))
    freq_max = float(np.max(target))

    searches = []
    dr, dz = resolve_mpirams_grid(
        env, freq_max, rmax, zs=float(np.min(source.depths)), notices=notices,
        searches=searches, knobs=knobs, log=log)
    log(
        f"mpiramS (broadband): fc={freq:.1f} Hz, Q={Q_bb}, T={T_bb}s, "
        f"band={freq_min:.2f}-{freq_max:.2f} Hz, "
        f"dr={dr:.1f} m, dz={dz:.3f} m (both at freq_max), "
        f"absorber at freq_min"
    )
    log(f"Bandwidth: {2.0 * freq / Q_bb:.2f} Hz "
              f"(fc ± {freq / Q_bb:.2f} Hz)")
    grid, rs = resolve_mpirams_deck(
        env, source, receiver, freq, Q_bb, T_bb, dr, dz, zmax_freq=freq_min,
        search=loosest_search(searches), notices=notices, knobs=knobs,
        log=log)
    report_band_grid_cost(env, 'mpirams', grid, freq_min, freq_max,
                          notices=notices, knobs=knobs, log=log)
    return dict(fc=freq, q_factor=Q_bb, record_duration=T_bb,
                bandwidth=2.0 * freq / Q_bb, df=1.0 / T_bb,
                marched_frequencies=marched, requested_frequencies=target,
                zmax_frequency=freq_min, stability_range=rs, grids=(grid,))


def resolve_mpirams_deck(env, source, receiver, freq: float,
                          q_factor: float, record_duration: float, dr: float, dz: float, *,
                          zmax_freq: float, search=None, notices=None, knobs,
                          log):
    """``(grid, rs)``: the domain depth and the stability range one
    mpiramS deck carries, with the checks the deck needs before any file
    is written.

    mpiramS plants the source identically to the Collins backends
    (ram.f90:110-114) and its solver also starts at row 2
    (solvetri.f90:46), so the row-1 check applies to every source depth
    here too. ``zmax_freq`` sizes the domain depth and the absorbing
    layer, both of which scale with wavelength; a broadband caller
    passes ``freq_min`` so the layer is ``absorber_width_wavelengths``
    wavelengths deep at the longest wavelength in the band rather than at
    fc. ``search`` is the Lytaev search that chose ``dr`` / ``dz``
    (:class:`_grid.GridSearch`, ``None`` for pinned steps); the grid records
    it with the deck's stability terms, sediment points and absorber
    floors (:class:`RamGrid`).
    """
    depths = np.atleast_1d(np.asarray(source.depths, dtype=float))
    for zs in depths:
        check_source_row_is_solved(float(zs), dz)
    rmax = float(np.max(receiver.ranges))
    zmax_pe = mpirams_zmax(env, float(zmax_freq), dz, max_range=rmax,
                           source_depth=float(depths.max()),
                           notices=notices, knobs=knobs, log=log)
    for zs in depths:
        check_source_inside_the_domain(deck_depth(float(zs), knobs=knobs), dz,
                                       deck_depth(zmax_pe, knobs=knobs))
    check_mpirams_memory(
        zmax_pe, dz, freq, q_factor, record_duration,
        len(np.atleast_1d(receiver.ranges)),
        len(np.atleast_1d(receiver.depths)), notices=notices, knobs=knobs)
    warn_if_decimated_depths_undersample(
        'mpirams', dz,
        float(np.max(broadband_frequencies(freq, q_factor, record_duration))),
        notices=notices, knobs=knobs)
    rs = (knobs.stability_range if knobs.stability_range is not None
          else rmax)
    warn_stability_range_inert_on_a_multi_range_grid(receiver,
                                                     notices=notices,
                                                     knobs=knobs)
    transformed = (flat_earth_depth(zmax_pe) if knobs.earth_curvature
                   else float(zmax_pe))
    sedlayer, nzs = mpirams_sediment_points(
        env, absorber_span(env, zmax_freq, zmax_pe, knobs=knobs), dz,
        knobs=knobs)
    _ranges, _cs, _rho, attn = sampled_sediment_profiles(
        env, nzs, sedlayer, zmax_pe, knobs=knobs, log=log)
    return RamGrid(
        frequency=float(freq), dr=float(dr), dz=float(dz), zmax=zmax_pe,
        n_depth_points=int(np.floor(transformed / float(dz) - 0.5)) + 2,
        n_stability=stability_terms(knobs), n_sediment_points=nzs,
        absorber_attenuation=tuple(float(a) for a in attn[-1, :]),
        search_accuracy=None if search is None else search.accuracy,
        search_angle_max_deg=(None if search is None
                              else search.angle_max_deg),
    ), rs


def resolve_mpirams_grid(env, freq: float, rmax: float,
                          zs: Optional[float] = None, *, notices=None,
                          searches=None, knobs, log):
    """``(dr, dz)`` for an mpiramS march: user values where pinned, the
    Lytaev Padé-error optimizer for whatever is still ``None``.

    mpiramS reads ``deltaz``/``deltar`` once (``peramx.f90:78-79``) and
    sizes its depth grid once (``icount = floor(zmax/deltaz - 0.5) + 2``,
    ``:391``) *before* the frequency loop opens at ``:414-417``, so the one
    grid this returns marches every bin of a broadband band. Broadband
    callers therefore pass the band's **highest** frequency: both steps
    have to resolve the shortest wavelength in the band, and a step sized
    lower in the band is under-resolved for every bin above it.

    ``dr`` is the *longest* step mpiramS takes, not the step it takes
    everywhere. The march lands exactly on each requested output range
    (``ram.f90``, the ``abs(rend-rnow)<abs(deltar)`` branch), so a leg
    shorter than ``dr`` is marched in one step of that leg's length and
    the effective step is ``min(dr, leg)``. Nothing here needs to know
    the receiver grid for that: overshooting a requested range is
    impossible at any ``dr`` on any grid, which is a property of the
    Fortran and is pinned by
    ``test_ram_backends.TestMarchLandsOnEachOutputRange``.

    With ``zmax`` pinned the automatic ``dz`` is moved, to the finer side,
    onto a value dividing it (:func:`dz_dividing_the_domain`): mpiramS's
    depth grid is right only on that lattice (:func:`mpirams_zmax`).
    ``searches``, when a list, receives the Lytaev search's ε and θ
    (:class:`_grid.GridSearch`).
    """
    dr = float(knobs.dr) if knobs.dr is not None else None
    dz = float(knobs.dz) if knobs.dz is not None else None
    if dr is None or dz is None:
        dr_auto, dz_auto = compute_grid_lytaev(
            env, freq, max_range=rmax, kind='mpirams', zs=zs,
            notices=notices, searches=searches, knobs=knobs, log=log
        )
        dr = dr_auto if dr is None else dr
        if dz is None:
            dz = (dz_auto if knobs.zmax is None else dz_dividing_the_domain(
                env, float(knobs.zmax), dz_auto, knobs=knobs))
    warn_if_trapped_modes_unresolved(env, freq, 'mpirams', dr, dz,
                                     rmax, notices=notices, knobs=knobs,
                                     log=log)
    return dr, dz


def check_mpirams_output_range_spacing(receiver: Receiver) -> None:
    """Refuse an output range grid mpiramS would march onto fewer
    positions than it has entries.

    The march steps toward each requested range until it is within
    ``MPIRAMS_RANGE_TOL`` of it and then records the position it
    stopped at as that range's ``rout`` entry (``ram.f90:169``, ``:271``).
    A pair of requested ranges closer together than the tolerance
    therefore shares one position, both ``rout`` entries holding the field
    there. Both run modes take each requested range from the recorded
    entry nearest it (:func:`_psif_on_receiver_ranges`) and label the
    Field with ``receiver.ranges``, so they would return that one field
    under two different ranges. Raised from ``validate_inputs`` so both
    run modes get the same answer before a deck is written.
    """
    ranges = np.atleast_1d(np.asarray(receiver.ranges, dtype=float))
    gaps = np.diff(ranges)
    tight = np.flatnonzero(gaps < MPIRAMS_RANGE_TOL)
    if tight.size == 0:
        return
    i = int(tight[0])
    raise ConfigurationError(
        f"RAM:mpirams: receiver.ranges[{i}]={ranges[i]:.6g} m and "
        f"receiver.ranges[{i + 1}]={ranges[i + 1]:.6g} m are "
        f"{float(gaps[i]):.6g} m apart — closer than the "
        f"{MPIRAMS_RANGE_TOL} m the mpiramS march resolves. It stops "
        f"stepping once it is within that distance of a requested range "
        f"and reports the position it stopped at, so the two would come "
        f"back as one output range. {int(tight.size)} pair(s) in this "
        f"grid are that close.",
        remediation=(
            f"Space receiver.ranges at least {MPIRAMS_RANGE_TOL} m "
            f"apart, or pass RAM(backend='ramgeo'), whose output grid is "
            f"the binary's own uniform range axis and is interpolated "
            f"onto receiver.ranges at any spacing."
        ),
    )


def mpirams_field_shape(zmax_pe: float, dz: float, freq: float,
                         q_factor: float, record_duration: float, n_ranges: int, *, knobs,
                         depth_decimation=None):
    """``(nzo, nf, nr)`` of the field ``psif`` this deck makes mpiramS
    allocate, from the binary's own arithmetic: ``icount =
    floor(zmax/deltaz - 0.5) + 2`` on the transformed ``zmax``
    (``peramx.f90:391``, after the ``:268-274`` flat-earth rescale),
    ``nzo`` = every ``dzm``-th of those (``:393-396``; ``dzm`` the knob's
    ``depth_decimation`` unless one is given), ``nf`` the ``(fc, Q, T)``
    sweep and ``nr`` the ranges file."""
    transformed = (flat_earth_depth(zmax_pe) if knobs.earth_curvature
                   else float(zmax_pe))
    icount = int(np.floor(transformed / float(dz) - 0.5)) + 2
    dzm = max(1, int(knobs.depth_decimation if depth_decimation is None
                     else depth_decimation))
    nzo = len(range(1, icount + 1, dzm))
    nf = int(broadband_frequencies(freq, q_factor, record_duration).size)
    return nzo, nf, int(n_ranges)


#: Bytes one mpiramS thread holds per depth point while it marches, beside
#: its ``psi(nz+2, nr)`` buffer (``ram.f90:158``, THREADPRIVATE at
#: ``fld.f90:10``): the Padé matrices ``r1..s3``, six complex(8) per Padé
#: term (``matrc.f90:24-25``), six complex vectors (``uu``, ``f3``, ``ksq``,
#: ``ksqw``, ``ksqb``, ``solvetri``'s ``v``; ``mattri.f90:12``,
#: ``profiles.f90:8``, ``matrc.f90:41``, ``solvetri.f90:19``) and about ten
#: real ones (``f1``, ``f2``, ``cwg``, ``rhob``, ``alpw``, ``alpb``,
#: ``csg``, ``attng``, the spline's ``gorp2`` and ``attwg``).
_MPIRAMS_COMPLEX_VECTORS_PER_DEPTH = 6
_MPIRAMS_REAL_VECTORS_PER_DEPTH = 10


def mpirams_threads(n_frequencies: int) -> int:
    """How many mpiramS threads march at once: the OpenMP thread count of
    :func:`~uacpy.models._launch.openmp_thread_env` (an exported
    ``OMP_NUM_THREADS``, 1 in a ``run_parallel`` worker, else one per CPU),
    at most one per frequency — each thread allocates its arrays inside the
    frequency loop it runs (``peramx.f90:414-439``)."""
    env, _ = openmp_thread_env()
    try:
        threads = int(env.get('OMP_NUM_THREADS', os.cpu_count() or 1))
    except ValueError:
        threads = os.cpu_count() or 1
    return max(1, min(int(n_frequencies), threads))


def mpirams_march_bytes(zmax_pe: float, dz: float, n_ranges: int,
                        n_threads: int, *, knobs) -> int:
    """Bytes the mpiramS march holds across ``n_threads`` threads on a grid
    of ``nz = floor(zmax/dz - 0.5)`` depth rows (``ram.f90:56``, on the
    transformed ``zmax``): per thread and depth row, the arrays of
    :data:`_MPIRAMS_COMPLEX_VECTORS_PER_DEPTH` and the ``psi`` buffer of
    ``n_ranges`` (16 bytes each) and :data:`_MPIRAMS_REAL_VECTORS_PER_DEPTH`
    (8 bytes each)."""
    transformed = (flat_earth_depth(zmax_pe) if knobs.earth_curvature
                   else float(zmax_pe))
    rows = int(np.floor(transformed / float(dz) - 0.5)) + 2
    per_row = (16 * (6 * int(knobs.n_pade)
                     + _MPIRAMS_COMPLEX_VECTORS_PER_DEPTH + int(n_ranges))
               + 8 * _MPIRAMS_REAL_VECTORS_PER_DEPTH)
    return int(n_threads) * rows * per_row


def mpirams_peak_bytes(zmax_pe, dz, freq, q_factor, record_duration,
                       n_ranges, n_depths, *, depth_decimation, knobs) -> int:
    """What an mpiramS run holds at its peak, in bytes: the field it makes
    the binary allocate (:func:`mpirams_field_shape`, here at
    ``depth_decimation``) times :data:`_MPIRAMS_FIELD_COPIES`, the
    ``n_depths`` receiver rows times :data:`_MPIRAMS_RECEIVER_ROW_COPIES`,
    and the arrays its threads march with (:func:`mpirams_march_bytes`)."""
    nzo, nf, nr = mpirams_field_shape(
        zmax_pe, dz, freq, q_factor, record_duration, n_ranges,
        knobs=knobs, depth_decimation=depth_decimation)
    per_sample = _MPIRAMS_FIELD_BYTES_PER_SAMPLE
    return (_MPIRAMS_FIELD_COPIES * per_sample * nzo * nf * nr
            + _MPIRAMS_RECEIVER_ROW_COPIES * per_sample * int(n_depths)
            * nf * nr
            + mpirams_march_bytes(zmax_pe, dz, nr, mpirams_threads(nf),
                                  knobs=knobs))


def check_mpirams_memory(zmax_pe, dz, freq, q_factor, record_duration,
                         n_ranges, n_depths, *, notices=None, knobs) -> None:
    """Weigh what an mpiramS run holds at its peak
    (:func:`mpirams_peak_bytes`: the field it will allocate and the copy
    the reader makes of it, the receiver rows the wrapper converts, and
    the arrays its threads march with) with
    :func:`~uacpy.models._budget.memory_budget` before the deck is written:
    its notice goes to ``notices``, and a run over what the host reports
    free is refused, naming the ``depth_decimation`` that fits and, when
    that one is past the faithful bound, the receiver-range count that fits
    at the bound.

    The binary has no estimate of its own (``allocate(psif(nzo,nf,nr))``
    at ``peramx.f90:399`` is the first thing that fails), so a many-range
    broadband run over many bins would die of a MemoryError or an OOM
    kill after the march. The march arrays grow with the depth rows alone,
    which a pinned ``accuracy`` marches with no depth-point cap
    (:func:`_grid.grid_for_pinned_accuracy`).
    """
    dzm = max(1, int(knobs.depth_decimation))
    nzo, nf, nr = mpirams_field_shape(zmax_pe, dz, freq, q_factor,
                                      record_duration, n_ranges, knobs=knobs)
    top = float(np.max(broadband_frequencies(freq, q_factor,
                                             record_duration)))
    faithful = faithful_depth_decimation(dz, top)
    field = _MPIRAMS_FIELD_BYTES_PER_SAMPLE * nzo * nf * nr
    rows = _MPIRAMS_FIELD_BYTES_PER_SAMPLE * int(n_depths) * nf * nr
    threads = mpirams_threads(nf)
    march = mpirams_march_bytes(zmax_pe, dz, nr, threads, knobs=knobs)

    def peak(decimation, ranges=nr):
        return mpirams_peak_bytes(zmax_pe, dz, freq, q_factor,
                                  record_duration, ranges, n_depths,
                                  depth_decimation=decimation, knobs=knobs)

    total = peak(dzm)
    gib = 1024.0 ** 3
    fits = ''
    available = _budget.available_memory_bytes()
    if available is not None and total > available:
        fits = _mpirams_fitting_settings(peak, available, nr=nr,
                                         faithful=faithful,
                                         depth_rows=mpirams_field_shape(
                                             zmax_pe, dz, freq, q_factor,
                                             record_duration, nr,
                                             knobs=knobs,
                                             depth_decimation=1)[0])
    notice = memory_budget(
        total, model_name='RAM:mpirams', what='mpiramS field and march',
        detail=(
            f"this deck makes the binary allocate a field of nzo={nzo} "
            f"depths × nf={nf} frequencies × nr={nr} ranges, "
            f"{field / gib:.2f} GiB of complex(8) (peramx.f90:399), and the "
            f"reader holds a copy of it "
            f"({_MPIRAMS_FIELD_COPIES * field / gib:.2f} GiB for the two); "
            f"the wrapper converts the {int(n_depths)} receiver depths of it "
            f"({_MPIRAMS_RECEIVER_ROW_COPIES * rows / gib:.2f} GiB at its "
            f"peak); its {threads} marching thread(s) hold "
            f"{march / gib:.2f} GiB of arrays over the dz={float(dz):.4g} m "
            f"depth grid (ram.f90:158, matrc.f90:24-25) — "
            f"{total / gib:.2f} GiB in all."),
        remediation=(
            f"{fits}Thin the field with depth_decimation (every n-th depth; "
            f"the receiver depths are then interpolated between the kept "
            f"depths, faithful while they stay under a quarter wavelength "
            f"apart at the band's top, {top:g} Hz: depth_decimation <= "
            f"{faithful} here), "
            "fewer receiver ranges, or fewer frequency bins (a Source "
            "listing a narrower or coarser band); shrink the march with "
            "a coarser dz (a looser accuracy, or accuracy unset), a "
            "shallower zmax, or fewer threads (OMP_NUM_THREADS)."))
    if notice is not None:
        give_notice(notices, notice.message, notice.category,
                    skip_file_prefixes=USER_FRAME_SKIP)


def _mpirams_fitting_settings(peak, available, *, nr, faithful,
                              depth_rows) -> str:
    """The sentence an mpiramS memory refusal opens its remedy with: the
    smallest ``depth_decimation`` whose run ``peak(decimation)`` fits in
    ``available`` bytes, and, when that one is past the ``faithful`` bound,
    the most receiver ranges that fit at the bound
    (``peak(faithful, ranges)``). ``depth_rows`` is the undecimated row
    count, the decimation that keeps one depth. Both searches bisect: the
    peak shrinks as the decimation grows and grows with the ranges."""
    free = available / 1024.0 ** 3
    lo, hi = 1, depth_rows + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if peak(mid) <= available:
            hi = mid
        else:
            lo = mid + 1
    fit = lo if lo <= depth_rows else None
    if fit is not None and fit <= faithful:
        return f"depth_decimation={fit} fits the {free:.1f} GiB free. "
    lo, hi = 0, nr
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if peak(faithful, mid) <= available:
            lo = mid
        else:
            hi = mid - 1
    head = (f"No depth_decimation alone fits this run in the {free:.1f} GiB "
            f"free" if fit is None else
            f"depth_decimation alone cannot fit this run faithfully: "
            f"<= {faithful} is faithful, and it fits the {free:.1f} GiB "
            f"free from {fit}")
    if lo == 0:
        return (f"{head}; at depth_decimation={faithful} no receiver-range "
                f"count fits either. ")
    return (f"{head}; at depth_decimation={faithful} it fits with at most "
            f"{lo} of the {nr} receiver ranges. ")


def write_mpirams_deck(inputs, *, knobs, log) -> Path:
    """Stage 4 of an mpiramS run: every input file the march reads —
    ``ssp.dat``, the bathymetry and sediment files, the water-attenuation
    table, ``ranges.dat`` — and ``in.pe``, whose path it returns, all from
    ``inputs.settings.engine``.

    One writer for the narrowband and broadband decks, which differ only
    in the ``(fc, Q, T)`` sweep they carry — keeping one writer is what
    stops the two from drifting apart. The domain depth and the absorbing
    layer are the ones stage 3 sized at ``zmax_frequency`` (the band's
    lowest frequency, so the layer is ``absorber_width_wavelengths``
    wavelengths deep at the longest wavelength in the band rather than
    at fc).
    """
    env = inputs.env
    source = inputs.source
    receiver = inputs.receiver
    work_dir = inputs.work_dir
    engine = inputs.settings.engine
    grid = launch_grid(inputs)
    freq, Q, T = engine.fc, engine.q_factor, engine.record_duration
    dz = grid.dz
    zmax_pe = grid.zmax
    rmax = float(np.max(receiver.ranges))
    ssp_filename = prepare_ssp(env, work_dir, zmax_pe, dz, log=log)
    bth_filename = prepare_bathymetry(env, rmax, work_dir)
    sedlayer, nzs, cs, rho_arr, attn_arr, isedrd, sed_filename = \
        prepare_bottom_properties(
            env, work_dir,
            absorber_span(env, engine.zmax_frequency, zmax_pe, knobs=knobs),
            zmax_pe, dz=dz, knobs=knobs, log=log)
    water_attn_filename = (
        write_mpirams_water_attenuation(env, work_dir, freq, Q, T,
                                        zmax_pe, knobs=knobs)
        if water_attenuation_active(env) else '')

    write_mpirams_ranges(work_dir / 'ranges.dat', receiver.ranges)

    # mpiramS's horizontal-interpolation branch (ihorz=1) resamples the
    # SSP onto a uniform grid of nrp=nint(rmax/10000) points
    # (peramx.f90:253). For rmax < 5 km that rounds to nrp=0 -> a
    # zero-length allocate, an all-NaN sound-speed field, IEEE
    # divide-by-zero and a SIGABRT (exit -6); for rmax < 15 km it
    # collapses range dependence to 1-2 coarse 10-km samples. Always use
    # ihorz=0 so mpiramS steps directly between the per-range profiles
    # uacpy already builds in prepare_ssp (_domain.ssp_range_axis) — both
    # crash-free and more faithful than the buggy 10-km resample.
    deck = work_dir / 'in.pe'
    write_mpirams_inpe(
        filepath=deck,
        fc=freq,
        q_factor=Q,
        record_duration=T,
        zs=float(source.depths[0]),
        dz=dz,
        dr=grid.dr,
        n_pade=knobs.n_pade,
        n_stability=stability_terms(knobs),
        stability_range=engine.stability_range,
        depth_decimation=knobs.depth_decimation,
        ssp_filename=ssp_filename,
        earth_curvature=bool(knobs.earth_curvature),
        horizontal_interpolation=False,
        bathymetry_from_file=True,
        bth_filename=bth_filename,
        sedlayer=sedlayer,
        n_sediment_points=nzs,
        cs=cs,
        rho=rho_arr,
        attn=attn_arr,
        range_dependent_sediment=bool(isedrd),
        sed_filename=sed_filename,
        c0=engine.c0,
        water_attn_filename=water_attn_filename,
    )
    return deck


def write_mpirams_water_attenuation(env: Environment,
                                     work_dir: Path, freq: float,
                                     q_factor: float, record_duration: float,
                                     zmax_pe: float, *, knobs) -> str:
    """Write mpiramS's water-attenuation table and return its name.

    One column per bin of the ``(fc, Q, T)`` sweep the binary marches
    (:func:`_band.broadband_frequencies`; the binary refuses a column set that
    does not match), each the block :func:`_domain.water_attenuation_block`
    would give a Collins deck at that bin, on the r = 0 sound-speed
    column — the table is range-independent, and the local wavelength
    moves by under a percent across any SSP's range dependence. Depths
    are written in the deck's frame (:func:`_domain.deck_depth`), which is the
    grid ``wksqw`` interpolates onto.
    """
    frequencies = broadband_frequencies(float(freq), float(q_factor),
                                        float(record_duration))
    depths = water_attenuation_depths(env, zmax_pe)
    c = ssp_column(env, 0.0, depths)
    absorption = _absorption_law(env.absorption)
    if absorption._needs_node_sound_speed:
        table = np.column_stack([
            water_alpha_dB_per_wavelength(env, float(f), depths, c)
            for f in frequencies
        ])
    else:
        # One ``alpha`` call over the whole sweep: one out-of-range
        # notice for the band, not one per bin.
        alpha_m = np.asarray(absorption.table(
            frequencies, depths=depths, units='dB/m').data,
            dtype=float).reshape(depths.size, np.size(frequencies))
        table = alpha_m * c[:, None] / np.asarray(frequencies)[None, :]
    name = 'water_attn.dat'
    write_water_attenuation_file(work_dir / name, deck_depth(depths,
                                                             knobs=knobs),
                                 frequencies, table)
    return name


def assemble_tl_field(result, env, source, receiver, work_dir,
                       engine, grid, *, knobs, model_name, provenance,
                       cleanup):
    """Stage 5 of an mpiramS COHERENT_TL run: the TL :class:`Field` from a
    finished ``psif`` result — pick the centre-frequency bin, take it onto
    the receiver depths (:func:`_psif_on_receiver_depths`), convert it to
    travelling-wave pressure on the ranges the march recorded, take it onto
    the receiver ranges (:func:`_psif_on_receiver_ranges`) and mask the
    absorbing layer
    (:func:`_domain.mask_absorbing_layer`). ``grid`` is the one grid the
    run marched (``engine.grids[0]``); a receiver at r = 0 is scaled at its
    ``dr``."""
    freq, dr = grid.frequency, grid.dr
    psif = result.pe_field  # (nzo, nf, nr)
    zg = result.depths
    rout = result.ranges

    # Center-frequency bin: nearest to fc. mpiramS sweeps a band
    # symmetric about fc, so odd nf has an exact middle; for an even
    # custom (Q,T) band this picks the closest bin (nf//2 would bias to
    # fc+Δf/2).
    center_idx = int(np.argmin(np.abs(result.frequencies - freq)))
    # pressure at center freq for all depths and ranges: (nzo, nr)
    pressure = psif[:, center_idx, :]

    # Interpolate COMPLEX PRESSURE from PE grid to receiver grid
    # BEFORE computing TL. Interpolating in dB destroys interference
    # nulls because linear interpolation of log-scale values smooths
    # out the sharp zeros in the field. Valid here — mpiramS writes its
    # output on the receiver range grid (write_mpirams_ranges), so psif is
    # not undersampled in range. The Collins backends interpolate depth
    # the same way and need the modulus/phasor split in range only
    # (interp_envelope_to_receiver_grid).

    # A NaN sample in the centre-frequency slice (PE divergence, or a depth
    # the march did not resolve) stays NaN through the interpolation and
    # reaches the user as no data, together with the receiver cells that
    # read it.
    n_nan_p = int(np.count_nonzero(~np.isfinite(pressure)))
    if n_nan_p > 0:
        warnings.warn(
            f"RAM:mpirams: {n_nan_p}/{pressure.size} complex samples are "
            f"NaN/inf — the march did not solve there. They are returned "
            f"as no data, along with every receiver cell that "
            f"interpolates one, rather than as a level.",
            NumericsWarning, skip_file_prefixes=USER_FRAME_SKIP
        )

    # Collins' RAM convention (ram1.5.f, User Guide eq 4):
    #   psi = uu * f3 has r^{-1/2} removed from the actual pressure.
    #   TL = -20*log10(|psi|) + 10*log10(r)
    #
    # In mpiramS, psif = psi * exp(i*(k0*r + pi/4)) / (4*pi),
    # so |psi| = |psif| * 4*pi.
    #
    # Convert the mpiramS .psif output to engineering travelling-wave
    # pressure on the ranges the march recorded (see
    # ``models/ram/_pe_phase.py``), as the band path does. ``Field.dB`` only
    # needs |p|, but downstream consumers that do coherent integration get
    # a meaningful phase. A receiver at r = 0 is scaled at dr so the rest of
    # the row still computes; mask_source_axis NaNs that column after
    # assembly.
    rout_safe = np.asarray(rout, dtype=np.float64).copy()
    rout_safe[rout_safe <= 0.0] = dr
    pressure = _psif_on_receiver_depths(pressure, zg, receiver)
    with np.errstate(divide='ignore', invalid='ignore'):
        pressure = psi_to_travelling_wave(
            pressure,
            convention='mpirams',
            ranges=rout_safe,
            range_axis=1,
        ).astype(np.complex128)
    pressure_field = _psif_on_receiver_ranges(pressure, rout, receiver,
                                              model_name=knobs.model_name)
    # An exactly-zero sample is the pressure-release surface node (z = 0,
    # where mpiramS's field is identically zero). It is left at zero: the
    # shared ``transmission_loss_dB`` reports it as the one no-energy loss
    # (+inf) every model reports, rather than this wrapper writing a level
    # of its own.

    field = Field(
        data=pressure_field,
        coords={'depth': receiver.depths, 'range': receiver.ranges},
        **result_kwargs(
            model_name, provenance, source,
            phase_reference='travelling_wave',
            backend='mpirams',
            frequencies=float(freq),
        )
    )
    field = mask_source_axis(model_name, field, source)
    field.data = mask_absorbing_layer(
        "RAM:mpirams", field.data, receiver.depths,
        mpirams_absorber_top(env, engine, grid, receiver.ranges, knobs=knobs))
    attach_output_paths(
        field, work_dir, '',
        primary_files=(('psif_file', 'psif.dat'),), cleanup=cleanup
    )
    return field


def _on_requested_ranges(pressure, rout, rcv_ranges):
    """``(pressure, reached)``: the march's ``(.., n_rout)`` columns taken
    onto the requested ``rcv_ranges`` (last axis), each from the recorded
    range nearest it when that lies within :data:`MPIRAMS_RANGE_TOL`,
    NaN where none does; ``reached`` marks the requested ranges found."""
    rout = np.asarray(rout, dtype=np.float64)
    pos = np.searchsorted(rout, rcv_ranges)
    left = np.clip(pos - 1, 0, rout.size - 1)
    right = np.clip(pos, 0, rout.size - 1)
    nearest = np.where(np.abs(rout[left] - rcv_ranges)
                       <= np.abs(rout[right] - rcv_ranges), left, right)
    reached = np.abs(rout[nearest] - rcv_ranges) <= MPIRAMS_RANGE_TOL
    out = np.array(pressure[..., nearest], dtype=np.complex128)
    out[..., ~reached] = np.nan
    return out, reached


def _psif_on_receiver_depths(pressure, zg, receiver):
    """``pressure`` on the march's depth grid ``zg`` (axis 0) taken onto
    ``receiver.depths``: linear between the two ``zg`` samples around each
    receiver depth, NaN outside ``zg`` (never an edge extrapolation). ``zg``
    is monotone but not uniform: with ``earth_curvature=1`` peramx
    un-transforms it by ``zg/(1 + eps/2 + eps²/3)``, ``eps = zg/Re``
    (``peramx.f90:444-449``).

    Both mpiramS assemblies take the receiver depths first, on the field as
    read: every later step (the phase factors, the bins, the ranges) then
    works on the receiver rows alone, not on every depth the binary wrote.
    Depth is interpolated on its own axis, then the range columns are taken
    (:func:`_psif_on_receiver_ranges`), rather than through
    :func:`~uacpy.acoustics.resample_depth_range`, whose range stencil
    reaches the neighbouring column even at a weight of 0, where a NaN (an
    unreached range) would still make the product NaN."""
    out_depths = np.asarray(receiver.depths, dtype=np.float64)
    if np.array_equal(zg, out_depths):
        return pressure
    idx_lo = np.clip(np.searchsorted(zg, out_depths, side='right') - 1,
                     0, len(zg) - 2)
    span = zg[idx_lo + 1] - zg[idx_lo]
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(span > 0.0, (out_depths - zg[idx_lo]) / span, 0.0)
    w = np.clip(w, 0.0, 1.0).reshape((-1,) + (1,) * (pressure.ndim - 1))
    out = pressure[idx_lo]
    out *= 1.0 - w
    upper = pressure[idx_lo + 1]
    upper *= w
    out += upper
    out[(out_depths < zg[0]) | (out_depths > zg[-1])] = np.nan
    return out


def _psif_on_receiver_ranges(pressure, rout, receiver, *, model_name):
    """``pressure`` with the march's recorded ranges ``rout`` on its last
    axis taken onto ``receiver.ranges``: each requested range takes the
    recorded column nearest it within :data:`MPIRAMS_RANGE_TOL`
    (:func:`_on_requested_ranges`). uacpy writes ``receiver.ranges`` into
    ``ranges.dat`` verbatim and in order, so ``rout`` is that grid handed
    back, each range recorded where the march stopped stepping toward it
    (``ram.f90:169``, ``:271``) — on the near side too, since the march
    starts at ``rnow = 0`` and a receiver axis is strictly increasing. A
    requested range with no recorded range within that tolerance is one the
    march did not reach: NaN, with one warning. A tolerance of half the
    receiver spacing would say nothing about the march: on a short ``rout``
    it pulled unmarched receivers onto ``rout[-1]`` and handed back that
    position's field under their labels."""
    rcv_ranges = np.asarray(receiver.ranges, dtype=np.float64)
    pressure, reached = _on_requested_ranges(pressure, rout, rcv_ranges)
    if not reached.all():
        warnings.warn(
            f"{model_name}: receiver ranges {rcv_ranges[~reached]} "
            f"were not reached by the march (its last output range is "
            f"{rout[-1]} m); those columns are returned as NaN.",
            NumericsWarning,
            skip_file_prefixes=USER_FRAME_SKIP
        )
    return pressure


def assemble_broadband_field(result, env, source, receiver,
                              work_dir, engine, grid, *, log, model_name,
                              provenance, cleanup, knobs):
    """Stage 5 of an mpiramS BROADBAND / TIME_SERIES run: the
    transfer-function :class:`Field` from a finished ``psif`` result —
    convert to travelling-wave pressure, trim the marched band onto the
    bins the settings ask for (``engine.requested_frequencies``), on the
    receiver depths first (:func:`_psif_on_receiver_depths`) and the
    receiver ranges last (:func:`_psif_on_receiver_ranges`), mask the
    absorbing layer
    (:func:`_domain.mask_absorbing_layer`), and tag with the sweep and the
    grid marched.
    """
    dr, dz, zmax = grid.dr, grid.dz, grid.zmax
    # mpiramS stores psif = ψ·exp(+i(k0 r + π/4)) / (4π): its exp(+i k0 r)
    # carrier is the outgoing wave of the physics exp(-iωt) convention,
    # the sign opposite to the exp(+iωt) (engineering) convention every
    # other uacpy model uses (``_pe_phase``).
    # ``psi_to_travelling_wave`` conjugates — which flips the carrier
    # sign and turns the baked-in exp(+iπ/4) into exp(-iπ/4) — and
    # then applies exactly two factors, 4π and 1/√r. It applies no
    # π/4 of its own; doing so would double-count the one
    # peramx.f90:429 already wrote. The result is Collins' p(f,r,z)
    # in the engineering travelling-wave form
    # p ∝ ψ̄·exp(-ik0 r)·exp(-iπ/4)/√r.
    psif = result.pe_field  # (nzo, nf, nr)
    rout = np.asarray(result.ranges, dtype=np.float64)  # (nr,)
    zg = result.depths
    # A receiver at r = 0 is scaled at dr so the rest of the row still
    # computes; mask_source_axis NaNs that column after assembly.
    rout_safe = rout.copy()
    rout_safe[rout_safe <= 0.0] = float(dr) if dr and dr > 0 else 1.0
    # The receiver depths first: the PE domain extends below the seafloor,
    # and every step below then holds the receiver rows, not the field.
    pressure = _psif_on_receiver_depths(psif, zg, receiver)
    # (n_d, nf, nr) — convert to engineering travelling-wave pressure via
    # models/ram/_pe_phase.py.
    pressure = psi_to_travelling_wave(
        pressure,
        convention='mpirams',
        ranges=rout_safe,
        range_axis=2,
    )
    # An exactly-zero sample is the pressure-release surface node
    # (z = 0, where mpiramS's field is identically zero). It is left at
    # zero for the shared ``transmission_loss_dB`` to report (+inf), so no
    # wrapper writes a no-energy level of its own.

    # Trim the marched (fc, Q, T) superset onto the caller's exact
    # frequency grid: pick the nearest marched bin for each requested
    # one and label the axis with the requested values, so H(f)
    # round-trips the request bin for bin.
    # The sweep psif.dat records is the marched one up to the binary's own
    # rounding (_PSIF_FREQUENCY_RTOL); restored, the axis is the one the
    # settings state.
    frq_out = _restore_requested_axis(
        np.atleast_1d(np.asarray(result.frequencies, dtype=float)),
        np.asarray(engine.marched_frequencies, dtype=float),
        _PSIF_FREQUENCY_RTOL)
    target = engine.requested_frequencies
    if target is not None and not np.array_equal(frq_out, target):
        idx = np.array([int(np.argmin(np.abs(frq_out - f)))
                        for f in target])
        df_grid = 1.0 / float(engine.record_duration)
        if not np.allclose(frq_out[idx], target, rtol=0.0,
                           atol=0.51 * df_grid):
            raise ConfigurationError(
                f"RAM broadband: the marched frequency vector "
                f"({frq_out[0]:.4g}-{frq_out[-1]:.4g} Hz, "
                f"{frq_out.size} bins) does not contain the requested "
                f"bins ({float(target[0]):.4g}-"
                f"{float(target[-1]):.4g} Hz, {np.size(target)} bins) "
                f"within Δf/2 = {0.5 * df_grid:.4g} Hz."
            )
        pressure = pressure[:, idx, :]
        frq_out = np.asarray(target, dtype=float)

    # The requested ranges: the march records each range where it stopped
    # (_psif_on_receiver_ranges, the TL path's rule).
    pressure = _psif_on_receiver_ranges(pressure, rout, receiver,
                                        model_name=model_name)
    out_depths = np.asarray(receiver.depths, dtype=np.float64)
    rcv_ranges = np.asarray(receiver.ranges, dtype=np.float64)
    log(f"Output: {len(out_depths)} depths x {frq_out.size} "
              f"freqs x {rcv_ranges.size} ranges")

    # (n_d, n_r, n_f).
    pressure = np.moveaxis(pressure, 1, 2)

    tf = Field(
        data=pressure,
        coords={
            'depth': out_depths,
            'range': rcv_ranges,
            'frequency': frq_out,
        },
        # The binary's own header ``cmin`` is the WATER minimum
        # (``peramx.f90:295``, ``cmin=minval(cw)`` over the water grid),
        # carried for the time window rather than for the grid.
        speeds=SoundSpeeds(water_min=result.water_min),
        # The stock driver's time-sample count Nsam = 4·fc·T
        # (peramx.f90:354-356): the synthesis floors its FFT length at it.
        synthesis_floor=result.n_samples,
        **result_kwargs(
            model_name, provenance, source,
            phase_reference='travelling_wave',
            backend='mpirams',
            frequencies=frq_out,
        )
    )
    tf = mask_source_axis(model_name, tf, source)
    tf.data = mask_absorbing_layer(
        "RAM:mpirams", tf.data, out_depths,
        mpirams_absorber_top(env, engine, grid, rcv_ranges, knobs=knobs))
    attach_output_paths(
        tf, work_dir, '',
        primary_files=(('psif_file', 'psif.dat'),), cleanup=cleanup
    )
    return tf
