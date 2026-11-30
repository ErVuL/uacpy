"""The lost-mode check of a krakenc.exe solve: two tests on the solver's own
output that tell when its mode set has a hole in it.

KRAKENC solves each frequency on a sequence of meshes. It computes the mode
shapes on the first mesh only (``IF ( iSet == 1 ) CALL Vector``,
``Kraken/krakenc.f90:263``) and Richardson-extrapolates the wavenumbers over
all of them (``:284``); each mesh's root search ends at the first root it
misses (``M = mode - 1``, ``:429``), and the deck uacpy writes allows it no
restart (``TopOpt(5:5)`` blank, ``MaxTries = 1``, ``:323-327``). A root
skipped on the first mesh leaves a shape out, one skipped on a later mesh
leaves its wavenumber out and pairs every shape after it with its
neighbour's wavenumber, and a search that stops early on every mesh leaves
the tail out. The ``.mod`` says nothing of it.

The tests read the mode set the ``.mod`` holds, against Jensen et al.,
*Computational Ocean Acoustics*, §5.8. A mode's Prüfer phase is monotonic
in the trial wavenumber and ends at ``m·π`` for mode ``m`` under a
pressure-release surface, so mode ``m`` has ``m - 1`` zeros in the column;
and any trial wavenumber is placed in the spectrum by the phase it
accumulates — the count of propagating modes is the zero count at
``min ω/c``, and the count under the window edge the one at ``ω/c_high``.
§5.8.1 carries both to an acousto-elastic half-space over the column;
§5.8.2 states there is no generalisation to arbitrary elastic media.

- **R1, zero counts.** The zero counts of consecutive modes must rise by
  one; a step of two or more is a shape left out, and a first mode with a
  zero is one or more slower shapes left out. A step of zero is allowed:
  an elastic layer's resonance and a root at the window edge repeat a
  count (measured on the audit's elastic seabeds, where every mode leaks
  shear energy).
- **R5, mode count.** The roots in the window must reach the count under
  the window edge ``k = ω/c_high``, estimated from the WKB phase index
  ``P(k) = (1/π) ∫ |Re √(ω²/c(z)² - k²)| dz`` over the acoustic column
  (Jensen et al. §2.5.2; :func:`mode_count_bound`).

The roots read are those at or above the slowest speed of the acoustic
column and the deck's ``c_low``, which leaves out interface (Scholte,
Stoneley) roots and roots trapped below it. A root whose shape the binary
zeroed when inverse iteration failed (``krakenc.f90:708-711``) counts for
R5 and carries no zero count for R1; the ``.prt`` relay names it already.

The shapes are read on a uniform grid over the acoustic column,
:data:`CHECK_POINTS_PER_WAVELENGTH` points per wavelength of its slowest
speed at the top frequency (:func:`check_grid`), which the modes deck
tabulates beside the run's own depths; a coupled track keeps its own
tabulation, whose coupling integrals the field is formed from, and R1 reads
a profile only where that tabulation resolves the shapes
(:func:`resolves_shapes`). Measured (uacpy measurements): on the
audit's 37 meshes of sand over limestone and chalk at 50 Hz and the hard
half-space at 100 Hz (28 meshes that lose modes, 56 that keep them) the two
tests found 26 of the 28 with no false alarm; on a battery of fluid,
layered, elastic and Scholte cases, 20 of 23 with none in 47; on a coupled
track over sand and limestone, 10 of 11 lossy profiles with none in 9; on
a sweep of six elastic seabeds at 25-200 Hz, 85 of 101 lossy runs with none
in 279 clean ones, and of Pekeris and two fluid layers at 30-300 Hz, 15 of
16 with none in 60. A shape
missing from the middle is what R1 sees and a short tail is what R5 sees; the
loss of only the strongly damped root at the window edge (limestone at 1200
and 2400 points: 2966 m/s, 299 dB/km), which leaves the field within the
audit's tolerance, is seen by neither. Which meshes lose modes depends on
the build (the AT Makefile's ``-march=native -ffast-math``: the root search
moves with the CPU the binary targets and the compiler); the counts are
one build's.
"""

import math
from typing import NamedTuple, Optional, Tuple

import numpy as np

from uacpy.core.boundary import BoundaryType
from uacpy.core.deck_limits import DECK_DEPTH_RESOLUTION
from uacpy.io.oalib_writer import at_mesh_count, deck_depth, writable_layers
from uacpy.models.kraken._segments import segments_at_ranges
from uacpy.models.kraken._settings import _deck_media
from uacpy.models.kraken._window import profile_c_high


#: Points per wavelength of the slowest speed in the acoustic column, at the
#: top frequency, of the grid the shapes are read on. uacpy guidance,
#: measured: on the audit's meshes R1 kept its detections and no false alarm
#: at every depth step tried, down to 4 points per wavelength at 50 Hz, and
#: R5 reads no shape; 16 leaves a margin.
CHECK_POINTS_PER_WAVELENGTH = 16.0

#: A sample under this fraction of a shape's largest is no sign: the
#: pressure-release surface sample and a sample on a node are not counted as
#: zeros of their own (uacpy guidance, the probe's value).
ZERO_FLOOR = 1e-6

#: The ``.mod`` holds its depths in single precision (``REAL zTab``,
#: ``Kraken/krakenc.f90:590``): a depth matches a deck depth to a few ulps of
#: a float32, and never closer than the deck's six decimals.
_FLOAT32_ULPS = 4.0 * float(np.finfo(np.float32).eps)


def _depth_tolerance(depth) -> np.ndarray:
    """m: how far a ``.mod`` depth may sit from the deck depth it
    tabulates."""
    return np.maximum(4.0 * DECK_DEPTH_RESOLUTION,
                      _FLOAT32_ULPS * np.abs(np.asarray(depth, dtype=float)))


class AcousticColumn(NamedTuple):
    """The acoustic media of one profile of a modes deck: the media
    krakenc.exe tabulates its shapes in.

    Attributes
    ----------
    bottom : float
        m: the base of the water and of the fluid sediment layers above the
        first elastic medium, at the deck's depths.
    media : tuple of (ndarray, ndarray)
        ``(depths, speeds)`` (m, m/s) of each acoustic medium, top down: the
        water column's sound-speed profile, then each fluid layer's
        constant speed at its top and base.
    below : str
        What lies under the column: ``'fluid'`` (a fluid half-space),
        ``'elastic'`` (an elastic layer or half-space), ``'rigid'``,
        ``'vacuum'`` or ``'table'`` (a tabulated reflection coefficient).
    halfspace_speed : float or None
        m/s: the compressional speed of the bottom half-space, ``None`` for
        a floor or table with none.
    """

    bottom: float
    media: Tuple[Tuple[np.ndarray, np.ndarray], ...]
    below: str
    halfspace_speed: Optional[float]

    @property
    def c_min(self) -> float:
        """m/s: the slowest speed in the column."""
        return min(float(np.min(speeds)) for _depths, speeds in self.media)

    @property
    def c_max(self) -> float:
        """m/s: the fastest speed in the column."""
        return max(float(np.max(speeds)) for _depths, speeds in self.media)

    def describe(self) -> str:
        """The column in words, for a message."""
        what = ('the water column' if len(self.media) == 1 else
                'the water column and fluid sediment layers')
        return f"{what} (0-{self.bottom:g} m)"


def _profile_column(profile) -> AcousticColumn:
    """The :class:`AcousticColumn` of the range-independent ``profile``, at
    the depths the deck writes (:func:`~uacpy.io.oalib_writer.deck_depth`):
    its water column, then its fluid sediment layers down to the first
    elastic one. A multi-profile deck's pad media, which repeat the
    half-space down to the common bottom, are not the profile's layers and
    are left out."""
    seafloor = deck_depth(profile.depth)
    water = profile.ssp.extend_to(seafloor).to_pairs()
    media = [(np.asarray(water[:, 0], dtype=float),
              np.asarray(water[:, 1], dtype=float))]
    top, below = seafloor, None
    bottom = profile.bottom
    if bottom.is_layered and not bottom.is_range_dependent:
        for layer in writable_layers(bottom):
            if float(layer.shear_speed) > 0.0:
                below = 'elastic'
                break
            base = deck_depth(top + float(layer.thickness))
            media.append((np.array([top, base]),
                          np.full(2, float(layer.sound_speed))))
            top = base
    halfspace = bottom.halfspace_at(range=0.0)
    kind = BoundaryType.from_string(str(halfspace.acoustic_type))
    if below is None:
        if kind in (BoundaryType.FILE, BoundaryType.PRECALC):
            below = 'table'
        elif kind is BoundaryType.RIGID:
            below = 'rigid'
        elif kind is BoundaryType.VACUUM:
            below = 'vacuum'
        else:
            below = ('elastic' if float(halfspace.shear_speed or 0.0) > 0.0
                     else 'fluid')
    return AcousticColumn(
        bottom=float(top), media=tuple(media), below=below,
        halfspace_speed=(float(halfspace.sound_speed) if kind.is_geoacoustic
                         else None))


def _deck_profiles(env, profile_ranges) -> list:
    """The range-independent environment of every profile of a modes deck
    written from ``env``: the environment itself on a single-profile deck
    (``profile_ranges`` ``None``), else the segment at each of
    ``profile_ranges`` (m) as the multi-profile deck writes it
    (:func:`~uacpy.models.kraken._segments.segments_at_ranges`)."""
    if profile_ranges is None:
        return [env]
    return [segment for _range, segment
            in segments_at_ranges(env, profile_ranges)]


def acoustic_columns(env, profile_ranges) -> Tuple[AcousticColumn, ...]:
    """The :class:`AcousticColumn` of every profile of a modes deck written
    from ``env`` (:func:`_deck_profiles`)."""
    return tuple(_profile_column(profile)
                 for profile in _deck_profiles(env, profile_ranges))


class ProfileCheck(NamedTuple):
    """What the check of one profile of a launch reads beside its mode
    sets: the profile's acoustic ``column``, the deck's ``c_low`` and
    ``c_high`` (m/s) for it, and whether ``c_high`` is the value uacpy
    derives (``derived``, :func:`mode_count_bound`)."""

    column: AcousticColumn
    c_low: float
    c_high: float
    derived: bool


def profile_checks(env, launch, *, leaky_modes) -> Tuple[ProfileCheck, ...]:
    """One :class:`ProfileCheck` per profile of the krakenc ``launch``
    (:class:`~uacpy.models.kraken._settings.KrakenLaunch`) written from
    ``env``. ``c_high`` is derived when it is the value
    :func:`~uacpy.models.kraken._window.profile_c_high` gives the profile
    with no pinned value (``leaky_modes`` as the run's), whoever set it: a
    model rebuilt from its run settings pins the value it derived."""
    checks = []
    for profile, c_high in zip(_deck_profiles(env, launch.profile_ranges),
                               launch.c_high):
        rule, _origin = profile_c_high(profile, launch.c_low,
                                       backend='krakenc',
                                       leaky_modes=leaky_modes,
                                       pinned_c_high=None)
        checks.append(ProfileCheck(
            column=_profile_column(profile), c_low=float(launch.c_low),
            c_high=float(c_high),
            derived=math.isclose(float(c_high), float(rule),
                                 rel_tol=1e-9)))
    return tuple(checks)


def tabulation_with_check(env, profile_ranges, frequencies, tabulation, *,
                          keep, limit=None):
    """``(tabulation, check_depths)``: the modes deck's tabulation depths
    (m) once the check grid of the deck's profiles at ``frequencies`` (Hz)
    joins the run's own ``tabulation`` (:func:`check_grid`,
    :func:`added_check_depths`; ``keep`` the source depths the binary
    merges in), and the depths that joined. When the union would hold more
    than ``limit`` depths with the source depths (field.exe's ``MaxN`` on a
    field run), none joins and the run's own depths, at 10 points per
    wavelength or finer, are what the check reads."""
    tabulation = np.asarray(tabulation, dtype=float)
    grid = check_grid(acoustic_columns(env, profile_ranges), frequencies)
    added = added_check_depths(tabulation, grid, keep=keep)
    if not added.size:
        return tabulation, added
    merged = np.union1d(tabulation, added)
    if limit is not None and np.union1d(
            merged, np.atleast_1d(np.asarray(keep, dtype=float))).size > limit:
        return tabulation, np.empty(0)
    return merged, added


def check_grid(columns, frequencies) -> np.ndarray:
    """m: the uniform depth grid the check reads the shapes on, from the
    surface to the deepest ``columns`` base, at
    :data:`CHECK_POINTS_PER_WAVELENGTH` points per wavelength of the slowest
    speed of every column at the top of ``frequencies`` (Hz), at the deck's
    six decimals."""
    f_max = float(np.max(np.atleast_1d(np.asarray(frequencies,
                                                  dtype=float))))
    c_min = min(column.c_min for column in columns)
    bottom = max(column.bottom for column in columns)
    step = c_min / (CHECK_POINTS_PER_WAVELENGTH * f_max)
    count = int(math.ceil(bottom / step)) + 1
    return np.round(np.linspace(0.0, bottom, count),
                    int(round(-math.log10(DECK_DEPTH_RESOLUTION))))


def added_check_depths(tabulation, grid, *, keep) -> np.ndarray:
    """m: the depths of the check ``grid`` the modes deck must tabulate
    beside its own ``tabulation`` and the depths ``keep`` it also tabulates
    (the source depths, which ``krakenc.f90:616`` merges in): none when those
    already sample the grid's span at its step or finer, else every grid
    depth not within a few float32 ulps of one of them, so the binary merges
    none of its depths with another (``MergeVectors``, which keeps whichever
    comes first) and each check depth is found again in the ``.mod``
    (:func:`check_rows`)."""
    grid = np.asarray(grid, dtype=float)
    existing = np.union1d(np.asarray(tabulation, dtype=float),
                          np.atleast_1d(np.asarray(keep, dtype=float)))
    if grid.size < 2:
        return np.empty(0)
    step = float(grid[1] - grid[0]) * (1.0 + 1e-9)
    inside = existing[(existing >= grid[0]) & (existing <= grid[-1])]
    if (inside.size and inside[0] - grid[0] <= step
            and grid[-1] - inside[-1] <= step
            and np.all(np.diff(inside) <= step)):
        return np.empty(0)
    distance = _nearest_distance(grid, existing)
    return grid[distance > 4.0 * _depth_tolerance(grid)]


def _nearest_distance(points, sorted_values) -> np.ndarray:
    """The distance of each of ``points`` to the nearest of
    ``sorted_values`` (``inf`` when there is none)."""
    points = np.asarray(points, dtype=float)
    if not sorted_values.size:
        return np.full(points.shape, np.inf)
    i = np.clip(np.searchsorted(sorted_values, points), 1,
                sorted_values.size - 1) if sorted_values.size > 1 else \
        np.zeros(points.shape, dtype=int)
    right = np.abs(sorted_values[i] - points)
    left = np.abs(sorted_values[np.maximum(i - 1, 0)] - points)
    return np.minimum(left, right)


def check_rows(depths, check_depths) -> np.ndarray:
    """Which rows of a ``.mod`` tabulated at ``depths`` (m, ascending) are
    the check grid's ``check_depths`` (m): a boolean mask, so the rest are
    the run's own depths."""
    depths = np.asarray(depths, dtype=float)
    rows = np.zeros(depths.size, dtype=bool)
    if check_depths is None or not np.size(check_depths) or not depths.size:
        return rows
    check = np.asarray(check_depths, dtype=float)
    i = np.searchsorted(depths, check)
    for candidate in (np.clip(i - 1, 0, depths.size - 1),
                      np.clip(i, 0, depths.size - 1)):
        near = np.abs(depths[candidate] - check) <= _depth_tolerance(check)
        rows[candidate[near]] = True
    return rows


def zero_count(shape) -> int:
    """The zeros of one sampled mode shape: the sign changes of its real
    part once the shape is turned by the global phase that maximises that
    part, ``θ = arg(Σ φ²)/2``, a sample under :data:`ZERO_FLOOR` of the
    largest taken as no sign; ``-1`` for a shape that is zero throughout."""
    shape = np.asarray(shape, dtype=complex)
    real = (shape * np.exp(-0.5j * np.angle(np.sum(shape * shape)))).real
    peak = float(np.max(np.abs(real))) if real.size else 0.0
    if peak == 0.0:
        return -1
    signs = np.sign(real)
    signs = signs[np.abs(real) >= ZERO_FLOOR * peak]
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def phase_index(k, column, frequency) -> float:
    """``P(k) = (1/π) ∫ |Re √(ω²/c(z)² - k²)| dz`` over the acoustic
    ``column`` at ``frequency`` (Hz): the WKB phase (Jensen et al. §2.5.2)
    the trial function at wavenumber ``k`` (rad/m) accumulates through the
    column, in units of π — a WKB estimate of the Prüfer phase §5.8 counts
    modes with. It is an estimate: the speed is the sound-speed profile
    linear between its samples, whatever ``interp_ssp`` the deck asks for,
    and each fluid layer's own; density jumps, which move the phase at an
    interface, add nothing to it; and turning points add none of their
    ``π/4``."""
    omega = 2.0 * math.pi * float(frequency)
    total = 0.0
    for depths, speeds in column.media:
        z = np.union1d(depths, np.linspace(depths[0], depths[-1], 2001))
        c = np.interp(z, depths, speeds)
        kz = np.sqrt((omega / c) ** 2 - complex(k) ** 2 + 0j)
        total += float(np.trapezoid(np.abs(kz.real), z))
    return total / math.pi


class Bound(NamedTuple):
    """R5's estimate of the modes in the window: ``count``, the rule that
    gave it (``rule``, in words) and the phase index ``phase_index`` it is
    read from."""

    count: int
    rule: str
    phase_index: float


def mode_count_bound(column, frequency, c_high, *, derived) -> Optional[Bound]:
    """R5's estimate of the fewest modes with phase speed under ``c_high``
    (m/s) the acoustic ``column`` holds at ``frequency`` (Hz), read from the
    phase index ``P = P(ω/c_high)`` (:func:`phase_index`), or ``None`` where
    it says nothing (a tabulated reflection coefficient, whose phase the
    column does not set). ``derived`` says ``c_high`` is the one uacpy
    derives for the profile
    (:func:`~uacpy.models.kraken._window.profile_c_high`).

    §5.8 places "a trial wavenumber" in the spectrum by the Prüfer phase it
    accumulates, any trial wavenumber, so the window edge ``ω/c_high`` is
    one; ``P`` estimates that phase.

    - ``⌊P + 1/2⌋`` at the derived ``c_high`` over a half-space, fluid or
      elastic, at least as fast as every speed of a column of water alone
      (the window edge at or above the half-space speed), and over a rigid
      floor. Mode ``m`` of isovelocity water sits at ``k_z D = (m - 1/2)π``
      when the bottom reflects as a rigid one, as a fluid half-space does at
      ``c_high`` equal to its speed. Over an elastic half-space it is
      empirical (uacpy guidance, measured): no false alarm in 279 clean
      krakenc runs over six elastic seabeds at 25-200 Hz, where one past
      ``⌊P⌋`` alarmed on 68.
    - ``⌊P⌋``, the Prüfer bound, for a ``c_high`` the caller set, and over a
      pressure-release floor, where it is exact (``k_z D = mπ``): under a
      pressure-release surface the trial function at the window edge holds
      about ``⌊P⌋`` zeros at least (§5.8; a top half-space only adds phase,
      §5.8.1).
    - ``⌊P⌋`` over a column with fluid sediment layers, as a WKB estimate
      with a margin rather than a bound: ``P`` leaves out the phase their
      density jumps add, and over two fluid layers at 30 Hz the rounded
      estimate called a complete set of four short where ``P = 4.65``
      (uacpy measurement: Scooter's wavenumber spectrum holds no fifth peak
      but the half-space branch point's, and krakenc's field sits as close
      to OAST's as Scooter's does, 0.05 against 0.07 dB median).
    """
    if column.below == 'table':
        return None
    omega = 2.0 * math.pi * float(frequency)
    p = phase_index(omega / float(c_high), column, frequency)
    edge_past_halfspace = (
        column.below in ('fluid', 'elastic')
        and column.halfspace_speed is not None
        and column.halfspace_speed >= column.c_max
        and float(c_high) >= column.halfspace_speed)
    if derived and len(column.media) == 1 and (
            column.below == 'rigid' or edge_past_halfspace):
        rule = ('⌊P + ½⌋, empirical over an elastic seabed'
                if column.below == 'elastic' else '⌊P + ½⌋')
        return Bound(math.floor(p + 0.5), rule, p)
    if derived and len(column.media) > 1 and column.below != 'vacuum':
        return Bound(math.floor(p), "⌊P⌋, the estimate less a margin for "
                     "the sediment layers' density jumps", p)
    return Bound(math.floor(p), '⌊P⌋, the Prüfer bound', p)


#: Samples per half wavelength of the column's slowest speed below which a
#: profile's shapes are not read (R1 skipped, R5 kept): the coarsest depth
#: step at which every rule of the probe stayed clean on the audit's meshes
#: was 3.8 samples per half wavelength (R1 alone stayed clean down to one);
#: uacpy guidance, measured.
R1_MIN_SAMPLES_PER_HALF_WAVELENGTH = 4.0


def resolves_shapes(depths, column, frequency) -> bool:
    """Whether the tabulation ``depths`` (m) sample the acoustic ``column``
    at :data:`R1_MIN_SAMPLES_PER_HALF_WAVELENGTH` or more per half
    wavelength of its slowest speed at ``frequency`` (Hz), from the surface
    to its base: the condition for R1 to read the zero counts."""
    z = np.asarray(depths, dtype=float)
    z = z[z <= column.bottom + _depth_tolerance(column.bottom)]
    if z.size < 2:
        return False
    widest = max(float(np.max(np.diff(z))), float(z[0]),
                 float(column.bottom - z[-1]))
    half_wavelength = column.c_min / (2.0 * float(frequency))
    return widest * R1_MIN_SAMPLES_PER_HALF_WAVELENGTH <= half_wavelength


class LostModes(NamedTuple):
    """What the check found in one mode set: R1's ``gaps`` and
    ``first_zeros``, R5's ``n_roots`` against ``bound``.

    Attributes
    ----------
    gaps : tuple of (int, int, int, int)
        One entry per step of the zero counts past what the modes between
        allow: the positions of the two modes with a shape in the set of
        such modes (0-based, fastest wavenumber first) and their zero
        counts.
    first_zeros : int or None
        The zero count of the first mode with a shape, past the zeroed
        shapes before it; ``None`` when R1 did not read it.
    n_roots : int
        Roots in the window, a zeroed shape's included.
    bound : Bound or None
        R5's estimate (:func:`mode_count_bound`); ``None`` when R5 does not
        apply. ``n_roots < bound.count`` is its finding.
    mode_numbers : tuple of int
        The ``.mod`` mode number (1-based) of each mode with a shape.
    speeds : tuple of float
        m/s: the phase speed of each mode with a shape.
    zeroed : tuple of int
        The ``.mod`` mode numbers of the roots in the window whose shape the
        binary zeroed (``krakenc.f90:708-711``).
    """

    gaps: Tuple[Tuple[int, int, int, int], ...]
    first_zeros: Optional[int]
    n_roots: int
    bound: Optional[Bound]
    mode_numbers: Tuple[int, ...]
    speeds: Tuple[float, ...]
    zeroed: Tuple[int, ...]

    @property
    def short(self) -> bool:
        """Whether R5 fired."""
        return self.bound is not None and self.n_roots < self.bound.count

    @property
    def first_missing(self) -> bool:
        """Whether R1's first-mode test fired."""
        return self.first_zeros is not None and self.first_zeros >= 1


def lost_modes(k, phi, depths, column, frequency, c_high, *, derived,
               c_low=0.0, cap=None, read_shapes=True) -> Optional[LostModes]:
    """R1 and R5 on one mode set: the wavenumbers ``k`` (rad/m), the shapes
    ``phi`` ``(n_depths, n_modes)`` at ``depths`` (m) the ``.mod`` holds for
    the acoustic ``column`` at ``frequency`` (Hz) in the deck's window
    ``c_low``..``c_high`` (m/s; ``derived`` as :func:`mode_count_bound`
    takes it). Returns ``None`` when neither test fires.

    The roots read are those at or above the slowest speed of the column
    and ``c_low``. A shape the binary zeroed (``krakenc.f90:708-711``) is a
    root R5 counts and R1 reads no zero count of, expecting one more zero
    across it; its loss of shape the run's ``.prt`` relay names already.
    With ``c_low`` above the column's slowest speed the window opens past
    the first modes, so R1 tests the steps only and R5 does not apply.
    ``read_shapes`` false (a tabulation too coarse, :func:`resolves_shapes`)
    leaves R1 out. ``cap`` is the count field.exe sums
    (``Kraken(n_modes=…)``): the roots past it are not read, and R5, which
    counts a tail it leaves out, does not apply when it cuts the set."""
    k = np.atleast_1d(np.asarray(k, dtype=complex))
    phi = np.asarray(phi, dtype=complex).reshape(-1, k.size)
    z = np.asarray(depths, dtype=float)
    truncated = cap is not None and int(cap) < k.size
    if truncated:
        k, phi = k[:int(cap)], phi[:, :int(cap)]
    shapes = phi[z <= column.bottom + _depth_tolerance(column.bottom)]
    omega = 2.0 * math.pi * float(frequency)
    floor_pinned = float(c_low) > column.c_min * (1.0 + 1e-9)
    with np.errstate(divide='ignore', invalid='ignore'):
        speeds = omega / np.real(k)
    window = np.isfinite(speeds) & (speeds >= max(column.c_min, float(c_low)))
    index = np.flatnonzero(window)
    index = index[np.argsort(-np.real(k[index]), kind='stable')]
    has_shape = [bool(np.any(shapes[:, j] != 0.0)) for j in index]
    zeroed = tuple(int(j) + 1 for j, ok in zip(index, has_shape) if not ok)
    gaps, first, numbers, kept_speeds = [], None, [], []
    if read_shapes:
        before, last = 0, None
        for j, ok in zip(index, has_shape):
            if not ok:
                before += 1
                continue
            count = zero_count(shapes[:, j])
            if last is None:
                if not floor_pinned and count - before >= 1:
                    first = count - before
                elif not floor_pinned:
                    first = 0
            elif count - last - before >= 2:
                gaps.append((len(numbers) - 1, len(numbers), last, count))
            numbers.append(int(j) + 1)
            kept_speeds.append(float(speeds[j]))
            last, before = count, 0
    bound = (None if truncated or floor_pinned else
             mode_count_bound(column, frequency, c_high, derived=derived))
    found = LostModes(
        gaps=tuple(gaps), first_zeros=first, n_roots=int(index.size),
        bound=bound, mode_numbers=tuple(numbers),
        speeds=tuple(kept_speeds), zeroed=zeroed)
    if found.gaps or found.first_missing or found.short:
        return found
    return None


def _counted(n, noun) -> str:
    """``'1 mode'``, ``'3 modes'``."""
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _listed(numbers) -> str:
    """``'mode 4'``, ``'modes 4 and 6'``, ``'modes 4, 6 and 9'``."""
    numbers = [str(n) for n in numbers]
    if len(numbers) == 1:
        return f"mode {numbers[0]}"
    return f"modes {', '.join(numbers[:-1])} and {numbers[-1]}"


def findings_text(found, column, c_high) -> str:
    """The findings of ``found`` (:class:`LostModes`) in words, one clause
    per test that fired, naming the modes, then the zeroed shapes among
    the roots."""
    clauses = []
    for a, b, za, zb in found.gaps:
        between = zb - za - 1
        clauses.append(
            f"zero count (R1): mode {found.mode_numbers[a]} "
            f"({found.speeds[a]:.1f} m/s) has {_counted(za, 'zero')} in the "
            f"column and mode {found.mode_numbers[b]} ({found.speeds[b]:.1f} "
            f"m/s) {zb}, where each mode has one zero more than the one "
            f"before (Jensen et al. §5.8), so {_counted(between, 'shape')} "
            f"between them {'is' if between == 1 else 'are'} missing")
    if found.first_missing:
        z = found.first_zeros
        clauses.append(
            f"zero count (R1): the first mode, mode {found.mode_numbers[0]} "
            f"({found.speeds[0]:.1f} m/s), has {_counted(z, 'zero')} in the "
            f"column, where the first mode has none (Jensen et al. §5.8), so "
            f"{_counted(z, 'slower shape')} {'is' if z == 1 else 'are'} "
            f"missing")
    if found.short:
        bound = found.bound
        missing = bound.count - found.n_roots
        clauses.append(
            f"mode count (R5): it kept {_counted(found.n_roots, 'root')} "
            f"between {column.c_min:.1f} m/s and c_high = "
            f"{float(c_high):.1f} m/s, where the WKB phase index "
            f"(1/π)∫|Re k_z| dz = {bound.phase_index:.2f} over "
            f"{column.describe()} at k = ω/c_high estimates {bound.count} "
            f"({bound.rule}; Jensen et al. §2.5.2, §5.8), so about "
            f"{_counted(missing, 'mode')} {'is' if missing == 1 else 'are'} "
            f"missing")
    if found.zeroed:
        one = len(found.zeroed) == 1
        clauses.append(
            f"{_listed(found.zeroed)} {'has' if one else 'have'} a root and "
            f"a shape the binary zeroed when inverse iteration failed "
            f"(krakenc.f90:708-711), so {'it adds' if one else 'they add'} "
            f"nothing to the field either")
    return '; '.join(clauses)


def without_check_rows(modes, check_depths) -> None:
    """Take the check grid's rows (:func:`check_rows`) out of the mode set
    ``modes`` read from a ``.mod``, in place: the depths, the shapes and
    the half-space tails' interface values, which are the first and last
    rows left, as they are on a deck that tabulated no check depth."""
    rows = check_rows(modes.depths, check_depths)
    if not rows.any():
        return
    keep = ~rows
    modes.depths = np.asarray(modes.depths, dtype=float)[keep]
    modes.phi = np.asarray(modes.phi)[keep]
    if modes.halfspace_tails:
        modes.halfspace_tails = {
            side: {**tail, 'phi': modes.phi[0 if side == 'top' else -1, :]}
            for side, tail in modes.halfspace_tails.items()}


#: Solves named one warning each; the solves past them share one more.
MAX_NAMED_SOLVES = 8

#: Frequencies the closing warning of the solves past
#: :data:`MAX_NAMED_SOLVES` lists before it counts the rest.
MAX_LISTED_FREQUENCIES = 8

#: What a loss does to the field, as the audit and its review measured it:
#: no one figure, so the range.
_FIELD_EFFECT = (
    "The field summed from these modes is wrong by an amount the check "
    "cannot tell: it depends on how strongly the lost modes are excited and "
    "how fast they decay (measured from under 0.1 dB, through 7.8 dB on sand "
    "over limestone at n_mesh=1990, to tens of dB where the first mode was "
    "lost).")


def largest_mesh_count(env, launch):
    """``(count, automatic)``: the largest per-medium mesh count the deck
    of ``launch`` (:class:`~uacpy.models.kraken._settings.KrakenLaunch`,
    written from ``env``) solved its first mesh on at its deck frequency,
    and whether AT sized every medium (``n_mesh`` 0): the count a medium
    the deck wrote 0 on is AT's own
    (:func:`~uacpy.io.oalib_writer.at_mesh_count`)."""
    counts = launch.n_mesh
    largest, automatic = 0, True
    for media in _deck_media(env, launch.profile_ranges):
        for m, (_top, _bottom, thickness, speed) in enumerate(media):
            count = counts[m] if isinstance(counts, tuple) else counts
            if count:
                automatic = False
            else:
                count = at_mesh_count(thickness, speed, launch.deck_frequency)
            largest = max(largest, int(count))
    return largest, automatic


def remedy_text(*, range_dependent, elastic, mesh=None) -> str:
    """What to do about a loss: another mesh recovers the modes only where
    the loss depends on the mesh, and a model with no mode search computes
    the field whatever the mesh. ``mesh`` is :func:`largest_mesh_count`'s
    ``(count, automatic)`` for the deck, from which the counts to try are
    named; ``None`` names none."""
    other = ("RAM for this track" if range_dependent else
             "Scooter" + (" (or OAST over shear)" if elastic else "")
             + " for this range-independent field")
    if mesh is None or not mesh[0]:
        rerun = ("Rerun at two other n_mesh values (twice and four times "
                 "the count of each medium)")
    else:
        count, automatic = mesh
        rerun = (f"Rerun with n_mesh={2 * count} and n_mesh={4 * count} "
                 f"(this deck meshed its media on up to {count} points"
                 + (", AT's automatic count" if automatic else "") + ")")
    return (f"{rerun}; if the warning repeats, the loss does not depend on "
            f"the mesh: use {other}.")


def lost_modes_message(found, check, *, model_name, exe_name, frequency,
                       where, range_dependent, elastic, mesh=None) -> str:
    """The warning of one solve whose mode set ``found``
    (:class:`LostModes`) holds a hole, on the profile ``check``
    (:class:`ProfileCheck`) at ``frequency`` Hz; ``where`` names the profile
    of a multi-profile deck (``''`` for one), and ``mesh`` the deck's mesh
    count (:func:`remedy_text`)."""
    return (
        f"{model_name}: {exe_name} lost normal modes at {frequency:g} Hz"
        f"{where}: {findings_text(found, check.column, check.c_high)}. "
        f"KRAKENC takes its mode shapes from the first mesh of its "
        f"Richardson sequence and its wavenumbers from every mesh, and ends "
        f"a mesh's root search at the first root it misses "
        f"(Kraken/krakenc.f90:263, :284, :429). {_FIELD_EFFECT} "
        + remedy_text(range_dependent=range_dependent, elastic=elastic,
                      mesh=mesh))


def more_lost_modes_message(frequencies, *, model_name, exe_name) -> str:
    """The one warning of the solves past :data:`MAX_NAMED_SOLVES`, at
    ``frequencies`` (Hz)."""
    listed = sorted({float(f) for f in frequencies})
    shown = ", ".join(f"{f:g}" for f in listed[:MAX_LISTED_FREQUENCIES])
    more = (f" and {len(listed) - MAX_LISTED_FREQUENCIES} more"
            if len(listed) > MAX_LISTED_FREQUENCIES else "")
    return (f"{model_name}: {exe_name} lost normal modes in "
            f"{len(frequencies)} more solves, at {shown}{more} Hz, found by "
            f"the tests the warnings above name. {_FIELD_EFFECT}")


def _profiles_named(entries) -> str:
    """``'profile 2 at 150 Hz, profile 10 at 150 Hz'`` (``'at 150 Hz'`` on a
    single-profile deck) for ``(frequency, profile, launch, ...)`` entries,
    in profile then frequency order, past :data:`MAX_NAMED_SOLVES` counted."""
    keys = sorted({(int(profile), float(frequency), launch.n_profiles > 1)
                   for frequency, profile, launch, *_rest in entries})
    named = [(f"profile {p + 1} at " if multi else "") + f"{f:g} Hz"
             for p, f, multi in keys]
    more = (f" and {len(named) - MAX_NAMED_SOLVES} more"
            if len(named) > MAX_NAMED_SOLVES else "")
    return ", ".join(named[:MAX_NAMED_SOLVES]) + more


def lost_mode_check_notes(*, r1_skipped, r5_skipped, unread) -> list:
    """The ``run_settings.notes`` lines of the solves the check read in part
    or not at all: ``r1_skipped`` (tabulation too coarse for the zero
    counts), ``r5_skipped`` (a window floor above the column's slowest
    speed, entries ending in their :class:`ProfileCheck`) and ``unread``
    (``(frequency, profile, launch, why, onward)``: a mode set the check
    could not read or interpret, and why; ``onward`` when the file could not
    be read past it, so no later profile was checked either)."""
    notes = []
    if r1_skipped:
        notes.append(
            f"lost-mode check: the zero counts (R1) were not read at "
            f"{_profiles_named(r1_skipped)}, whose mode tabulation samples "
            f"the acoustic column at fewer than "
            f"{R1_MIN_SAMPLES_PER_HALF_WAVELENGTH:g} points per half "
            f"wavelength of its slowest speed (raise mode_points_per_meter); "
            f"the mode count (R5) was read there.")
    if r5_skipped:
        floors = sorted({(entry[-1].c_low, entry[-1].column.c_min)
                         for entry in r5_skipped})
        c_low, c_min = floors[0]
        notes.append(
            f"lost-mode check: the mode count (R5) did not run at "
            f"{_profiles_named(r5_skipped)}: c_low = {c_low:g} m/s lies above "
            f"the slowest speed of the acoustic column ({c_min:g} m/s), so "
            f"the window opens past the first modes; only the steps of the "
            f"zero counts (R1) were read, and a lost tail of modes there "
            f"goes unseen.")
    for frequency, profile, launch, why, onward in unread:
        if launch.n_profiles == 1:
            where = "the mode set"
        elif onward and profile + 1 < launch.n_profiles:
            where = (f"profiles {profile + 1}-{launch.n_profiles} of "
                     f"{launch.n_profiles}")
        else:
            where = f"profile {profile + 1} of {launch.n_profiles}"
        notes.append(
            f"lost-mode check: {where} at {frequency:g} Hz not checked: the "
            f"mode file could not be read or interpreted there ({why}); the "
            f"result does not depend on the check.")
    return notes
