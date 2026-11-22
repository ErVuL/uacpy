"""
Receiver class for defining hydrophones and receiver arrays
"""

import warnings

import numpy as np
from typing import TYPE_CHECKING, Any, Union, List, Optional

from uacpy.core._repr import axis, build
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core.deck_limits import (
    DECK_DEPTH_RESOLUTION, DECK_RANGE_RESOLUTION,
)
from uacpy.core._validate import (
    require_non_negative, require_positive_finite_scalar, require_real_array,
    require_strictly_increasing, rounded_down,
)
from uacpy.core._carrier import (
    DeepCopyMixin, RevalidateOnAssignMixin, carrier,
)
from uacpy.core._export import CarrierExport, DEPTH_RANGE_XARRAY_FIELDS
from uacpy.core._warn_frames import USER_FRAME_SKIP

__all__ = [
    'Receiver',
]


#: Constructor sentinel for ``ranges``: ``None`` means "not given", which
#: ``__post_init__`` turns into a single 0 m point after warning. Typed
#: ``Any`` so the field itself can declare the ndarray every attribute read
#: sees, without the sentinel widening that declaration back to Optional.
_RANGES_NOT_GIVEN: Any = None


# eq=False: a dataclass __eq__ over ndarray fields raises; compare by identity.
# The constructor keeps the input types the Parameters section documents;
# without them ``inspect.signature`` / ``help()`` would advertise a default the
# field annotation refuses (``ranges: np.ndarray = None``).
@carrier(eq=False, init_annotations=dict(
    depths=Union[float, List[float], np.ndarray],
    ranges=Optional[Union[float, List[float], np.ndarray]],
))
class Receiver(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """
    Acoustic receiver definition

    Represents one or more receivers (hydrophones) at specified depths and
    ranges. The model evaluates the field on the full depth x range
    cartesian grid.

    Parameters
    ----------
    depths : float or array-like
        Receiver depth(s) in meters. Positive down from surface. More than
        one must be strictly increasing, with a minimum step of
        ``DECK_DEPTH_RESOLUTION`` (the resolution the decks write).
    ranges : float or array-like, optional
        Receiver range(s) in meters. Default is single point at 0m. More
        than one must be strictly increasing, with a minimum step of
        ``DECK_RANGE_RESOLUTION``.

    Attributes
    ----------
    depths : ndarray
        Receiver depths
    ranges : ndarray
        Receiver ranges
    n_depths : int
        Number of depth points
    n_ranges : int
        Number of range points

    Notes
    -----
    Paired samples — depths and ranges paired point-by-point, e.g. a
    glider track or tilted array — come from a grid run: every model
    returns the full depth×range cross-product, except Bellhop's
    ``grid_type='I'``, which pairs the i-th depth with the i-th range after
    sorting both (shallow-near to deep-far only). Run a grid over the
    track's distinct depths and ranges and index the pairs, which works
    for any track (a glider's yo-yo included)::

        zu, iz = np.unique(track_depths, return_inverse=True)
        ru, ir = np.unique(track_ranges, return_inverse=True)
        tl = model.run(env, src, Receiver(depths=zu, ranges=ru)).dB
        paired = tl[iz, ir]      # one value per track point

    Examples
    --------
    Single receiver at 50m depth, 1km range:

    >>> rx = Receiver(depths=50, ranges=1000)

    Vertical line array:

    >>> rx = Receiver(depths=np.linspace(10, 90, 9), ranges=5000)

    Grid of receivers:

    >>> rx = Receiver(
    ...     depths=np.linspace(0, 100, 51),
    ...     ranges=np.linspace(0, 10000, 201)
    ... )
    """

    depths: np.ndarray
    ranges: np.ndarray = _RANGES_NOT_GIVEN

    # The export protocol: the grid's two axes as coordinates.
    _XARRAY_FIELDS = DEPTH_RANGE_XARRAY_FIELDS

    def _coords(self):
        return {'depth': (self.depths, 'm'), 'range': (self.ranges, 'm')}

    if TYPE_CHECKING:
        # The two roles of a dataclass field annotation, separated: the
        # attributes hold what ``__post_init__`` normalizes them to (float64
        # ndarrays, as the Attributes section above says), while the
        # constructor keeps taking the wide input union the Parameters
        # section documents. Declaring both through the field annotation
        # alone gives the union to every attribute read, so ``r.ranges.max()``
        # and ``for d in r.depths`` are reported as errors in downstream code
        # that runs correctly. Never executed; the runtime ``__init__`` is
        # ``@carrier``'s, with the same parameters.
        def __init__(
            self,
            depths: Union[float, List[float], np.ndarray],
            ranges: Optional[Union[float, List[float], np.ndarray]] = None,
        ) -> None: ...

    def __post_init__(self):
        if self.ranges is None:
            # The walk, not a count: ``@carrier``'s ``__init__`` and the
            # rebuild an assignment runs are package frames the walk steps
            # over, so the warning names the user's line from a
            # ``Receiver(depths=…)`` and from ``receiver.ranges = None``
            # alike, and each call site keeps its own dedup key.
            warnings.warn(
                "Receiver: ranges not given, defaulting to a single point at "
                "0 m (the source location), which is singular for TL/pressure "
                "runs; pass explicit ranges= to avoid this.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
            # An array, not the 0.0 scalar: the field declares ndarray, and
            # the atleast_1d cast below turns either into the same array([0.]).
            object.__setattr__(self, 'ranges', np.zeros(1))

        # Read by the package's one rule for numbers, whose guard makes the
        # float64 cast. Stored with object.__setattr__: a plain store to a
        # set field is an assignment, which rebuilds the Receiver through
        # this method (_RevalidateOnAssignMixin).
        object.__setattr__(self, 'depths', np.atleast_1d(require_real_array(
            self.depths, "receiver depths",
            hint="metres, positive down from surface")))
        object.__setattr__(self, 'ranges', np.atleast_1d(require_real_array(
            self.ranges, "receiver ranges",
            hint="metres, outward from source")))
        for name in ('depths', 'ranges'):
            shape = getattr(self, name).shape
            if len(shape) != 1:
                raise ConfigurationError(
                    f"Receiver.{name} must be a scalar or a 1-D axis; got "
                    f"shape {shape}. The Receiver is the cross-product of "
                    f"its depth and range axes (the grid is built for "
                    f"you), so pass the two 1-D axes, not a meshgrid.")

        if self.depths.size < 1:
            raise ConfigurationError(
                "receiver depths must contain at least one value, got empty array."
            )
        if self.ranges.size < 1:
            raise ConfigurationError(
                "receiver ranges must contain at least one value, got empty array."
            )

        require_non_negative(
            self.depths, "receiver depths",
            hint="metres, positive down from surface",
            sign_hint="pass -z for a z-up axis")
        require_non_negative(
            self.ranges, "receiver ranges", hint="metres, outward from source")

        require_strictly_increasing(self.depths, "Receiver.depths",
                                    min_step=DECK_DEPTH_RESOLUTION)
        require_strictly_increasing(self.ranges, "Receiver.ranges",
                                    min_step=DECK_RANGE_RESOLUTION)

    @property
    def n_depths(self) -> int:
        """Number of depth entries."""
        return len(self.depths)

    @property
    def n_ranges(self) -> int:
        """Number of range entries."""
        return len(self.ranges)

    @property
    def depth_min(self) -> float:
        """Minimum receiver depth."""
        return float(np.min(self.depths))

    @property
    def depth_max(self) -> float:
        """Maximum receiver depth."""
        return float(np.max(self.depths))

    @property
    def range_min(self) -> float:
        """Minimum receiver range."""
        return float(np.min(self.ranges))

    @property
    def range_max(self) -> float:
        """Maximum receiver range."""
        return float(np.max(self.ranges))

    def grid(self):
        """``(Z, R)``: the depth and range (m) of every receiver of the
        grid, each of shape ``(n_depths, n_ranges)`` — the depth-first
        layout of a ``(depth, range)`` Field, so ``Z[i, j]`` and
        ``R[i, j]`` are where ``field.data[i, j]`` was computed."""
        return np.meshgrid(self.depths, self.ranges, indexing='ij')

    def with_gradient_stencil(self, *, depth_spacing,
                              range_spacing) -> 'Receiver':
        """A new Receiver that surrounds each of this receiver's positions
        with a five-point finite-difference stencil, one axis at a time.

        Each axis becomes the sorted union of
        ``{x - 2h, x - h, x, x + h, x + 2h}`` over its positions ``x``, with
        ``h`` that axis's spacing. A run on the result gives a derivation of
        particle velocity from the modelled pressure (Euler's equation) the
        samples a centred difference needs at each sensor, and the two on one
        side a second-order one-sided difference needs at the sea surface,
        at the seafloor or a layer interface, and near the source axis. No
        environment is needed: the stencil does not have to know where the
        boundaries are. The positions themselves stay on the axes exactly,
        so the derivation collapses the run back to this receiver by value.
        Stencilling both axes costs 25 cells per sensor cell (5 × 5), far
        fewer than a λ/20 grid over the same span.

        Parameters
        ----------
        depth_spacing : float or None
            Stencil step in depth (m). ``None`` keeps the depth axis as
            given.
        range_spacing : float or None
            Stencil step in range (m). ``None`` keeps the range axis as
            given: the form OASP needs (see Notes).

        Returns
        -------
        Receiver
            A new receiver; this one is unchanged.

        Raises
        ------
        ConfigurationError
            ``value.not_a_number`` for a spacing that is not one real
            number (a bool, text, a sequence); ``value.not_positive`` or
            ``value.not_finite`` for one that is not positive or not
            finite; ``stencil.below_resolution`` for a spacing not above
            the resolution the solver decks write that axis at
            (``DECK_DEPTH_RESOLUTION``, 1 µm, in depth;
            ``DECK_RANGE_RESOLUTION``, 1 mm, in range);
            ``stencil.overlap`` for two positions on an axis closer than
            ``4h``, whose stencils would overlap, or farther apart than
            ``4h`` by no more than that resolution, whose outer points the
            decks could not tell apart. Each names its argument
            (``parameter``). The result is built by the constructor, whose
            ``axis.step_too_small`` can still refuse what these tests let
            through by rounding: a spacing within rounding of the
            resolution, or two positions whose gap lies within a few ulps
            of ``4h`` or of ``4h`` plus the resolution.

        Notes
        -----
        **Choosing h.** About λ/50, with λ at the highest frequency and the
        slowest sound speed of the run. The centred difference's own error
        is then about 0.02 dB and the one-sided one's about 0.05 dB, well
        under the 0.5 dB the derivation holds the velocity to (against the
        local velocity scale, about ``|p|/(ρc)``), which leaves that margin
        to the engine's own interpolation.

        **Boundaries.** Points at negative depth (above the sea surface)
        are not added, nor points at range ≤ 0 (at or before the source
        axis, where the field is singular) or within the 1 mm range
        resolution of it, which the decks print as 0. The positions
        themselves are kept as given, a depth or range of 0 included. Two
        positions exactly ``4h`` apart share their outer point.

        **Engine limits.** They are not checked here: the engine refuses
        them or the derivation warns about them.

        - RAM: the mpiramS backend, the one to use for a velocity, marches
          to each requested range but refuses ranges closer than 0.1 m
          (``MPIRAMS_RANGE_TOL``), so its ``range_spacing`` must be at
          least 0.1 m. The three Collins backends (``ramgeo``, ``rams``,
          ``ramsurf``) write the field every ``dr × ndr`` in range and
          resample it onto the receiver ranges with its modulus and phase
          apart: a range stencil on the ranges they wrote is exact, any
          other is flagged with no figure. Their stride puts every receiver
          on a written range when all the receiver ranges are whole
          multiples of ``dr``, so ``RAM(dr=h)`` with the sensor ranges on
          multiples of ``h`` aligns the stencil, while the farthest receiver
          is within 20 000 spacings. In depth every backend interpolates
          the complex field between the depths it keeps (``dz`` ×
          ``depth_decimation``).
        - OASP: its deck takes only a uniform range axis. Pass
          ``range_spacing=None`` and give this receiver a dense uniform
          range axis; the depths can still be stencilled.
        - Kraken and Scooter: the depth derivative is limited by the
          finite-difference mesh (``n_mesh``), whose solution is linearly
          interpolated to the receiver depths, not by this spacing.
        - Bellhop ``BROADBAND``: the arrival delays are stored in single
          precision, which sets a minimum spacing (about 1.6 cm at 15 km).

        Examples
        --------
        >>> sensors = Receiver(depths=[40, 50, 60], ranges=[3000])
        >>> grid = sensors.with_gradient_stencil(depth_spacing=0.03,
        ...                                      range_spacing=0.03)
        >>> grid.n_depths, grid.n_ranges
        (15, 5)
        """
        return Receiver(
            # The surface is a depth the field has. Range 0 is the source
            # axis, where it is singular, and a range within the deck
            # resolution of it is printed as 0.
            depths=_stencil_axis(self.depths, depth_spacing, 'depth_spacing',
                                 'depths', DECK_DEPTH_RESOLUTION,
                                 keep=lambda z: z >= 0.0),
            ranges=_stencil_axis(self.ranges, range_spacing, 'range_spacing',
                                 'ranges', DECK_RANGE_RESOLUTION,
                                 keep=lambda r: r > DECK_RANGE_RESOLUTION),
        )

    def __repr__(self) -> str:
        return build('Receiver', [axis(self.depths, 'depths', 'm'),
                                  axis(self.ranges, 'ranges', 'm')])


def _stencil_axis(positions: np.ndarray, spacing, name: str, noun: str,
                  resolution: float, *, keep) -> np.ndarray:
    """One axis of :meth:`Receiver.with_gradient_stencil`: ``positions``
    with ``x ± h`` and ``x ± 2h`` added around each, ``h`` being
    ``spacing``, or a copy of ``positions`` when ``spacing`` is ``None``.
    An added point is kept where ``keep`` (a mask of an array) holds.
    ``name`` is the argument the refusals name, ``noun`` what the axis
    holds (``'depths'``), and ``resolution`` the step the decks write this
    axis at."""
    if spacing is None:
        return positions.copy()
    who = "Receiver.with_gradient_stencil"
    h = require_positive_finite_scalar(spacing, who, name, " m")
    if h <= resolution:
        raise ConfigurationError(
            f"{who}: {name} must be more than {resolution:g} m (got "
            f"{h:g} m): receiver {noun} must step by more than the "
            f"resolution the solver decks print them at.",
            remediation=f"Pass a {name} above {resolution:g} m.",
            code='stencil.below_resolution', parameter=name)
    # Two stencils that meet (positions exactly 4h apart) share their outer
    # point, which rounding can compute as two values a few ulps apart. A
    # tolerance far below any step of the stencil, and above the rounding
    # of the largest value on the axis, tells that shared point from two
    # distinct ones: the clash test lets such a gap through and the union
    # keeps the point once.
    tol = max(1e-6 * h, 8.0 * float(np.spacing(positions[-1] + 2.0 * h)))
    gaps = np.diff(positions)
    four_h = 4.0 * h
    # Closer than 4h, the stencils overlap; farther by no more than the
    # resolution, their outer points are distinct but the decks print them
    # as one value.
    clash = np.flatnonzero(
        (gaps < four_h - tol)
        | ((gaps > four_h + tol) & (gaps <= four_h + resolution)))
    if clash.size:
        i = int(clash[0])
        gap = float(gaps[i])
        if gap < four_h:
            why = (f"closer than 4 × {name} = {four_h:g} m, so their "
                   f"five-point stencils would overlap")
        else:
            why = (f"{gap - four_h:g} m more than 4 × {name} = {four_h:g} "
                   f"m, so the outer points of their five-point stencils "
                   f"would be no more than the {resolution:g} m the decks "
                   f"resolve apart")
        # The spacing to suggest: every gap on the axis passes at it and at
        # any smaller one. It leaves each gap two resolutions beyond 4h, not
        # the one the clash test asks, so the value printed (rounded down)
        # still passes when read back.
        largest = (float(gaps.min()) - 2.0 * resolution) / 4.0
        largest = rounded_down(largest, 3) if largest > 0.0 else 0.0
        raise ConfigurationError(
            f"{who}: receiver {noun} {float(positions[i])} m and "
            f"{float(positions[i + 1])} m are {gap:g} m apart, {why}.",
            remediation=(f"Pass a {name} of at most {largest:g} m, or "
                         f"stencil the two positions in separate runs."
                         if largest > resolution else
                         "Stencil the two positions in separate runs."),
            code='stencil.overlap', parameter=name)
    added = (positions[:, None] + h * np.array([-2.0, -1.0, 1.0, 2.0])).ravel()
    points = np.union1d(positions, added[keep(added)])
    return points[np.concatenate(([True], np.diff(points) > tol))]

