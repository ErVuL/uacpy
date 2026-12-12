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
    """Receiver positions: every depth at every range.

    An engine computes the field on the grid of the two axes; :meth:`grid`
    gives the position of each sample.

    Parameters
    ----------
    depths : float or array_like
        Receiver depths, m, positive down from the surface, strictly
        increasing by more than ``DECK_DEPTH_RESOLUTION``, 1 µm.
    ranges : float or array_like, optional
        Receiver ranges from the source, m, strictly increasing by more than
        ``DECK_RANGE_RESOLUTION``, 1 mm. Default is None: one range, 0 m, the
        source's own, where a field is singular.

    Attributes
    ----------
    depths, ranges : ndarray
        The axes as float64 arrays.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.complex``, ``value.not_finite``,
        ``value.negative``, ``axis.not_increasing``,
        ``axis.step_too_small``; without a code: an empty axis, a 2-D axis
        such as a meshgrid.

    Warns
    -----
    FallbackWarning
        ``ranges`` not given.

    See Also
    --------
    Source : The sources a run pairs with the grid.
    uacpy.Field : A run's result, on this grid's depth and range axes.

    Notes
    -----
    To get a field along a track, run the grid of its depths and ranges, then
    index the result.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> receiver = uacpy.Receiver(depths=np.linspace(5, 95, 10),
    ...                           ranges=np.linspace(1000, 5000, 5))
    >>> print(receiver.n_depths, receiver.n_ranges)
    10 5
    >>> depth, rng = receiver.grid()
    >>> print(depth.shape, float(depth[9, 4]), float(rng[9, 4]))
    (10, 5) 95.0 5000.0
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
        """Number of receiver depths.
        """
        return len(self.depths)

    @property
    def n_ranges(self) -> int:
        """Number of receiver ranges.
        """
        return len(self.ranges)

    @property
    def depth_min(self) -> float:
        """Shallowest receiver depth, m.
        """
        return float(np.min(self.depths))

    @property
    def depth_max(self) -> float:
        """Deepest receiver depth, m.
        """
        return float(np.max(self.depths))

    @property
    def range_min(self) -> float:
        """Nearest receiver range, m.
        """
        return float(np.min(self.ranges))

    @property
    def range_max(self) -> float:
        """Farthest receiver range, m.
        """
        return float(np.max(self.ranges))

    def grid(self):
        """Depth and range, m, of every sample of the grid.

        Returns
        -------
        Z : ndarray
            Depth of each sample, shape ``(n_depths, n_ranges)``.
        R : ndarray
            Range of each sample, same shape: a field's ``data[i, j]`` was
            computed at ``(Z[i, j], R[i, j])``.
        """
        return np.meshgrid(self.depths, self.ranges, indexing='ij')

    def with_gradient_stencil(self, *, depth_spacing,
                              range_spacing) -> 'Receiver':
        """A new Receiver adding a five-point stencil around each position, per axis.

        A stencilled axis is the sorted union of ``x - 2h`` to ``x + 2h`` in steps
        of ``h`` over its positions ``x``, which stay on it exactly: the samples a
        particle-velocity derivation by finite differences needs.

        Parameters
        ----------
        depth_spacing : float or None
            Stencil step in depth, m, above ``DECK_DEPTH_RESOLUTION`` (1 µm);
            None keeps the depth axis as given.
        range_spacing : float or None
            Stencil step in range, m, above ``DECK_RANGE_RESOLUTION`` (1 mm);
            None keeps the range axis as given, the form OASP needs.

        Returns
        -------
        Receiver
            The stencilled receiver, which adds no depth above the surface and no
            range within 1 mm of the source; this one is unchanged.

        Raises
        ------
        ConfigurationError
            ``value.not_a_number``, ``value.not_positive``, ``value.not_finite``;
            ``stencil.below_resolution``, a spacing not above its resolution;
            ``stencil.overlap``, two positions closer than ``4h``, or farther by
            no more than the resolution; each names its argument in
            ``parameter``. The constructor's ``axis.step_too_small`` for a
            spacing or a gap within rounding of those limits.

        Notes
        -----
        A step of about λ/50, at the highest frequency and slowest speed, keeps
        the difference's own error far under the 0.5 dB at which
        :meth:`uacpy.Field.particle_velocity` warns.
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

