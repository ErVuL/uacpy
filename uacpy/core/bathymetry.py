"""Bathymetry shape carrier: seafloor depth as a function of range.

A 1-D profile (``depth`` vs ``range``), the seafloor analogue of
:class:`uacpy.core.ssp.SoundSpeedProfile`. Re-exported from
:mod:`uacpy.core.environment` for stable import paths.
"""

import numpy as np
from uacpy.core._carrier import carrier
from uacpy.core.collapse import DEPTH_COLLAPSE_METHODS, _method_list

from uacpy.core.exceptions import ConfigurationError
from uacpy.core._export import DEPTH_RANGE_XARRAY_FIELDS
from uacpy.core._grid import _RangeProfile
from uacpy.core._validate import (
    real_array_or_none, refuse_two_columns, require_positive,
    scalar_or_none,
)
from uacpy.core._provenance import coerce_data_sources

__all__ = [
    'Bathymetry', 'mask_below_seafloor',
]


# eq=False: a dataclass __eq__ over ndarray fields raises; compare by identity.
@carrier(eq=False)
class Bathymetry(_RangeProfile):
    """Seafloor depth, m, positive down, as a function of range, m.

    Its selectors ``at`` (nearest), ``isel`` (by position) and ``eval``
    (interpolated) take ``range=`` and return depths, as
    :meth:`collapse_range` does: a float for one range, an array for several.

    Parameters
    ----------
    ranges : array_like, shape (N,)
        Range axis, m, non-negative, increasing by more than 1 mm; ``[0.0]``
        for a flat seafloor.
    depths : array_like, shape (N,)
        Seafloor depth at each range, m, positive down, above 0.
    data_sources : tuple of DataProvenance, optional
        Where the values came from. Default is ``()``.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.complex``, ``value.not_finite``,
        ``value.not_positive`` (``depths``), ``value.negative``,
        ``axis.not_increasing``, ``axis.step_too_small`` (``ranges``).
        Without a code: axes of different lengths, or empty.

    See Also
    --------
    Environment : Takes a Bathymetry, one depth or ``(range, depth)`` pairs.
    Altimetry : The sea-surface counterpart.

    Examples
    --------
    >>> import uacpy
    >>> bathy = uacpy.Bathymetry(ranges=[0.0, 5000.0], depths=[100.0, 200.0])
    >>> print(float(bathy.eval(range=2500.0)), bathy.depth)
    150.0 200.0
    """

    ranges: np.ndarray
    depths: np.ndarray
    data_sources: tuple = ()

    _VALUE_FIELD = 'depths'
    _PAYLOAD_NAME = 'depth'
    _XARRAY_FIELDS = DEPTH_RANGE_XARRAY_FIELDS
    _PAYLOAD_ATTRS = {'depth': {'long_name': 'seafloor depth'}}
    _VALUE_LABEL = 'depth'
    _AXIS_DOWN = True

    def __post_init__(self):
        self.data_sources = coerce_data_sources(self.data_sources, "Bathymetry")
        self._init_range_profile()

    def _validate_values(self) -> None:
        # A zero depth is a column with no water in it; a wedge or a beach
        # is modelled up to a small positive depth short of its apex.
        require_positive(
            self.depths, "Bathymetry depths",
            hint="metres, down; end a shoaling track at a small positive "
                 "depth, short of the apex or shoreline",
            sign_hint="pass -z for a z-up axis")

    def collapse_range(self, method: str = 'max') -> float:
        """The one depth, m, that stands for this seafloor.

        What an engine that cannot take a sloping bottom runs on.

        Parameters
        ----------
        method : {'max', 'median', 'mean', 'min', 'r0', 'rmax'}, optional
            The deepest, median, mean (each node weighs the same) or shallowest
            node, or the first or last one. Default is ``'max'``.

        Returns
        -------
        float
            The depth, m.

        Raises
        ------
        ConfigurationError
            An unknown ``method``.
        """
        depths = self.depths
        if method == 'median':
            return float(np.median(depths))
        if method == 'mean':
            return float(np.mean(depths))
        if method == 'min':
            return float(np.min(depths))
        if method == 'max':
            return float(np.max(depths))
        if method == 'r0':
            return float(depths[0])
        if method == 'rmax':
            return float(depths[-1])
        raise ConfigurationError(
            f"Bathymetry.collapse_range: unknown method={method!r}; "
            f"valid: {_method_list(DEPTH_COLLAPSE_METHODS)}.")

    # ── constructors ────────────────────────────────────────────────────────
    @classmethod
    def coerce(cls, value) -> 'Bathymetry':
        """A :class:`Bathymetry` from an ``Environment(bathymetry=...)`` value.

        Parameters
        ----------
        value : Bathymetry, float or array_like
            A carrier, returned as is; one depth in m (flat); or ``(range,
            depth)`` pairs of shape (N, 2), a 2 x 2 input read as two pairs.

        Returns
        -------
        Bathymetry
            The carrier.

        Raises
        ------
        ConfigurationError
            ``table.two_columns``: ``(ranges, depths)`` columns;
            ``value.not_a_number``: a bool; the constructor's codes. Without a
            code: None (there is no default seafloor), text, another shape.
        """
        if isinstance(value, Bathymetry):
            return value
        # A scalar (a 0-d array included) is a flat seafloor; a bool is
        # refused as one — the shared guard says why.
        depth = scalar_or_none(value, lambda v: (
            f"Bathymetry: {v!r} is a bool, not a depth — as a scalar it "
            f"would mean a {float(v):g} m deep seafloor."))
        if depth is not None:
            return cls(ranges=np.array([0.0]), depths=np.array([depth]))
        # ``scalar_or_none`` returned for every numeric scalar, so a 0-d
        # value here (None, a string, bytes, a 0-d string array) is not a
        # depth: ``arr`` stays None for it, as for a non-numeric sequence.
        try:
            arr = real_array_or_none(value) if np.ndim(value) else None
        except ValueError:
            arr = None
        if arr is None:
            raise ConfigurationError(
                f"Bathymetry: must be a positive scalar depth or shape (N, 2) "
                f"as [(range, depth), ...]; got non-numeric {value!r}.")
        refuse_two_columns(
            value, who='Bathymetry', name='bathymetry',
            columns='ranges, depths', pair='range, depth',
            carrier='a Bathymetry',
            remediation="Pass bathymetry=np.column_stack([ranges, depths]) "
                        "or Bathymetry(ranges=ranges, depths=depths).")
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ConfigurationError(
                f"Bathymetry: must be a positive scalar or shape (N, 2) as "
                f"[(range, depth), ...]; got shape {arr.shape} "
                f"(example: [(0, 100), (5000, 200)]).")
        return cls(ranges=arr[:, 0], depths=arr[:, 1])

    # ── derived ─────────────────────────────────────────────────────────────
    @property
    def depth(self) -> float:
        """The deepest seafloor depth of the profile, m.
        """
        return float(np.max(self.depths))


def mask_below_seafloor(data, depths, ranges, bathymetry, *,
                        paired: bool = False) -> np.ndarray:
    """A copy of ``data`` with every sample below the local seafloor set to NaN.

    Bellhop's field routes apply it; the engines that compute into the seabed
    do not, and this call puts them on the water column alone.

    Parameters
    ----------
    data : array_like
        Depth on axis 0, range on axis 1, trailing axes masked with their cell;
        with ``paired``, axis 0 is the receiver pair.
    depths : array_like
        Receiver depths of ``data``, m.
    ranges : array_like
        Receiver ranges of ``data``, m.
    bathymetry : Bathymetry, float or array_like
        The seafloor: a ``Bathymetry``, a flat depth, or ``(range, depth)``
        pairs, read linearly and held constant past the ends.
    paired : bool, optional
        Sample ``i`` is the receiver ``(depths[i], ranges[i])`` (a Bellhop
        irregular grid), not a depth-by-range grid. Default is False.

    Returns
    -------
    ndarray
        The masked copy; a sample on the seafloor is kept. A float payload
        keeps its dtype, an integer one becomes float64.

    Raises
    ------
    ConfigurationError
        Without a code: ``data``'s first axes not the depths and ranges, paired
        depths and ranges of different lengths, a bathymetry that is not one.

    See Also
    --------
    uacpy.Field.mask_below_seafloor : The same, on a Field.

    Examples
    --------
    >>> import numpy as np
    >>> from uacpy.acoustics import mask_below_seafloor
    >>> mask_below_seafloor(np.ones((2, 2)), [50.0, 150.0], [0.0, 1000.0],
    ...                     100.0).tolist()
    [[1.0, 1.0], [nan, nan]]
    """
    arr = np.asarray(data)
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.inexact) else np.float64
    out = arr.astype(dtype, copy=True)
    depths = np.atleast_1d(np.asarray(depths, dtype=float))
    seafloor = np.atleast_1d(Bathymetry.coerce(bathymetry).eval(
        range=np.asarray(ranges, dtype=float)))
    if paired:
        if depths.shape != seafloor.shape or out.shape[0] != depths.size:
            raise ConfigurationError(
                f"mask_below_seafloor(paired=True): {depths.size} depths, "
                f"{seafloor.size} ranges and {out.shape[0]} samples on axis "
                f"0; a paired grid has one of each per receiver.")
        below = depths > seafloor
    else:
        if out.shape[:2] != (depths.size, seafloor.size):
            raise ConfigurationError(
                f"mask_below_seafloor: data's first axes {out.shape[:2]} are "
                f"not (len(depths), len(ranges)) = "
                f"({depths.size}, {seafloor.size}).")
        below = depths[:, None] > seafloor[None, :]
    out[below, ...] = np.nan
    return out
