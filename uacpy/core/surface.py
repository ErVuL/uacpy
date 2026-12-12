"""Sea-surface boundary carrier: surface acoustic properties vs range.

The top-surface analogue of :class:`uacpy.core.bottom.Bottom`. A `Surface`
holds one :class:`BoundaryProperties` per range node (vacuum / pressure-release,
a half-space, an elastic ice cover, …). The common uniform case is a single
node (``ranges=None``); a range-dependent surface (e.g. a marginal ice zone,
open water → ice → open water) carries several.

Like `Bottom`, distinct boundary types cannot be blended, so a `Surface` has
``at`` / ``isel`` (select by range / index) but no ``eval`` — only the surface
*shape* (:class:`uacpy.core.altimetry.Altimetry`) interpolates. Reads of
:class:`BoundaryProperties` attributes (``acoustic_type``, ``sound_speed``, …)
delegate to the r = 0 node, so a uniform `Surface` reads as a single
`BoundaryProperties` does.
"""

import copy as _copy

import numpy as np
from typing import List, Optional

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.deck_limits import DECK_RANGE_RESOLUTION
from uacpy.core._grid import nearest_index_on_axis
from uacpy.core._repr import axis, build
from uacpy.core._validate import (
    require_non_negative, require_real_array, require_strictly_increasing,
    require_whole_index,
)
from uacpy.core.collapse import RANGE_COLLAPSE_METHODS, _method_list
from uacpy.core._provenance import dedupe_provenance
from uacpy.core._carrier import (
    DeepCopyMixin, RevalidateOnAssignMixin, carrier,
)
from uacpy.core._export import CarrierExport
from uacpy.core.boundary import (
    BoundaryProperties, _PROPERTY_UNITS, _columns, _delegate_write,
    _property_row,
    _reduce_uniform_nodes,
    _HALFSPACE_DELEGATED,
)

__all__ = [
    'Surface',
]


# eq=False: a dataclass __eq__ over ndarray fields raises; compare by identity.
@carrier(eq=False)
class Surface(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """Sea-surface boundary: one BoundaryProperties per range node.

    A read of a boundary field (``surface.acoustic_type``) comes from the first
    node; a write sets every node, with a warning past one.

    Parameters
    ----------
    nodes : list of BoundaryProperties
        One boundary per range node, copied; at least one.
    ranges : array_like, shape (N,), optional
        Node ranges, m, non-negative, increasing by more than 1 mm. Default is
        None: one uniform node.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.complex``, ``value.not_finite``,
        ``value.negative``, ``axis.not_increasing``, ``axis.step_too_small`` (``ranges``). Without a code: no node, a
        node that is no BoundaryProperties, nodes and ranges that disagree, a
        written value a node refuses.

    Warns
    -----
    FallbackWarning
        A field written on a surface of several nodes, which sets them all.

    See Also
    --------
    Altimetry : The sea surface's shape.
    uacpy.Bottom : The seabed counterpart.

    Examples
    --------
    >>> import uacpy
    >>> water = uacpy.BoundaryProperties(acoustic_type='vacuum')
    >>> ice = uacpy.BoundaryProperties(sound_speed=3500.0, density=0.9,
    ...                                attenuation=0.2, shear_speed=1800.0)
    >>> edge = uacpy.Surface(nodes=[water, ice], ranges=[0.0, 5000.0])
    >>> print(edge.is_range_dependent, edge.at(range=4000.0).acoustic_type)
    True half-space
    """

    nodes: List[BoundaryProperties]
    ranges: Optional[np.ndarray] = None

    #: ``to_xarray`` also writes the table as NetCDF variables
    #: (:meth:`~uacpy.core._export.CarrierExport._table_variables`).
    _TABLE_VARIABLES = True

    def __post_init__(self):
        self.nodes = list(self.nodes)
        if not self.nodes:
            raise ConfigurationError("Surface: needs at least one boundary.")
        for p in self.nodes:
            if not isinstance(p, BoundaryProperties):
                raise ConfigurationError(
                    f"Surface: every node must be a BoundaryProperties; got "
                    f"{type(p).__name__}.")
        # The surface holds copies: a node the caller edits afterwards
        # never reaches it.
        self.nodes = [_copy.deepcopy(p) for p in self.nodes]
        if self.ranges is not None:
            self.ranges = require_real_array(
                self.ranges, "Surface.ranges", hint="metres").reshape(-1)
            if self.ranges.size != len(self.nodes):
                raise ConfigurationError(
                    f"Surface: ranges ({self.ranges.size}) and nodes "
                    f"({len(self.nodes)}) must have the same length.")
            require_non_negative(self.ranges, "Surface.ranges", hint="metres")
            if self.ranges.size > 1:
                require_strictly_increasing(
                    self.ranges, "Surface.ranges", min_step=DECK_RANGE_RESOLUTION)
        elif len(self.nodes) != 1:
            raise ConfigurationError(
                "Surface: multiple boundaries require a matching ranges= axis.")

    def _table(self):
        """One row per range node: ``range`` (m; 0 for a uniform surface),
        ``acoustic_type`` and the acoustic properties, NaN where a boundary
        type carries none."""
        ranges = (np.zeros(len(self.nodes)) if self.ranges is None
                  else np.asarray(self.ranges, dtype=float))
        return _columns([{'range': float(r),
                          'acoustic_type': node.acoustic_type,
                          **_property_row(node)}
                         for r, node in zip(ranges, self.nodes)])

    def _table_units(self):
        return {**super()._table_units(), **_PROPERTY_UNITS}

    def __repr__(self) -> str:
        if not self.is_range_dependent:
            return build('Surface', self.nodes[0]._repr_bits())
        types = sorted({p.acoustic_type for p in self.nodes})
        return build('Surface', [axis(self.ranges, 'ranges', 'm'),
                                 f"types [{', '.join(types)}]"])

    @property
    def data_sources(self) -> tuple:
        """Every node's provenance, exact repeats removed.

        On a range-dependent surface each record carries its node's ``range``.
        """
        return dedupe_provenance(
            self.nodes, ranges=self.ranges if len(self.nodes) > 1 else None)

    # ── constructors ────────────────────────────────────────────────────────
    @classmethod
    def coerce(cls, value) -> 'Surface':
        """A :class:`Surface` from an ``Environment(surface=...)`` value.

        Parameters
        ----------
        value : None, BoundaryProperties, Surface or sequence
            None (vacuum, pressure release), one boundary, a carrier returned as
            is, or ``[(range, BoundaryProperties), ...]`` nodes.

        Returns
        -------
        Surface
            The carrier.

        Raises
        ------
        ConfigurationError
            The constructor's codes. Without a code: any other value.
        """
        if isinstance(value, Surface):
            return value
        if value is None:
            return cls(nodes=[BoundaryProperties(acoustic_type='vacuum')])
        if isinstance(value, BoundaryProperties):
            return cls(nodes=[value])
        try:
            nodes = list(value)
        except TypeError:
            nodes = []
        if nodes and all(isinstance(n, (tuple, list)) and len(n) == 2
                         and isinstance(n[1], BoundaryProperties) for n in nodes):
            ranges = [r for r, _ in nodes]
            props = [p for _, p in nodes]
            return cls(nodes=props, ranges=ranges)
        raise ConfigurationError(
            "Surface: expected None, a BoundaryProperties, a Surface, or a list "
            "of (range, BoundaryProperties) nodes; got "
            f"{type(value).__name__}.")

    # ── derived ─────────────────────────────────────────────────────────────
    @property
    def n_ranges(self) -> int:
        """The number of range nodes."""
        return len(self.nodes)

    @property
    def range_max(self) -> float:
        """The largest range node (m), 0 without ``ranges``."""
        return 0.0 if self.ranges is None else float(np.max(self.ranges))

    @property
    def is_range_dependent(self) -> bool:
        """Whether the surface holds more than one range node, equal or not.
        """
        return self.ranges is not None and len(self.nodes) > 1

    @property
    def is_elastic(self) -> bool:
        """Whether any node has a shear speed above 0.
        """
        return any((getattr(p, 'shear_speed', 0.0) or 0.0) > 0
                   for p in self.nodes)

    # ── slicing ─────────────────────────────────────────────────────────────
    def _nearest_index(self, range: float, who: str) -> int:
        return nearest_index_on_axis(self.ranges, range, who=who,
                                     several=", or index positions with "
                                             "isel()")

    def at(self, *, range: float) -> BoundaryProperties:
        """A copy of the node nearest ``range``; boundaries are never blended.

        Parameters
        ----------
        range : float
            Range, m, one finite number.

        Returns
        -------
        BoundaryProperties
            The node, a copy.

        Raises
        ------
        ConfigurationError
            Without a code: a range that is not one finite number.
        """
        return _copy.deepcopy(self.nodes[self._nearest_index(range,
                                                              "Surface.at")])

    def isel(self, *, range: int) -> BoundaryProperties:
        """A copy of the node at index ``range``.

        Parameters
        ----------
        range : int
            Node index.

        Returns
        -------
        BoundaryProperties
            The node, a copy.

        Raises
        ------
        ConfigurationError
            ``index.not_whole``: an index that is not a whole number.
        IndexError
            An index out of range.
        """
        i = require_whole_index(range, 'Surface.isel', 'range')
        n = len(self.nodes)
        if not -n <= i < n:
            raise IndexError(
                f"Surface.isel: range index {i} out of range for {n} node(s)")
        return _copy.deepcopy(self.nodes[i])

    def collapse_range(self, method: str = 'r0') -> 'Surface':
        """The surface reduced to one uniform node, as a copy.

        Parameters
        ----------
        method : {'r0', 'rmax', 'mean', 'median'}, optional
            The first or last node, or the node-wise mean or median of the
            properties, each node weighing the same. Default is ``'r0'``.

        Returns
        -------
        Surface
            One node; ``'mean'`` and ``'median'`` keep a ``name`` or
            ``grain_size_phi`` only when every node has the same one.

        Raises
        ------
        ConfigurationError
            An unknown ``method``; ``'mean'`` or ``'median'`` over nodes of
            different ``acoustic_type``, or over reflection tables from different
            files.
        """
        # Validated before the early return: a range-independent
        # carrier has nothing to reduce, and returning before the check
        # would leave a typo silent until the user switched to a
        # range-dependent environment — the moment they are least
        # looking for one.
        if method not in RANGE_COLLAPSE_METHODS:
            raise ConfigurationError(
                f"Surface.collapse_range: unknown method={method!r}; "
                f"valid: {_method_list(RANGE_COLLAPSE_METHODS)}.")
        if not self.is_range_dependent:
            return self.copy()
        if method == 'r0':
            return Surface(nodes=[_copy.deepcopy(self.nodes[0])])
        if method == 'rmax':
            return Surface(nodes=[_copy.deepcopy(self.nodes[-1])])
        return Surface(nodes=[_reduce_uniform_nodes(
            self.nodes, method, 'Surface.collapse_range', 'nodes')])

    def __getattr__(self, name):
        # Forward BoundaryProperties reads to the r = 0 node so a Surface
        # stands in for a single BoundaryProperties.
        if name in _HALFSPACE_DELEGATED:
            return getattr(self.nodes[0], name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}.")

    def __setattr__(self, name, value):
        # Writes must follow reads through to the nodes. A plain assignment
        # would create an instance attribute shadowing ``__getattr__``, so
        # ``surface.roughness`` would report the new value while ``at()``,
        # ``collapse_range()``, the repr and every writer — all of which read
        # ``nodes`` — would keep the previous one.
        if name in _HALFSPACE_DELEGATED and 'nodes' in self.__dict__:
            _delegate_write('Surface', self.nodes, name, value,
                            noun='nodes', hint='.nodes[i]')
            return
        super().__setattr__(name, value)
