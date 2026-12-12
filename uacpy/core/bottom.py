"""Seabed carriers: a column of sediment layers over a half-space
(:class:`SeabedColumn`) and the seabed along range (:class:`Bottom`). The
boundary nodes they hold are :mod:`uacpy.core.boundary`'s. Re-exported from
:mod:`uacpy.core.environment` for stable import paths.
"""

import warnings
import copy as _copy
import numpy as np
from typing import List, Tuple, Optional, Dict

from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.boundary import (
    BoundaryProperties, BoundaryType, SedimentLayer, _PROPERTY_UNITS,
    _columns, _property_row,
    _HALFSPACE_DELEGATED, _LAYER_ACOUSTIC_FIELDS, _boundary_from_values,
    _delegate_write, _reduce_boundaries, _reduce_uniform_nodes,
)
from uacpy.core.deck_limits import DECK_RANGE_RESOLUTION
from uacpy.core._repr import axis, build, qty
from uacpy.core.sediment import DEFAULT_GRAIN_SIZE_MODEL
from uacpy.core._grid import (
    finite_scalar_label, nearest_index_on_axis,
)
from uacpy.core._validate import (
    require_strictly_increasing, require_non_negative, require_real_array,
    require_whole_index, scalar_or_none,
)
from uacpy.core.collapse import (
    COLUMN_COLLAPSE_METHODS, RANGE_COLLAPSE_METHODS, _method_list,
)
from uacpy.core._provenance import dedupe_provenance
from uacpy.core._carrier import (
    DeepCopyMixin, RevalidateOnAssignMixin, carrier,
)
from uacpy.core._export import CarrierExport

__all__ = [
    'SeabedColumn', 'Bottom',
]


# ─────────────────────────────────────────────────────────────────────────────
# Unified bottom carrier — one ``Bottom`` (range as an optional axis), mirroring
# ``SoundSpeedProfile``. A ``SeabedColumn`` is "layers over a half-space" at one
# range; an empty layer list means a pure half-space. ``Bottom`` holds one or
# more columns plus an optional ``ranges`` vector.
# ─────────────────────────────────────────────────────────────────────────────


@carrier
class SeabedColumn(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """The seabed at one range: sediment layers over a half-space.

    It holds copies of its inputs, and its accessors return copies. A
    half-space field written on it, ``column.sound_speed = 1700.0``, writes the
    half-space.

    Parameters
    ----------
    layers : list of SedimentLayer
        Layers, shallowest first; empty for a bare half-space.
    halfspace : BoundaryProperties
        The half-space below the layers.

    Raises
    ------
    ConfigurationError
        A layer that is no SedimentLayer, a half-space that is no
        BoundaryProperties; a half-space field written on a layered column.

    See Also
    --------
    Bottom : The columns along range, as an environment holds them.
    SedimentLayer : One layer.

    Examples
    --------
    >>> import uacpy
    >>> sand = uacpy.BoundaryProperties(sound_speed=1650.0, density=1.9,
    ...                                 attenuation=0.8)
    >>> silt = uacpy.SedimentLayer(5.0, sound_speed=1575.0, density=1.7)
    >>> column = uacpy.SeabedColumn(layers=[silt], halfspace=sand)
    >>> print(column.total_thickness(), column.at(depth=8.0).sound_speed)
    5.0 1650.0
    """
    layers: List[SedimentLayer]
    halfspace: BoundaryProperties

    #: ``to_xarray`` also writes the table as NetCDF variables
    #: (:meth:`~uacpy.core._export.CarrierExport._table_variables`).
    _TABLE_VARIABLES = True

    #: Which total sediment thickness shaped a column the CRUST1.0 fetcher
    #: built (``uacpy.data.crust1_local.fetch_bottom_crust1``): ``'globsed'``,
    #: ``'globsed-ignored'`` (GlobSed consulted, but the column had no
    #: sediment layer to rescale) or ``None`` — CRUST1.0's own thickness, an
    #: explicit one, or a column built any other way. The fetcher stamps it;
    #: it is not a constructor argument.
    sediment_thickness_source = None

    def __post_init__(self):
        if self.layers is None:
            self.layers = []
        self.layers = list(self.layers)
        for la in self.layers:
            if not isinstance(la, SedimentLayer):
                raise ConfigurationError(
                    "SeabedColumn: every layer must be a SedimentLayer; got "
                    f"{type(la).__name__}.")
        if not isinstance(self.halfspace, BoundaryProperties):
            raise ConfigurationError(
                "SeabedColumn: halfspace must be a BoundaryProperties; "
                f"got {type(self.halfspace).__name__}."
            )
        # The column holds copies: a layer or half-space the caller edits
        # afterwards never reaches it.
        self.layers = [_copy.deepcopy(la) for la in self.layers]
        self.halfspace = _copy.deepcopy(self.halfspace)

    @property
    def is_layered(self) -> bool:
        """Whether the column holds sediment layers above its half-space."""
        return len(self.layers) > 0

    @property
    def data_sources(self) -> tuple:
        """Provenance of the column: its half-space's ``data_sources``.
        """
        return tuple(getattr(self.halfspace, 'data_sources', ()) or ())

    def _rows(self) -> list:
        """One row per layer, shallow first, then the half-space: depth
        below the seafloor of its ``top`` and ``bottom`` (m; ``inf`` for the
        half-space), ``layer`` (index; the half-space's is the layer
        count), ``name``, ``acoustic_type`` (``'layer'`` for a sediment
        layer) and the acoustic properties."""
        rows, top = [], 0.0
        for i, layer in enumerate(self.layers):
            rows.append({'layer': i, 'name': layer.name or '',
                         'acoustic_type': 'layer', 'top': top,
                         'bottom': top + float(layer.thickness),
                         **_property_row(layer)})
            top += float(layer.thickness)
        rows.append({'layer': len(self.layers),
                     'name': self.halfspace.name or '',
                     'acoustic_type': self.halfspace.acoustic_type,
                     'top': top, 'bottom': np.inf,
                     **_property_row(self.halfspace)})
        return rows

    def _table(self):
        """The layers, then the half-space, one row each (see
        :meth:`_rows`)."""
        return _columns(self._rows())

    def _table_units(self):
        return {**super()._table_units(), **_PROPERTY_UNITS}

    def _layers_text(self) -> Optional[str]:
        """``'2 layers 30 m'`` (count and total thickness, and ``elastic``
        when a layer carries shear); ``None`` for a bare half-space."""
        if not self.layers:
            return None
        n = len(self.layers)
        text = (f"{n} layer{'s' if n > 1 else ''} "
                f"{qty(self.total_thickness(), 'm')}")
        if any(layer.shear_speed > 0 for layer in self.layers):
            text += ' elastic'
        return text

    def _repr_bits(self) -> List[str]:
        """The column in repr words: its layers, then its half-space."""
        layers = self._layers_text()
        return ([layers] if layers else []) + self.halfspace._repr_bits()

    def _short(self) -> str:
        """The column in a few words, with no comma."""
        layers = self._layers_text()
        return (f"{layers} over " if layers else '') + self.halfspace._short()

    def __repr__(self) -> str:
        return build('SeabedColumn', self._repr_bits())

    def total_thickness(self) -> float:
        """Total thickness of the layers, m.

        Returns
        -------
        float
            The thickness, m; 0 for a bare half-space.
        """
        return sum(layer.thickness for layer in self.layers)

    def __setattr__(self, name, value):
        # Writes to a half-space field follow through to ``halfspace``. A plain
        # assignment would create an instance attribute that echoes the new
        # value back while ``at()``, RAM's seabed samples, the repr and every
        # writer — all of which read ``halfspace`` — keep the previous one.
        if name in _HALFSPACE_DELEGATED and 'halfspace' in self.__dict__:
            _delegate_write(type(self).__name__, [self.halfspace], name,
                            value, layered=bool(self.layers))
            return
        super().__setattr__(name, value)

    def layer_at(self, depth: float) -> Optional[SedimentLayer]:
        """The layer holding a sub-bottom depth, or None in the half-space below.

        A depth on an interface belongs to the layer above it.

        Parameters
        ----------
        depth : float
            Depth below the top of the column, m, a finite scalar.

        Returns
        -------
        SedimentLayer or None
            The column's own layer, not a copy; None below the stack.

        Raises
        ------
        ConfigurationError
            A non-finite or non-scalar ``depth``.
        """
        z = finite_scalar_label(depth, 'depth', who="SeabedColumn.layer_at")
        cumulative = 0.0
        for layer in self.layers:
            cumulative += layer.thickness
            if z <= cumulative:
                return layer
        return None

    def at(self, *, depth: float) -> BoundaryProperties:
        """The material at a sub-bottom depth, as a boundary.

        A step lookup, never a blend; :meth:`isel` selects by position.

        Parameters
        ----------
        depth : float
            Depth below the top of the column, m, a finite scalar.

        Returns
        -------
        BoundaryProperties
            A half-space with the containing layer's properties, roughness and
            name (a depth on an interface reads the layer above), or a copy of the
            half-space below the stack.

        Raises
        ------
        ConfigurationError
            A non-finite or non-scalar ``depth``.
        """
        layer = self.layer_at(depth)
        if layer is None:
            return _copy.deepcopy(self.halfspace)
        return BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=layer.sound_speed, density=layer.density,
            attenuation=layer.attenuation,
            shear_speed=layer.shear_speed,
            shear_attenuation=layer.shear_attenuation,
            roughness=layer.roughness,
            name=layer.name)

    def isel(self, *, layer: int) -> SedimentLayer:
        """A copy of the layer at position ``layer``.

        Parameters
        ----------
        layer : int
            Layer index, negative from the deepest; the half-space is
            ``halfspace``.

        Returns
        -------
        SedimentLayer
            A copy of the layer.

        Raises
        ------
        ConfigurationError
            ``index.not_whole``: a ``layer`` that is no whole number.
        IndexError
            An index past the stack.
        """
        i = require_whole_index(layer, 'SeabedColumn.isel', 'layer')
        n = len(self.layers)
        if not -n <= i < n:
            raise IndexError(
                f"SeabedColumn.isel: layer index {i} out of range for "
                f"{n} layer(s)")
        return _copy.deepcopy(self.layers[i])

    def layer_depths(self, seafloor_depth: float) -> List[Tuple[float, float]]:
        """The top and bottom depths of each layer below a seafloor depth, m.

        Parameters
        ----------
        seafloor_depth : float
            Depth of the top of the first layer, m.

        Returns
        -------
        list of tuple of float
            One ``(top, bottom)`` pair per layer, shallowest first; empty for a
            bare half-space.
        """
        depths = []
        current = seafloor_depth
        for layer in self.layers:
            top = current
            bottom = current + layer.thickness
            depths.append((top, bottom))
            current = bottom
        return depths

    def collapse_layers(self, method: str = 'halfspace') -> BoundaryProperties:
        """The column reduced to one boundary.

        Parameters
        ----------
        method : {'halfspace', 'top_layer', 'volume_average'}, optional
            The half-space as given; the top layer's properties; or each
            property's thickness-weighted mean over the layers and the half-space,
            which weighs as the deepest layer. Default is ``'halfspace'``.

        Returns
        -------
        BoundaryProperties
            A copy of the half-space for ``'halfspace'`` or a bare half-space.
            Otherwise a boundary of the half-space's type with the seafloor's
            (first layer's) roughness, named after the top layer (``'top_layer'``)
            or nothing (``'volume_average'``); over ``'vacuum'`` or ``'rigid'``
            only that roughness, over a table the half-space's name and ϕ.

        Raises
        ------
        ConfigurationError
            An unknown ``method``.

        Warns
        -----
        FallbackWarning
            Layers reduced over a half-space the solver reads no numbers from.
        """
        if method not in COLUMN_COLLAPSE_METHODS:
            raise ConfigurationError(
                f"SeabedColumn.collapse_layers: unknown method={method!r}; "
                f"valid: {_method_list(COLUMN_COLLAPSE_METHODS)}."
            )
        if method == 'halfspace' or not self.layers:
            return _copy.deepcopy(self.halfspace)
        # The solver reads no geoacoustic parameters from a non-geoacoustic
        # half-space, so the caller's 'top_layer'/'volume_average' request
        # cannot influence the result. Deliberate, but say so — and say what
        # each type actually does with the reduced values: vacuum/rigid drop
        # them (only roughness survives — see _boundary_from_values), while
        # file/precalc store them on the returned object but the solver reads
        # the reflection-coefficient file instead.
        halfspace_type = BoundaryType.from_string(self.halfspace.acoustic_type)
        if not halfspace_type.is_geoacoustic:
            if halfspace_type.is_parameter_free:
                outcome = (f"the {len(self.layers)} sediment layer(s)' "
                           f"properties are dropped (only the interfacial "
                           f"roughness survives)")
            else:
                outcome = (f"the values reduced from the {len(self.layers)} "
                           f"sediment layer(s) are kept on the returned "
                           f"boundary but the solver reads the "
                           f"reflection-coefficient file and ignores them")
            warnings.warn(
                f"SeabedColumn.collapse_layers({method!r}): the half-space is "
                f"'{self.halfspace.acoustic_type}' — the solver reads no "
                f"geoacoustic parameters from it, so {outcome}.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
        if method == 'top_layer':
            top = self.layers[0]
            values = {name: float(getattr(top, name))
                      for name in _LAYER_ACOUSTIC_FIELDS}
        else:
            # Thickness-weighted mean over the finite layers plus the
            # half-space. The semi-infinite half-space has no finite thickness,
            # so it takes the deepest layer's thickness as its weight: it
            # counts as much as the layer above it, rather than dominating
            # (∞ weight) or vanishing (0).
            weights = np.array([float(la.thickness) for la in self.layers])
            weights = np.append(weights, float(weights[-1]))

            def _avg(field):
                vals = np.array([getattr(la, field) for la in self.layers]
                                + [getattr(self.halfspace, field)])
                return float(np.average(vals, weights=weights))
            values = {name: _avg(name) for name in _LAYER_ACOUSTIC_FIELDS}
        # A material's roughness is the interface at its top, so the
        # seafloor's is the first layer's; the half-space's is the buried
        # interface at the base of the stack, which a collapsed column does
        # not carry.
        values['roughness'] = float(self.layers[0].roughness)
        if not halfspace_type.is_geoacoustic:
            # The solver reads the half-space itself (its type or its
            # table), so the result is that half-space's material.
            identity = {'name': self.halfspace.name,
                        'grain_size_phi': self.halfspace.grain_size_phi}
        elif method == 'top_layer':
            identity = {'name': self.layers[0].name, 'grain_size_phi': None}
        else:
            identity = {'name': None, 'grain_size_phi': None}
        return _boundary_from_values(self.halfspace, values, **identity)

    @classmethod
    def from_halfspace(cls, halfspace: BoundaryProperties) -> 'SeabedColumn':
        """A column with no layers over a copy of ``halfspace``.

        Parameters
        ----------
        halfspace : BoundaryProperties
            The half-space.

        Returns
        -------
        SeabedColumn
            A bare half-space column.
        """
        return cls(layers=[], halfspace=_copy.deepcopy(halfspace))

    @classmethod
    def from_presets(
        cls,
        layers: List[Tuple],
        *,
        halfspace: str,
        halfspace_overrides: Optional[Dict] = None,
        elastic: bool = True,
    ) -> 'SeabedColumn':
        """A column from presets of :data:`uacpy.MATERIALS`, elastic by default.

        Parameters
        ----------
        layers : sequence of tuple
            ``(name, thickness)`` or ``(name, thickness, overrides)`` per layer,
            shallowest first, ``thickness`` in m.
        halfspace : str
            The half-space's preset name.
        halfspace_overrides : dict, optional
            Constructor arguments replacing the half-space preset's values.
            Default is None.
        elastic : bool, optional
            Keep the presets' shear speed and attenuation; False gives a fluid
            seabed. Default is True.

        Returns
        -------
        SeabedColumn
            The column, each layer and the half-space named after its preset.

        Raises
        ------
        ConfigurationError
            A layer entry of another length, an unknown preset; a value the
            constructors refuse.
        """
        sediment_layers = []
        for entry in layers:
            if len(entry) == 2:
                name, thickness = entry
                overrides = {}
            elif len(entry) == 3:
                name, thickness, overrides = entry
            else:
                raise ConfigurationError(
                    "SeabedColumn.from_presets: layer entry must be "
                    f"(name, thickness) or (name, thickness, overrides); "
                    f"got {entry!r}."
                )
            sediment_layers.append(
                SedimentLayer.from_preset(name, thickness=thickness,
                                          elastic=elastic, **overrides)
            )
        hs = BoundaryProperties.from_preset(
            halfspace, elastic=elastic, **(halfspace_overrides or {}))
        return cls(layers=sediment_layers, halfspace=hs)


# eq=False: a dataclass __eq__ over ndarray fields raises; compare by identity.
@carrier(eq=False)
class Bottom(RevalidateOnAssignMixin, DeepCopyMixin, CarrierExport):
    """The seabed along range: one SeabedColumn per range, or one for all.

    What ``Environment(bottom=...)`` holds; accessors and reductions return
    copies. A half-space field written on it sets every column's half-space.

    Parameters
    ----------
    columns : list of SeabedColumn
        One column per range, at least one; copied.
    ranges : array_like, optional
        Range of each column, m, non-negative, increasing by more than 1 mm.
        Default is None: range-independent, one column.

    Raises
    ------
    ConfigurationError
        ``value.not_a_number``, ``value.not_finite``, ``value.negative``,
        ``axis.empty``, ``axis.not_increasing``, ``axis.step_too_small``
        (``ranges``). Without a code: no column, a column that is no
        SeabedColumn, ``ranges`` and ``columns`` of different lengths, several
        columns without ``ranges``; a half-space field written on a layered
        seabed.

    Warns
    -----
    FallbackWarning
        A half-space field written over several columns: it sets them all.

    See Also
    --------
    SeabedColumn : One column of layers over a half-space.
    uacpy.Environment : The environment that holds the bottom.
    uacpy.plot.plot_bottom_properties : Draws it from the environment, for its seafloor depth.

    Examples
    --------
    >>> import uacpy
    >>> bottom = uacpy.Bottom.from_halfspaces(
    ...     [0.0, 5000.0], sound_speed=[1650.0, 1800.0], density=1.9,
    ...     attenuation=0.8)
    >>> print(bottom.is_range_dependent, bottom.halfspace_sound_speed.tolist())
    True [1650.0, 1800.0]
    """
    columns: List[SeabedColumn]
    ranges: Optional[np.ndarray] = None

    #: ``to_xarray`` also writes the table as NetCDF variables
    #: (:meth:`~uacpy.core._export.CarrierExport._table_variables`).
    _TABLE_VARIABLES = True

    #: ``'globsed'`` when the CRUST1.0 transect fetcher
    #: (``uacpy.data.crust1_local.fetch_bottom_crust1_transect``) rescaled
    #: any of its columns to GlobSed, else ``None``, as
    #: :attr:`SeabedColumn.sediment_thickness_source`. The fetcher stamps
    #: it; it is not a constructor argument.
    sediment_thickness_source = None

    def __post_init__(self):
        self.columns = list(self.columns)
        if not self.columns:
            raise ConfigurationError("Bottom: requires at least one SeabedColumn.")
        for c in self.columns:
            if not isinstance(c, SeabedColumn):
                raise ConfigurationError(
                    "Bottom: columns must be SeabedColumn instances; got "
                    f"{type(c).__name__}.")
        # The bottom holds copies: a column the caller edits afterwards
        # never reaches it.
        self.columns = [_copy.deepcopy(c) for c in self.columns]
        if self.ranges is None:
            if len(self.columns) != 1:
                raise ConfigurationError(
                    "Bottom: range-independent bottom (ranges=None) needs "
                    f"exactly one column; got {len(self.columns)}.")
        else:
            self.ranges = require_real_array(
                self.ranges, "Bottom.ranges", hint="metres").ravel()
            require_non_negative(self.ranges, "Bottom.ranges", hint="metres")
            require_strictly_increasing(
                self.ranges, "Bottom.ranges", min_step=DECK_RANGE_RESOLUTION)
            if len(self.ranges) != len(self.columns):
                raise ConfigurationError(
                    f"Bottom: ranges length ({len(self.ranges)}) must match "
                    f"columns length ({len(self.columns)})")

    # ── queries (replace isinstance dispatch) ──────────────────────────────
    @property
    def data_sources(self) -> tuple:
        """Every column's provenance, exact repeats removed.

        On a range-dependent bottom each record carries its column's ``range``.
        """
        return dedupe_provenance(
            self.columns,
            ranges=self.ranges if len(self.columns) > 1 else None)

    @property
    def is_range_dependent(self) -> bool:
        """Whether the bottom holds more than one column.

        A node count: identical columns still count, where
        ``Bathymetry.varies_with_range`` tests the values.
        """
        return self.ranges is not None and len(self.columns) > 1

    @property
    def is_layered(self) -> bool:
        """Whether a column holds sediment layers above its half-space."""
        return any(c.is_layered for c in self.columns)

    @property
    def is_elastic(self) -> bool:
        """Whether a half-space or a layer has a shear speed above 0."""
        for c in self.columns:
            if c.halfspace.shear_speed > 0 or any(
                    la.shear_speed > 0 for la in c.layers):
                return True
        return False

    @property
    def n_ranges(self) -> int:
        """The number of columns, one per range node."""
        return len(self.columns)

    @property
    def acoustic_type(self) -> str:
        """The ``acoustic_type`` of the first column's half-space."""
        return self.columns[0].halfspace.acoustic_type

    def _table(self):
        """Every column's layers and half-space, one row each, with the
        ``range`` (m) of the column they belong to first; see
        :meth:`SeabedColumn._rows` for the other columns."""
        ranges = (np.zeros(len(self.columns)) if self.ranges is None
                  else np.asarray(self.ranges, dtype=float))
        return _columns([{'range': float(r), **row}
                         for r, column in zip(ranges, self.columns)
                         for row in column._rows()])

    def _table_units(self):
        return {**super()._table_units(), **_PROPERTY_UNITS}

    def __repr__(self) -> str:
        if not self.is_range_dependent:
            return build('Bottom', self.columns[0]._repr_bits())
        return build('Bottom', [axis(self.ranges, 'ranges', 'm'),
                                'layered' if self.is_layered else 'half-space',
                                'elastic' if self.is_elastic else None])

    def _short(self) -> str:
        """The seabed in a few words, with no comma."""
        if not self.is_range_dependent:
            return self.columns[0]._short()
        return (f"{len(self.columns)} columns "
                f"{'layered' if self.is_layered else 'half-space'}")

    # ── slicing ─────────────────────────────────────────────────────────────
    def _nearest_index(self, range: float, who: str) -> int:
        return nearest_index_on_axis(self.ranges, range, who=who,
                                     several=", or index positions with "
                                             "isel()")

    def at(self, *, range: float) -> SeabedColumn:
        """A copy of the column nearest ``range``.

        Columns are never blended; :meth:`halfspace_at` can blend half-spaces.

        Parameters
        ----------
        range : float
            Range, m, a finite scalar.

        Returns
        -------
        SeabedColumn
            A copy of the nearest column.

        Raises
        ------
        ConfigurationError
            A non-finite or non-scalar ``range``, or one so far off the axis that
            no column is nearer than another.
        """
        return _copy.deepcopy(
            self.columns[self._nearest_index(range, "Bottom.at")])

    def column_index_at(self, *, range: float) -> int:
        """The index into ``columns`` of the column nearest ``range``.

        The read-only counterpart of :meth:`at`: ``bottom.columns[i]`` is the live
        column, with no copy made; edit it only to edit the bottom.

        Parameters
        ----------
        range : float
            Range, m, a finite scalar.

        Returns
        -------
        int
            The index, by the nearest rule of :meth:`at`.

        Raises
        ------
        ConfigurationError
            A non-finite or non-scalar ``range``, or one so far off the axis that
            no column is nearer than another.
        """
        return self._nearest_index(range, "Bottom.column_index_at")

    def isel(self, *, range: int) -> SeabedColumn:
        """A copy of the column at position ``range``.

        Parameters
        ----------
        range : int
            Column index, negative from the last.

        Returns
        -------
        SeabedColumn
            A copy of the column.

        Raises
        ------
        ConfigurationError
            ``index.not_whole``: a ``range`` that is no whole number.
        IndexError
            An index past the columns.
        """
        i = require_whole_index(range, 'Bottom.isel', 'range')
        n = len(self.columns)
        if not -n <= i < n:
            raise IndexError(
                f"Bottom.isel: range index {i} out of range for "
                f"{n} column(s)")
        return _copy.deepcopy(self.columns[i])

    def halfspace_at(self, *, range: float,
                     method: Optional[str] = None) -> BoundaryProperties:
        """The half-space at ``range``: the nearest column's, or a blend.

        The nearest column switches midway between ``ranges``, where every engine
        deck switches.

        Parameters
        ----------
        range : float
            Range, m, a finite scalar.
        method : {None, 'nearest', 'linear'}, optional
            The nearest column's half-space, or a linear blend of the two
            bracketing ones, on bare ``'half-space'`` columns only. Default is
            None: ``'nearest'``.

        Returns
        -------
        BoundaryProperties
            A copy; a blend takes the r = 0 column's type and table, and a name
            or ϕ only when every column has the same.

        Raises
        ------
        ConfigurationError
            An unknown ``method``; a non-finite or non-scalar ``range``;
            ``'linear'`` over layers or another boundary type.
        """
        if method not in (None, 'linear', 'nearest'):
            raise ConfigurationError(
                f"Bottom.halfspace_at: method must be 'linear', 'nearest' or "
                f"None; got {method!r}.")
        # Checked here as well as in ``_nearest_index`` because the blend below
        # never reaches that helper: ``np.interp`` would carry a NaN range into
        # every blended property, and the error then names the stored density
        # rather than the label the caller passed.
        label = finite_scalar_label(range, 'range', who="Bottom.halfspace_at",
                                    coords=self.ranges)
        # Blending is well-defined only when every column is a genuine
        # 'half-space' carrying real acoustic numbers: a vacuum/rigid/file
        # column holds construction-time placeholders, and interpolating
        # those (with column 0's type stamped on the result) fabricates a
        # boundary that exists nowhere on the axis.
        blendable = (not self.is_layered and all(
            c.halfspace.acoustic_type == 'half-space' for c in self.columns))
        if self.ranges is None or method in (None, 'nearest'):
            return _copy.deepcopy(
                self.columns[self._nearest_index(
                    range, "Bottom.halfspace_at")].halfspace)
        if not blendable:
            types = sorted({c.halfspace.acoustic_type for c in self.columns})
            raise ConfigurationError(
                f"Bottom.halfspace_at(method='linear') needs every column to "
                f"be a pure 'half-space' to blend; got {types}"
                f"{' with sediment layers' if self.is_layered else ''}. Use "
                f"method='nearest' (the default) to read the nearest column "
                f"intact.")
        return _reduce_boundaries(
            [c.halfspace for c in self.columns],
            lambda values: np.interp(label, self.ranges, values))

    def total_thickness_max(self) -> float:
        """The largest sediment thickness of any column, m.

        Returns
        -------
        float
            The thickness, m; 0 when no column has layers.
        """
        return max(c.total_thickness() for c in self.columns)

    def all_sound_speeds(self) -> List[float]:
        """Every compressional speed in the seabed, m/s, for sizing a grid.

        A ``'vacuum'``, ``'rigid'``, ``'file'`` or ``'precalc'`` half-space holds a
        placeholder speed and is left out.

        Returns
        -------
        list of float
            The speeds, column by column, layers first.
        """
        speeds: List[float] = []
        for c in self.columns:
            speeds.extend(float(la.sound_speed) for la in c.layers)
            if BoundaryType.from_string(
                    c.halfspace.acoustic_type).is_geoacoustic:
                speeds.append(float(c.halfspace.sound_speed))
        return speeds

    # ── SoA half-space views (one value per column) ─────────────────────────
    @property
    def halfspace_sound_speed(self) -> np.ndarray:
        """Each column's half-space compressional speed, m/s.
        """
        return np.array([c.halfspace.sound_speed for c in self.columns])

    @property
    def halfspace_density(self) -> np.ndarray:
        """Each column's half-space density, g/cm³.
        """
        return np.array([c.halfspace.density for c in self.columns])

    @property
    def halfspace_attenuation(self) -> np.ndarray:
        """Each column's half-space compressional attenuation, dB/λ.
        """
        return np.array([c.halfspace.attenuation for c in self.columns])

    @property
    def halfspace_shear_speed(self) -> np.ndarray:
        """Each column's half-space shear speed, m/s; 0 for a fluid.
        """
        return np.array([c.halfspace.shear_speed for c in self.columns])

    @property
    def halfspace_shear_attenuation(self) -> np.ndarray:
        """Each column's half-space shear attenuation, dB/λ.
        """
        return np.array([c.halfspace.shear_attenuation for c in self.columns])

    @property
    def halfspace_roughness(self) -> np.ndarray:
        """Each column's half-space RMS interface roughness, m.
        """
        return np.array([c.halfspace.roughness for c in self.columns])

    # ── reductions ──────────────────────────────────────────────────────────
    def collapse_range(self, method: str = 'median') -> 'Bottom':
        """The bottom reduced to one column, range-independent.

        Parameters
        ----------
        method : {'r0', 'rmax', 'mean', 'median'}, optional
            The first or last column, or the mean or median half-space over the
            columns, each weighing the same; ``'median'`` of layered columns takes
            the middle one. Default is ``'median'``, as an engine collapses.

        Returns
        -------
        Bottom
            A new bottom: a copy of the column taken, or one bare half-space,
            named only when every column has the same name; columns of one table
            keep it. A range-independent bottom comes back with its ``ranges``.

        Raises
        ------
        ConfigurationError
            An unknown ``method``; ``'mean'`` over layered columns; an average over
            several boundary types or different reflection tables.

        Warns
        -----
        FallbackWarning
            ``'median'`` over layered columns, naming the middle column taken (the
            upper one of an even count).
        """
        # Validated before the early return: a range-independent bottom has
        # nothing to reduce, and returning first would leave a typo silent
        # until the environment became range-dependent.
        if method not in RANGE_COLLAPSE_METHODS:
            raise ConfigurationError(
                f"Bottom.collapse_range: unknown method={method!r}; "
                f"valid: {_method_list(RANGE_COLLAPSE_METHODS)}.")
        if not self.is_range_dependent:
            # Nothing to reduce: one column in, one column out. A single-node
            # ``ranges`` is a coordinate at that range (``from_halfspaces``
            # keeps it, and ``env.range_max`` reads it), so it travels with
            # the column instead of being dropped here.
            return Bottom(columns=[_copy.deepcopy(self.columns[0])],
                          ranges=self.ranges)
        if method == 'r0':
            return Bottom(columns=[_copy.deepcopy(self.columns[0])],
                          ranges=None)
        if method == 'rmax':
            return Bottom(columns=[_copy.deepcopy(self.columns[-1])],
                          ranges=None)
        if self.is_layered:
            if method == 'median':
                middle = len(self.columns) // 2
                warnings.warn(
                    f"Bottom.collapse_range('median'): layer stacks cannot "
                    f"be averaged, so the middle column — index {middle} of "
                    f"{len(self.columns)}, at {float(self.ranges[middle]):g} "
                    f"m — stands for the whole transect. Pick an end with "
                    f"'r0' or 'rmax', or flatten the layers first "
                    f"(bottom.collapse(layers=...).collapse_range('median')) "
                    f"for a property-wise median.",
                    FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
                return Bottom(
                    columns=[_copy.deepcopy(self.columns[middle])],
                    ranges=None)
            raise ConfigurationError(
                "Bottom.collapse_range('mean') is undefined for a layered "
                "bottom (layer stacks can't be averaged); use 'r0', 'rmax' "
                "or 'median'.")
        halfspace = _reduce_uniform_nodes(
            [c.halfspace for c in self.columns], method,
            'Bottom.collapse_range', 'columns')
        return Bottom(columns=[SeabedColumn(layers=[], halfspace=halfspace)],
                      ranges=None)

    def collapse(self, *, range: Optional[str] = None,
                 layers: Optional[str] = None) -> 'Bottom':
        """The bottom reduced along range, layers, or both.

        Parameters
        ----------
        range : str, optional
            A :meth:`collapse_range` method. Default is None: the range axis kept.
        layers : str, optional
            A :meth:`~uacpy.SeabedColumn.collapse_layers` method, applied to each
            column. Default is None: the layers kept.

        Returns
        -------
        Bottom
            A new bottom; this one when both are None.

        Raises
        ------
        ConfigurationError
            A refusal of :meth:`collapse_range` or of the layer reduction.

        Warns
        -----
        FallbackWarning
            As :meth:`collapse_range` and the layer reduction warn.
        """
        b = self
        if range is not None:
            b = b.collapse_range(range)
        if layers is not None:
            new_cols = [SeabedColumn(layers=[], halfspace=c.collapse_layers(layers))
                        for c in b.columns]
            # One flattened column per input column, so the range axis is
            # untouched — including a single-node ``ranges``, which is a
            # coordinate ``env.range_max`` reads rather than an empty axis.
            b = Bottom(columns=new_cols, ranges=b.ranges)
        return b

    def to_halfspace(self, range_method: str = 'median') -> BoundaryProperties:
        """The bottom reduced to one half-space, its layers dropped.

        Parameters
        ----------
        range_method : str, optional
            A :meth:`collapse_range` method. Default is ``'median'``.

        Returns
        -------
        BoundaryProperties
            The half-space of the collapsed column.

        Raises
        ------
        ConfigurationError
            A refusal of :meth:`collapse_range`.
        """
        return self.collapse_range(range_method).columns[0].collapse_layers('halfspace')

    def __setattr__(self, name, value):
        # Writes to a half-space field follow through to every column. A plain
        # assignment would create an instance attribute that echoes the new
        # value back while ``halfspace_at()`` — and every writer and model
        # reading it — kept the stored half-spaces.
        if name in _HALFSPACE_DELEGATED and 'columns' in self.__dict__:
            _delegate_write(type(self).__name__,
                            [c.halfspace for c in self.columns], name, value,
                            layered=any(c.layers for c in self.columns))
            return
        super().__setattr__(name, value)

    @classmethod
    def coerce(cls, bottom) -> 'Bottom':
        """An environment's ``bottom=`` argument as a Bottom.

        Parameters
        ----------
        bottom : float, str, BoundaryProperties, SeabedColumn, Bottom or None
            A half-space's sound speed in m/s, a preset name (with its shear), a
            boundary, a column, a bottom (returned as it is), or None for the
            default half-space.

        Returns
        -------
        Bottom
            The bottom.

        Raises
        ------
        ConfigurationError
            ``value.not_a_number``: a bool. Without a code: an unknown preset, any
            other type.
        """
        if bottom is None:
            return cls.from_halfspace(
                BoundaryProperties(acoustic_type='half-space'))
        if isinstance(bottom, cls):
            return bottom
        if isinstance(bottom, SeabedColumn):
            return cls.from_column(bottom)
        if isinstance(bottom, BoundaryProperties):
            return cls.from_halfspace(bottom)
        # A scalar (a 0-d array included) always means "half-space at this
        # cp" — never let inference see it (a bare 1600.0 equals the resolved
        # default and would otherwise be indistinguishable from unset). A bool
        # is refused as one — the shared guard says why.
        sound_speed = scalar_or_none(bottom, lambda v: (
            f"Environment: bottom={v!r} is a bool, not a scalar sound speed "
            f"— as a scalar it would mean a {float(v):g} m/s half-space."))
        if sound_speed is not None:
            return cls.from_halfspace(BoundaryProperties(
                acoustic_type='half-space', sound_speed=sound_speed))
        if isinstance(bottom, str):
            return cls.from_halfspace(BoundaryProperties.from_preset(bottom))
        raise ConfigurationError(
            "Environment: bottom must be a Bottom, SeabedColumn, "
            "BoundaryProperties, a scalar sound speed (m/s), or a material "
            f"preset name; got {type(bottom).__name__}.")

    # ── factories (mirror SoundSpeedProfile.from_*) ─────────────────────────
    @classmethod
    def from_halfspace(cls, halfspace: BoundaryProperties) -> 'Bottom':
        """A range-independent bottom of one bare half-space.

        Parameters
        ----------
        halfspace : BoundaryProperties
            The half-space, at every range.

        Returns
        -------
        Bottom
            The bottom.
        """
        return cls(columns=[SeabedColumn(layers=[], halfspace=halfspace)],
                   ranges=None)

    @classmethod
    def from_grain_size(cls, grain_size_phi: float, *, model: str = DEFAULT_GRAIN_SIZE_MODEL,
                        hamilton_fit: Optional[str] = None,
                        roughness: float = 0.0,
                        water_sound_speed: Optional[float] = None,
                        water_density: Optional[float] = None) -> 'Bottom':
        """A range-independent half-space bottom from a mean grain size, ϕ.

        Every argument goes to :meth:`BoundaryProperties.from_grain_size`.

        Parameters
        ----------
        grain_size_phi : float
            Mean grain size, Wentworth ϕ, finite.
        model : {'hamilton', 'apl-uw'}, optional
            Conversion model. Default is ``'hamilton'``.
        hamilton_fit : {'continental-terrace', 'abyssal-hill', 'abyssal-plain'}, optional
            Hamilton & Bachman's fit that ``'hamilton'`` evaluates; nothing infers
            it from the site. Default is None: ``'continental-terrace'``.
        roughness : float, optional
            RMS interface roughness, m. Default is 0.0.
        water_sound_speed : float, optional
            In-situ water sound speed the speed ratio scales by, m/s. Default is
            None: 1500 m/s.
        water_density : float, optional
            In-situ water density the density ratio scales by, g/cm³. Default is
            None: 1.027 g/cm³.

        Returns
        -------
        Bottom
            The bottom.

        Raises
        ------
        ConfigurationError
            ``choice.unknown`` (``model``, ``hamilton_fit``), ``value.not_finite``
            (``grain_size_phi``), ``value.negative`` (``roughness``, a negative
            water speed); without a code, an abyssal fit with ``'apl-uw'``, a
            water density that gives a seabed above 20 g/cm³.

        Warns
        -----
        FallbackWarning
            A ϕ outside a source's range: the quantity is held at its edge.
        """
        from uacpy.core.sediment import _canonical_grain_size_selection
        model, hamilton_fit = _canonical_grain_size_selection(
            model, hamilton_fit, who='Bottom.from_grain_size')
        return cls.from_halfspace(BoundaryProperties.from_grain_size(
            grain_size_phi, model=model, hamilton_fit=hamilton_fit,
            roughness=roughness,
            water_sound_speed=water_sound_speed, water_density=water_density))

    @classmethod
    def from_column(cls, column: SeabedColumn) -> 'Bottom':
        """A range-independent bottom of one column.

        Parameters
        ----------
        column : SeabedColumn
            The column, at every range.

        Returns
        -------
        Bottom
            The bottom.
        """
        return cls(columns=[column], ranges=None)

    @classmethod
    def from_columns(cls, columns: List[SeabedColumn],
                     ranges) -> 'Bottom':
        """A range-dependent bottom of one column per range.

        Parameters
        ----------
        columns : list of SeabedColumn
            One column per range.
        ranges : array_like
            The range of each column, m.

        Returns
        -------
        Bottom
            The bottom.

        Raises
        ------
        ConfigurationError
            As the constructor refuses its ``columns`` and ``ranges``.
        """
        return cls(columns=list(columns), ranges=ranges)

    @classmethod
    def from_halfspaces(
        cls,
        ranges,
        *,
        sound_speed,
        density,
        attenuation,
        shear_speed=None,
        shear_attenuation=None,
        roughness=None,
        acoustic_type: Optional[str] = None,
    ) -> 'Bottom':
        """A half-space bottom from per-range property values.

        Each property is one value for every range or one per range. The
        compressional three have no default: they are the caller's data.

        Parameters
        ----------
        ranges : array_like
            Range of each half-space, m.
        sound_speed : float or array_like
            Compressional speed, m/s.
        density : float or array_like
            Density, g/cm³.
        attenuation : float or array_like
            Compressional attenuation, dB/λ.
        shear_speed : float or array_like, optional
            Shear speed, m/s. Default is None: 0 m/s.
        shear_attenuation : float or array_like, optional
            Shear attenuation, dB/λ. Default is None: 0.
        roughness : float or array_like, optional
            RMS interface roughness, m. Default is None: 0 m.
        acoustic_type : str, optional
            The half-spaces' type. Default is None: ``'half-space'``.

        Returns
        -------
        Bottom
            One bare column per range; ``ranges`` is kept even for one range.

        Raises
        ------
        ConfigurationError
            ``value.not_a_number``; without a code, a ``sound_speed``, ``density``
            or ``attenuation`` of None, a property whose length is not
            ``ranges``'; a refusal of the constructors.
        """
        # RD bottoms always carry user cp/ρ/α, so 'half-space' is the coherent
        # default — never infer vacuum just because a sample happens to equal
        # the BoundaryProperties defaults.
        if acoustic_type is None:
            acoustic_type = 'half-space'
        ranges = require_real_array(
            ranges, "Bottom.from_halfspaces ranges", hint="m").ravel()
        n = len(ranges)

        def _per_range(name, value, default=None):
            if value is None:
                if default is None:
                    raise ConfigurationError(
                        f"Bottom.from_halfspaces: {name} is required.")
                return np.full(n, float(default))
            arr = require_real_array(
                value, f"Bottom.from_halfspaces {name}").ravel()
            if arr.size == 1:
                return np.full(n, arr[0])
            if arr.size != n:
                raise ConfigurationError(
                    f"Bottom.from_halfspaces: {name} length ({arr.size}) must "
                    f"match ranges length ({n})")
            return arr

        cp = _per_range('sound_speed', sound_speed)
        rho = _per_range('density', density)
        alpha = _per_range('attenuation', attenuation)
        cs = _per_range('shear_speed', shear_speed, 0.0)
        a_s = _per_range('shear_attenuation', shear_attenuation, 0.0)
        rough = _per_range('roughness', roughness, 0.0)
        columns = [
            SeabedColumn(layers=[], halfspace=BoundaryProperties(
                acoustic_type=acoustic_type, sound_speed=float(cp[i]),
                density=float(rho[i]), attenuation=float(alpha[i]),
                shear_speed=float(cs[i]), shear_attenuation=float(a_s[i]),
                roughness=float(rough[i])))
            for i in range(n)
        ]
        # The caller's ranges are kept even for a single break: ranges=[r]
        # is a coordinate at range r (it feeds env.range_max), while
        # ``is_range_dependent`` — a >1-node test — stays False for it.
        return cls(columns=columns, ranges=ranges)

    @classmethod
    def from_presets(cls, layers, *, halfspace, halfspace_overrides=None,
                     elastic: bool = True) -> 'Bottom':
        """A range-independent layered bottom from presets of :data:`uacpy.MATERIALS`.

        Parameters
        ----------
        layers : sequence of tuple
            ``(name, thickness)`` or ``(name, thickness, overrides)`` per layer,
            shallowest first, ``thickness`` in m.
        halfspace : str
            The half-space's preset name.
        halfspace_overrides : dict, optional
            Constructor arguments replacing the half-space preset's values.
            Default is None.
        elastic : bool, optional
            Keep the presets' shear speed and attenuation; False gives a fluid
            seabed. Default is True.

        Returns
        -------
        Bottom
            The bottom of one column, each layer and the half-space named after
            its preset.

        Raises
        ------
        ConfigurationError
            A layer entry of another length, an unknown preset; a value the
            constructors refuse.
        """
        return cls.from_column(SeabedColumn.from_presets(
            layers, halfspace=halfspace,
            halfspace_overrides=halfspace_overrides, elastic=elastic))
