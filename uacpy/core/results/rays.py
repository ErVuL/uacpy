"""Ray/eigenray and arrival result types."""

from __future__ import annotations

import json
import operator
import warnings
import numpy as np
from typing import (Optional, Dict, Any, List, Tuple, TYPE_CHECKING,
                    Union)

from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._validate import require_positive
from uacpy.core.acoustics.ray_geometry import polyline_miss_distance
from uacpy.core._export import (FrozenDict, FrozenList, _from_json,
                                _to_json, read_only)

from uacpy.core._grid import (axis_match_tolerance, finite_scalar_label,
                              nearest_index_on_axis, off_axis_notice)
from uacpy.core.results._base import (PhaseReference, Result, _count,
                                      _window_pair, coordinate_axis)
from uacpy.core.results.quantities import coordinate_unit
from uacpy.core._repr import count


if TYPE_CHECKING:                      # the runtime imports are deferred
    from uacpy.acoustic_signal.delay_profile import ChannelRegime
    from uacpy.comms.channel import ChannelTaps
    from uacpy.core.results.field import Field


def _arrival_kind(n_top: int, n_bot: int) -> str:
    if n_top >= 1 and n_bot >= 1:
        return 'both'
    if n_bot >= 1:
        return 'bottom'
    if n_top >= 1:
        return 'surface'
    return 'direct'


_BOUNCE_KINDS = ('direct', 'surface', 'bottom', 'both')


def _bounce_in_bounds(value: int, spec) -> bool:
    """Match ``value`` against an integer (exact; a numpy integer, such as
    a bounce column's own ``max()``, included) or ``(lo, hi)`` tuple
    (closed range, ``None`` = unbounded). Shared with :class:`Rays`."""
    if spec is None:
        return True
    try:
        return value == operator.index(spec)
    except TypeError:
        pass
    try:
        lo, hi = spec
    except (TypeError, ValueError):
        raise ConfigurationError(
            f"bounce filter: a bounce count is an integer or a (lo, hi) "
            f"pair, either end None; got {spec!r}.") from None
    if lo is not None and value < lo:
        return False
    if hi is not None and value > hi:
        return False
    return True


def _bounce_predicate(kind, top, bot):
    """Build a predicate ``(n_top, n_bot) -> bool`` for bounce filtering.

    Shared by :class:`Arrivals` and :class:`Rays`. ``kind`` is one of
    :data:`_BOUNCE_KINDS` (or ``None``); ``top`` / ``bot`` are
    int / (lo, hi) / None specs matching :func:`_bounce_in_bounds`.
    """
    if kind is not None and kind not in _BOUNCE_KINDS:
        raise ConfigurationError(
            f"bounce filter: kind={kind!r} not in {_BOUNCE_KINDS}."
        )

    def predicate(n_top: int, n_bot: int) -> bool:
        if kind is not None and _arrival_kind(n_top, n_bot) != kind:
            return False
        return (_bounce_in_bounds(n_top, top)
                and _bounce_in_bounds(n_bot, bot))

    return predicate


#: The per-arrival table of :class:`Arrivals`: record key -> (column name,
#: dtype). The eight ``.arr`` columns keep the dtype ``read_arr_file`` gives
#: its cells, so the derived :attr:`Arrivals.by_receiver` cells are the
#: reader's, dtype for dtype; the cell indices are integers.
_ARRIVAL_COLUMNS = {
    'delay': ('delays', 'float64'), 'delay_imag': ('delays_imag', 'float64'),
    'amplitude': ('amplitudes', 'float64'), 'phase': ('phases', 'float64'),
    'n_top_bounces': ('n_top_bounces', 'int32'),
    'n_bot_bounces': ('n_bot_bounces', 'int32'),
    'source_angle_deg': ('source_angles_deg', 'float64'),
    'receiver_angle_deg': ('receiver_angles_deg', 'float64'),
    'src_idx': ('src_idx', 'int64'), 'depth_idx': ('depth_idx', 'int64'),
    'range_idx': ('range_idx', 'int64'),
}

#: The keys of one ``read_arr_file`` cell, in the reader's order.
_CELL_KEYS = ('amplitudes', 'phases', 'delays', 'delays_imag', 'source_angles_deg',
              'receiver_angles_deg', 'n_top_bounces', 'n_bot_bounces')

#: A record key a cell may omit, and the value an arrival takes then.
_CELL_DEFAULTS = {'delays_imag': 0.0, 'source_angles_deg': 0.0, 'receiver_angles_deg': 0.0,
                  'n_top_bounces': 0, 'n_bot_bounces': 0}

#: The bounce counts: a cell or ray that omits them leaves its multipath
#: class unknown, so a bounce question is refused (:func:`_refuse_no_bounces`).
_BOUNCE_KEYS = ('n_top_bounces', 'n_bot_bounces')


def _refuse_no_bounces(who: str, n_missing: int, n_total: int,
                       what: str) -> None:
    """Refuse a bounce question (a class, a bounce filter) on ``what``
    (``'rays'`` / ``'arrivals'``) of which ``n_missing`` of ``n_total``
    carry no bounce counts."""
    raise ConfigurationError(
        f"{who}: {n_missing} of {n_total} {what} carry no bounce counts "
        f"('n_top_bounces' / 'n_bot_bounces'), so their multipath class "
        f"has no answer; 'direct' would be a class no data produced.",
        remediation="A file read through uacpy.io (read_ray_file, "
                    "read_arr_file) supplies them; give both per "
                    f"{what[:-1]} when building one by hand.")


def _columns_from_records(records) -> Dict[str, np.ndarray]:
    """The table of a record list: one column per :data:`_ARRIVAL_COLUMNS`
    key every record carries (``kind`` is derived from the bounce counts,
    so it is not stored)."""
    records = list(records)
    columns = {}
    for key, (name, dtype) in _ARRIVAL_COLUMNS.items():
        if records and all(key in a for a in records):
            columns[name] = np.asarray([a[key] for a in records],
                                       dtype=dtype)
    return columns


def _grid_shape_of(by_receiver):
    """``(n_src, n_depth, n_range)`` of a nested receiver grid, or ``None``."""
    if by_receiver is None:
        return None
    return (len(by_receiver),
            len(by_receiver[0]) if by_receiver else 0,
            len(by_receiver[0][0]) if by_receiver and by_receiver[0] else 0)


def _columns_from_cells(by_receiver):
    """``(table, grid_shape)`` of Bellhop's ``[src][depth][range] -> cell``
    nesting, the cells in source / depth / range order and each cell's
    arrivals in its own order. A cell without arrivals adds no row."""
    shape = _grid_shape_of(by_receiver)
    parts = {name: [] for name in (*_CELL_KEYS, 'src_idx', 'depth_idx',
                                   'range_idx')}
    # A bounce count a cell does not state is unknown, not zero: its column
    # is left out, and a bounce question is refused.
    unstated = set()
    for s_idx, by_src in enumerate(by_receiver if isinstance(by_receiver, list) else []):
        for d_idx, by_depth in enumerate(by_src if isinstance(by_src, list) else []):
            for r_idx, cell in enumerate(by_depth if isinstance(by_depth, list) else []):
                if not isinstance(cell, dict):
                    continue
                delays = np.asarray(cell.get('delays', []))
                n = len(delays)
                # An arrival needs its amplitude and its delay: a zero
                # amplitude would model a receiver no path reaches.
                if n or np.size(cell.get('amplitudes', ())):
                    for column in ('delays', 'amplitudes'):
                        if column not in cell:
                            raise ConfigurationError(
                                f"Arrivals: the arrival cell at by_receiver"
                                f"[{s_idx}][{d_idx}][{r_idx}] holds arrivals "
                                f"but no {column!r}; got the keys "
                                f"{sorted(cell)}.",
                                remediation="Give each cell 'amplitudes' "
                                            "and 'delays' (s), one of each "
                                            "per arrival — 'phases' are "
                                            "zeros when left out.")
                if n == 0:
                    continue
                for name in _CELL_KEYS:
                    if name in cell:
                        parts[name].append(np.asarray(cell[name]))
                    else:
                        if name in _BOUNCE_KEYS:
                            unstated.add(name)
                        fill = (np.zeros_like(delays) if name == 'phases'
                                else np.full(n, _CELL_DEFAULTS[name]))
                        parts[name].append(fill)
                parts['src_idx'].append(np.full(n, s_idx))
                parts['depth_idx'].append(np.full(n, d_idx))
                parts['range_idx'].append(np.full(n, r_idx))
    dtypes = dict(_ARRIVAL_COLUMNS.values())
    columns = {name: (np.concatenate(chunks).astype(dtypes[name], copy=False)
                      if chunks else np.zeros(0, dtype=dtypes[name]))
               for name, chunks in parts.items() if name not in unstated}
    return columns, shape


def _records_from_columns(columns) -> List[Dict[str, Any]]:
    """One record per table row, each key a Python scalar: floats, the
    bounce counts and cell indices as ints, and ``kind`` from the counts."""
    keys = [(key, name, dtype) for key, (name, dtype) in _ARRIVAL_COLUMNS.items()
            if name in columns]
    if not keys:
        return []
    lists = {key: np.asarray(columns[name]).tolist() for key, name, _ in keys}
    n = len(next(iter(lists.values())))
    records = []
    for i in range(n):
        record = {}
        for key, _name, dtype in keys:
            value = lists[key][i]
            record[key] = int(value) if dtype.startswith('int') else float(value)
        if 'n_top_bounces' in record and 'n_bot_bounces' in record:
            record['kind'] = _arrival_kind(record['n_top_bounces'],
                                           record['n_bot_bounces'])
        records.append(record)
    return records


def _cells_from_columns(columns, shape):
    """The ``[src][depth][range] -> cell`` nesting of a table on a grid of
    ``shape``, each cell the record ``read_arr_file`` builds: the eight
    columns in their dtypes and ``n_arrivals`` as an int. Rows whose cell
    lies outside the grid are not placed."""
    n_src, n_depth, n_range = shape
    n = len(columns.get('delays', ()))
    src = np.asarray(columns.get('src_idx', np.zeros(n, int)))
    dep = np.asarray(columns.get('depth_idx', np.zeros(n, int)))
    rng = np.asarray(columns.get('range_idx', np.zeros(n, int)))
    dtypes = dict(_ARRIVAL_COLUMNS.values())
    full = {name: (np.asarray(columns[name]) if name in columns
                   else np.full(n, _CELL_DEFAULTS.get(name, 0.0),
                                dtype=dtypes[name]))
            for name in _CELL_KEYS
            if name in columns or name not in _BOUNCE_KEYS}
    flat = (src * n_depth + dep) * n_range + rng
    inside = (src < n_src) & (dep < n_depth) & (rng < n_range)
    order = np.argsort(np.where(inside, flat, -1), kind='stable')
    bounds = np.searchsorted(np.where(inside, flat, -1)[order],
                             np.arange(n_src * n_depth * n_range + 1))
    cells = []
    for s in range(n_src):
        by_depth = []
        for d in range(n_depth):
            row = []
            for r in range(n_range):
                k = (s * n_depth + d) * n_range + r
                rows = order[bounds[k]:bounds[k + 1]]
                cell = {name: read_only(values[rows])
                        for name, values in full.items()}
                cell['n_arrivals'] = int(len(rows))
                row.append(FrozenDict(cell))
            by_depth.append(FrozenList(row))
        cells.append(FrozenList(by_depth))
    return FrozenList(cells)


def _absorption_from(saved):
    """The water absorption ``saved`` names, a law or a measured table as
    the traced environment held it: itself when it is one, the one its
    ``to_dict`` mapping rebuilds when it is that, ``None`` for ``None``."""
    from uacpy.core.absorption import Absorption, AbsorptionCoefficient
    from uacpy.core._export import CarrierExport, _resolve_class
    if saved is None or isinstance(saved,
                                   (Absorption, AbsorptionCoefficient)):
        return saved
    path = saved.get('__class__')
    table = path is not None and issubclass(
        _resolve_class(path, CarrierExport), AbsorptionCoefficient)
    return (AbsorptionCoefficient if table else Absorption).from_dict(saved)


class Arrivals(Result):
    """Ray arrivals from Bellhop: one table, one row per arrival at each receiver cell.

    The table is the single store: :attr:`arrivals`, :attr:`by_receiver` and the
    column properties are read-only views of it, and ``to_dataframe`` returns
    it. The filters and sorts return new ``Arrivals``, as those of :class:`Rays`.

    Parameters
    ----------
    arrivals : list of dict, optional
        One record per arrival, keyed as :attr:`arrivals` lists them, ``phase``
        in radians. Default is None: the rows come from ``by_receiver``.
    by_receiver : list, optional
        The nested ``[src][depth][range] -> cell`` form ``read_arr_file``
        builds, each cell holding ``'amplitudes'`` and ``'delays'`` (s) per
        arrival, the other columns optional (``'phases'`` zero); with
        ``arrivals`` given, read for its grid shape only. Default is None.
    receiver_depths : array_like
        The receiver depth axis (m) the cell indices refer to.
    receiver_ranges : array_like
        The receiver range axis (m); on an irregular grid the i-th receiver is
        ``(receiver_depths[i], receiver_ranges[i])``.
    absorption : Absorption or AbsorptionCoefficient, optional
        The water-column absorption the ``delays_imag`` column was traced
        with; an attribute, refused inside ``metadata``. Default is None:
        lossless water.
    **kwargs
        The identity keywords of :class:`~uacpy.Result`; ``frequencies``
        gives ``f0``, the frequency the arrivals were traced at.

    Attributes
    ----------
    receiver_depths : ndarray
        The receiver depth axis (m), 1-D.
    receiver_ranges : ndarray
        The receiver range axis (m), 1-D.

    Raises
    ------
    ConfigurationError
        ``metadata.restates_field`` (``absorption`` inside ``metadata``);
        without a code, a cell holding arrivals but no ``'amplitudes'`` or no
        ``'delays'``, and the refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.Rays : The ray paths of the same kind of run.
    uacpy.Bellhop : The engine whose ``ARRIVALS`` run returns them.
    uacpy.io.read_arr_file : Reads a Bellhop ``.arr`` file into the cells.
    uacpy.acoustic_signal.arrival_transfer_function : ``H(f)`` of a plain list.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> cell = {'delays': [0.100, 0.116], 'amplitudes': [1e-3, 5e-4],
    ...         'phases': [0.0, np.pi], 'n_top_bounces': [0, 1],
    ...         'n_bot_bounces': [0, 0]}
    >>> arr = uacpy.Arrivals(by_receiver=[[[cell]]], receiver_depths=[50.0],
    ...                      receiver_ranges=[150.0], frequencies=1000.0)
    >>> arr.n_arrivals, list(arr.kinds)
    (2, ['direct', 'surface'])
    >>> round(arr.rms_delay_spread() * 1e3, 1)
    6.4
    >>> arr.transfer_function(np.arange(0.0, 101.0, 10.0)).shape
    (1, 1, 11)
    """

    #: The plotter that draws this result (``.plot()``).
    _plotter = '_plot_arrivals'

    def __init__(
        self,
        *,
        arrivals: Optional[List[Dict[str, Any]]] = None,
        by_receiver: Any = None,
        receiver_depths: np.ndarray,
        receiver_ranges: np.ndarray,
        absorption=None,
        **kwargs,
    ):
        # The law is the arrivals' own attribute; a metadata entry naming
        # it would be a second decider.
        if 'absorption' in (kwargs.get('metadata') or {}):
            raise ConfigurationError(
                "Arrivals: metadata carries 'absorption', which is an "
                "attribute of the arrivals, not metadata.",
                remediation="Pass it as a keyword: Arrivals(..., "
                            "absorption=...).",
                code='metadata.restates_field', parameter='metadata')
        super().__init__(**kwargs)
        self._absorption = absorption
        self.receiver_depths = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
        self.receiver_ranges = np.atleast_1d(np.asarray(receiver_ranges, dtype=float))
        # One table, one row per arrival, is the single store; the record
        # list and the nested ``[src][depth][range] -> cell`` form Bellhop's
        # IO produces are both derived from it.
        if arrivals is not None:
            self._columns = _columns_from_records(arrivals)
            self._grid_shape = _grid_shape_of(by_receiver)
        else:
            self._columns, self._grid_shape = _columns_from_cells(by_receiver)

    @classmethod
    def _from_columns(cls, columns: Dict[str, np.ndarray], grid_shape,
                      **kwargs) -> 'Arrivals':
        """An :class:`Arrivals` holding ``columns`` (as :attr:`_COLUMNS`
        names them) on a receiver grid of ``grid_shape`` (``None`` for a
        list built without one), the other keywords as the constructor's."""
        out = cls(arrivals=[], **kwargs)
        out._columns = {name: np.asarray(values)
                        for name, values in columns.items()}
        out._grid_shape = (None if grid_shape is None
                           else tuple(int(n) for n in grid_shape))
        return out

    def _with_columns(self, columns: Dict[str, np.ndarray],
                      grid_shape=None, **changes) -> 'Arrivals':
        """These arrivals with their table replaced by ``columns`` (and the
        grid by ``grid_shape`` when given), keeping the receiver axes and the
        identity unless ``changes`` names them."""
        kwargs = dict(receiver_depths=self.receiver_depths,
                      receiver_ranges=self.receiver_ranges,
                      absorption=self._absorption,
                      **self.id_kwargs())
        kwargs.update(changes)
        return Arrivals._from_columns(
            columns, self._grid_shape if grid_shape is None else grid_shape,
            **kwargs)

    # The producer's in-place edits of a freshly read table: Bellhop trims
    # its padded range columns, scales a line source to the package level and
    # empties the cells below the seabed before the result is handed out.

    def _record_absorption(self, absorption) -> None:
        """Record ``absorption``, the law the table's ``Im tau`` was
        traced with, as :attr:`absorption`."""
        self._absorption = absorption

    def _trim_ranges(self, lo: int, hi: int) -> None:
        """Keep range cells ``lo`` to ``hi - 1``, renumbered from 0, and
        the receiver ranges with them."""
        index = self._cell_index('range_idx')
        keep = (index >= lo) & (index < hi)
        self._columns = {name: values[keep]
                         for name, values in self._columns.items()}
        if 'range_idx' in self._columns:
            self._columns['range_idx'] = self._columns['range_idx'] - lo
        if self._grid_shape is not None:
            self._grid_shape = (*self._grid_shape[:2], hi - lo)
        self.receiver_ranges = np.asarray(self.receiver_ranges)[lo:hi]

    def _scale_paths(self, amplitude: float, phase: float) -> None:
        """Multiply every amplitude by ``amplitude`` and add ``phase`` (rad)
        to every phase."""
        self._columns['amplitudes'] = (
            np.asarray(self._columns['amplitudes'], dtype=float) * amplitude)
        self._columns['phases'] = (
            np.asarray(self._columns['phases'], dtype=float) + phase)

    def _empty_cells(self, empty, *, by) -> None:
        """Drop the arrivals of every cell whose ``by`` index
        (``'depth_idx'`` or ``'range_idx'``) ``empty`` flags, or, with
        ``by=('depth_idx', 'range_idx')``, every cell a 2-D
        ``empty[depth_idx, range_idx]`` flags."""
        names = by if isinstance(by, tuple) else (by,)
        drop = np.asarray(empty, dtype=bool)[
            tuple(self._cell_index(name) for name in names)]
        self._columns = {name: values[~drop]
                         for name, values in self._columns.items()}

    @property
    def arrivals(self) -> List[Dict[str, Any]]:
        """The arrivals as a read-only list of record dicts, one per arrival, built on each call.

        Each key the table holds: ``delay`` and ``delay_imag`` (s), ``amplitude``
        (Pa), ``phase`` (rad), ``n_top_bounces``, ``n_bot_bounces``,
        ``source_angle_deg`` and ``receiver_angle_deg`` (deg), ``kind``, and the
        cell ``src_idx``, ``depth_idx``, ``range_idx``.
        """
        return FrozenList(FrozenDict(record) for record in
                          _records_from_columns(self._columns))

    @property
    def by_receiver(self) -> Any:
        """The nested ``[src][depth][range] -> cell`` view, or None for arrivals built without a receiver grid.

        Each cell a read-only dict as ``read_arr_file`` builds it: ``amplitudes``,
        ``phases``, ``delays``, ``delays_imag``, ``source_angles_deg``,
        ``receiver_angles_deg``, the bounce counts and ``n_arrivals``; regrouped
        from the table on each call.
        """
        if self._grid_shape is None:
            return None
        return _cells_from_columns(self._columns, self._grid_shape)

    def __len__(self) -> int:
        return self.n_arrivals

    def __iter__(self):
        return iter(self.arrivals)

    @property
    def n_arrivals(self) -> int:
        """How many arrivals the table holds.
        """
        return int(len(self._columns.get('delays', ())))

    def _repr_bits(self) -> list:
        return [count(self.n_arrivals, 'arrival'),
                coordinate_axis('receiver_depth', self.receiver_depths),
                coordinate_axis('receiver_range', self.receiver_ranges)]

    # Per-field bulk views ---------------------------------------------------

    def _column(self, name: str, default=None) -> np.ndarray:
        """Column ``name`` as a read-only view; ``default`` (a fill value)
        for a table that holds no such column."""
        values = self._columns.get(name)
        if values is None:
            values = np.full(self.n_arrivals, default, dtype=float)
        return read_only(values)

    @property
    def delays(self) -> np.ndarray:
        """Travel time (s) of every arrival.
        """
        return read_only(np.asarray(self._column('delays'), dtype=float))

    @property
    def delays_imag(self) -> np.ndarray:
        """Imaginary travel time (s) of every arrival, Bellhop's volume absorption; 0 where not given.
        """
        return self._column('delays_imag', 0.0)

    @property
    def amplitudes(self) -> np.ndarray:
        """Geometric amplitude (Pa) of every arrival, with no volume absorption in it.

        What each path delivers is :attr:`received_amplitudes`.
        """
        return read_only(np.asarray(self._column('amplitudes'), dtype=float))

    @property
    def n_top_bounces(self) -> np.ndarray:
        """Surface reflections of every arrival.

        Refused when the arrivals carry no bounce counts.
        """
        return self._bounce_column('n_top_bounces')

    @property
    def n_bot_bounces(self) -> np.ndarray:
        """Bottom reflections of every arrival.

        Refused when the arrivals carry no bounce counts.
        """
        return self._bounce_column('n_bot_bounces')

    def _bounce_column(self, name: str,
                       who: Optional[str] = None) -> np.ndarray:
        """Column ``name`` of the bounce counts, refused (naming ``who``,
        else the column's accessor) when the arrivals carry none."""
        if any(key not in self._columns for key in _BOUNCE_KEYS) and len(
                self):
            _refuse_no_bounces(who or f"Arrivals.{name}", len(self),
                               len(self), 'arrivals')
        return self._column(name, 0)

    @property
    def kinds(self) -> np.ndarray:
        """The multipath class of every arrival: ``'direct'``, ``'surface'``, ``'bottom'`` or ``'both'``.

        From its bounce counts; refused when the arrivals carry none.
        """
        top = self._bounce_column('n_top_bounces', 'Arrivals.kinds')
        bot = self._bounce_column('n_bot_bounces', 'Arrivals.kinds')
        return read_only(np.array(
            [_arrival_kind(int(t), int(b)) for t, b in zip(top, bot)],
            dtype=object))

    @property
    def receiver_depth(self) -> np.ndarray:
        """The receiver depth (m) each arrival reaches, from its cell.

        On an irregular grid, the depth paired with the arrival's range.
        """
        index = self._cell_index('range_idx' if self._paired_grid
                                 else 'depth_idx')
        return read_only(self.receiver_depths[index])

    @property
    def receiver_range(self) -> np.ndarray:
        """The receiver range (m) each arrival reaches, from its cell.
        """
        return read_only(self.receiver_ranges[self._cell_index('range_idx')])

    def _cell_index(self, name: str) -> np.ndarray:
        index = self._columns.get(name)
        if index is None:
            return np.zeros(self._n_rows, dtype=int)
        return np.asarray(index, dtype=int)

    @property
    def _n_rows(self) -> int:
        """Rows of the table, counted on its first column as
        :attr:`arrivals` counts them: :attr:`n_arrivals` on a well-formed
        table, and the rows of a hand-built one that lacks the ``delays``
        column, which the consumers then refuse as invalid input rather
        than as an empty cell."""
        return int(len(next(iter(self._columns.values()), ())))

    @property
    def received_amplitudes(self) -> np.ndarray:
        """Complex amplitude (Pa) each arrival delivers, absorption included: ``A·exp(ω·Im τ)·exp(i·phase)``.

        What to compare or sum, not :attr:`amplitudes`; at ``f0``. On plain
        columns, :func:`~uacpy.acoustic_signal.received_amplitudes`. Refused
        (``ConfigurationError``) when a result with no ``f0`` carries a non-zero
        ``delays_imag``.
        """
        if self._absorption_has_no_frequency():
            raise ConfigurationError(
                "Arrivals.received_amplitudes: the arrivals carry volume "
                "absorption (a non-zero delays_imag), which Im tau states at "
                "the frequency they were traced at, and this result has no "
                "frequency (f0).",
                remediation="Build the Arrivals with frequencies=[the trace "
                            "frequency in Hz], as Bellhop records it.")
        return self._received_amplitudes_at(self.f0 or 0.0)

    def _absorption_has_no_frequency(self) -> bool:
        """Whether the arrivals carry absorption (a non-zero
        ``delays_imag``) that no :attr:`f0` places: their received
        amplitudes are then undefined."""
        return (self.f0 is None
                and bool(np.any(self._column('delays_imag', 0.0) != 0.0)))

    @property
    def absorption(self):
        """The water-column absorption the ``delays_imag`` column was traced with, or None.

        The traced environment's law or measured
        :class:`~uacpy.AbsorptionCoefficient`, as Bellhop records it; with ``f0`` it
        scales the loss to another frequency. None for lossless water or a list
        built without ``absorption=``.
        """
        return self._absorption

    def _received_amplitudes_at(self, frequency: float) -> np.ndarray:
        """``A * exp(e) * exp(1j * phase)`` of every arrival at
        ``frequency`` (Hz), ``e`` the absorption exponent scaled from
        :attr:`f0` by :attr:`absorption` — :attr:`received_amplitudes` at a
        frequency other than the result's own, which the channel-tap builder
        needs at its carrier."""
        amplitude = self.amplitudes
        # Both derived columns are read tolerantly, unlike the strict
        # ``phases`` accessor. A magnitude does not depend on phase, so an
        # arrival set assembled without one — Bellhop always writes it, but
        # callers building Arrivals by hand need not — must still be able to
        # ask what reaches the receiver, and :meth:`_arrival_power` goes
        # through here. The stored phase is radians. A column the table does
        # not hold is zeros, one per amplitude.
        absent = np.zeros(np.size(amplitude))
        delays_imag = (absent if self._columns.get('delays_imag') is None
                       else self._column('delays_imag'))
        phase = (absent if self._columns.get('phases') is None
                 else self._column('phases'))
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.channel import received_amplitudes
        return received_amplitudes(frequency, amplitude,
                                   delays_imag=delays_imag, phases=phase,
                                   trace_frequency=self.f0,
                                   absorption=self.absorption)

    @property
    def phases(self) -> np.ndarray:
        """Phase (rad) of every arrival, ready for ``exp(1j * phase)``.

        The ``.arr`` file's degrees are converted once on reading. Refused
        (``AttributeError``) when the arrivals carry no phase.
        """
        return self._required_column('phase', 'phases')

    def _required_column(self, key: str, name: str) -> np.ndarray:
        """Column ``name`` (record key ``key``) as a read-only view, with an
        error that names the cause when the table holds no such column."""
        if name not in self._columns:
            raise AttributeError(
                f"Arrivals.{name}: these arrivals carry no '{key}'. Bellhop "
                f"always writes it, so this is an Arrivals built by hand or "
                f"read from a source that dropped the column; supply "
                f"'{key}s' in each receiver cell to use this accessor.")
        return read_only(np.asarray(self._columns[name], dtype=float))

    @property
    def source_angles_deg(self) -> np.ndarray:
        """Declination (deg) at which each arrival left the source, positive down.

        Degrees, not radians: take ``np.deg2rad`` before a trigonometric function.
        Refused (``AttributeError``) when the arrivals carry none.
        """
        return self._required_column('source_angle_deg', 'source_angles_deg')

    @property
    def receiver_angles_deg(self) -> np.ndarray:
        """Declination (deg) at which each arrival reached the receiver.

        A platform closing at ``v`` shifts each path by ``f·v·cos θ / c``, so the
        spread of this column is the Doppler spread. Refused (``AttributeError``)
        when the arrivals carry none.
        """
        return self._required_column('receiver_angle_deg', 'receiver_angles_deg')

    # Filter / chain / sort --------------------------------------------------

    #: Per-arrival record key -> the column name :meth:`to_dict` writes it
    #: under: the bulk-accessor / ``.arr`` reader-cell name.
    _COLUMNS = {
        **{key: name for key, (name, _dtype) in _ARRIVAL_COLUMNS.items()},
        'kind': 'kinds',
    }

    def _table(self):
        """One row per arrival, each column named for one arrival as the
        record keys are: the stored columns (``delay`` s, ``delay_imag`` s,
        ``amplitude``, ``phase`` rad, the bounce counts, ``source_angle_deg`` /
        ``receiver_angle_deg`` deg, the cell indices), ``kind``, the complex
        ``received_amplitude`` (:attr:`received_amplitudes`, the volume
        absorption applied; left out where no :attr:`f0` places that
        absorption), and the receiver each arrival reaches,
        ``receiver_depth`` and ``receiver_range`` (m). The bulk accessors
        and :meth:`to_dict` keep the plural column names."""
        record_key = {name: key for key, name in self._COLUMNS.items()}
        table = {record_key[name]: np.asarray(values).copy()
                 for name, values in self._columns.items()}
        if 'n_top_bounces' in table and 'n_bot_bounces' in table:
            table['kind'] = np.asarray(self.kinds).copy()
        # Left out where it is undefined (absorption with no f0 to place it).
        if ('amplitude' in table and 'phase' in table
                and not self._absorption_has_no_frequency()):
            table['received_amplitude'] = np.asarray(
                self.received_amplitudes).copy()
        table['receiver_depth'] = np.asarray(self.receiver_depth).copy()
        table['receiver_range'] = np.asarray(self.receiver_range).copy()
        return table

    def _table_units(self):
        """The stored columns' units under the table's one-arrival names,
        the received amplitude's (Pa, the amplitude with the absorption
        applied) and the receiver's position in metres."""
        units = {key: self._COLUMN_UNITS.get(name, '')
                 for key, name in self._COLUMNS.items()}
        units.update(received_amplitude='Pa', receiver_depth='m',
                     receiver_range='m')
        return units

    #: The unit of each stored column; an amplitude is the pressure (Pa) a
    #: path delivers from the unit source, 1 Pa at 1 m, as the Field it
    #: synthesises is.
    _COLUMN_UNITS = {'amplitudes': 'Pa', 'delays': 's', 'delays_imag': 's',
                     'phases': 'rad', 'source_angles_deg': 'deg',
                     'receiver_angles_deg': 'deg'}

    def _payload(self):
        return {name: (values, ('arrival',),
                       self._COLUMN_UNITS.get(name, ''))
                for name, values in self._columns.items()}

    def _coords(self):
        return {'depth': (self.receiver_depths, coordinate_unit('depth')),
                'range': (self.receiver_ranges, coordinate_unit('range'))}

    def _export_attrs(self):
        attrs = super()._export_attrs()
        if self._grid_shape is not None:
            attrs['grid_shape'] = np.asarray(self._grid_shape, dtype=int)
        if self._absorption is not None:
            # The law or table as the JSON of its own to_dict.
            attrs['absorption'] = json.dumps(
                _to_json(self._absorption.to_dict()))
        return attrs

    @classmethod
    def _from_export(cls, arrays, attrs):
        columns = {name: np.asarray(arrays[name], dtype=dtype)
                   for name, dtype in _ARRIVAL_COLUMNS.values()
                   if name in arrays}
        grid_shape = attrs.get('grid_shape')
        law = attrs.get('absorption')
        return cls._from_columns(
            columns, None if grid_shape is None else tuple(grid_shape),
            receiver_depths=arrays['depth'], receiver_ranges=arrays['range'],
            absorption=_absorption_from(
                None if law is None else _from_json(json.loads(law))),
            **cls._identity_from_attrs(attrs,
                                       ('grid_shape', 'absorption')))

    def to_dict(self) -> Dict[str, Any]:
        """Write the arrivals to plain arrays, one 1-D column per record key.

        The columns as :attr:`by_receiver` names them (``delays``, ``phases``, ...,
        ``kinds``, ``src_idx``, ``depth_idx``, ``range_idx``), then
        ``receiver_depths``, ``receiver_ranges``, ``by_receiver_shape``,
        ``absorption`` (its ``to_dict``, or None) and the identity, enums as strings.

        Returns
        -------
        dict
            ``np.savez(f, **d)`` stores it and :meth:`from_dict` reads it back; for
            a file from elsewhere use ``to_netcdf``.
        """
        d: Dict[str, Any] = {name: np.asarray(values).copy()
                             for name, values in self._columns.items()}
        if 'n_top_bounces' in d and 'n_bot_bounces' in d and len(self):
            d['kinds'] = np.asarray(self.kinds).astype(str)
        d.update({
            'receiver_depths': self.receiver_depths.copy(),
            'receiver_ranges': self.receiver_ranges.copy(),
            'by_receiver_shape': self._grid_shape,
            'absorption': (None if self._absorption is None
                           else self._absorption.to_dict()),
            **self._identity_dict(),
        })
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Arrivals':
        """Rebuild arrivals from :meth:`to_dict` output.

        The :attr:`by_receiver` view is regrouped from the cell indices when the
        saved set had one.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of
            ``np.savez(f, **d)``, which unpickles: load only files you wrote.

        Returns
        -------
        Arrivals
            The arrivals as they were written.

        Raises
        ------
        ConfigurationError
            An entry missing, or arrival columns without ``delays`` and
            ``amplitudes``.
        """
        d = cls._unwrap_saved(
            d, required=('receiver_depths', 'receiver_ranges',
                         'by_receiver_shape', 'absorption'))
        columns = {name: np.atleast_1d(np.asarray(d[name], dtype=dtype))
                   for name, dtype in _ARRIVAL_COLUMNS.values() if name in d}
        # An empty set writes no columns at all; a set with arrivals writes
        # at least their delays and amplitudes (a hand-built set may hold no
        # other column).
        absent = sorted({'delays', 'amplitudes'} - set(columns))
        if columns and absent:
            raise ConfigurationError(
                f"Arrivals.from_dict: the mapping holds arrival columns but "
                f"no {absent}; it reads what Arrivals.to_dict writes.",
                remediation="Pass the dict Arrivals.to_dict returned (or "
                            "np.load of the .npz it was saved to).")
        identity = cls._identity_from_dict(d)
        return cls._from_columns(
            columns, d.get('by_receiver_shape'),
            receiver_depths=d['receiver_depths'],
            receiver_ranges=d['receiver_ranges'],
            absorption=_absorption_from(d.get('absorption')),
            **identity)

    def filter(self, predicate) -> 'Arrivals':
        """Keep the arrivals for which ``predicate(record)`` is true.

        Parameters
        ----------
        predicate : callable
            ``predicate(record) -> bool``, ``record`` one dict of :attr:`arrivals`.

        Returns
        -------
        Arrivals
            The rows kept, in order, on the same receiver grid.
        """
        return self._rows(np.asarray(
            [i for i, a in enumerate(self.arrivals) if predicate(a)],
            dtype=int))

    def filter_by_bounces(
        self,
        kind: Optional[str] = None,
        top: Optional[Union[int, Tuple[Optional[int], Optional[int]]]] = None,
        bot: Optional[Union[int, Tuple[Optional[int], Optional[int]]]] = None,
    ) -> 'Arrivals':
        """Keep the arrivals of one multipath class or bounce count.

        The rule of :meth:`Rays.filter_by_bounces`.

        Parameters
        ----------
        kind : {'direct', 'surface', 'bottom', 'both'}, optional
            The bounce class to keep. Default is None: every class.
        top : int or (int, int), optional
            Surface bounce count: exact, or a closed ``(lo, hi)`` range, ``None``
            an open end. Default is None: any count.
        bot : int or (int, int), optional
            Bottom bounce count, as ``top``. Default is None: any count.

        Returns
        -------
        Arrivals
            The arrivals kept, in order.

        Raises
        ------
        ConfigurationError
            An unknown ``kind``, a count neither an integer nor a pair, and
            arrivals that carry no bounce counts.
        """
        pred = _bounce_predicate(kind, top, bot)
        who = 'Arrivals.filter_by_bounces'
        return self._rows(np.flatnonzero(np.asarray(
            [pred(int(t), int(b)) for t, b in zip(
                self._bounce_column('n_top_bounces', who),
                self._bounce_column('n_bot_bounces', who))],
            dtype=bool)))

    def window(self, *, delay) -> 'Arrivals':
        """Keep the arrivals whose delay falls in an inclusive window.

        An empty window keeps no arrival: an answer about the channel, not a
        refusal.

        Parameters
        ----------
        delay : (float, float)
            ``(lo, hi)`` in s, inclusive; ``None`` leaves that end open, as on
            :meth:`~uacpy.Field.window`.

        Returns
        -------
        Arrivals
            The arrivals kept, in order.

        Raises
        ------
        ConfigurationError
            ``delay`` not a pair, or inverted.
        """
        low, high = _window_pair('Arrivals.window', 'delay', delay)
        delays = self.delays
        keep = np.ones(delays.size, dtype=bool)
        if low is not None:
            keep &= delays >= low
        if high is not None:
            keep &= delays <= high
        return self._rows(np.flatnonzero(keep))

    def sorted_by_amplitude(self, descending: bool = True) -> 'Arrivals':
        """Sort the arrivals by received amplitude, absorption included.

        Ranked on :attr:`received_amplitudes`, not on the geometric
        :attr:`amplitudes`; where no absorption is carried, the column's order.

        Parameters
        ----------
        descending : bool, optional
            Loudest first. Default is True.

        Returns
        -------
        Arrivals
            The arrivals, reordered.

        Raises
        ------
        ConfigurationError
            The refusal of :attr:`received_amplitudes`.
        """
        # argsort on power: monotone in received amplitude, so it orders the
        # same way without the square root, and it is the same quantity
        # ``rms_delay_spread`` and ``energy_support`` weigh by.
        order = np.argsort(self._arrival_power(), kind='stable')
        if descending:
            order = order[::-1]
        return self._rows(order)

    def top_n_by_amplitude(self, n: int) -> 'Arrivals':
        """Keep the ``n`` arrivals that reach the receiver loudest, absorption included.

        Parameters
        ----------
        n : int
            How many arrivals to keep, at least 1.

        Returns
        -------
        Arrivals
            Loudest first.

        Raises
        ------
        ConfigurationError
            ``n`` not an integer or below 1, and the refusal of
            :attr:`received_amplitudes`.
        """
        n = _count(n, 'Arrivals.top_n_by_amplitude')
        order = np.argsort(self._arrival_power(), kind='stable')[::-1]
        return self._rows(order[:n])

    def _rows(self, index) -> 'Arrivals':
        """These arrivals reduced to the table rows ``index``, in that
        order, on the parent's receiver grid: one fancy index per column,
        not a record per row, so every column survives (with no row when
        ``index`` is empty) and the derived :attr:`by_receiver` holds
        exactly the rows kept."""
        return self._with_columns({name: np.asarray(values)[index]
                                   for name, values in self._columns.items()})

    def _arrival_power(self) -> np.ndarray:
        """Power each arrival delivers to the receiver, absorption included.

        Volume absorption does not live in the amplitude column: Bellhop
        carries it in the IMAGINARY travel time, so the received amplitude is
        ``A * exp(w * Im tau)`` — the convention ``read_arr_file`` documents
        for ``delays_imag`` and ``arrival_grid_transfer_function`` applies. Scoring
        on ``A`` alone treats a late, heavily absorbed path as though the
        water were lossless, and the late paths are the ones every caller of
        this is weighing.
        """
        with np.errstate(over='ignore'):
            return np.abs(self.received_amplitudes) ** 2

    def _cell_profile(self, receiver, who: str):
        """``(delays, powers)`` of one receiver cell's power delay profile
        (:meth:`_one_cell`), absorption included."""
        cell = self._one_cell(receiver, who)
        return cell.delays, cell._arrival_power()

    def rms_delay_spread(self, *, receiver=None) -> float:
        """Energy-weighted rms spread (s) of one receiver's arrival delays.

        The second central moment of the power delay profile, each arrival weighted
        by its received power; on plain arrays,
        :func:`~uacpy.acoustic_signal.rms_delay_spread`.

        Parameters
        ----------
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Default is None: the arrivals must sit in one cell.

        Returns
        -------
        float
            Seconds; 0.0 for one arrival or none carrying energy, NaN when a delay
            or an amplitude is not finite.

        Raises
        ------
        ConfigurationError
            The cell refusals: arrivals spanning several cells without ``receiver=``, several
            source depths, a ``receiver`` that is not a pair or that :meth:`at`
            refuses, a cell with no arrivals; and the refusal of
            :attr:`received_amplitudes`.
        """
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.delay_profile import _rms_delay_spread
        who = "Arrivals.rms_delay_spread"
        delays, powers = self._cell_profile(receiver, who)
        return _rms_delay_spread(delays, powers, who=who)

    def energy_support(self, fraction: float = 0.999, *,
                       receiver=None) -> float:
        """Delay span (s) from the first arrival to the one by which ``fraction`` of the energy has arrived.

        How long a synthesis record must be; ``fraction=1`` is the peak-to-peak
        span. On plain arrays, :func:`~uacpy.acoustic_signal.energy_support`.

        Parameters
        ----------
        fraction : float, optional
            Share of the received energy the span holds, in (0, 1]; the default
            leaves a thousandth, 30 dB down, outside. Default is 0.999.
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Default is None: the arrivals must sit in one cell.

        Returns
        -------
        float
            Seconds; 0.0 for one arrival or none carrying energy, NaN when a delay
            or an amplitude is not finite.

        Raises
        ------
        ConfigurationError
            A ``fraction`` outside (0, 1], and the cell refusals of
            :meth:`rms_delay_spread`.
        """
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.delay_profile import _energy_support
        who = "Arrivals.energy_support"
        delays, powers = self._cell_profile(receiver, who)
        return _energy_support(delays, powers, fraction, who=who)

    def synthesis_band(
        self,
        *,
        bandwidth: float,
        fc: Optional[float] = None,
        output_duration: Optional[float] = None,
        energy_fraction: Optional[float] = None,
        margin: Optional[float] = None,
        t_start: Optional[str] = None,
        reduction_speed: Optional[float] = None,
    ) -> np.ndarray:
        """Frequency grid whose ``1/df`` record holds these arrivals unaliased.

        The spacing, not the bandwidth, decides how much multipath a synthesised
        trace holds. Only the arrivals are budgeted: add the pulse through
        ``output_duration``.

        Parameters
        ----------
        bandwidth : float
            Width (Hz) of the band, centred on ``fc``.
        fc : float, optional
            Band centre (Hz). Default is None: the result's ``f0``.
        output_duration : float, optional
            Record length (s), stated rather than derived; ``margin`` then does not
            apply. Default is None: derived from the arrivals.
        energy_fraction : float, optional
            Share of the arrival energy the derived record holds; the rest wraps, at
            a level this reports. Default is None: 0.999.
        margin : float, optional
            Headroom, at least 1, on the derived span; also the frequency samples
            per interference fringe. Default is None: 1.2.
        t_start : {None, 'reduced'}, optional
            ``None``: one record every cell shares, as
            :meth:`~uacpy.Field.synthesize_time_series` places it; ``'reduced'``:
            each range its own record on ``t - |r|/c``, as
            :meth:`~uacpy.Field.impulse_response` places it. Default is None.
        reduction_speed : float, optional
            The ``c`` (m/s) of ``t_start='reduced'``, required there: the field's
            :attr:`~uacpy.Field.reduction_speed`. Default is None.

        Returns
        -------
        ndarray
            Ascending frequencies (Hz) to hand to a broadband run.

        Raises
        ------
        ConfigurationError
            ``value.not_positive`` and ``value.not_finite`` (``bandwidth``, ``fc``,
            ``output_duration``, ``reduction_speed``), ``value.not_a_number``
            (``reduction_speed``); without a code, no ``fc`` and no ``f0``, a band
            reaching 0 Hz, ``output_duration`` with ``energy_fraction``, an
            ``energy_fraction`` outside (0, 1], a ``margin`` below 1, an unknown
            ``t_start``, ``'reduced'`` without ``reduction_speed`` or with arrivals
            indexing ranges the result does not hold, a non-finite energy span, and
            the refusal of :attr:`received_amplitudes`.

        Warns
        -----
        NumericsWarning
            The record does not reach the last arrival: how many fold back, and at
            what level.
        FallbackWarning
            ``margin`` given with ``output_duration``, or ``reduction_speed`` given
            without ``t_start='reduced'``.
        """
        who = "Arrivals.synthesis_band"
        if fc is None:
            fc = self.f0
            if fc is None:
                raise ConfigurationError(
                    f"{who}: this result carries no "
                    "frequency, so the band has no centre. Pass fc= (Hz).")
        ranges = None
        if t_start == 'reduced':
            # Each arrival's receiver range, from the result's axis.
            axis = np.atleast_1d(np.asarray(self.receiver_ranges,
                                            dtype=float))
            index = self._cell_index('range_idx')
            if index.size and (axis.size == 0
                               or int(index.max()) >= axis.size):
                raise ConfigurationError(
                    f"{who}: t_start='reduced' reduces each arrival by its "
                    f"receiver range, and these arrivals index ranges this "
                    f"result does not hold ({axis.size} receiver "
                    f"range(s)).",
                    remediation="Build the Arrivals with receiver_ranges= "
                                "covering every arrival's range_idx.")
            ranges = axis[index] if index.size else np.zeros(0)
        # POOLED over every cell: one band serves the whole grid. With
        # t_start=None the synthesis shares one record across the grid, so
        # it has to hold every cell's arrivals at once; 'reduced' pools the
        # reduced delays, each range's record holding its own. Deferred:
        # acoustic_signal is imported on first use.
        from uacpy.acoustic_signal.delay_profile import _synthesis_band
        return _synthesis_band(
            self.delays, self._arrival_power(), bandwidth=bandwidth,
            fc=fc, output_duration=output_duration,
            energy_fraction=energy_fraction, margin=margin,
            t_start=t_start, reduction_speed=reduction_speed, ranges=ranges,
            who=who)

    # Communications view -------------------------------------------------

    def at(self, *, depth=None, range=None) -> 'Arrivals':
        """The arrivals at the receivers nearest to the labels given, as :meth:`~uacpy.Field.at` selects.

        On an irregular grid a depth and a range name one receiver, matched as
        given, and one label alone keeps every receiver at its nearest value.

        Parameters
        ----------
        depth : float, optional
            Receiver depth (m). Default is None: every depth.
        range : float, optional
            Receiver range (m). Default is None: every range.

        Returns
        -------
        Arrivals
            On the chosen receivers' depths and ranges, as a run on those
            receivers returns them, every source kept; empty where nothing
            arrives; with no label, these arrivals unchanged.

        Raises
        ------
        ConfigurationError
            A label that is not one finite real number, or one so large it absorbs
            the axis, or one for an empty receiver axis; on an irregular grid, a
            depth and range of no receiver.

        Warns
        -----
        FallbackWarning
            A label more than half the edge step past the axis: the edge receiver
            is returned.
        """
        return self._at(depth, range, "Arrivals.at", used='returned')

    def _at(self, depth, range, who: str, *, used: str) -> 'Arrivals':
        """:meth:`at`, its refusals and warnings naming ``who`` and saying the
        edge receiver is ``used``: the one selection rule of ``at`` and of
        every ``receiver=`` (:meth:`_one_cell`)."""
        if depth is None and range is None:
            return self._rows(np.arange(self._n_rows))
        # An Arrivals assembled by hand may have no receiver axis, and no
        # nearest sample exists on an empty one.
        for name, axis, label in (('depth', self.receiver_depths, depth),
                                  ('range', self.receiver_ranges, range)):
            if label is not None and axis.size == 0:
                raise ConfigurationError(
                    f"{who}: these arrivals carry no receiver {name} axis "
                    f"to select on: receiver_{name}s is empty.",
                    remediation=f"Build the Arrivals with the receiver_"
                                f"{name}s its rows index.")
        if self._paired_grid:
            # One receiver per range index: (receiver_depths[i],
            # receiver_ranges[i]); a value may repeat on either axis.
            if depth is not None and range is not None:
                keep = [_pair_index(
                    self.receiver_depths, self.receiver_ranges,
                    finite_scalar_label(depth, 'depth', who=who),
                    finite_scalar_label(range, 'range', who=who), who)]
            else:
                name, axis, label = (('depth', self.receiver_depths, depth)
                                     if range is None else
                                     ('range', self.receiver_ranges, range))
                samples = np.unique(axis)
                chosen = samples[_nearest_label(samples, label, name, who,
                                                used)]
                keep = np.flatnonzero(np.abs(axis - chosen)
                                      <= axis_match_tolerance(axis, chosen))
            return self._narrowed([0], keep)
        depth_cells = (np.arange(self.receiver_depths.size) if depth is None
                       else [_nearest_label(self.receiver_depths, depth,
                                            'depth', who, used)])
        range_cells = (np.arange(self.receiver_ranges.size) if range is None
                       else [_nearest_label(self.receiver_ranges, range,
                                            'range', who, used)])
        return self._narrowed(depth_cells, range_cells)

    def _narrowed(self, depth_cells, range_cells) -> 'Arrivals':
        """These arrivals on the receiver cells ``depth_cells`` x
        ``range_cells`` (ascending indices on the depth and range axes; on an
        irregular grid ``[0]`` and the receivers), renumbered from 0 with the
        receiver axes and the grid narrowed to them, the source axis kept:
        what a run on those receivers returns."""
        depth_cells = np.asarray(depth_cells, dtype=int)
        range_cells = np.asarray(range_cells, dtype=int)
        picked = np.flatnonzero(
            np.isin(self._cell_index('depth_idx'), depth_cells)
            & np.isin(self._cell_index('range_idx'), range_cells))
        columns = {name: np.asarray(values)[picked]
                   for name, values in self._columns.items()}
        for name, cells in (('depth_idx', depth_cells),
                            ('range_idx', range_cells)):
            if name in columns:
                columns[name] = np.searchsorted(
                    cells, columns[name]).astype(columns[name].dtype)
        return self._with_columns(
            columns,
            grid_shape=(None if self._grid_shape is None
                        else (self._grid_shape[0], depth_cells.size,
                              range_cells.size)),
            receiver_depths=self.receiver_depths[
                range_cells if self._paired_grid else depth_cells],
            receiver_ranges=self.receiver_ranges[range_cells])

    @property
    def _paired_grid(self) -> bool:
        """Whether the receivers form an irregular grid: one depth block
        whose cell ``i`` is the receiver ``(receiver_depths[i],
        receiver_ranges[i])`` (``bellhop.f90:202-206``)."""
        return (self._grid_shape is not None and self._grid_shape[1] == 1
                and self.receiver_depths.size > 1
                and self.receiver_depths.size == self.receiver_ranges.size)

    def _one_cell(self, receiver, who: str, *,
                  allow_empty: bool = False) -> 'Arrivals':
        """The arrivals of one receiver cell.

        ``receiver=None`` is accepted only when every arrival sits in one
        cell; otherwise ``receiver=(depth, range)`` picks the cell as
        ``at(depth=depth, range=range)`` does (:meth:`_at`) and returns it on
        a one-cell grid of that receiver's depth and range. An empty cell —
        a shadow zone — is an empty ``Arrivals`` with ``allow_empty`` (the
        channel products: the empty sum, a silent receiver) and refused
        without it (the statistics, which have no value on an empty profile).
        """
        src = self._cell_index('src_idx')
        depth_index = self._cell_index('depth_idx')
        range_index = self._cell_index('range_idx')
        cells = sorted(set(zip(src.tolist(), depth_index.tolist(),
                               range_index.tolist())))
        if receiver is None:
            if len(cells) > 1:
                raise ConfigurationError(
                    f"{who}: these arrivals span {len(cells)} receiver "
                    f"cells ({self.receiver_depths.size} depths x "
                    f"{self.receiver_ranges.size} ranges), and a channel "
                    f"is one receiver's. Pass receiver=(depth, range) "
                    f"to choose the cell, or select it first with "
                    f"at(depth=..., range=...).")
            if not cells and not allow_empty:
                raise ConfigurationError(
                    f"{who}: no arrivals — nothing reaches this cell, and "
                    f"{who} has no value on an empty arrival list.")
            return self._rows(np.arange(self._n_rows))
        try:
            depth, rng = (float(v) for v in receiver)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"{who}: receiver= must be a (depth, range) pair; got "
                f"{receiver!r}.") from exc
        cell = self._at(depth, rng, who, used='used')
        sources = sorted({c[0] for c in cells})
        if len(sources) > 1:
            raise ConfigurationError(
                f"{who}: these arrivals come from {len(sources)} source "
                f"depths, and a channel is one source's too. Filter on "
                f"'src_idx' first: arr.filter(lambda a: a['src_idx'] == 0).")
        if not cell._n_rows and not allow_empty:
            raise ConfigurationError(
                f"{who}: no arrivals at receiver depth "
                f"{cell.receiver_depths[0]:g} m, range "
                f"{cell.receiver_ranges[0]:g} m — nothing reaches this cell, "
                f"and {who} has no value on an empty arrival list.")
        return cell

    def transfer_function(self, frequencies, *, receiver=None) -> "Field":
        """The transfer function ``H(f)`` of these arrivals, as a Field over frequency.

        Each path adds ``a_i(f)·exp(i·φ_i)·exp(-2πi·f·τ_i)``, ``a_i(f)`` its
        received amplitude with the absorption scaled from ``f0`` by
        :attr:`absorption`; on a plain list,
        :func:`~uacpy.acoustic_signal.arrival_transfer_function`.

        Parameters
        ----------
        frequencies : array_like
            Frequencies (Hz), finite and non-negative; a 0 Hz bin carries no
            absorption.
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Zero if nothing reaches it. Default is None: every cell of
            :attr:`by_receiver` (an empty one zero), or the one cell of a list
            without a grid.

        Returns
        -------
        Field
            Complex ``H`` on ``(depth, range, frequency)``, a paired grid's
            receivers on ``range`` with their depths in
            ``aux_coords['receiver_depth']``; ``speeds.water_max`` is the fastest
            ``r/τ`` of a cell's first arrival, at most the water's fastest speed.

        Raises
        ------
        ConfigurationError
            An empty, non-finite or negative grid, a non-finite delay, several
            source depths, several cells of a list without a grid and no
            ``receiver=``, an empty list, and a ``receiver`` that is not a pair or
            that :meth:`at` refuses.
        """
        who = "Arrivals.transfer_function"
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float)).ravel()
        if freqs.size == 0:
            raise ConfigurationError(
                f"{who}: frequencies is empty; H(f) needs a grid to be "
                f"evaluated on.")
        if not np.all(np.isfinite(freqs)):
            raise ConfigurationError(
                f"{who}: frequencies must all be finite.")
        if np.any(freqs < 0.0):
            raise ConfigurationError(
                f"{who}: frequencies must be non-negative (Hz); got a "
                f"minimum of {freqs.min():g}.")
        if receiver is None and self.by_receiver is not None:
            return self._grid_transfer_function(freqs, who)
        # A picked cell nothing reaches is silent: zeros, the empty sum.
        cell = self._one_cell(receiver, who,
                              allow_empty=receiver is not None)
        delays = cell.delays
        if not np.all(np.isfinite(delays)):
            raise ConfigurationError(
                f"{who}: an arrival has a non-finite delay, so its phase "
                f"term is undefined at every frequency.")
        # The amplitude is re-evaluated at each frequency rather than taken
        # once at the result's own: the absorption lives in Im(tau), traced
        # at f0, and is scaled to each frequency by the traced law
        # (arrival_absorption_exponent: alpha(f)/alpha(f0) for Thorp and
        # Francois-Garrison, linear in f otherwise). The phase term is the
        # outer product of delays and frequencies.
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.channel import _arrival_transfer_function
        H = _arrival_transfer_function(
            freqs, cell.amplitudes, delays,
            delays_imag=cell.delays_imag,
            phases=cell._column('phases', 0.0),
            trace_frequency=self.f0, absorption=self.absorption,
            who=who)
        depth, rng = self._cell_coordinates(cell, receiver)
        # Deferred: ``field`` imports ``core.environment``, and importing it
        # at this module's scope pulls that chain into every ``Arrivals``.
        from uacpy.core.results.field import Field
        # The identity and run settings of the arrivals run carry over; the
        # arrival-list metadata describes the records, not H(f).
        id_kwargs = self.id_kwargs()
        id_kwargs.update(phase_reference=PhaseReference.TRAVELLING_WAVE,
                         frequencies=freqs, metadata=None)
        return Field(
            data=H.reshape(1, 1, freqs.size),
            coords={'depth': np.array([depth]),
                    'range': np.array([rng]),
                    'frequency': freqs},
            speeds=(_first_arrival_speeds([rng], [delays.min()])
                    if delays.size else None),
            **id_kwargs,
        )


    def _receiver_cells(self, who: str):
        """The ``[depth][range]`` arrival records of the one source that
        holds rows (``by_receiver[0]`` when none does: every cell silent),
        refusing a result with no per-receiver form or with rows from
        several sources. Sources are counted on the rows, as
        :meth:`_one_cell` counts them, so a set filtered to one
        ``src_idx`` — which keeps its parent's grid — is one source's."""
        cells = self.by_receiver
        if cells is None:
            raise ConfigurationError(
                f"{who}: these arrivals carry no per-receiver grid "
                f"(by_receiver); pass receiver=(depth, range) for one "
                f"cell.")
        sources = sorted(set(self._cell_index('src_idx').tolist()))
        if len(sources) > 1:
            raise ConfigurationError(
                f"{who}: these arrivals come from {len(sources)} source "
                f"depths, and a channel is one source's. Filter on "
                f"'src_idx' first: arr.filter(lambda a: a['src_idx'] == 0).")
        return cells[sources[0] if sources else 0]

    def _grid_transfer_function(self, freqs, who: str) -> "Field":
        """:meth:`transfer_function` over every cell: a Field on the
        receiver axes, zero where a cell's arrival list is empty."""
        from uacpy.acoustic_signal.channel import (
            _arrival_grid_transfer_function,
        )
        from uacpy.core.results.field import Field
        cells = self._receiver_cells(who)
        H = _arrival_grid_transfer_function(
            freqs, cells, trace_frequency=self.f0,
            absorption=self.absorption, who=who)
        depths = np.atleast_1d(np.asarray(self.receiver_depths, dtype=float))
        ranges = np.atleast_1d(np.asarray(self.receiver_ranges, dtype=float))
        first = [[np.asarray(cell.get('delays', ()), dtype=float)
                  for cell in row] for row in cells]
        filled = [(ranges[j], float(delays.min()))
                  for row in first for j, delays in enumerate(row)
                  if delays.size]
        id_kwargs = self.id_kwargs()
        id_kwargs.update(phase_reference=PhaseReference.TRAVELLING_WAVE,
                         frequencies=freqs, metadata=None,
                         speeds=_first_arrival_speeds(
                             [r for r, _ in filled], [t for _, t in filled]))
        if self._paired_grid:
            # A paired grid: one block whose cells are the receivers
            # (depths[i], ranges[i]), the depths labelling the range axis.
            return Field(data=H[0], coords={'range': ranges,
                                            'frequency': freqs},
                         aux_coords={'receiver_depth': ('range', depths)},
                         **id_kwargs)
        return Field(data=H, coords={'depth': depths, 'range': ranges,
                                     'frequency': freqs},
                     **id_kwargs)

    def synthesize_time_series(self, *, source_waveform, sample_rate: float,
                               output_duration: Optional[float] = None,
                               t_start: Optional[float] = None,
                               receiver=None) -> "Field":
        """The pressure every receiver of these arrivals receives from ``source_waveform``, on one shared time axis.

        Each arrival delivers the waveform at its delay, phase-rotated and filtered
        by its absorption at every frequency, exactly at ``sample_rate``
        (:func:`~uacpy.acoustic_signal.simulate_arrival_grid`, at ``f0``).

        Parameters
        ----------
        source_waveform : ndarray
            The 1-D real source waveform, sampled at ``sample_rate``.
        sample_rate : float
            Rate (Hz) of the waveform and of the traces.
        output_duration : float, optional
            Length (s) of the shared window; an echo it omits is left out whole.
            Default is None: to the latest arrival plus one pulse length and a
            quiet tail of one pulse length, capped at the delay span.
        t_start : float, optional
            Start (s) of the shared window. Default is None: the earliest arrival
            less a tenth of the pulse.
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Default is None: every cell of :attr:`by_receiver`, or the one cell
            of a list without a grid.

        Returns
        -------
        Field
            ``p(t)`` in Pa on ``(depth, range, time)``, a paired grid's receivers on
            ``range`` with their depths in ``aux_coords['receiver_depth']``; an
            empty cell is a silent trace.

        Raises
        ------
        ConfigurationError
            The cell refusals of :meth:`transfer_function`, and those of
            :func:`~uacpy.acoustic_signal.simulate_arrival_grid` for the waveform
            and the window.

        Warns
        -----
        NumericsWarning
            A stated window that omits echoes, with how many and their energy.
        """
        who = "Arrivals.synthesize_time_series"
        single = None
        if receiver is not None or self.by_receiver is None:
            cell = self._one_cell(receiver, who,
                                  allow_empty=receiver is not None)
            single = self._cell_coordinates(cell, receiver)
        t_vec, data = self._time_series(
            source_waveform, sample_rate, output_duration=output_duration,
            t_start=t_start, who=who,
            cells=None if single is None else [[cell._cell_record()]])
        return self._receiver_field(data, 'time', t_vec, kind='pressure',
                                    unit='Pa', single=single)

    def _cell_record(self) -> dict:
        """These one-cell arrivals as the cell record the array functions
        take (``n_arrivals``, ``amplitudes``, ``delays``, ``delays_imag``,
        ``phases``; no phase column reads as zero phase)."""
        return {'n_arrivals': self.n_arrivals,
                'amplitudes': self.amplitudes,
                'delays': self.delays,
                'delays_imag': self.delays_imag,
                'phases': self._column('phases', 0.0)}

    def _time_series(self, source_waveform, sample_rate, *, output_duration,
                     t_start, who: str, cells=None):
        """``(time, traces)`` of :meth:`synthesize_time_series`, the traces on
        ``by_receiver``'s ``(depth block, range)`` grid (or on ``cells``,
        a ``[depth][range]`` nesting of cell records), its refusals and
        window notice reported as ``who``."""
        from uacpy.acoustic_signal.channel import _simulate_arrival_grid
        return _simulate_arrival_grid(
            self._receiver_cells(who) if cells is None else cells,
            source_waveform=source_waveform,
            sample_rate=sample_rate, trace_frequency=self.f0,
            output_duration=output_duration, t_start=t_start,
            absorption=self.absorption, who=who)

    def impulse_response(self, *, sample_rate: float,
                         t_start='reduced',
                         output_duration: Optional[float] = None,
                         band=None, receiver=None) -> "Field":
        """The impulse response ``h(t)`` (1/s) of every receiver these arrivals reach, at exactly ``sample_rate``.

        Each path's received amplitude as a band-limited impulse at its delay, up to
        the Nyquist frequency, for :meth:`~uacpy.Field.apply`; on plain lists,
        :func:`~uacpy.acoustic_signal.arrival_impulse_response`.

        Parameters
        ----------
        sample_rate : float
            The rate (Hz) of ``h``.
        t_start : 'reduced', float or None, optional
            ``'reduced'``: each range its own record on ``t - |r|/c``, ``c`` the
            fastest ``r/τ`` of a cell's first arrival (one shared record if none
            defines it); a number: one shared record from there (s); ``None``: one
            from the earliest arrival less the margin. Default is ``'reduced'``.
        output_duration : float, optional
            Length (s) of each record; one that misses an arrival leaves it out.
            Default is None: the arrivals, their delay span either side and at
            least 256 samples.
        band : (float, float), optional
            ``(low, high)`` (Hz) where ``H`` is kept, zero outside. Default is None:
            0 Hz to the Nyquist frequency.
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Default is None: every cell of :attr:`by_receiver`, or the one cell
            of a list without a grid.

        Returns
        -------
        Field
            ``kind='impulse_response'`` on ``(depth, range, time)``, a paired grid's
            receivers on ``range``, ``reduction_speed`` set under ``'reduced'``;
            zeros in an empty cell, one zero tap at ``t_start`` (0 s unless a number)
            or zeros over ``output_duration`` where nothing is reached.

        Raises
        ------
        ConfigurationError
            ``value.not_positive``, ``value.not_finite`` and ``value.not_a_number``
            (``sample_rate``, ``output_duration``); without a code, an unknown
            ``t_start``, a ``band`` outside ``[0, sample_rate/2]`` or keeping no
            bin, a non-finite delay, and the cell refusals of
            :meth:`transfer_function`.

        Warns
        -----
        NumericsWarning
            A record that leaves arrivals out, with the share of the energy lost.
        """
        who = "Arrivals.impulse_response"
        from uacpy.core._validate import (real_scalar_or_none,
                                          require_positive_finite_scalar)
        from uacpy.acoustic_signal._synthesis import arrival_ir_margin
        from uacpy.acoustic_signal.channel import (
            _arrival_cells_impulse_response,
        )
        fs = require_positive_finite_scalar(sample_rate, who, "sample_rate",
                                            " Hz")
        if receiver is None and self.by_receiver is not None:
            cells = self._receiver_cells(who)
            ranges = np.atleast_1d(np.asarray(self.receiver_ranges,
                                              dtype=float))
            single = None
        else:
            cell = self._one_cell(receiver, who,
                                  allow_empty=receiver is not None)
            single = self._cell_coordinates(cell, receiver)
            cells = [[cell._cell_record()]]
            ranges = np.array([single[1]])
        n_i, n_j = len(cells), len(cells[0])
        cell_range = np.broadcast_to(ranges[:n_j], (n_i, n_j))
        first = np.full((n_i, n_j), np.nan)
        last = np.full((n_i, n_j), np.nan)
        for i in range(n_i):
            for j in range(n_j):
                delays = np.asarray(cells[i][j].get('delays', ()),
                                    dtype=float)
                if int(cells[i][j].get('n_arrivals', delays.size)):
                    if not np.all(np.isfinite(delays)):
                        raise ConfigurationError(
                            f"{who}: an arrival has a non-finite delay, so "
                            f"its place on the record is undefined.")
                    first[i, j], last[i, j] = delays.min(), delays.max()
        reached = np.isfinite(first)
        n_samples = None
        if output_duration is not None:
            record = require_positive_finite_scalar(
                output_duration, who, "output_duration", " s",
                why=" Pass each record's length, or None to size it from "
                    "the arrivals.")
            # The relative 1e-12 keeps floating-point dust from adding a
            # sample (1.1 s at 48 kHz is 52800.00000000001 samples).
            n_samples = int(np.ceil(record * fs * (1.0 - 1e-12)))
        # The margin either side of the arrivals is the plain function's;
        # the widest serves every range.
        margin = max((arrival_ir_margin(span, fs)
                      for span in (last - first)[reached]), default=0.0)
        speeds = _first_arrival_speeds(cell_range[reached], first[reached])
        reduction = None
        stated = None
        if isinstance(t_start, str):
            if t_start != 'reduced':
                raise ConfigurationError(
                    f"{who}: t_start must be 'reduced' (each range its own "
                    f"record, on the reduced time), a time in seconds or "
                    f"None (one shared record from the earliest arrival); "
                    f"got {t_start!r}.",
                    remediation="Pass one time (s) for a record every cell "
                                "shares, 'reduced' for each range its own "
                                "record, or None to start at the earliest "
                                "arrival less the margin.")
        elif t_start is not None:
            stated = real_scalar_or_none(t_start)
            if stated is None or not np.isfinite(stated):
                raise ConfigurationError(
                    f"{who}: t_start must be 'reduced', one finite time in "
                    f"seconds or None; got {t_start!r}.",
                    remediation="Pass one time (s) for a record every cell "
                                "shares, 'reduced' for each range its own "
                                "record, or None to start at the earliest "
                                "arrival less the margin.")
        if not reached.any():
            # Receivers no path reaches: the empty sum, as the array
            # function returns it — zeros from t_start, 0 when not stated.
            origin = 0.0 if stated is None else stated
            starts = np.full((n_i, n_j), origin)
        elif t_start == 'reduced' and speeds is not None:
            reduction = float(speeds.water_max)
            starts = np.abs(cell_range) / reduction - margin
            origin = -margin
        elif stated is None:
            origin = float(np.nanmin(first)) - margin
            starts = np.full((n_i, n_j), origin)
        else:
            origin = stated
            starts = np.full((n_i, n_j), origin)
        _, taps = _arrival_cells_impulse_response(
            cells, sample_rate=fs, trace_frequency=self.f0,
            absorption=self.absorption, t_start=starts,
            n_samples=n_samples, band=band, who=who,
            remedy="Lengthen output_duration= or move t_start=, or leave "
                   "both at their defaults to size each record from its "
                   "arrivals.", length_knob="output_duration=")
        time_vec = origin + np.arange(taps.shape[-1]) / fs
        return self._receiver_field(taps * fs, 'time', time_vec,
                                    kind='impulse_response', unit='1/s',
                                    reduction_speed=reduction, single=single)

    def _receiver_field(self, data, axis_name: str, axis_values, *, kind,
                        unit, reduction_speed=None, single=None) -> "Field":
        """``data`` ``(n_depth_blocks, n_ranges, n)`` over ``by_receiver``'s
        grid as a Field on ``(depth, range, axis_name)`` — a paired grid's
        one block on ``(range, axis_name)``, its depths on
        ``aux_coords['receiver_depth']`` — or, with ``single`` a
        ``(depth, range)`` pair, ``data`` ``(1, 1, n)`` on that one cell;
        with this result's identity and
        ``phase_reference='time_domain_native'``."""
        from uacpy.core.results.field import Field
        id_kwargs = self.id_kwargs()
        id_kwargs.update(phase_reference=PhaseReference.TIME_DOMAIN_NATIVE,
                         metadata=None, reduction_speed=reduction_speed)
        if single is not None:
            return Field(data=data, coords={'depth': np.array([single[0]]),
                                            'range': np.array([single[1]]),
                                            axis_name: axis_values},
                         kind=kind, unit=unit, **id_kwargs)
        depths = np.atleast_1d(np.asarray(self.receiver_depths, dtype=float))
        ranges = np.atleast_1d(np.asarray(self.receiver_ranges, dtype=float))
        if self._paired_grid:
            return Field(data=data[0], coords={'range': ranges,
                                               axis_name: axis_values},
                         aux_coords={'receiver_depth': ('range', depths)},
                         kind=kind, unit=unit, **id_kwargs)
        return Field(data=data, coords={'depth': depths, 'range': ranges,
                                        axis_name: axis_values},
                     kind=kind, unit=unit, **id_kwargs)

    def _cell_coordinates(self, cell: 'Arrivals', receiver):
        """``(depth, range)`` of the one-cell arrivals ``cell``.

        With ``receiver=`` given, ``cell`` is the receiver :meth:`_one_cell`
        chose, on one-sample axes holding its coordinates, which may differ
        from the ones asked for. Otherwise the arrivals carry indices into
        the receiver axes, so the labels come from the axes when they are
        populated. An ``Arrivals`` assembled by hand may have neither, and a
        transfer function is still defined for it — the coordinates are then
        zero, which is a placement on the Field's axes and not a claim about
        geometry.
        """
        if receiver is not None:
            return float(cell.receiver_depths[0]), float(cell.receiver_ranges[0])
        d_idx = int(cell._cell_index('depth_idx')[0])
        r_idx = int(cell._cell_index('range_idx')[0])
        depths = np.atleast_1d(np.asarray(self.receiver_depths, dtype=float))
        ranges = np.atleast_1d(np.asarray(self.receiver_ranges, dtype=float))
        depth = float(depths[d_idx]) if d_idx < depths.size else 0.0
        rng = float(ranges[r_idx]) if r_idx < ranges.size else 0.0
        return depth, rng

    def channel_taps(
        self,
        symbol_rate: float,
        *,
        fc: float,
        sps: int = 1,
        pulse: Optional[str] = None,
        rolloff: float = 0.25,
        span: int = 8,
        receiver=None,
        normalize: bool = False,
    ) -> ChannelTaps:
        """Baseband channel taps of these arrivals for a modem at carrier ``fc``.

        ``h[k] = Σ a_i·exp(iφ_i)·exp(-2πi·f_c·τ_i)·g(kT - τ_i)``,
        ``T = 1/(sps·symbol_rate)``, ``a_i·exp(iφ_i)`` the received amplitude at
        ``fc``; the grid starts at the first arrival, the rotation keeps absolute
        delays.

        Parameters
        ----------
        symbol_rate : float
            Symbol rate (Bd).
        fc : float
            Carrier (Hz) the modem mixes with; it sets the rotations and the
            absorption, so it has no default.
        sps : int, optional
            Samples per symbol; 1 is the symbol-spaced channel
            :func:`~uacpy.comms.simulate_link` takes. Default is 1.
        pulse : {'rc', 'rrc', 'nearest'}, optional
            ``g``: the raised cosine (the channel at the decision instants), the
            transmit root-raised-cosine alone, or no pulse, each arrival on its
            nearest sample. Default is None: ``'rc'`` at ``sps=1``, else ``'rrc'``.
        rolloff : float, optional
            Excess bandwidth of the pulse; ignored for ``'nearest'``. Default is
            0.25.
        span : int, optional
            Pulse length in symbols; ignored for ``'nearest'``. Default is 8.
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Default is None: the arrivals must sit in one cell.
        normalize : bool, optional
            Scale the taps to unit energy, ``sum |h|^2 = 1``, for a slicer with no
            equaliser. Default is False.

        Returns
        -------
        ChannelTaps
            ``(taps, delays, symbol_rate, fc, sps, first_arrival)``.

        Raises
        ------
        ConfigurationError
            ``value.not_positive`` and ``value.not_finite`` (``symbol_rate``,
            ``fc``); without a code, ``sps`` not a whole number of at least 1, an
            unknown ``pulse``, a non-finite delay or amplitude, ``normalize`` with
            every tap zero, the refusals of :func:`~uacpy.comms.pulse_shaped_taps`,
            and the cell refusals of :meth:`rms_delay_spread`.
        """
        who = "Arrivals.channel_taps"
        symbol_rate = float(symbol_rate)
        require_positive(symbol_rate, f"{who} symbol_rate", hint="Bd")
        fc = float(fc)
        require_positive(fc, f"{who} fc (carrier frequency)", hint="Hz")
        if int(sps) != sps or int(sps) < 1:
            raise ConfigurationError(
                f"{who}: sps must be a whole number of samples per symbol, "
                f">= 1; got {sps!r}.")
        sps = int(sps)
        if pulse is None:
            pulse = 'rc' if sps == 1 else 'rrc'
        if pulse not in ('rc', 'rrc', 'nearest'):
            raise ConfigurationError(
                f"{who}: pulse must be 'rc' (raised cosine, the channel at "
                f"the decision instants), 'rrc' (transmit root-raised-"
                f"cosine alone), 'nearest' (no pulse) or None to infer "
                f"from sps; got {pulse!r}.")
        cell = self._one_cell(receiver, who)
        delays = cell.delays
        gains = cell._received_amplitudes_at(fc)
        if not (np.all(np.isfinite(delays)) and np.all(np.isfinite(gains))):
            raise ConfigurationError(
                f"{who}: an arrival carries a non-finite delay or amplitude, "
                f"so the channel is undefined.")
        first = float(delays.min())
        rel = delays - first
        # Baseband rotation of each path by its own carrier delay; the sign
        # is derived in the docstring from the package's exp(+i omega t)
        # convention.
        gains = gains * np.exp(-2j * np.pi * fc * delays)
        fs = sps * symbol_rate
        from uacpy.comms.channel import (
            ChannelTaps, multipath_channel, _pulse_shaped_taps,
        )
        if pulse == 'nearest':
            taps = multipath_channel(gains, rel, sample_rate=fs)
            times = np.arange(taps.size) / fs
        else:
            # The placement is pulse_shaped_taps'; what this branch adds
            # is the carrier rotation and absorption already in `gains`.
            shaped = _pulse_shaped_taps(
                gains, rel, symbol_rate, pulse=pulse, rolloff=rolloff,
                sps=sps, span=span, who=who)
            times, taps = shaped.delays, shaped.taps
        if normalize:
            energy = float(np.sum(np.abs(taps) ** 2))
            if energy <= 0.0:
                raise ConfigurationError(
                    f"{who}: every tap is zero, so there is no energy to "
                    f"normalise to.")
            taps = taps / np.sqrt(energy)
        return ChannelTaps(taps=taps, delays=times, symbol_rate=symbol_rate,
                           fc=fc, sps=sps, first_arrival=first)

    def coherence_bandwidth(self, *, convention: Optional[str] = None,
                            factor: Optional[float] = None,
                            receiver=None) -> float:
        """Bandwidth (Hz) over which one receiver's transfer function stays correlated: ``1/(k·τ_rms)``.

        ``τ_rms`` the :meth:`rms_delay_spread`; inf for a single arrival, NaN when
        the spread is. On plain arrays,
        :func:`~uacpy.acoustic_signal.coherence_bandwidth`.

        Parameters
        ----------
        convention : {'inverse_spread', 'rappaport_0.5', 'rappaport_0.9'}, optional
            ``k`` = 1, 5 (0.5 correlation) or 50 (0.9 correlation). Default is
            None: ``'inverse_spread'``.
        factor : float, optional
            An explicit ``k > 0`` in place of ``convention``, refused together with
            one. Default is None.
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Default is None: the arrivals must sit in one cell.

        Returns
        -------
        float
            Hz.

        Raises
        ------
        ConfigurationError
            ``value.not_positive``, ``value.not_finite`` and ``value.not_a_number``
            (``factor``); without a code, ``factor`` with ``convention``, an unknown
            ``convention``, and the cell refusals of :meth:`rms_delay_spread`.
        """
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.delay_profile import _coherence_bandwidth
        who = "Arrivals.coherence_bandwidth"
        delays, powers = self._cell_profile(receiver, who)
        return _coherence_bandwidth(
            delays, powers, convention=convention, factor=factor, who=who)

    def channel_regime(self, symbol_rate: float, *,
                       convention: Optional[str] = None,
                       factor: Optional[float] = None,
                       rolloff: float = 0.25,
                       receiver=None) -> ChannelRegime:
        """Whether a modem at ``symbol_rate`` sees this channel as flat or frequency-selective.

        Selective when the signal bandwidth ``(1 + rolloff)·symbol_rate`` exceeds
        :meth:`coherence_bandwidth`; on plain arrays,
        :func:`~uacpy.acoustic_signal.channel_regime`.

        Parameters
        ----------
        symbol_rate : float
            Symbol rate (Bd).
        convention : str, optional
            As on :meth:`coherence_bandwidth`. Default is None: ``'inverse_spread'``.
        factor : float, optional
            As on :meth:`coherence_bandwidth`. Default is None.
        rolloff : float, optional
            Excess bandwidth of the pulse, in [0, 1]; 0 takes the Nyquist bandwidth,
            the symbol rate. Default is 0.25.
        receiver : (float, float), optional
            ``(depth, range)`` (m): the nearest receiver, as :meth:`at` picks it.
            Default is None: the arrivals must sit in one cell.

        Returns
        -------
        ChannelRegime
            ``frequency_selective``, both bandwidths, the rms spread, the symbol
            duration, ``isi_symbols`` (the rms spread in symbols, a width, not the
            span an equaliser covers: :meth:`energy_support`) and the ``convention``
            judged under, ``'factor=k'`` for a factor.

        Raises
        ------
        ConfigurationError
            ``value.not_positive``, ``value.not_finite`` and ``value.not_a_number``
            (``symbol_rate``, ``factor``); without a code, a ``rolloff`` outside
            [0, 1], and the refusals of :meth:`coherence_bandwidth`.
        """
        # Deferred: acoustic_signal pulls scipy, and uacpy's public
        # surface is imported without it (test_lazy_imports).
        from uacpy.acoustic_signal.delay_profile import _channel_regime
        who = "Arrivals.channel_regime"
        delays, powers = self._cell_profile(receiver, who)
        return _channel_regime(
            delays, powers, symbol_rate, convention=convention,
            factor=factor, rolloff=rolloff, who=who)


def _nearest_label(axis: np.ndarray, label, name: str, who: str,
                   used: str) -> int:
    """Index of the sample of ``axis`` nearest to ``label``, by the rule of
    :meth:`~uacpy.Field.at`: its label refusals, and a
    ``FallbackWarning`` when the label lies more than half the edge step past
    the axis, saying the edge sample is ``used``."""
    index = nearest_index_on_axis(axis, label, name, who=who)
    said = off_axis_notice(axis, float(label), name, who=who, used=used)
    if said is not None:
        warnings.warn(said, FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)
    return index


def _first_arrival_speeds(ranges, first_delays):
    """The :class:`~uacpy.core.results.SoundSpeeds` a transfer function
    built from arrivals states: as ``water_max``, the fastest mean
    horizontal speed ``r / tau`` of a cell's first arrival (cells at a
    positive range with a positive first delay), so a synthesis window
    anchored on ``r / water_max`` opens at or before every cell's first
    arrival; ``None`` when no cell qualifies."""
    from uacpy.core.results.speeds import SoundSpeeds
    r = np.abs(np.asarray(ranges, dtype=float))
    tau = np.asarray(first_delays, dtype=float)
    usable = (r > 0.0) & (tau > 0.0) & np.isfinite(tau)
    if not np.any(usable):
        return None
    return SoundSpeeds(water_max=float(np.max(r[usable] / tau[usable])))


def _pair_index(depths: np.ndarray, ranges: np.ndarray, depth: float,
                rng: float, who: str) -> int:
    """Index ``i`` of the irregular-grid receiver ``(depths[i], ranges[i])``
    at ``(depth, rng)``, each matched within
    :func:`~uacpy.core._grid.axis_match_tolerance`."""
    depths = np.asarray(depths, dtype=float).ravel()
    ranges = np.asarray(ranges, dtype=float).ravel()
    hits = np.flatnonzero(
        (np.abs(depths - depth) <= axis_match_tolerance(depths, depth))
        & (np.abs(ranges - rng) <= axis_match_tolerance(ranges, rng)))
    if hits.size != 1:
        raise ConfigurationError(
            f"{who}: receiver (depth {depth:g} m, range {rng:g} m) is not "
            f"one of this irregular grid's {depths.size} receivers, whose "
            f"i-th receiver is (receiver_depths[i], receiver_ranges[i]); "
            f"pass one of those pairs.")
    return int(hits[0])


#: The unit of each per-ray scalar a :class:`Rays` export carries.
_RAY_COLUMN_UNITS = {'launch_angle_deg': 'deg', 'miss_distance': 'm'}


class Rays(Result):
    """Ray paths from Bellhop (any backend): ray polylines and the run's receiver geometry.

    A pure data container: its filters return new ``Rays`` and call no solver.
    Rays at a receiver come from
    :meth:`~uacpy.PropagationModel.compute_eigenrays`, Bellhop's eigenray run.

    Parameters
    ----------
    rays : list of dict
        One dict per ray: ``r`` and ``z`` (m), the polyline's ranges and
        depths, ``launch_angle_deg``, ``n_top_bounces``, ``n_bot_bounces``.
    is_eigen : bool, optional
        True for eigenrays (Bellhop ``RunType='E'``), False for a ray fan
        (``'R'``), set by the wrapper from the run type. Default is False.
    receiver_depths : array_like, optional
        The receiver depths (m) the run targeted. Default is None: no receiver
        context, as from a standalone reader call.
    receiver_ranges : array_like, optional
        The receiver ranges (m) the run targeted. Default is None.
    **kwargs
        The identity keywords of :class:`~uacpy.Result`.

    Attributes
    ----------
    rays : list of dict
        The rays, as given.
    is_eigen : bool
        Whether these are eigenrays.
    receiver_depths : ndarray or None
        The receiver depths (m), 1-D.
    receiver_ranges : ndarray or None
        The receiver ranges (m), 1-D.

    Raises
    ------
    ConfigurationError
        The refusals of :class:`~uacpy.Result`.

    See Also
    --------
    uacpy.Arrivals : The arrival table of an ``ARRIVALS`` run.
    uacpy.Bellhop : The engine whose ``RAYS`` and ``EIGENRAYS`` runs return them.
    uacpy.io.read_ray_file : Reads a Bellhop ``.ray`` file.

    Examples
    --------
    >>> import numpy as np
    >>> import uacpy
    >>> fan = [{'r': np.array([0.0, 500.0, 1000.0]),
    ...         'z': np.array([50.0, 100.0, 50.0]), 'launch_angle_deg': 5.7,
    ...         'n_top_bounces': 0, 'n_bot_bounces': 1},
    ...        {'r': np.array([0.0, 1000.0]), 'z': np.array([50.0, 50.0]),
    ...         'launch_angle_deg': 0.0, 'n_top_bounces': 0, 'n_bot_bounces': 0}]
    >>> rays = uacpy.Rays(rays=fan, receiver_depths=[50.0],
    ...                   receiver_ranges=[1000.0])
    >>> rays.n_rays, list(rays.kinds)
    (2, ['bottom', 'direct'])
    >>> np.round(rays.lengths, 1)
    array([1005., 1000.])
    >>> rays.window(launch_angle_deg=(1.0, None)).n_rays
    1
    """

    #: The plotter that draws this result (``.plot()``).
    _plotter = '_plot_rays'

    #: Its view takes ``env=`` and draws the environment under the rays.
    _draws_env = True

    def __init__(
        self,
        *,
        rays: List[Any],
        is_eigen: bool = False,
        receiver_depths: Optional[np.ndarray] = None,
        receiver_ranges: Optional[np.ndarray] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rays = list(rays)
        self.is_eigen = bool(is_eigen)
        self.receiver_depths = (
            np.atleast_1d(np.asarray(receiver_depths, dtype=float))
            if receiver_depths is not None else None
        )
        self.receiver_ranges = (
            np.atleast_1d(np.asarray(receiver_ranges, dtype=float))
            if receiver_ranges is not None else None
        )

    def to_dict(self) -> Dict[str, Any]:
        """Write the rays to plain arrays, the ragged polylines concatenated.

        ``r`` and ``z`` (m) hold every vertex in order, ``ray_lengths`` the count
        per ray, ``columns`` each scalar key every ray carries (``launch_angle_deg``,
        the bounce counts, ``miss_distance`` after a miss sort); then ``is_eigen``,
        the receiver geometry and the identity.

        Returns
        -------
        dict
            ``np.savez(f, **d)`` stores it and :meth:`from_dict` reads it back; for
            a file from elsewhere use ``to_netcdf``.
        """
        rays = self.rays
        common = [key for key in (rays[0] if rays else {})
                  if key not in ('r', 'z')
                  and all(key in ray and np.ndim(ray[key]) == 0
                          for ray in rays)]

        def vertices(key):
            if not rays:
                return np.zeros(0)
            return np.concatenate([np.asarray(ray[key], dtype=float).ravel()
                                   for ray in rays])

        return {
            'r': vertices('r'),
            'z': vertices('z'),
            'ray_lengths': np.array([np.size(ray['r']) for ray in rays],
                                    dtype=int),
            'columns': {key: np.asarray([ray[key] for ray in rays])
                        for key in common},
            'is_eigen': self.is_eigen,
            'receiver_depths': (None if self.receiver_depths is None
                                else self.receiver_depths.copy()),
            'receiver_ranges': (None if self.receiver_ranges is None
                                else self.receiver_ranges.copy()),
            **self._identity_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Rays':
        """Rebuild rays from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(f, allow_pickle=True)`` of
            ``np.savez(f, **d)``, which unpickles: load only files you wrote.

        Returns
        -------
        Rays
            The rays as they were written.

        Raises
        ------
        ConfigurationError
            An entry missing.
        """
        d = cls._unwrap_saved(d, payload=('r', 'z', 'ray_lengths'),
                              required=('columns', 'is_eigen',
                                        'receiver_depths', 'receiver_ranges'))
        return cls._from_vertices(
            d['r'], d['z'], d['ray_lengths'], d['columns'],
            is_eigen=bool(d['is_eigen']),
            receiver_depths=d['receiver_depths'],
            receiver_ranges=d['receiver_ranges'],
            **cls._identity_from_dict(d))

    @classmethod
    def _from_vertices(cls, r, z, ray_lengths, columns, **kwargs) -> 'Rays':
        """The rays held as one vertex list ``r``, ``z`` cut at
        ``ray_lengths``, each ray's scalar entries from its row of the
        per-ray ``columns``; ``kwargs`` go to the constructor."""
        bounds = np.concatenate([[0], np.cumsum(np.asarray(
            ray_lengths, dtype=int))])
        r, z = np.asarray(r, dtype=float), np.asarray(z, dtype=float)
        rays = []
        for i in range(bounds.size - 1):
            ray = {'r': r[bounds[i]:bounds[i + 1]].copy(),
                   'z': z[bounds[i]:bounds[i + 1]].copy()}
            ray.update({key: np.asarray(col)[i].item()
                        for key, col in (columns or {}).items()})
            rays.append(ray)
        return cls(rays=rays, **kwargs)

    def _repr_bits(self) -> list:
        bits = [count(len(self.rays), 'eigenray' if self.is_eigen else 'ray')]
        for name in ('receiver_depth', 'receiver_range'):
            values = getattr(self, name + 's')
            if values is not None:
                bits.append(coordinate_axis(name, values))
        return bits

    def __len__(self) -> int:
        return self.n_rays

    @property
    def n_rays(self) -> int:
        """How many rays (or eigenrays) these are.
        """
        return len(self.rays)

    # Per-ray bulk views ----------------------------------------------------

    def _ray_column(self, key: str, default=np.nan, dtype=float) -> np.ndarray:
        return read_only(np.array([ray.get(key, default) for ray in self.rays],
                                  dtype=dtype))

    @property
    def launch_angles_deg(self) -> np.ndarray:
        """Launch angle (deg) of every ray; NaN for a ray without one.
        """
        return self._ray_column('launch_angle_deg')

    @property
    def n_top_bounces(self) -> np.ndarray:
        """Surface reflections of every ray.

        Refused when a ray carries no bounce counts.
        """
        self._require_bounces('Rays.n_top_bounces')
        return self._ray_column('n_top_bounces', 0, int)

    @property
    def n_bot_bounces(self) -> np.ndarray:
        """Bottom reflections of every ray.

        Refused when a ray carries no bounce counts.
        """
        self._require_bounces('Rays.n_bot_bounces')
        return self._ray_column('n_bot_bounces', 0, int)

    @property
    def kinds(self) -> np.ndarray:
        """The multipath class of every ray: ``'direct'``, ``'surface'``, ``'bottom'`` or ``'both'``.

        From its bounce counts, the rule of :attr:`Arrivals.kinds` and
        :meth:`filter_by_bounces`; refused when a ray carries none.
        """
        self._require_bounces('Rays.kinds')
        top, bot = self.n_top_bounces, self.n_bot_bounces
        return read_only(np.array(
            [_arrival_kind(int(t), int(b)) for t, b in zip(top, bot)],
            dtype=object))

    @property
    def lengths(self) -> np.ndarray:
        """Path length (m) of every ray, the summed lengths of its polyline segments.
        """
        return read_only(np.array([
            float(np.sum(np.hypot(np.diff(np.asarray(ray['r'], dtype=float)),
                                  np.diff(np.asarray(ray['z'], dtype=float)))))
            for ray in self.rays], dtype=float))

    @property
    def miss_distances(self) -> np.ndarray:
        """Miss distance (m) of every ray to the target a miss filter or sort measured it against; NaN where none did.
        """
        return self._ray_column('miss_distance')

    def _table(self):
        """One row per ray: ``ray`` (its index), ``launch_angle_deg`` (deg),
        ``n_top_bounces``, ``n_bot_bounces``, ``length`` (m),
        ``miss_distance`` (m, NaN unmeasured) and ``n_vertices``. The
        polylines themselves are in :meth:`to_xarray`. A bounce count a ray
        does not state is unknown, not zero: the two count columns are left
        out unless every ray carries both."""
        counted = all(key in ray for ray in self.rays for key in _BOUNCE_KEYS)
        return {
            'ray': np.arange(self.n_rays),
            'launch_angle_deg': np.asarray(self.launch_angles_deg).copy(),
            **({'n_top_bounces': np.asarray(self.n_top_bounces).copy(),
                'n_bot_bounces': np.asarray(self.n_bot_bounces).copy()}
               if counted else {}),
            'length': np.asarray(self.lengths).copy(),
            'miss_distance': np.asarray(self.miss_distances).copy(),
            'n_vertices': np.array([np.size(ray['r']) for ray in self.rays],
                                   dtype=int),
        }

    def _table_units(self):
        return {'ray': '', 'launch_angle_deg': 'deg', 'n_top_bounces': '',
                'n_bot_bounces': '', 'length': 'm', 'miss_distance': 'm',
                'n_vertices': ''}

    def _payload(self):
        d = self.to_dict()
        ray_of_vertex = np.repeat(np.arange(self.n_rays), d['ray_lengths'])
        return {
            'r': (d['r'], ('vertex',), 'm'),
            'z': (d['z'], ('vertex',), 'm'),
            'ray_index': (ray_of_vertex, ('vertex',), ''),
            **{key: (column, ('ray',), _RAY_COLUMN_UNITS.get(key, ''))
               for key, column in d['columns'].items()},
        }

    def _export_attrs(self):
        attrs = super()._export_attrs()
        attrs['is_eigen'] = int(self.is_eigen)
        return attrs

    def _coords(self):
        coords = {}
        if self.receiver_depths is not None:
            coords['receiver_depth'] = (self.receiver_depths, 'm')
        if self.receiver_ranges is not None:
            coords['receiver_range'] = (self.receiver_ranges, 'm')
        return coords

    @classmethod
    def _from_export(cls, arrays, attrs):
        index = np.asarray(arrays['ray_index'], dtype=int)
        columns = {key: values for key, values in arrays.items()
                   if key not in ('r', 'z', 'ray_index', 'receiver_depth',
                                  'receiver_range')}
        # A ray of one vertex still has its row in every per-ray column.
        n_rays = max([(int(index.max()) + 1) if index.size else 0]
                     + [len(values) for values in columns.values()])
        return cls._from_vertices(
            arrays['r'], arrays['z'], np.bincount(index, minlength=n_rays),
            columns, is_eigen=bool(attrs.get('is_eigen', 0)),
            receiver_depths=arrays.get('receiver_depth'),
            receiver_ranges=arrays.get('receiver_range'),
            **cls._identity_from_attrs(attrs, ('is_eigen',)))

    # ------------------------------------------------------------------
    # Filtering helpers — pure data subsets. ``is_eigen`` is preserved
    # (a subset of a fan stays a fan; a subset of eigenrays stays
    # eigenrays). None of these accept receiver coordinates: geometric
    # "rays at a receiver" is what ``PropagationModel.compute_eigenrays`` is for.
    # ------------------------------------------------------------------

    def filter(self, predicate) -> 'Rays':
        """Keep the rays for which ``predicate(ray)`` is true.

        Parameters
        ----------
        predicate : callable
            ``predicate(ray) -> bool``, ``ray`` one dict of ``rays``.

        Returns
        -------
        Rays
            The rays kept, in order.
        """
        kept = [r for r in self.rays if predicate(r)]
        return self._spawn(kept)

    def filter_by_bounces(
        self,
        kind: Optional[str] = None,
        top: Optional[Union[int, Tuple[Optional[int], Optional[int]]]] = None,
        bot: Optional[Union[int, Tuple[Optional[int], Optional[int]]]] = None,
    ) -> 'Rays':
        """Keep the rays of one multipath class or bounce count.

        ``bot=(1, None)`` keeps the rays with at least one bottom bounce,
        ``top=(0, 1)`` those with at most one surface bounce.

        Parameters
        ----------
        kind : {'direct', 'surface', 'bottom', 'both'}, optional
            The bounce class to keep. Default is None: every class.
        top : int or (int, int), optional
            Surface bounce count: exact, or a closed ``(lo, hi)`` range, ``None``
            an open end. Default is None: any count.
        bot : int or (int, int), optional
            Bottom bounce count, as ``top``. Default is None: any count.

        Returns
        -------
        Rays
            The rays kept, in order.

        Raises
        ------
        ConfigurationError
            An unknown ``kind``, a count neither an integer nor a pair, and rays
            that carry no bounce counts.
        """
        self._require_bounces('Rays.filter_by_bounces')
        pred = _bounce_predicate(kind, top, bot)
        return self.filter(
            lambda r: pred(int(r['n_top_bounces']), int(r['n_bot_bounces'])))

    def _require_bounces(self, who: str) -> None:
        """Refuse a bounce question on rays some of which carry no bounce
        counts (:func:`_refuse_no_bounces`)."""
        missing = sum(1 for ray in self.rays
                      if any(key not in ray for key in _BOUNCE_KEYS))
        if missing:
            _refuse_no_bounces(who, missing, len(self.rays), 'rays')

    def window(self, *, launch_angle_deg) -> 'Rays':
        """Keep the rays whose launch angle falls in an inclusive window.

        Parameters
        ----------
        launch_angle_deg : (float, float)
            ``(lo, hi)`` in degrees, inclusive; ``None`` leaves that end open, as
            on :meth:`~uacpy.Field.window`.

        Returns
        -------
        Rays
            The rays kept, in order; a ray without a launch angle is dropped.

        Raises
        ------
        ConfigurationError
            ``launch_angle_deg`` not a pair, or inverted.

        Warns
        -----
        FallbackWarning
            No ray carries a launch angle, so none is kept.
        """
        low, high = _window_pair('Rays.window', 'launch_angle_deg',
                                 launch_angle_deg)
        if self.rays and not any('launch_angle_deg' in r for r in self.rays):
            warnings.warn(
                "Rays.window: rays carry no launch angles, "
                "so the filter drops every ray. A .ray file read through "
                "uacpy.io.read_ray_file always supplies 'launch_angle_deg'; a "
                "hand-built Rays must set it per ray.",
                FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP,
            )
        def pred(ray):
            a = ray.get('launch_angle_deg')
            return (a is not None and (low is None or a >= low)
                    and (high is None or a <= high))
        return self.filter(pred)

    def first_n(self, n: int) -> 'Rays':
        """Keep the first ``n`` rays, in the order held.

        After :meth:`sorted_by_miss`, the ``n`` closest (:meth:`top_n_by_miss`); on
        an untouched fan, ordered by launch angle, one edge of it: slice a fan with
        :meth:`window`.

        Parameters
        ----------
        n : int
            How many rays to keep, at least 1, as ``Modes.first_n`` and
            :meth:`top_n_by_miss` take it.

        Returns
        -------
        Rays
            The rays kept.

        Raises
        ------
        ConfigurationError
            ``n`` not an integer or below 1.
        """
        return self._spawn(self.rays[:_count(n, 'Rays.first_n')])

    def _miss_distance_to(
        self, ray, target_range: float, target_depth: float,
    ) -> Tuple[float, int]:
        """Closest approach of the ray to a point, and the vertex index there.

        Measured to the polyline's SEGMENTS, not to its vertices
        (:func:`~uacpy.core.acoustics.polyline_miss_distance`). A ray that
        passes exactly through the receiver still has its nearest stored point
        half a step away, so a vertex-only distance reports the ray step
        rather than the miss. Measured on a flat 1500 m case at 40 kHz with a
        0.5 m step, the single-surface-bounce eigenray came back 0.188 m from
        a receiver it passes through, and a 10 cm
        :meth:`filter_by_miss_distance` therefore discarded it as a miss while
        keeping other classes whose vertices happened to fall closer. The
        floor tracked the step (1.0 m at the 30 m default), which is the
        signature of a sampling artefact rather than a real miss.

        The returned index is still a VERTEX index — the one nearest the
        closest approach — because :meth:`truncate_at_receiver` clips the
        polyline there.

        Ray polylines are required to carry ``r`` / ``z`` in **metres**
        (see :class:`Rays` docstring). The Bellhop reader in
        :mod:`uacpy.io.oalib_reader` already preserves Bellhop's native
        metres, so no unit-detection heuristic is needed here.
        """
        return polyline_miss_distance(ray.get('r', []), ray.get('z', []),
                                      target_range, target_depth)

    def distinct_paths(
        self,
        *,
        target_depth: Optional[float] = None,
        target_range: Optional[float] = None,
    ) -> 'Rays':
        """Keep one eigenray per physical path, the one passing closest to the target.

        A path is keyed by its bounce counts and whether it left the source
        downward; Bellhop's default beam writes both bracketing rays of a path.

        Parameters
        ----------
        target_depth : float, optional
            Target depth (m), keyword-only as on every miss helper. Default is
            None: the single receiver depth this result was built for.
        target_range : float, optional
            Target range (m). Default is None: the single receiver range.

        Returns
        -------
        Rays
            Closest first, each ray with its ``miss_distance``.

        Raises
        ------
        ConfigurationError
            A ray fan (``is_eigen`` false), whose rays sample a continuum: subset it
            with :meth:`window`; rays that carry no bounce counts; no target given
            where the receiver geometry is not one point.
        """
        if not self.is_eigen:
            raise ConfigurationError(
                "Rays.distinct_paths: this Rays is a ray fan, not an "
                "eigenray set — its rays sample a continuum rather than "
                "reaching the receiver, so there are no paths to collapse "
                "to. Run RunMode.EIGENRAYS, or subset the fan with "
                "window(launch_angle_deg=...)."
            )
        self._require_bounces('Rays.distinct_paths')
        seen = set()
        kept = []
        for ray in self.sorted_by_miss(target_range=target_range,
                                       target_depth=target_depth).rays:
            key = (ray['n_top_bounces'], ray['n_bot_bounces'],
                   ray['launch_angle_deg'] >= 0.0)
            if key not in seen:
                seen.add(key)
                kept.append(ray)
        return self._spawn(kept)

    def _resolve_target(
        self,
        target_range: Optional[float],
        target_depth: Optional[float],
    ) -> Tuple[float, float]:
        """Default target to the receiver context when this Rays was built
        from a single-point eigenray query."""
        if target_range is None:
            if self.receiver_ranges is None or len(self.receiver_ranges) != 1:
                raise ConfigurationError(
                    "Rays.miss-distance helpers: target_range must be "
                    "supplied unless this Rays carries a single-point "
                    "receiver context."
                )
            target_range = float(self.receiver_ranges[0])
        if target_depth is None:
            if self.receiver_depths is None or len(self.receiver_depths) != 1:
                raise ConfigurationError(
                    "Rays.miss-distance helpers: target_depth must be "
                    "supplied unless this Rays carries a single-point "
                    "receiver context."
                )
            target_depth = float(self.receiver_depths[0])
        return target_range, target_depth

    def filter_by_miss_distance(
        self,
        max_miss: float,
        *,
        target_depth: Optional[float] = None,
        target_range: Optional[float] = None,
    ) -> 'Rays':
        """Keep the rays whose closest approach to the target is at most ``max_miss``.

        Parameters
        ----------
        max_miss : float
            Largest miss distance (m) kept.
        target_depth : float, optional
            Target depth (m), keyword-only as on every miss helper. Default is
            None: the single receiver depth this result was built for.
        target_range : float, optional
            Target range (m). Default is None: the single receiver range.

        Returns
        -------
        Rays
            The rays kept, each with its ``miss_distance``.

        Raises
        ------
        ConfigurationError
            No target given where the receiver geometry is not one point.
        """
        tr, td = self._resolve_target(target_range, target_depth)
        kept = []
        for ray in self.rays:
            miss, _ = self._miss_distance_to(ray, tr, td)
            if miss <= max_miss:
                ray = dict(ray)
                ray['miss_distance'] = miss
                kept.append(ray)
        return self._spawn(kept)

    def sorted_by_miss(
        self,
        *,
        target_depth: Optional[float] = None,
        target_range: Optional[float] = None,
    ) -> 'Rays':
        """Sort the rays by ascending miss distance to the target.

        Compose with :meth:`first_n` to cap, or :meth:`truncate_at_receiver` to
        clip the polylines.

        Parameters
        ----------
        target_depth : float, optional
            Target depth (m), keyword-only as on every miss helper. Default is
            None: the single receiver depth this result was built for.
        target_range : float, optional
            Target range (m). Default is None: the single receiver range.

        Returns
        -------
        Rays
            Every ray, each with its ``miss_distance``.

        Raises
        ------
        ConfigurationError
            No target given where the receiver geometry is not one point.
        """
        tr, td = self._resolve_target(target_range, target_depth)
        scored = []
        for ray in self.rays:
            miss, _ = self._miss_distance_to(ray, tr, td)
            ray = dict(ray)
            ray['miss_distance'] = miss
            scored.append((miss, ray))
        scored.sort(key=lambda t: t[0])
        return self._spawn([r for _, r in scored])

    def top_n_by_miss(
        self,
        n: int,
        *,
        target_depth: Optional[float] = None,
        target_range: Optional[float] = None,
    ) -> 'Rays':
        """Keep the ``n`` rays passing closest to the target.

        ``sorted_by_miss(...).first_n(n)``.

        Parameters
        ----------
        n : int
            How many rays to keep, at least 1.
        target_depth : float, optional
            Target depth (m), keyword-only as on every miss helper. Default is
            None: the single receiver depth this result was built for.
        target_range : float, optional
            Target range (m). Default is None: the single receiver range.

        Returns
        -------
        Rays
            Closest first, each ray with its ``miss_distance``.

        Raises
        ------
        ConfigurationError
            ``n`` not an integer or below 1, and no target given where the
            receiver geometry is not one point.
        """
        n = _count(n, 'Rays.top_n_by_miss')
        return self.sorted_by_miss(
            target_range=target_range,
            target_depth=target_depth).first_n(n)

    def truncate_at_receiver(
        self,
        *,
        target_depth: Optional[float] = None,
        target_range: Optional[float] = None,
    ) -> 'Rays':
        """Clip each ray's polyline at its closest approach to the target.

        So that drawn eigenrays stop at the receiver instead of running on.

        Parameters
        ----------
        target_depth : float, optional
            Target depth (m), keyword-only as on every miss helper. Default is
            None: the single receiver depth this result was built for.
        target_range : float, optional
            Target range (m). Default is None: the single receiver range.

        Returns
        -------
        Rays
            Every ray, clipped, each with its ``miss_distance``.

        Raises
        ------
        ConfigurationError
            No target given where the receiver geometry is not one point.
        """
        tr, td = self._resolve_target(target_range, target_depth)
        clipped = []
        for ray in self.rays:
            miss, k = self._miss_distance_to(ray, tr, td)
            ray = dict(ray)
            ray['miss_distance'] = miss
            r = np.asarray(ray.get('r', []))
            z = np.asarray(ray.get('z', []))
            if k + 1 < len(r):
                ray['r'] = r[:k + 1]
                ray['z'] = z[:k + 1]
            clipped.append(ray)
        return self._spawn(clipped)

    def _spawn(self, rays: List[Any]) -> 'Rays':
        """Build a new ``Rays`` from a subset, preserving identification."""
        return Rays(
            rays=rays,
            is_eigen=self.is_eigen,
            receiver_depths=self.receiver_depths,
            receiver_ranges=self.receiver_ranges,
            **self.id_kwargs(),
        )
