"""The export protocol: one engine for every value-bearing type.

A type declares its arrays once, through two hooks:

* ``_payload()`` — ``name -> (array, dims, unit)``, the values it holds, the
  primary one first;
* ``_coords()`` — ``name -> (values, unit)`` for a dimension coordinate, or
  ``name -> (values, unit, dim)`` for an auxiliary coordinate along ``dim``;

and, where its data are a table, a third:

* ``_table()`` — ``column -> 1-D array``, one row per record.

:class:`Exportable` derives the rest from them, identically on every type:
:meth:`~Exportable.values` (read-only views), ``to_xarray`` /
``from_xarray`` (dimensions, coordinates and CF ``units``),
:meth:`~Exportable.to_netcdf` and :meth:`~Exportable.to_dataframe`. The npz
round trip is ``np.savez(path, **x.to_dict())`` read back with
``cls.from_dict(dict(np.load(path, allow_pickle=True)))``; there is no
separate save method.

**Load only npz files you wrote.** The nested records a ``to_dict`` holds
are stored as object arrays, so reading them back needs
``allow_pickle=True``, and unpickling runs whatever code the file carries.
For a file from elsewhere use the NetCDF route (``to_netcdf`` /
``from_netcdf``): JSON attributes and arrays, every class path checked by
``_resolve_class`` before anything is imported. Every ``allow_pickle=True``
sentence in the package points here.

The xarray and pandas imports are deferred to the call: both come with the
optional ``uacpy[xarray]`` extra.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from uacpy.core.exceptions import (ConfigurationError, FallbackWarning,
                                   FileFormatError, UACPYError)
from uacpy.core.provenance import DataProvenance
from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core._repr import FieldsRepr, unit_of

__all__ = ['Exportable', 'CarrierExport', 'read_only', 'encode_attrs',
           'decode_attrs', 'units_attrs', 'coordinate_attrs',
           'require_extra', 'FrozenList',
           'FrozenDict', 'saved_class_path']


def _with_article(name: str) -> str:
    """``'a Field'`` / ``'an Environment'``: a class name with its article."""
    return f"{'an' if name[:1] in 'AEIOU' else 'a'} {name}"


def read_only(array) -> np.ndarray:
    """A view of ``array`` that refuses writes; the stored array is untouched.

    ``np.asarray`` of the view still reads every value, and ``.copy()``
    gives a writeable array. A write through the view raises numpy's
    ``ValueError: assignment destination is read-only``.
    """
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


class _Frozen:
    """Refuses every in-place edit of a derived view: what it holds is
    rebuilt from the object it came from on each access, so an edit would
    change nothing there and must not look as if it had."""

    __slots__ = ()

    def _refuse(self, *args, **kwargs):
        raise TypeError(
            f"this {type(self).__name__} is a read-only view, rebuilt from its "
            f"result on every access; editing it would change nothing. Copy "
            f"it (list(...), dict(...)) to edit, or build a new result.")

    __setitem__ = __delitem__ = __iadd__ = __imul__ = __ior__ = _refuse
    append = extend = insert = pop = remove = clear = sort = reverse = _refuse
    popitem = setdefault = update = _refuse


class FrozenList(_Frozen, list):
    """A list that refuses in-place edits (see :class:`_Frozen`); a copy
    (``copy.copy``, pickle) is an ordinary list."""

    __slots__ = ()

    def __reduce__(self):
        return (list, (list(self),))


class FrozenDict(_Frozen, dict):
    """A dict that refuses in-place edits (see :class:`_Frozen`); a copy
    is an ordinary dict."""

    __slots__ = ()

    def __reduce__(self):
        return (dict, (dict(self),))


def require_extra(module: str, who: str):
    """Import ``module`` (``'xarray'`` or ``'pandas'``) or raise a
    ConfigurationError naming the extra that provides it."""
    try:
        if module == 'xarray':
            import xarray
            return xarray
        import pandas
        return pandas
    except ImportError as exc:
        raise ConfigurationError(
            f"{who}: {module} is not installed.",
            remediation="pip install 'uacpy[xarray]'") from exc


def encode_attrs(entries: Mapping[str, Any], attrs: Dict[str, Any], *,
                 skip: Iterable[str] = (), who: str) -> None:
    """Write every entry of ``entries`` a NetCDF attribute can hold into
    ``attrs``.

    A string, number, bool or real numeric array goes in as itself; a
    complex number or array as a ``<key>_real`` / ``<key>_imag`` pair named
    in ``attrs['complex_attrs']``; a tuple or list of numbers as a real array
    named in ``attrs['tuple_attrs']``; a list or tuple of strings (one file
    path per source depth, say) as a JSON string named in
    ``attrs['string_list_attrs']``. :func:`decode_attrs` restores all
    four, a string sequence as a list. Keys already in ``attrs``, keys in
    ``skip`` and ``None`` values
    are passed over. Any other entry (a dict, an array of more than one
    dimension) is left out, with a warning that names it and ``who``.
    """
    skip = set(skip)
    complex_keys, tuple_keys, string_keys, dropped = [], [], [], []
    for key, value in entries.items():
        if key in attrs or key in skip or value is None:
            continue
        if isinstance(value, (str, bool, int, float, np.integer,
                              np.floating)):
            attrs[key] = value
            continue
        if (isinstance(value, (list, tuple)) and value
                and all(isinstance(v, str) for v in value)):
            attrs[key] = json.dumps(list(value))
            string_keys.append(key)
            continue
        numbers = None
        if isinstance(value, (np.ndarray, list, tuple, complex,
                              np.complexfloating)):
            try:
                numbers = np.asarray(value)
            except ValueError:          # a ragged list
                numbers = None
        if numbers is None or numbers.dtype.kind not in 'biufc' \
                or numbers.ndim > 1:
            dropped.append(key)
        elif numbers.dtype.kind == 'c':
            attrs[f'{key}_real'] = numbers.real.astype(float)
            attrs[f'{key}_imag'] = numbers.imag.astype(float)
            complex_keys.append(key)
        elif isinstance(value, (list, tuple)):
            attrs[key] = numbers.astype(float)
            tuple_keys.append(key)
        else:
            attrs[key] = value
    if complex_keys:
        attrs['complex_attrs'] = ','.join(complex_keys)
    if tuple_keys:
        attrs['tuple_attrs'] = ','.join(tuple_keys)
    if string_keys:
        attrs['string_list_attrs'] = ','.join(string_keys)
    if dropped:
        warnings.warn(
            f"{who}: metadata {sorted(dropped)} cannot be held "
            f"in a NetCDF attribute and is left out of the xarray object; "
            f"read it from the {who.split('.')[0]}'s metadata before writing.",
            FallbackWarning, skip_file_prefixes=USER_FRAME_SKIP)


def _attr_names(listing) -> List[str]:
    """The keys a ``complex_attrs`` / ``tuple_attrs`` /
    ``string_list_attrs`` attr names."""
    return [name for name in str(listing or '').split(',') if name]


def decode_attrs(attrs: Mapping[str, Any],
                 reserved: Iterable[str] = ()) -> Dict[str, Any]:
    """The entries :func:`encode_attrs` wrote, back as a plain dict: every
    attr outside ``reserved`` and the three listing attrs, with the complex
    pairs joined, the tuple entries made tuples again and the string
    sequences lists again."""
    reserved = set(reserved) | {'complex_attrs', 'tuple_attrs',
                                'string_list_attrs'}
    out = {k: v for k, v in attrs.items() if k not in reserved}
    restore_bool_attrs(out)
    for key in _attr_names(attrs.get('complex_attrs')):
        real = out.pop(f'{key}_real')
        imag = out.pop(f'{key}_imag')
        value = np.asarray(real, dtype=float) + 1j * np.asarray(
            imag, dtype=float)
        out[key] = complex(value) if value.ndim == 0 else value
    for key in _attr_names(attrs.get('tuple_attrs')):
        out[key] = tuple(float(x) for x in np.atleast_1d(out[key]))
    for key in _attr_names(attrs.get('string_list_attrs')):
        out[key] = json.loads(out[key])
    return out


def units_attrs(unit: Optional[str]) -> Dict[str, str]:
    """``{'units': unit}``, CF's attribute, or ``{}`` for a unitless entry."""
    return {'units': unit} if unit else {}


#: The CF attributes an exported coordinate carries beside its ``units``, by
#: coordinate name (external: CF Conventions 1.11, §3.1 ``long_name``; §4.3,
#: a vertical coordinate in units of length states the direction its values
#: grow in ``positive``; §4, ``axis='Z'`` marks it vertical). uacpy's depth
#: grows downward from z = 0.
COORDINATE_CF_ATTRS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    'depth': MappingProxyType({'long_name': 'depth', 'positive': 'down',
                               'axis': 'Z'}),
    'range': MappingProxyType({'long_name': 'horizontal range'}),
    'frequency': MappingProxyType({'long_name': 'frequency'}),
})


def coordinate_attrs(name: str, unit: Optional[str]) -> Dict[str, str]:
    """The attributes of exported coordinate ``name``: its CF ``units``
    (:func:`units_attrs`) and the CF attributes :data:`COORDINATE_CF_ATTRS`
    gives that name."""
    return {**units_attrs(unit), **COORDINATE_CF_ATTRS.get(str(name), {})}


class Exportable:
    """The derived half of the export protocol (see the module docstring).

    A subclass implements ``_payload`` and, where it has axes, ``_coords``;
    a tabular one implements ``_table``. ``to_xarray`` builds an
    ``xarray.Dataset`` with one data variable per payload entry; a type that
    exports a single ``DataArray`` overrides it. ``_export_attrs`` and
    ``_from_export`` connect the generic xarray round trip to the type's
    identity and constructor.
    """

    #: A sentence a gridded type adds to its ``to_dataframe`` refusal (a
    #: Field: its dB table).
    _TABLE_HINT = ''

    #: The CF attributes a payload variable carries beside its ``units``
    #: (its ``long_name``, a CF ``standard_name`` where one names it), by
    #: payload name.
    _PAYLOAD_ATTRS: Mapping[str, Mapping[str, str]] = MappingProxyType({})

    def _payload(self) -> Dict[str, Tuple[np.ndarray, Tuple[str, ...], str]]:
        raise NotImplementedError

    def _coords(self) -> Dict[str, Tuple]:
        return {}

    def _table(self) -> Optional[Dict[str, np.ndarray]]:
        return None

    def _table_units(self) -> Dict[str, str]:
        """The unit of each ``_table`` column that states one: the payload's
        and the coordinates' units under the same name, then the record's
        ``_REPR_UNITS``, then the unit the name itself states
        (:func:`~uacpy.core._repr.unit_of`). A type whose columns are named
        otherwise adds its own."""
        units = {name: unit_of(name) for name in (self._table() or {})}
        units.update(getattr(self, '_REPR_UNITS', {}) or {})
        units.update({name: entry[1] or ''
                      for name, entry in self._coords().items()})
        units.update({name: unit or ''
                      for name, (_, _, unit) in self._payload().items()})
        return units

    def _export_attrs(self) -> Dict[str, Any]:
        return {}

    # ── values ────────────────────────────────────────────────────────

    def values(self, name: Optional[str] = None) -> np.ndarray:
        """A read-only view of the primary payload, or of the one named.

        A write through the view raises, so the stored array cannot be
        changed by accident. ``.copy()`` gives a writeable array.

        Parameters
        ----------
        name : str, optional
            A data variable :meth:`to_xarray` writes (a ``Bathymetry``'s
            ``'depth'``, where ``to_dict`` writes the constructor field
            ``depths``). Default is None: the primary payload.

        Returns
        -------
        numpy.ndarray
            The read-only view.

        Raises
        ------
        ConfigurationError
            A type that holds no array payload; a ``name`` it does not hold,
            the refusal listing those it holds.
        """
        payload = self._payload()
        if not payload:
            raise ConfigurationError(
                f"{type(self).__name__}.values: "
                f"{_with_article(type(self).__name__)} holds no array "
                f"payload; its fields are attributes.",
                remediation="Read the attribute you need directly, or "
                            "to_dict() for every field.")
        if name is None:
            name = next(iter(payload))
        elif name not in payload:
            raise ConfigurationError(
                f"{type(self).__name__}.values: no payload {name!r}; this "
                f"type holds {list(payload)}.")
        return read_only(payload[name][0])

    # ── tabular export ────────────────────────────────────────────────

    def to_dataframe(self):
        """The data as a ``pandas.DataFrame``, one row per record.

        For the types whose data are a table; it needs the optional extra
        ``uacpy[xarray]``.

        Returns
        -------
        pandas.DataFrame
            The table. ``attrs['units']`` maps every column to its unit, the
            units :meth:`to_xarray` writes as CF ``units`` (``''`` for a
            count, a label or a dimensionless quantity), so a table saved to
            CSV can carry them along.

        Raises
        ------
        ConfigurationError
            A type whose data are gridded rather than tabular (its labelled
            form is ``to_xarray``), or one that holds no data values (an
            ``Environment``, a ``Source``, a ``Receiver``: its fields are in
            ``to_dict``); pandas not installed.
        """
        who = f"{type(self).__name__}.to_dataframe"
        table = self._table()
        if table is None and not self._payload():
            raise ConfigurationError(
                f"{who}: {_with_article(type(self).__name__)} holds no "
                f"data values, so there is no table to give; its fields are "
                f"attributes.",
                remediation="Use to_dict() for its fields (a Receiver's "
                            "grid() gives the depth and range of every "
                            "receiver); a carrier it holds may give its own "
                            "table (env.bottom.to_dataframe()).")
        if table is None:
            raise ConfigurationError(
                f"{who}: {_with_article(type(self).__name__)} is gridded, "
                f"not a table.",
                remediation="Use to_xarray() for the labelled form; "
                            "to_xarray().to_dataframe() flattens it."
                            + self._TABLE_HINT)
        pandas = require_extra('pandas', who)
        frame = pandas.DataFrame(table)
        units = self._table_units()
        frame.attrs['units'] = {column: units.get(column, '')
                                for column in frame.columns}
        return frame

    # ── labelled export ───────────────────────────────────────────────

    def to_xarray(self):
        """Convert the object to an ``xarray.Dataset``.

        It needs the optional extra ``uacpy[xarray]``. :meth:`from_xarray`
        reads it back.

        Returns
        -------
        xarray.Dataset
            One data variable per payload entry on its named dimensions,
            every coordinate on its axis, and each carrying its unit as the
            CF ``units`` attribute (a depth axis also ``positive='down'``,
            ``axis='Z'``). ``attrs`` hold the identity and the metadata a
            NetCDF attribute can hold.

        Raises
        ------
        ConfigurationError
            xarray not installed.
        """
        xarray = require_extra('xarray', f"{type(self).__name__}.to_xarray")
        data_vars = {name: (dims, np.asarray(array),
                            {**units_attrs(unit),
                             **self._PAYLOAD_ATTRS.get(name, {})})
                     for name, (array, dims, unit) in self._payload().items()}
        coords = {}
        for name, entry in self._coords().items():
            values, unit = entry[0], entry[1]
            dim = entry[2] if len(entry) > 2 else name
            coords[name] = (dim, np.asarray(values),
                            coordinate_attrs(name, unit))
        return xarray.Dataset(data_vars, coords=coords,
                              attrs=self._export_attrs())

    @classmethod
    def from_xarray(cls, obj):
        """Build an object of this class from what :meth:`to_xarray` writes.

        Parameters
        ----------
        obj : xarray.Dataset
            What :meth:`to_xarray` writes, or what ``xarray.open_dataset``
            reads back from a NetCDF file (its complex values joined back).

        Returns
        -------
        object
            Of this class.
        """
        obj = join_complex(obj)
        arrays = {name: np.asarray(obj[name].values) for name in obj.data_vars}
        arrays.update({name: np.asarray(c.values)
                       for name, c in obj.coords.items()})
        return cls._from_export(arrays, dict(obj.attrs))

    @classmethod
    def _from_export(cls, arrays: Dict[str, np.ndarray],
                     attrs: Dict[str, Any]):
        raise NotImplementedError

    def to_netcdf(self, path, *, global_attrs=None, **kwargs) -> None:
        """Write :meth:`to_xarray` to a NetCDF file.

        A complex payload or coordinate is written as its real and imaginary
        parts on a trailing ``_pfnc_complex`` dimension (index 0 the real
        part, 1 the imaginary), which every backend writes and any netCDF
        reader opens: ``netCDF4.Dataset(path, auto_complex=True)``
        (netCDF4 >= 1.7) reads it back as complex.

        Parameters
        ----------
        path : str or path-like
            The file to write.
        global_attrs : dict, optional
            The file's global attributes (``{'title': ..., 'institution':
            ...}``), which :meth:`from_netcdf` passes over. Default is None.
        **kwargs
            Passed to xarray's ``to_netcdf``.

        Raises
        ------
        ConfigurationError
            ``global_attrs`` not a dict, a name empty, ``uacpy_``-prefixed,
            an ACDD attribute uacpy writes or one the object's record
            already holds, a value NetCDF cannot hold; xarray not installed.
        """
        obj = self.to_xarray()
        given = checked_global_attrs(global_attrs,
                                     f"{type(self).__name__}.to_netcdf")
        refuse_global_attrs_held(given, obj.attrs,
                                 f"{type(self).__name__}.to_netcdf")
        if given:
            obj.attrs.update(given)
            obj.attrs[GLOBAL_ATTRS_LIST] = json.dumps(list(given))
        write_netcdf(obj, path, **kwargs)

    @classmethod
    def from_netcdf(cls, path, **kwargs):
        """Read the object :meth:`to_netcdf` wrote to ``path``.

        :meth:`from_xarray` of the file, its numeric and boolean attributes
        restored as Python scalars and its global attributes passed over.

        Parameters
        ----------
        path : str or path-like
            The file to read.
        **kwargs
            Passed to ``xarray.open_dataset``.

        Returns
        -------
        object
            Of this class.

        Raises
        ------
        ConfigurationError
            Without a code: xarray not installed, and the refusals of
            :meth:`from_xarray` (a field the file neither holds nor lists).
        """
        xarray = require_extra('xarray', f"{cls.__name__}.from_netcdf")
        with xarray.open_dataset(path, **kwargs) as dataset:
            dataset = dataset.load()
        # A netCDF reader hands a number back as a numpy scalar, a boolean
        # as the int8 portable_attrs wrote; the object held Python ones. The
        # user's global attributes describe the file, not the object.
        dataset.attrs.update({key: value.item()
                              for key, value in dataset.attrs.items()
                              if isinstance(value, np.generic)})
        restore_bool_attrs(dataset.attrs)
        take_global_attrs(dataset.attrs, record_at_root=True)
        return cls.from_xarray(dataset)


def write_netcdf(obj, path, **kwargs) -> None:
    """Write the xarray ``obj`` (a Dataset or a DataArray) to a NetCDF file
    at ``path``: what every ``to_netcdf`` of the export protocol does.

    Boolean attributes (a Field's ``coherent``) are written as ``int8``
    and listed in ``uacpy_bool_attrs`` (:func:`portable_attrs`), and
    complex values as real and imaginary parts on a trailing
    :data:`COMPLEX_DIM` (:func:`split_complex`): both what every
    backend stores and any netCDF reader opens, so no backend is
    special to a complex result. A coordinate variable is written with no
    ``_FillValue`` (:func:`_coordinate_encoding`). ``kwargs`` go to
    xarray's ``to_netcdf``.
    """
    obj = split_complex(portable_attrs(obj))
    obj.to_netcdf(path, **_coordinate_encoding(obj, kwargs))


def _coordinate_encoding(obj, kwargs) -> Dict[str, Any]:
    """``kwargs`` with an ``encoding`` that writes every coordinate variable
    of ``obj`` (a coordinate on its own one dimension) without a
    ``_FillValue``, an ``encoding`` the caller gives winning per variable:
    xarray writes a NaN ``_FillValue`` on a float variable by default, and
    CF 1.11 §2.5.1 (external) allows no missing data in a coordinate
    variable."""
    encoding = {name: {'_FillValue': None}
                for name, coord in obj.coords.items()
                if coord.dims == (name,)}
    encoding.update(kwargs.get('encoding') or {})
    return {**kwargs, 'encoding': encoding}


def write_netcdf_groups(parts, path, *, global_attrs=None, user_attrs=None,
                        who='to_netcdf', **kwargs) -> None:
    """Write several xarray objects to one NetCDF file at ``path``: each of
    ``parts`` is ``(group, obj)``, ``group`` ``None`` for the file's root
    (written first) or a ``/``-separated group path, each written as
    :func:`write_netcdf` writes one. ``global_attrs`` (the
    :func:`acdd_attrs`) are written as the file's global attributes: added
    to the root Dataset's own, or, for a root DataArray, to the
    one-variable Dataset that holds it (the variable keeps its attributes,
    so ``xarray.open_dataarray`` and ``from_netcdf`` read the same
    DataArray back). A ``Conventions`` the root already holds is kept,
    the global one appended by its own separator when it does not list it
    (:func:`with_convention`). ``user_attrs`` (what
    :func:`checked_global_attrs` returns) are the user's global attributes,
    written beside them and named in the root's :data:`GLOBAL_ATTRS_LIST`;
    one the root already holds is refused (:func:`refuse_global_attrs_held`,
    naming ``who``), and a ``Conventions`` among them is the list the ACDD
    name is appended to."""
    parts = [(group, split_complex(portable_attrs(obj)))
             for group, obj in parts]
    global_attrs = dict(global_attrs or {})
    user_attrs = dict(user_attrs or {})
    if global_attrs or user_attrs:
        group, root = parts[0]
        if not hasattr(root, 'data_vars'):
            root = root.to_dataset(
                name=('__xarray_dataarray_variable__' if root.name is None
                      else root.name))
        refuse_global_attrs_held(user_attrs, root.attrs, who)
        held = user_attrs.get('Conventions', root.attrs.get('Conventions'))
        if held and 'Conventions' in global_attrs:
            global_attrs = {**global_attrs, 'Conventions': with_convention(
                held, global_attrs['Conventions'])}
        root.attrs.update({**user_attrs, **global_attrs})
        if user_attrs:
            root.attrs[GLOBAL_ATTRS_LIST] = json.dumps(list(user_attrs))
        parts[0] = (group, root)
    for i, (group, obj) in enumerate(parts):
        obj.to_netcdf(path, mode='w' if i == 0 else 'a', group=group,
                      **_coordinate_encoding(obj, kwargs))


# ── discovery attributes of a NetCDF file ──────────────────────────────────

#: The ACDD 1.3 global attributes :func:`acdd_attrs` writes (external:
#: Attribute Convention for Data Discovery 1.3, ESIP). uacpy's readers pass
#: them over and read the values they describe from the file's own uacpy
#: record.
ACDD_ATTRS = ('geospatial_lat_min', 'geospatial_lat_max',
              'geospatial_lon_min', 'geospatial_lon_max',
              'geospatial_lat_units', 'geospatial_lon_units',
              'time_coverage_start', 'Conventions')

#: The ``Conventions`` value of a file that writes ACDD attributes: ACDD 1.3
#: asks a file following it to name ``'ACDD-1.3'`` there (external: ACDD
#: 1.3, ``Conventions``).
ACDD_CONVENTION = 'ACDD-1.3'


def _convention_pieces(value) -> Tuple[List[str], str]:
    """``(pieces, separator)`` of a ``Conventions`` value: its convention
    names as written alternating with the separators between them, so
    ``''.join(pieces)`` is the value (outer blanks trimmed), and the
    separator a name appended to it takes. A value holding any comma is a
    comma-separated list, any other a blank-separated one (external: CF
    1.11 §2.6.1, "a list of the convention names separated by blank space
    (recommended) or commas", "If the string contains any commas, it is
    assumed to be a comma-separated list"; ACDD 1.3, ``Conventions``: "A
    comma-separated list"). A comma list and a single name take ``', '``,
    which both texts read as a list; a blank list of two names or more
    keeps its blank."""
    text = '' if value is None else str(value).strip()
    if ',' in text:
        return re.split(r'(,)', text), ', '
    pieces = re.split(r'(\s+)', text) if text else []
    return pieces, (' ' if len(pieces) > 1 else ', ')


def convention_tokens(value) -> List[str]:
    """The convention names a ``Conventions`` value lists
    (:func:`_convention_pieces`); ``[]`` for none."""
    pieces, _ = _convention_pieces(value)
    return [piece.strip() for piece in pieces[0::2] if piece.strip()]


def with_convention(value, name: str) -> str:
    """``value`` listing ``name``: as it is when it lists it already, else
    with ``name`` appended by the value's own separator (``', '`` after a
    comma list or a single name, ``' '`` after a blank list of two names
    or more); ``name`` alone when ``value`` lists nothing."""
    names = convention_tokens(value)
    if not names:
        return name
    if name in names:
        return str(value)
    pieces, separator = _convention_pieces(value)
    return ''.join(pieces) + separator + name


def without_convention(value, name: str) -> Optional[str]:
    """``value`` with ``name`` taken out of its list and every other name
    and separator kept as written: :func:`with_convention` undone.
    ``None`` when nothing else is listed."""
    pieces, _ = _convention_pieces(value)
    kept: List[str] = []
    for i, piece in enumerate(pieces[0::2]):
        if piece.strip() == name:
            continue
        if kept:
            kept.append(pieces[2 * i - 1])
        kept.append(piece)
    return ''.join(kept).strip() or None


#: The metadata key under which a result holds its file's global
#: attributes: what ``to_netcdf`` writes at the file's root beside the ACDD
#: ones (with its ``global_attrs=``), and what ``from_netcdf`` reads back
#: there.
GLOBAL_ATTRS_KEY = 'global_attrs'

#: The root attribute that lists, as JSON, the names of the user's global
#: attributes a file holds, which a root that is itself a result's record
#: (an Arrivals' Dataset) tells from its own attributes by.
GLOBAL_ATTRS_LIST = 'uacpy_global_attrs'


def checked_global_attrs(global_attrs, who) -> Dict[str, Any]:
    """``global_attrs`` as the dict of global attributes a NetCDF file's root
    takes, ``{}`` for ``None``. Refused (:class:`ConfigurationError`): a
    value that is not a mapping; a name that is not a non-empty string, or
    one uacpy writes at the root itself — an ACDD attribute of the site and
    date (:data:`ACDD_ATTRS` but ``Conventions``, written from the
    ``location``, ``transect`` and ``date``) or a ``uacpy_`` record; a value
    other than text, a number, or a 1-D sequence of real numbers or of text
    (a list of text, such as a catalogue's string-array attribute, kept as
    a list; a boolean
    is refused: NetCDF holds none). ``Conventions`` is the user's list, the
    ACDD name appended to it when the file states the site or date."""
    if global_attrs is None:
        return {}
    if not isinstance(global_attrs, Mapping):
        raise ConfigurationError(
            f"{who}: global_attrs must be a dict of attribute names to "
            f"values; got {type(global_attrs).__name__}.",
            remediation="Pass global_attrs={'title': ..., "
                        "'institution': ...}.")
    out: Dict[str, Any] = {}
    for name, value in global_attrs.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError(
                f"{who}: global_attrs names must be non-empty strings; got "
                f"{name!r}.")
        if name in ACDD_ATTRS and name != 'Conventions':
            raise ConfigurationError(
                f"{who}: global_attrs[{name!r}] is an ACDD attribute uacpy "
                f"writes itself, from a result's or an environment's "
                f"location, transect and date.",
                remediation="Set the location, transect or date (the "
                            "geospatial_* and time_coverage_start "
                            "attributes are written from them), and drop "
                            f"{name!r} from global_attrs.")
        if name.startswith('uacpy_'):
            raise ConfigurationError(
                f"{who}: global_attrs[{name!r}] takes the uacpy_ prefix of "
                f"the records uacpy writes in the file.",
                remediation="Name the attribute without the uacpy_ prefix.")
        if isinstance(value, str):
            out[name] = value
            continue
        if isinstance(value, (int, float, np.integer, np.floating)) \
                and not isinstance(value, (bool, np.bool_)):
            out[name] = value
            continue
        sequence = isinstance(value, (list, tuple, np.ndarray))
        if (sequence and np.ndim(value) == 1 and len(value)
                and all(isinstance(v, str) for v in value)):
            # A string-array attribute (netCDF4's setncattr_string), which
            # xarray writes from a list on either backend.
            out[name] = [str(v) for v in value]
            continue
        array = np.asarray(value) if sequence else None
        if (array is None or array.ndim != 1 or array.size == 0
                or array.dtype.kind not in 'iuf'):
            raise ConfigurationError(
                f"{who}: global_attrs[{name!r}] = {value!r} is not what a "
                f"NetCDF attribute holds.",
                remediation="Give text, a number, or a list of real numbers "
                            "or of text (a boolean as 0 or 1).")
        out[name] = array
    return out


def refuse_global_attrs_held(given, held, who) -> None:
    """Refuse a global attribute of ``given`` that the root's own attributes
    ``held`` (a result's record at the root: its identity and metadata)
    already hold, naming it: two values for one attribute. A
    ``Conventions`` listing the same names as the held one is the same
    value."""
    clash = [name for name in given if name in held
             and not (name == 'Conventions'
                      and convention_tokens(given[name])
                      == convention_tokens(held[name]))]
    if clash:
        raise ConfigurationError(
            f"{who}: global_attrs names {clash}, which the file's root "
            f"already holds from the object's own record (its identity or "
            f"metadata).",
            remediation="Keep one of the two: drop the name from "
                        "global_attrs, or from the result's metadata.")


def take_global_attrs(attrs, *, record_at_root: bool) -> Dict[str, Any]:
    """The user's global attributes of a file, taken out of its root
    ``attrs``: those the root's :data:`GLOBAL_ATTRS_LIST` names, and, when
    the root holds no record of its own (``record_at_root`` False: a Field's
    file, whose record is its variable's), every attribute but the ACDD ones
    and the ``uacpy_`` records — one a catalogue added after writing
    included. ``Conventions`` comes without the ACDD name, and only when it
    lists another."""
    listed = attrs.pop(GLOBAL_ATTRS_LIST, None)
    names = [] if not listed else list(json.loads(listed))
    if not record_at_root:
        names += [name for name in attrs
                  if name not in names and not name.startswith('uacpy_')
                  and (name not in ACDD_ATTRS or name == 'Conventions')]
    out: Dict[str, Any] = {}
    for name in names:
        if name not in attrs:
            continue
        value = attrs.pop(name)
        if name == 'Conventions':
            value = without_convention(value, ACDD_CONVENTION)
            if value is None:
                continue
        out[name] = value
    return out


def acdd_attrs(location=None, transect=None, date=None, *,
               sites=()) -> Dict[str, Any]:
    """The ACDD 1.3 global attributes (external: Attribute Convention for
    Data Discovery 1.3, ESIP) that say, to any NetCDF reader, where and when
    the data of a file are:

    * ``geospatial_lat_min`` / ``geospatial_lat_max`` (with
      ``geospatial_lat_units='degrees_north'``) and ``geospatial_lon_min`` /
      ``geospatial_lon_max`` (with ``geospatial_lon_units='degrees_east'``,
      in [-180, 180)): the box that holds ``location`` and the end points
      of ``transect`` — and those of every further ``(location, transect)``
      pair of ``sites``, the slabs of a stack over several sites — its
      longitudes the narrowest arc holding all of them
      from its west end (``geospatial_lon_min``) to its east end, so
      ``geospatial_lon_min`` > ``geospatial_lon_max`` when that arc crosses
      the antimeridian;
    * ``time_coverage_start``: ``date`` (a :class:`datetime.date`) as ISO
      8601 text, ``'2026-06-14'``;
    * ``Conventions``: :data:`ACDD_CONVENTION`, with any of the above.

    Each is written only when its value exists, so the result is ``{}``
    when none does."""
    from uacpy.core.geo import normalize_lon
    attrs: Dict[str, Any] = {}
    points = [point for site, path in ((location, transect), *sites)
              for point in (site, *(path or ())) if point is not None]
    if points:
        lats = [float(lat) for lat, _ in points]
        # A longitude already in [-180, 180) is kept as given: the wrap's
        # arithmetic would move it by a rounding error.
        lons = sorted({float(lon) if -180.0 <= float(lon) < 180.0
                       else normalize_lon(float(lon)) for _, lon in points})
        # The arc that holds every longitude leaves out the widest gap
        # between neighbouring ones, the gap across ±180° included: its west
        # end is the longitude after that gap, its east end the one before.
        gaps = [(lons[(i + 1) % len(lons)] - lons[i]) % 360.0
                for i in range(len(lons))]
        widest = int(np.argmax(gaps))
        attrs.update(
            geospatial_lat_min=min(lats), geospatial_lat_max=max(lats),
            geospatial_lon_min=lons[(widest + 1) % len(lons)],
            geospatial_lon_max=lons[widest],
            geospatial_lat_units='degrees_north',
            geospatial_lon_units='degrees_east')
    if date is not None:
        attrs['time_coverage_start'] = date.isoformat()
    if attrs:
        attrs['Conventions'] = ACDD_CONVENTION
    return attrs


def complex_netcdf_backend():
    """The NetCDF backend that reads a file holding complex values
    natively (h5netcdf's ``invalid_netcdf``, netCDF4's compound type):
    ``'h5netcdf'`` when it can write (h5netcdf and its h5py backend are
    both installed; h5netcdf does not require h5py), else
    ``'netcdf4'`` when netCDF4 1.7.1 or later is, else ``None``. A file
    this package writes needs none (:func:`split_complex`)."""
    import importlib.metadata
    import importlib.util
    if (importlib.util.find_spec('h5netcdf') is not None
            and importlib.util.find_spec('h5py') is not None):
        return 'h5netcdf'
    if importlib.util.find_spec('netCDF4') is not None:
        try:
            version = importlib.metadata.version('netCDF4')
        except importlib.metadata.PackageNotFoundError:
            return None
        parts = tuple(int(p) for p in version.split('.')[:3]
                      if p.isdigit())
        if parts >= (1, 7, 1):
            return 'netcdf4'
    return None


def refuse_complex_without_backend(who: str, name: str) -> None:
    """Refuse ``name``'s natively stored complex values for want of a
    backend that reads them (:func:`complex_netcdf_backend` found
    none)."""
    raise ConfigurationError(
        f"{who}: {name!r} holds complex values, and neither h5netcdf nor "
        f"netCDF4 1.7.1 or later, the backends that read them as stored, "
        f"is installed.",
        remediation="pip install h5netcdf h5py — or install netCDF4 1.7.1 or "
                    "later, whose compound type holds complex values.")


def untagged_array(array) -> bool:
    """Whether the xarray DataArray ``array`` carries neither a ``kind`` nor
    a ``units`` attribute, so nothing in it says what its numbers are
    (``Field.to_xarray`` writes both)."""
    return 'kind' not in array.attrs and 'units' not in array.attrs


def netcdf_holding(dataset) -> Tuple[str, str]:
    """``(what, reader)``: what the root ``dataset`` of a NetCDF file holds
    and the call that reads it back, for the refusal a reader of another
    class gives when it is handed the file.

    A result names its class (``uacpy_class``, on the dataset or on its one
    array) and reads back with ``Result.from_netcdf``; a carrier keeps its
    fields as JSON (``uacpy_fields``, whose ``'__class__'`` names it) and
    reads back with its own ``from_netcdf``; a signal result
    lists its fields (``uacpy_result_fields``) and reads back with its
    class's ``from_netcdf``. One array naming no class is a Field as
    ``Field.to_xarray`` and xarray alone write it, unless it carries neither
    a ``kind`` nor a ``units`` attribute (:func:`untagged_array`): then
    nothing says what it holds, and the user states it."""
    attrs = dict(dataset.attrs)
    variables = [str(name) for name in dataset.data_vars]
    if len(variables) == 1 and 'uacpy_class' not in attrs:
        attrs.update({k: v for k, v in dataset[variables[0]].attrs.items()
                      if k == 'uacpy_class'})
    if 'uacpy_class' in attrs:
        name = str(attrs['uacpy_class']).rpartition('.')[2]
        return (_with_article(name),
                f"{name}.from_netcdf(path), or Result.from_netcdf(path)")
    if CarrierExport._FIELDS_ATTR in attrs:
        try:
            saved = json.loads(attrs[CarrierExport._FIELDS_ATTR])
            path = saved.get('__class__') if isinstance(saved, dict) else None
        except (TypeError, ValueError):
            path = None
        name = str(path or 'carrier').rpartition('.')[2]
        if name == 'carrier':
            return "a carrier", "the from_netcdf of the class that wrote it"
        return _with_article(name), f"{name}.from_netcdf(path)"
    if 'uacpy_result_fields' in attrs:
        return (f"a signal result (fields {attrs['uacpy_result_fields']})",
                "the from_netcdf(path) of its class")
    if not variables:
        return ("no data variable",
                "the reader of the class that wrote it, if it is the file "
                "meant")
    if len(variables) == 1:
        dims = [str(d) for d in dataset[variables[0]].dims]
        if untagged_array(dataset[variables[0]]):
            return (f"one array, {variables[0]!r} over {dims}, naming no "
                    f"class and carrying neither a 'kind' nor a 'units' "
                    f"attribute, so nothing says what its numbers are",
                    "Field.from_xarray(da) once its attributes say what it "
                    "is (da = xarray.open_dataarray(path); "
                    "da.attrs.update(kind='pressure', units='dB')), or build "
                    "Field(data=..., coords=..., kind=..., unit=...)")
        return (f"one array, {variables[0]!r} over {dims}, naming no class "
                f"(a Field as Field.to_xarray writes it)",
                "Field.from_netcdf(path), or Result.from_netcdf(path)")
    return (f"variables {variables} naming no uacpy class",
            "the from_netcdf or from_xarray of the class that wrote it")


# ── complex values in a netCDF file ────────────────────────────────────────

#: The trailing dimension a complex variable is written on: its real and
#: imaginary parts, in that order. The name is the nc-complex convention's,
#: which netCDF4 1.7 with ``auto_complex=True`` reads back as complex itself.
COMPLEX_DIM = '_pfnc_complex'


def _stacked(values) -> np.ndarray:
    """``values`` as ``(..., 2)`` real: the real part, then the imaginary."""
    values = np.asarray(values)
    return np.stack([values.real, values.imag], axis=-1)


def _joined(values) -> np.ndarray:
    """The complex array a ``(..., 2)`` real/imaginary pair holds, each part
    assigned as stored (so a NaN in one part leaves the other as it was)."""
    values = np.asarray(values)
    out = np.empty(values.shape[:-1],
                   dtype=np.result_type(values.dtype, np.complex64))
    out.real = values[..., 0]
    out.imag = values[..., 1]
    return out


def _is_split(variable) -> bool:
    return bool(variable.dims) and variable.dims[-1] == COMPLEX_DIM \
        and variable.shape[-1] == 2


def split_complex(obj):
    """``obj`` (a Dataset or a DataArray) with each complex variable and
    non-index coordinate as a real one on a trailing :data:`COMPLEX_DIM` of
    length 2, so every netCDF backend stores it and any netCDF reader opens
    it; ``obj`` itself when nothing is complex. :func:`join_complex` undoes
    it exactly."""
    if hasattr(obj, 'data_vars'):
        out = obj
        for name, variable in obj.variables.items():
            if np.iscomplexobj(variable.values):
                entry = (variable.dims + (COMPLEX_DIM,),
                         _stacked(variable.values), dict(variable.attrs))
                out = (out.assign_coords({name: entry}) if name in obj.coords
                       else out.assign({name: entry}))
        return out
    out = obj
    if np.iscomplexobj(obj.values):
        out = obj.expand_dims({COMPLEX_DIM: 2}, axis=-1).copy(
            data=_stacked(obj.values))
    for name, coord in obj.coords.items():
        if np.iscomplexobj(coord.values):
            out = out.assign_coords({name: (
                coord.dims + (COMPLEX_DIM,), _stacked(coord.values),
                dict(coord.attrs))})
    return out


def join_complex(obj):
    """``obj`` (a Dataset or a DataArray) with each variable and coordinate
    :func:`split_complex` wrote on :data:`COMPLEX_DIM` made complex again;
    ``obj`` itself when none is. What every reader of the protocol applies
    first, so a file opened with plain xarray reads back as written."""
    if hasattr(obj, 'data_vars'):
        out = obj
        for name, variable in obj.variables.items():
            if _is_split(variable):
                entry = (variable.dims[:-1], _joined(variable.values),
                         dict(variable.attrs))
                out = (out.assign_coords({name: entry}) if name in obj.coords
                       else out.assign({name: entry}))
        return out
    out = obj
    if _is_split(obj.variable):
        out = obj.isel({COMPLEX_DIM: 0}, drop=True).copy(
            data=_joined(obj.values))
    for name, coord in obj.coords.items():
        if _is_split(coord.variable):
            out = out.assign_coords({name: (
                coord.dims[:-1], _joined(coord.values), dict(coord.attrs))})
    return out


#: The attribute that names the attributes written as ``int8`` for a
#: boolean (:func:`portable_attrs`).
BOOL_ATTRS = 'uacpy_bool_attrs'


def portable_attrs(obj):
    """``obj`` (a Dataset or a DataArray) with each boolean attribute — of
    the object and of each of its variables — as an ``int8``, the names
    listed in that attrs' :data:`BOOL_ATTRS`, so every netCDF backend
    stores it (netCDF4 refuses a boolean); a shallow copy when any changes,
    ``obj`` itself otherwise. :func:`restore_bool_attrs` undoes it."""
    def convert(attrs):
        names = [k for k, v in attrs.items() if isinstance(v, (bool, np.bool_))]
        if not names:
            return None
        out = {k: (np.int8(v) if k in names else v) for k, v in attrs.items()}
        out[BOOL_ATTRS] = ','.join(names)
        return out
    variables = (obj.variables if hasattr(obj, 'variables') else obj.coords)
    if convert(obj.attrs) is None and all(convert(v.attrs) is None
                                          for v in variables.values()):
        return obj
    obj = obj.copy(deep=False)
    new = convert(obj.attrs)
    if new is not None:
        obj.attrs = new
    for name in list(variables):
        new = convert(obj[name].attrs)
        if new is not None:
            obj[name].attrs = new
    return obj


def restore_bool_attrs(attrs) -> None:
    """Make the attributes :data:`BOOL_ATTRS` names booleans again, in
    place, and drop the listing (the inverse of :func:`portable_attrs`)."""
    for key in _attr_names(attrs.pop(BOOL_ATTRS, None)):
        if key in attrs:
            attrs[key] = bool(attrs[key])


# ── carriers ───────────────────────────────────────────────────────────────


def saved_class_path(cls) -> str:
    """The ``module.qualname`` a saved record names ``cls`` by: the parent
    package of its module when that package re-exports the same class (an
    engine package's ``__init__``, the class's one public home), else the
    module that defines it. :meth:`RunSettings.from_dict` and the ``from_dict`` of a saved carrier or
    result import either."""
    parent = cls.__module__.rpartition('.')[0]
    package = sys.modules.get(parent)
    if package is not None and getattr(package, cls.__qualname__,
                                       None) is cls:
        return f"{parent}.{cls.__qualname__}"
    return f"{cls.__module__}.{cls.__qualname__}"


#: The homes of the classes a saved file names: every module
#: :func:`saved_class_path` gives for a carrier or a record
#: (:class:`CarrierExport`), a result or an engine's settings of this
#: package. They are the only modules :func:`_resolve_class` imports on a
#: file's word, and importing one only defines its classes; a path naming
#: any other module of the package (an example script, which runs when
#: imported) is refused unimported. ``tests/test_export_protocol.py`` holds
#: the table to the classes the package defines.
_SAVED_CLASS_HOMES = frozenset({
    'uacpy.acoustic_signal',
    'uacpy.comms',
    'uacpy.core',
    'uacpy.core._export',
    'uacpy.core._grid',
    'uacpy.core._water',
    'uacpy.core.absorption',
    'uacpy.core.acoustics',
    'uacpy.core.results',
    'uacpy.core.results.metrics',
    'uacpy.core.run_settings',
    'uacpy.data',
    'uacpy.io',
    'uacpy.models',
    'uacpy.models.bellhop',
    'uacpy.models.bounce',
    'uacpy.models.kraken',
    'uacpy.models.multimodal_pe',
    'uacpy.models.oases',
    'uacpy.models.ram',
    'uacpy.models.scooter',
    'uacpy.models.sparc',
    'uacpy.models.star',
    'uacpy.sonar',
})


def _resolve_class(path: str, base: type, *,
                   already_imported: bool = False) -> type:
    """The class a saved ``__class__`` path names, refused unless it is a
    ``base`` found in one of :data:`_SAVED_CLASS_HOMES`: a file names what
    to rebuild, and importing the module a file chose would run that
    module's code.

    ``already_imported=True`` also accepts a class from any other module
    that this program has already imported (an engine a user defined):
    looking it up imports nothing, so the file runs no code."""
    import importlib
    module, _, name = str(path).rpartition('.')
    if module in _SAVED_CLASS_HOMES:
        try:
            klass = getattr(importlib.import_module(module), name, None)
        except ImportError:
            klass = None
    elif already_imported and module in sys.modules:
        klass = getattr(sys.modules[module], name, None)
    else:
        raise ConfigurationError(
            f"from_dict: {path!r} is not a uacpy class; a saved carrier names "
            f"one of the package's own.",
            remediation=("A class defined outside uacpy loads only from a "
                         "module the program has already imported: import "
                         "it before loading the file."
                         if already_imported else None))
    if not (isinstance(klass, type) and issubclass(klass, base)):
        raise ConfigurationError(
            f"from_dict: {path!r} is not a {base.__name__}.")
    return klass


def _encode(value):
    """One carrier field as plain data: a nested carrier as its own
    :meth:`CarrierExport.to_dict`, a provenance record by its source id, a
    date or a date and time as ISO text, an enum by its value, a path as text;
    arrays copied, sequences and mappings element by element, everything else
    as it is."""
    import datetime
    import enum
    import pathlib
    if isinstance(value, CarrierExport):
        return value.to_dict()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, DataProvenance):
        # Every field the record defines, through its own to_dict, so a field
        # added to the record cannot be dropped here.
        fields = {k: v for k, v in value.to_dict().items() if v is not None}
        return {'__provenance__': str(fields.pop('source')), **fields}
    if isinstance(value, datetime.datetime):
        return {'__datetime__': value.isoformat()}
    if isinstance(value, datetime.date):
        return {'__date__': value.isoformat()}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, pathlib.PurePath):
        return str(value)
    if isinstance(value, (list, tuple)):
        return type(value)(_encode(v) for v in value)
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    return value


def unwrap_0d(value):
    """``value``, or the object inside it when it is the 0-d object array
    ``np.load(path, allow_pickle=True)`` hands back for a saved scalar or
    mapping."""
    if isinstance(value, np.ndarray) and value.dtype == object \
            and value.ndim == 0:
        return value.item()
    return value


def _decode(value):
    """The inverse of :func:`_encode`, also of what ``np.load(path,
    allow_pickle=True)`` hands back for it: a 0-d array (a saved scalar,
    text or mapping) is the value inside it, and an object array (a saved
    list of records) the list of its items."""
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        elif value.dtype == object:
            value = value.tolist()
    if isinstance(value, dict):
        if '__class__' in value:
            return _resolve_class(value['__class__'],
                                  CarrierExport).from_dict(value)
        if '__provenance__' in value:
            fields = dict(value)
            fields['source'] = fields.pop('__provenance__')
            return DataProvenance.from_dict(fields)
        if '__date__' in value:
            import datetime
            return datetime.date.fromisoformat(value['__date__'])
        if '__datetime__' in value:
            import datetime
            return datetime.datetime.fromisoformat(value['__datetime__'])
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_decode(v) for v in value)
    return value


def _to_json(value):
    """Plain data (what :func:`_encode` returns) as JSON-ready values:
    an array as ``{'__array__': values, 'dtype': ...}`` (a complex one as
    ``[real, imag]`` pairs), a tuple as ``{'__tuple__': [...]}``, a numpy
    scalar as its Python value."""
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            data = np.stack([value.real, value.imag], axis=-1).tolist()
        else:
            data = value.tolist()
        return {'__array__': data, 'dtype': value.dtype.str}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {'__complex__': [value.real, value.imag]}
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return {'__tuple__': [_to_json(v) for v in value]}
    if isinstance(value, list):
        return [_to_json(v) for v in value]
    return value


def _from_json(value):
    """The inverse of :func:`_to_json`."""
    if isinstance(value, dict):
        if '__array__' in value:
            dtype = np.dtype(value['dtype'])
            data = np.asarray(value['__array__'],
                              dtype=float if dtype.kind == 'c' else dtype)
            if dtype.kind == 'c':
                data = (data[..., 0] + 1j * data[..., 1]).astype(dtype)
            return data
        if '__tuple__' in value:
            return tuple(_from_json(v) for v in value['__tuple__'])
        if '__complex__' in value:
            return complex(*value['__complex__'])
        return {k: _from_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_json(v) for v in value]
    return value


#: The member of a saved ``.npz`` archive that holds its record: the JSON of
#: what a ``to_dict`` returned, in the notation of :func:`_to_archive`.
ARCHIVE_RECORD = 'uacpy_record'

#: The keys of the archive's notation, each alone in its mapping or, for a
#: date and a provenance record, as :func:`_encode` writes them: an array
#: (the name of the member that holds it), a numpy scalar (its
#: zero-dimensional member), a tuple, a complex number, a date, a date and
#: time, a provenance record, a carrier (its ``to_dict``), and a mapping of
#: the saved data that itself holds one of these keys, kept as that mapping.
_ARCHIVE_NOTATION = frozenset({
    '__member__', '__scalar__', '__tuple__', '__complex__', '__date__',
    '__datetime__', '__provenance__', '__carrier__', '__mapping__'})


def _to_archive(value, members: Dict[str, np.ndarray], who: str, where: str):
    """``value``, the entry ``where`` of the mapping ``who`` saves, as the
    JSON an archive record holds, its arrays and numpy scalars added to
    ``members``. Only what :func:`_from_archive` gives back as the same
    type with the same value is written: ``None``, a bool, an int, a float,
    text, a complex, a list, a tuple, a dict with text keys, an array or a
    numpy scalar of no Python objects, a date, a date and time, a
    provenance record, and a carrier of a class :func:`_resolve_class`
    finds. Anything else — a subclass of one of them included, which would
    come back as the plain type — is refused naming ``where``."""
    import datetime
    import reprlib

    def refuse(what):
        raise ConfigurationError(
            f"{who}: {where} {what}, which an .npz file cannot give back "
            f"as it is.",
            remediation="A file holds numbers, text, dates, arrays and "
                        "numpy scalars of numbers, text or dates, carriers "
                        "of uacpy, and lists, tuples and text-keyed dicts "
                        "of them. Take the entry out of what is saved (a "
                        "result's metadata, most likely) or store it as "
                        "one of those.")

    def entry(item, key):
        return _to_archive(item, members, who, f'{where}[{key!r}]')

    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return value
    if kind is complex:
        return {'__complex__': [value.real, value.imag]}
    if kind is np.ndarray or isinstance(value, np.generic):
        if value.dtype.hasobject:
            refuse(f"is an array of Python objects ({reprlib.repr(value)})")
        name = f'array_{len(members)}'
        members[name] = np.asarray(value)
        return {'__member__' if kind is np.ndarray else '__scalar__': name}
    if kind is list:
        return [entry(item, i) for i, item in enumerate(value)]
    if kind is tuple:
        return {'__tuple__': [entry(item, i) for i, item in enumerate(value)]}
    if kind is dict:
        for key in value:
            if type(key) is not str:
                refuse(f"has the key {key!r} "
                       f"({_with_article(type(key).__name__)}), not text")
        entries = {key: entry(item, key) for key, item in value.items()}
        return ({'__mapping__': entries}
                if _ARCHIVE_NOTATION & entries.keys() else entries)
    if kind in (datetime.date, datetime.datetime, DataProvenance):
        return {key: entry(item, key)
                for key, item in _encode(value).items()}
    if isinstance(value, CarrierExport):
        try:
            found = _resolve_class(saved_class_path(kind), CarrierExport)
        except ConfigurationError:
            found = None
        if found is kind:
            return {'__carrier__': _to_archive(value.to_dict(), members,
                                               who, where)}
        refuse(f"is {_with_article(kind.__name__)} of {kind.__module__}, "
               f"a carrier class no file can name")
    refuse(f"is {_with_article(kind.__name__)} ({reprlib.repr(value)})")


def _from_archive(value, members):
    """The inverse of :func:`_to_archive`; ``members`` is the open archive
    an array and a numpy scalar are read from. A carrier is rebuilt by its
    class's ``from_dict``, the class found by :func:`_resolve_class`."""
    if type(value) is list:
        return [_from_archive(item, members) for item in value]
    if type(value) is not dict:
        return value
    if len(value) == 1:
        (key, held), = value.items()
        if key == '__member__':
            return members[held]
        if key == '__scalar__':
            return members[held][()]
        if key == '__tuple__':
            return tuple(_from_archive(item, members) for item in held)
        if key == '__complex__':
            return complex(*held)
        if key == '__mapping__':
            return {name: _from_archive(item, members)
                    for name, item in held.items()}
        if key == '__carrier__':
            saved = _from_archive(held, members)
            return _resolve_class(saved['__class__'],
                                  CarrierExport).from_dict(saved)
    entries = {name: _from_archive(item, members)
               for name, item in value.items()}
    if entries.keys() & {'__date__', '__datetime__', '__provenance__'}:
        return _decode(entries)
    return entries


def write_archive(saved: Mapping[str, Any], path, who: str) -> None:
    """Write ``saved`` (what a ``to_dict`` returned, under the
    ``'__class__'`` that reads it back) to a NumPy ``.npz`` archive at
    ``path`` that holds no pickle: every array is a member of the archive,
    with its dtype and shape, and the rest is one JSON record, the member
    :data:`ARCHIVE_RECORD` (:func:`_to_archive`). A value the archive
    cannot give back as it is is refused naming ``who`` and where the value
    sits, before anything is written. The archive is written beside the
    file ``path`` names (the target of a symbolic link) and moved over it
    once whole, with the permissions of the file it replaces, so a write
    that fails leaves the file that was there. A file there that this
    process may not write is refused, as opening it for writing would be:
    moving a file over it needs the directory's permission alone. Where
    the directory takes no new file and the file there may be written, the
    archive is written into that file in place, which a write that fails
    then leaves damaged. A directory that does not exist, or one that
    takes no new file for a path that names none, is refused naming
    ``path``."""
    import os
    import shutil
    import uuid
    members: Dict[str, np.ndarray] = {}
    record = json.dumps({key: _to_archive(value, members, who, key)
                         for key, value in saved.items()})
    target = os.path.realpath(path)
    if os.path.exists(target) and not os.access(target, os.W_OK):
        raise ConfigurationError(
            f"{who}: {target!r} exists and is write-protected, so it is "
            f"not replaced.",
            remediation="Save under another name, or make the file "
                        "writable (chmod u+w) to replace it.")
    folder, name = os.path.split(target)
    beside = os.path.join(folder, f'.{name}.{uuid.uuid4().hex}.part')
    archive = {ARCHIVE_RECORD: np.array(record), **members}
    try:
        file = open(beside, 'xb')
    except FileNotFoundError as error:
        raise ConfigurationError(
            f"{who}: {str(path)!r} cannot be written: the directory "
            f"{folder!r} does not exist.",
            remediation="Create the directory first, or save "
                        "elsewhere.") from error
    except PermissionError as error:
        if not os.path.exists(target):
            raise ConfigurationError(
                f"{who}: {str(path)!r} cannot be written: the directory "
                f"{folder!r} does not allow creating a file.",
                remediation="Save elsewhere, or make the directory "
                            "writable.") from error
        with open(target, 'wb') as file:
            np.savez(file, **archive)
        return
    try:
        with file:
            np.savez(file, **archive)
        if os.path.exists(target):
            shutil.copymode(target, beside)
        os.replace(beside, target)
    except BaseException:
        if os.path.exists(beside):
            os.unlink(beside)
        raise


def read_archive(path, who: str) -> Dict[str, Any]:
    """The mapping :func:`write_archive` wrote to ``path``
    (:func:`_from_archive` of its record). The archive is opened with
    ``allow_pickle=False``, so a member holding a pickle is refused unread;
    a file that is no such archive, or whose record is damaged, is a
    :class:`~uacpy.core.exceptions.FileFormatError` naming ``who``."""
    import zipfile

    def not_saved(why, remediation=None):
        return FileFormatError(f"{who}: {str(path)!r} {why}",
                               remediation=remediation)

    try:
        archive = np.load(path, allow_pickle=False)
        if not hasattr(archive, 'files'):
            raise not_saved("holds one array, not an archive uacpy saved.")
        with archive:
            if ARCHIVE_RECORD not in archive.files:
                raise not_saved(
                    f"holds no {ARCHIVE_RECORD!r} member, so it is not an "
                    f"archive uacpy saved.",
                    remediation="A file np.savez(path, **x.to_dict()) wrote "
                                "is read by its class's from_dict(dict("
                                "np.load(path, allow_pickle=True))), for a "
                                "file you wrote yourself.")
            saved = _from_archive(json.loads(str(archive[ARCHIVE_RECORD])),
                                  archive)
    except UACPYError:
        raise
    # The record is a file's data: an entry of the wrong kind (a number
    # where a mapping or a member's name belongs) or nested past the
    # interpreter's recursion limit fails as any of these.
    except (OSError, ValueError, TypeError, KeyError, AttributeError,
            RecursionError, EOFError, zipfile.BadZipFile) as error:
        raise not_saved(f"is not an archive uacpy saved, or is damaged "
                        f"({type(error).__name__}: {error}).") from error
    if not (isinstance(saved, dict) and '__class__' in saved):
        raise not_saved("holds a record that names no class to rebuild.")
    return saved


#: ``to_xarray`` names of the constructor fields ``depths`` and ``ranges``:
#: a carrier holding a depth and a range vector (a seafloor over range, a
#: receiver grid) writes them as ``depth`` and ``range``.
DEPTH_RANGE_XARRAY_FIELDS = {'depth': 'depths', 'range': 'ranges'}


class CarrierExport(Exportable):
    """The export protocol on a dataclass carrier.

    :meth:`to_dict` writes every constructor field (:func:`_encode`) under the
    carrier's public class path; :meth:`from_dict` rebuilds it through the
    constructor, so the result passes every check a new carrier does. A
    carrier with gridded values adds ``_payload`` / ``_coords`` for
    ``values()`` and ``to_xarray``.
    """

    def _payload(self):
        return {}

    #: For a gridded carrier: each payload / coordinate name of
    #: ``to_xarray`` -> the constructor field that holds it.
    _XARRAY_FIELDS: Dict[str, str] = {}

    #: The ``attrs`` key that holds the constructor fields ``to_xarray``
    #: does not write as variables, as JSON.
    _FIELDS_ATTR = 'uacpy_fields'

    #: Whether :meth:`to_xarray` also writes the carrier's ``_table`` as
    #: variables on a ``row`` dimension (:meth:`_table_variables`): the
    #: seabed and the sea surface, whose numbers are otherwise only in the
    #: JSON.
    _TABLE_VARIABLES = False

    #: The dimension of the table variables :meth:`_table_variables` writes.
    _TABLE_DIM = 'row'

    def _table_variables(self) -> Dict[str, Tuple]:
        """``column -> (dims, values, attrs)``: the table
        :meth:`~Exportable.to_dataframe` gives, one variable per column on
        the ``row`` dimension in the table's column order, each with the
        CF ``units`` of :meth:`~Exportable._table_units` (none for a label
        column), the strings as strings and NaN / inf as the table holds
        them. Written for readers other than uacpy: :meth:`from_xarray`
        rebuilds the carrier from the JSON, which also holds what the table
        cannot (provenance, grain sizes, a reflection file)."""
        units = self._table_units()
        return {column: ((self._TABLE_DIM,), np.asarray(values),
                         units_attrs(units.get(column, '')))
                for column, values in (self._table() or {}).items()}

    def to_xarray(self):
        """Convert the carrier to an ``xarray.Dataset``.

        It needs the optional extra ``uacpy[xarray]``. :meth:`from_xarray`
        rebuilds the carrier exactly.

        Returns
        -------
        xarray.Dataset
            The gridded values as variables on their named axes with CF
            ``units``, and every other constructor field (the nested
            carriers and the provenance included) as JSON in
            ``attrs['uacpy_fields']``. A carrier whose numbers are a table
            (a :class:`~uacpy.Bottom`, a :class:`~uacpy.SeabedColumn`, a
            :class:`~uacpy.Surface`) also writes that table as variables on
            a ``row`` dimension, for other readers; they are not read back.

        Raises
        ------
        ConfigurationError
            xarray not installed.
        """
        dataset = super().to_xarray()
        if self._TABLE_VARIABLES:
            dataset = dataset.assign(self._table_variables())
        rest = self._record()
        for field in self._XARRAY_FIELDS.values():
            rest.pop(field, None)
        dataset.attrs[self._FIELDS_ATTR] = json.dumps(_to_json(rest))
        return dataset

    def _record(self) -> Dict[str, Any]:
        """:meth:`to_dict` as the JSON ``uacpy_fields`` record holds it."""
        return self.to_dict()

    @classmethod
    def from_netcdf(cls, path, **kwargs):
        """Read the carrier :meth:`~Exportable.to_netcdf` wrote.

        It is rebuilt through its constructor: :meth:`from_xarray` of the
        file.

        Parameters
        ----------
        path : str or path-like
            The file to read.
        **kwargs
            Passed to ``xarray.open_dataset``.

        Returns
        -------
        object
            Of this class.

        Raises
        ------
        ConfigurationError
            The file holds something other than a carrier of this class (a
            result, another carrier); the refusal names it and the call that
            reads it. xarray not installed.
        """
        who = f"{cls.__name__}.from_netcdf"
        xarray = require_extra('xarray', who)
        with xarray.open_dataset(path, **kwargs) as dataset:
            dataset = dataset.load()
        saved = dataset.attrs.get(cls._FIELDS_ATTR)
        klass = None
        if saved is not None:
            named = _from_json(json.loads(saved)).get('__class__')
            klass = cls if named is None else _resolve_class(named,
                                                             CarrierExport)
        if klass is None or not issubclass(klass, cls):
            what, reader = netcdf_holding(dataset)
            raise ConfigurationError(
                f"{who}: {str(path)!r} holds {what}, not a {cls.__name__}.",
                remediation=f"Read it with {reader}.")
        return cls.from_xarray(dataset)

    @classmethod
    def from_xarray(cls, obj):
        """Rebuild the carrier :meth:`to_xarray` wrote, by its constructor.

        It reads ``attrs['uacpy_fields']`` and the gridded variables; the
        table variables of a seabed or a sea surface are not read.

        Parameters
        ----------
        obj : xarray.Dataset
            What :meth:`to_xarray` writes, or what ``xarray.open_dataset``
            reads back from a NetCDF file.

        Returns
        -------
        object
            Of the class ``attrs['uacpy_fields']`` names, this class or a
            subclass.
        """
        obj = join_complex(obj)
        d = _from_json(json.loads(obj.attrs[cls._FIELDS_ATTR]))
        path = d.get('__class__')
        klass = cls if path is None else _resolve_class(path, cls)
        for name, field in klass._XARRAY_FIELDS.items():
            if name in obj.variables:
                d[field] = np.asarray(obj[name].values)
        return klass.from_dict(d)

    def _constructor_fields(self) -> Dict[str, Any]:
        """The constructor arguments that rebuild this carrier as it is:
        every constructor field's current value. A carrier that stores a
        resolved default its constructor would read as an explicit choice
        overrides it."""
        import dataclasses
        return {f.name: getattr(self, f.name)
                for f in dataclasses.fields(self) if f.init}

    def to_dict(self) -> Dict[str, Any]:
        """Every constructor field as plain data, nested carriers as their own.

        ``np.savez(path, **c.to_dict())`` saves it; :meth:`from_dict` of
        ``dict(np.load(path, allow_pickle=True))`` reads it back, for a
        file you wrote only, since unpickling runs the file's code
        (:meth:`from_netcdf` for others).

        Returns
        -------
        dict
            Field name to value, and ``'__class__'``, the carrier's public
            class path.
        """
        return {'__class__': saved_class_path(type(self)),
                **{name: _encode(value)
                   for name, value in self._constructor_fields().items()}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]):
        """Rebuild the carrier :meth:`to_dict` wrote, through its constructor.

        Parameters
        ----------
        d : mapping
            What :meth:`to_dict` returns, or the mapping ``np.load(path,
            allow_pickle=True)`` returns. ``'__class__'`` picks the class,
            which must be this one or a subclass.

        Returns
        -------
        object
            Of the class ``'__class__'`` names.

        Raises
        ------
        ConfigurationError
            A ``'__class__'`` that is not a uacpy class, or not this one or a
            subclass; the constructor's refusals.
        """
        d = {k: _decode(v) for k, v in dict(d).items()}
        path = d.pop('__class__', None)
        klass = cls if path is None else _resolve_class(path, cls)
        return klass(**d)


# ── records ────────────────────────────────────────────────────────────────


class ExportRecord(FieldsRepr, CarrierExport):
    """The export protocol on a record a reader, a fetcher or a
    computation returns, usually a ``@dataclass(frozen=True, eq=False)``,
    whose array fields, named in
    ``_ARRAY_FIELDS``, are held as read-only views of the arrays passed,
    with the one-line :class:`FieldsRepr`.

    :meth:`to_dict` / :meth:`from_dict` and :meth:`to_xarray` are the
    carriers' (:class:`CarrierExport`). A record whose data are a table
    names its columns in ``_TABLE_FIELDS``, and :meth:`to_dataframe` gives
    one row per entry.
    """

    _ARRAY_FIELDS: Tuple[str, ...] = ()
    _TABLE_FIELDS: Tuple[str, ...] = ()

    def __post_init__(self):
        self._freeze_arrays()

    def _freeze_arrays(self) -> None:
        for name in self._ARRAY_FIELDS:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, read_only(value))

    def __setstate__(self, state):
        # numpy unpickles an array writeable; the record's stay read-only.
        for name, value in state.items():
            object.__setattr__(self, name, value)
        self._freeze_arrays()

    def _table(self):
        if not self._TABLE_FIELDS:
            return None
        return {name: np.asarray(getattr(self, name))
                for name in self._TABLE_FIELDS}
