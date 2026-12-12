"""The :class:`ResultStack`: the sparse results of one run (rays,
arrivals), one per value of a coordinate."""

from __future__ import annotations

import numpy as np
from typing import Optional, Dict, Any, List, Mapping, Union

from uacpy.core._export import (_resolve_class, saved_class_path,
                                require_extra)
from uacpy.core._repr import build, count
from uacpy.core.exceptions import ConfigurationError
from uacpy.core._plotting import plotter
from uacpy.core._grid import nearest_index_on_axis
from uacpy.core.results._base import (Result, _integer_index, coordinate_axis,
                                      joint_environment_identity)
from uacpy.core.results.field import Field, _AXIS_IDENTITY_ATTR
from uacpy.core.results._superposition import (_check_labels, _same_value,
                                               _stacked_record)


class ResultStack(Result):
    """Results that share no grid, one slab per value of a coordinate.

    What a multi-depth run of ``RAYS``, ``EIGENRAYS`` or ``ARRIVALS`` returns,
    one slab per source depth, and ``ParallelResult.stack`` of non-Field
    results. A Field is never a slab; its depths are an axis.

    Parameters
    ----------
    slabs : list of Result
        At least one, none a Field; of one concrete type and identity but the
        stacking axis.
    coordinate : array_like
        The label of each slab: finite, each once, a slab's own value on
        ``source_depth`` or ``frequency``.
    coordinate_name : str, optional
        The stacking axis. Default is ``'source_depth'``.

    Raises
    ------
    ConfigurationError
        Without a code: no slabs, a coordinate count other than one per slab,
        a slab that is not a Result or is a Field, slabs of different types or
        identities, labels not finite, used twice, or contradicting a slab's
        own value.

    See Also
    --------
    uacpy.stack_fields : The Field form, one array along a new axis.
    uacpy.Arrivals : A slab of an ``ARRIVALS`` run.

    Examples
    --------
    >>> import uacpy
    >>> tables = [uacpy.ReflectionCoefficient(
    ...     angles_deg=[10.0, 20.0], magnitude=[1.0, 0.5], phase=[0.0, 0.0],
    ...     frequencies=f) for f in (100.0, 200.0)]
    >>> stack = uacpy.ResultStack(tables, [100.0, 200.0],
    ...                           coordinate_name='frequency')
    >>> len(stack), stack.at(frequency=190.0) is tables[1], stack[0] is tables[0]
    (2, True, True)
    """

    def __init__(
        self,
        slabs: List[Result],
        coordinate: Union[List[float], np.ndarray],
        *,
        coordinate_name: str = 'source_depth',
    ):
        slabs = list(slabs)
        if len(slabs) == 0:
            raise ConfigurationError("ResultStack: requires at least one slab.")
        coord = np.atleast_1d(np.asarray(coordinate, dtype=float))
        if coord.size != len(slabs):
            raise ConfigurationError(
                f"ResultStack: coordinate length ({coord.size}) does not "
                f"match number of slabs ({len(slabs)})"
            )
        not_results = sorted({type(s).__name__ for s in slabs
                              if not isinstance(s, Result)})
        if not_results:
            raise ConfigurationError(
                f"ResultStack: every slab must be a Result; got "
                f"{not_results}.")
        if any(isinstance(s, Field) for s in slabs):
            raise ConfigurationError(
                "ResultStack: a Field is not a slab. The fields of several "
                "sources (or of any sweep on one grid) are one Field with a "
                "leading axis over them.",
                remediation=(
                    "Take the one Field a multi-depth run returns "
                    "(Field.superpose() sums it), or join separately "
                    "computed fields into it: stack_fields(fields, depths) "
                    "(coordinate_name= names another axis)."))
        types = {type(s) for s in slabs}
        if len(types) != 1:
            raise ConfigurationError(
                f"ResultStack: every slab must have the same concrete "
                f"type; got {sorted(t.__name__ for t in types)}."
            )
        # The labels follow stack_fields' rule: a NaN or repeated label
        # makes the nearest-label lookup pick one slab for all, and a slab
        # of one source depth labelled another is found under the wrong one.
        _check_labels(slabs, coord, str(coordinate_name), 'ResultStack',
                      noun='slab')

        # The identity the stack states as its own, which every slab must
        # share (the one rule stack_fields applies to a Field); the run
        # settings may differ, and then the stack states none
        # (:attr:`run_settings`).
        varying_attr = _AXIS_IDENTITY_ATTR.get(str(coordinate_name))
        shared_attrs = ['model', 'backend', 'run_mode', 'phase_reference',
                        'source_level_dB', 'source_weights']
        for attr in ('frequencies', 'source_depths'):
            if attr != varying_attr:
                shared_attrs.append(attr)

        first = slabs[0]
        for attr in shared_attrs:
            ref = getattr(first, attr, None)
            for i, s in enumerate(slabs[1:], start=1):
                val = getattr(s, attr, None)
                if not _same_value(ref, val):
                    # The two attributes a stack may vary along name their
                    # own stacking coordinate, so a sweep over one of them
                    # is told which coordinate_name admits it.
                    axis = {v: k for k, v in
                            _AXIS_IDENTITY_ATTR.items()}.get(attr)
                    raise ConfigurationError(
                        f"ResultStack: slabs[0].{attr}={ref!r} but "
                        f"slabs[{i}].{attr}={val!r} — every slab must "
                        f"share the same {attr} (stacking axis is "
                        f"{coordinate_name!r})",
                        remediation=(
                            "For a source-depth sweep, stack along "
                            "coordinate_name='source_depth', or pass "
                            "Source(depths=[...]) to one run."
                            if axis == 'source_depth' else
                            f"For a sweep over {attr}, stack along "
                            f"coordinate_name={axis!r}."
                            if axis is not None else
                            f"Stack only results that share {attr}; a "
                            f"result with a different {attr} goes in a "
                            f"separate ResultStack."),
                    )

        self.slabs: List[Result] = slabs
        self.coordinate: np.ndarray = coord
        self.coordinate_name: str = str(coordinate_name)

    @classmethod
    def from_slabs(cls, slabs, coordinate, *,
                   coordinate_name: str = 'source_depth'):
        """Return the lone slab when ``slabs`` holds one, else a ResultStack of them.

        The rule for a sparse result that may vary along an axis: a single slab
        comes back as it is.

        Parameters
        ----------
        slabs : sequence of Result
            The slabs, at least one, none a Field.
        coordinate : array_like
            The stacking label of each slab.
        coordinate_name : str, optional
            The stacking axis. Default is ``'source_depth'``.

        Returns
        -------
        Result
            The one slab, or a :class:`ResultStack`.

        Raises
        ------
        ConfigurationError
            No slabs, and the constructor's refusals.
        """
        slabs = list(slabs)
        if len(slabs) == 1:
            return slabs[0]
        return cls(slabs, coordinate, coordinate_name=coordinate_name)

    @property
    def slab_type(self) -> type:
        """The class of the slabs."""
        return type(self.slabs[0])

    @property
    def n_slabs(self) -> int:
        """The number of slabs, one per value of ``coordinate``."""
        return int(self.coordinate.size)

    # ── identity: the first slab's, the stacking axis excepted ─────────────

    @property
    def model(self) -> str:
        """The ``model`` of the first slab."""
        return self.slabs[0].model

    @property
    def backend(self) -> str:
        """The ``backend`` of the first slab."""
        return self.slabs[0].backend

    @property
    def model_source(self):
        """The engine provenance of the first slab, which the plotters credit.
        """
        return self.slabs[0].model_source

    @property
    def model_source_id(self) -> Optional[Union[str, tuple]]:
        """The engine id of the first slab, kept through a NetCDF save without its record.
        """
        return self.slabs[0].model_source_id

    @property
    def phase_reference(self) -> Optional[str]:
        """The ``phase_reference`` of the first slab."""
        return self.slabs[0].phase_reference

    @property
    def run_mode(self) -> Optional[str]:
        """The ``run_mode`` of the first slab."""
        return self.slabs[0].run_mode

    @property
    def run_settings(self):
        """The run record the slabs share, or None when their records differ otherwise.

        One record when every slab holds the same; the multi-depth record when
        one-depth runs differ only in source depth along ``'source_depth'``; else
        None, each slab keeping its own.
        """
        return _stacked_record(self.slabs, self.coordinate,
                               self.coordinate_name)

    @property
    def frequencies(self) -> Optional[np.ndarray]:
        """Frequencies (Hz): the coordinate when stacking by frequency, else the value every slab holds.
        """
        return self._identity_axis('frequencies')

    @property
    def source_depths(self) -> np.ndarray:
        """Source depths (m): the coordinate when stacking by source depth, else the value every slab holds.
        """
        return self._identity_axis('source_depths')

    @property
    def source_level_dB(self) -> Optional[float]:
        """The ``Source`` drive level (dB re 1 µPa² m²), as every slab records it.
        """
        return self.slabs[0].source_level_dB

    @property
    def source_weights(self) -> Optional[np.ndarray]:
        """The ``Source`` weights every slab records, one per source depth, or None.

        A sparse result has no sum to apply them to.
        """
        return self.slabs[0].source_weights

    def _identity_axis(self, attr: str):
        if _AXIS_IDENTITY_ATTR.get(self.coordinate_name) == attr:
            return self.coordinate.copy()
        return getattr(self.slabs[0], attr)

    @property
    def metadata(self) -> Dict[str, Any]:
        """A copy of the first slab's metadata.

        Slabs need not agree on it; read a slab's own as ``stack[i].metadata``.
        """
        return dict(self.slabs[0].metadata)

    @property
    def components(self) -> Mapping[str, Result]:
        """The components of the first slab, which one run puts on every slab.
        """
        return self.slabs[0].components

    @property
    def location(self):
        """The location every slab holds, else the midpoint of the transect they share, else None.

        None on a sweep over sites, each slab keeping its own.
        """
        return joint_environment_identity(self.slabs)['location']

    @property
    def transect(self):
        """The transect every slab holds, else None.
        """
        return joint_environment_identity(self.slabs)['transect']

    @property
    def date(self):
        """The date every slab holds, else None.
        """
        return joint_environment_identity(self.slabs)['date']

    @property
    def data_sources(self) -> tuple:
        """Every slab's ``data_sources`` records, in slab order, each once.
        """
        return joint_environment_identity(self.slabs)['data_sources']

    def _part_sites(self) -> tuple:
        """Every slab's ``(location, transect)``, and those of the slabs'
        own parts: the file's ACDD box holds every site of a sweep over
        sites, whose joint ``location`` is ``None``."""
        return tuple(site for slab in self.slabs
                     for site in ((slab.location, slab.transect),
                                  *slab._part_sites()))

    # ── access ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return self.n_slabs

    def __getitem__(self, index: int) -> Result:
        return self.slabs[_integer_index(index, "ResultStack[index]")]

    def __iter__(self):
        for c, slab in zip(self.coordinate, self.slabs):
            yield float(c), slab

    def at(self, **kwargs) -> Result:
        """Select the slab nearest a value of the stacking coordinate.

        Parameters
        ----------
        **kwargs
            Exactly ``<coordinate_name>=value``, one finite real number, as
            ``Field.at`` takes a label.

        Returns
        -------
        Result
            The slab.

        Raises
        ------
        ConfigurationError
            Another keyword or several, a value that is not one finite real
            number.
        """
        if len(kwargs) != 1 or self.coordinate_name not in kwargs:
            raise ConfigurationError(
                f"ResultStack.at(): pass exactly the stacking-axis "
                f"keyword ({self.coordinate_name}=<value>); got "
                f"{list(kwargs)}."
            )
        idx = nearest_index_on_axis(
            self.coordinate, kwargs[self.coordinate_name],
            self.coordinate_name, who="ResultStack.at",
            several=", or index positions with isel()")
        return self.slabs[idx]

    def isel(self, **kwargs) -> Result:
        """Select a slab by its position on the stacking axis, as ``stack[index]`` does.

        Parameters
        ----------
        **kwargs
            Exactly ``<coordinate_name>=index``, an integer.

        Returns
        -------
        Result
            The slab.

        Raises
        ------
        ConfigurationError
            Another keyword or several, an index that is not an integer.
        """
        if len(kwargs) != 1 or self.coordinate_name not in kwargs:
            raise ConfigurationError(
                f"ResultStack.isel(): pass exactly the stacking-axis "
                f"keyword ({self.coordinate_name}=<index>); got {list(kwargs)}."
            )
        return self.slabs[_integer_index(
            kwargs[self.coordinate_name],
            f"ResultStack.isel: {self.coordinate_name}")]

    # ── export ─────────────────────────────────────────────────────────────

    def values(self, name: Optional[str] = None) -> np.ndarray:
        """Refuse: the slabs share no grid, so the stack holds no payload of its own.

        Parameters
        ----------
        name : str, optional
            A payload name, as ``Exportable.values`` takes it. Default is None.

        Raises
        ------
        ConfigurationError
            Always; read a slab's, ``stack[i].values()``.
        """
        raise ConfigurationError(
            f"ResultStack.values: a stack holds one "
            f"{self.slab_type.__name__} per {self.coordinate_name}, which "
            f"share no grid, so it has no array of its own.",
            remediation="Read one slab's: stack[i].values().")

    def to_xarray(self):
        """Refuse: the slabs share no grid, so they are not one xarray object.

        Raises
        ------
        ConfigurationError
            Always; ``to_netcdf`` writes each slab in its own group, and
            ``stack[i].to_xarray()`` is one slab.
        """
        raise ConfigurationError(
            f"ResultStack.to_xarray: a stack holds one "
            f"{self.slab_type.__name__} per {self.coordinate_name}, which "
            f"share no grid, so it is not one xarray object.",
            remediation="Read one slab (stack[i].to_xarray()); to_netcdf() "
                        "writes every slab and from_netcdf() reads the "
                        "stack back; to_dataframe() lists every slab's "
                        "rows.")

    @classmethod
    def from_xarray(cls, obj):
        """Refuse: a stack is not one xarray object.

        Parameters
        ----------
        obj : xarray.Dataset or xarray.DataArray
            The object a caller would read.

        Raises
        ------
        ConfigurationError
            Always; ``from_netcdf`` reads the file ``to_netcdf`` wrote.
        """
        raise ConfigurationError(
            "ResultStack.from_xarray: a stack is not one xarray object.",
            remediation="Read the file to_netcdf() wrote with "
                        "ResultStack.from_netcdf(path).")

    def _table(self) -> Optional[Dict[str, np.ndarray]]:
        """Every slab's rows, in stacking order, under a first column named
        by the stacking axis that holds each row's coordinate; ``None`` when
        the slabs are not tables."""
        tables = [slab._table() for slab in self.slabs]
        if any(t is None for t in tables):
            return None
        columns = list(tables[0])
        if self.coordinate_name in columns:
            raise ConfigurationError(
                f"ResultStack.to_dataframe: the slabs already carry a "
                f"{self.coordinate_name!r} column.")
        rows = [np.full(len(next(iter(t.values()))) if t else 0, c)
                for c, t in zip(self.coordinate, tables)]
        out = {self.coordinate_name: np.concatenate(rows)}
        for column in columns:
            out[column] = np.concatenate([np.asarray(t[column])
                                          for t in tables])
        return out

    def _table_units(self) -> Dict[str, str]:
        """The slabs' column units, after the stacking axis's own."""
        from uacpy.core.results.quantities import coordinate_unit
        return {self.coordinate_name: coordinate_unit(self.coordinate_name),
                **self.slabs[0]._table_units()}

    def _netcdf_parts(self, group, parts) -> None:
        """The stack's own part — its coordinate, named by the stacking
        axis, and the class and slab count — then each slab (with its own
        components) in the group ``slab_<i>`` below it."""
        xarray = require_extra('xarray', 'ResultStack.to_netcdf')
        root = xarray.Dataset(
            coords={self.coordinate_name: (self.coordinate_name,
                                           np.asarray(self.coordinate,
                                                      dtype=float))},
            attrs={'uacpy_class': saved_class_path(type(self)),
                   'uacpy_components': '',
                   'coordinate_name': self.coordinate_name,
                   'n_slabs': int(self.n_slabs)})
        parts.append((group, root))
        for i, slab in enumerate(self.slabs):
            below = f'slab_{i}' if group is None else f'{group}/slab_{i}'
            slab._netcdf_parts(below, parts)

    @classmethod
    def _from_netcdf_part(cls, xarray, path, group, obj, kwargs,
                          who) -> 'ResultStack':
        """The stack :meth:`_netcdf_parts` wrote: the coordinate from the
        part ``obj``, each slab read back from its group below it."""
        name = str(obj.attrs['coordinate_name'])
        coordinate = np.asarray(obj.coords[name].values, dtype=float)
        slabs = [Result._from_netcdf_group(
                     xarray, path,
                     f'slab_{i}' if group is None else f'{group}/slab_{i}',
                     Result, kwargs, who)
                 for i in range(int(obj.attrs['n_slabs']))]
        return cls(slabs, coordinate, coordinate_name=name)

    def to_dict(self) -> Dict[str, Any]:
        """Return this stack as plain data, each slab its own ``to_dict``.

        ``np.savez(path, **stack.to_dict())`` stores it and :meth:`from_dict`
        reads ``dict(np.load(path, allow_pickle=True))`` back, which unpickles:
        load only files you wrote, and use ``to_netcdf`` for others.

        Returns
        -------
        dict
            ``'__class__'``, ``'coordinate'`` (a copy), ``'coordinate_name'`` and
            ``'slabs'``, each slab under its public class path.
        """
        return {
            '__class__': saved_class_path(type(self)),
            'coordinate': np.array(self.coordinate, dtype=float),
            'coordinate_name': self.coordinate_name,
            'slabs': [{'__class__': saved_class_path(type(slab)),
                       **slab.to_dict()} for slab in self.slabs],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> 'ResultStack':
        """Rebuild the stack :meth:`to_dict` wrote, each slab by its own class.

        Parameters
        ----------
        d : mapping
            :meth:`to_dict` output, or ``np.load(path, allow_pickle=True)`` of its
            file, which unpickles: load only files you wrote.

        Returns
        -------
        ResultStack
            As it was written.

        Raises
        ------
        ConfigurationError
            A slab class path outside uacpy or naming no Result; a Field slab.
        """
        d = cls._unwrap_saved(
            dict(d), required=('coordinate', 'coordinate_name', 'slabs'),
            identity=False)
        saved_slabs = [dict(saved) for saved in list(d['slabs'])]
        klasses = [_resolve_class(saved.pop('__class__'), Result)
                   for saved in saved_slabs]
        slabs = [klass.from_dict(saved)
                 for klass, saved in zip(klasses, saved_slabs)]
        coordinate = np.asarray(d['coordinate'], dtype=float)
        name = str(d['coordinate_name'])
        return cls(slabs, coordinate, coordinate_name=name)

    def plot(self, **kwargs):
        """Refuse: the slabs are drawn one at a time.

        Parameters
        ----------
        **kwargs
            The plotter keywords a slab's ``plot`` takes.

        Returns
        -------
        tuple
            Nothing: the call raises.

        Raises
        ------
        ConfigurationError
            Always, naming this call and the slab to pick.
        """
        return plotter('_draw_result')('ResultStack.plot', self, **kwargs)

    def __repr__(self) -> str:
        return build('ResultStack', [
            count(self.n_slabs, f"{self.slab_type.__name__} slab"),
            coordinate_axis(self.coordinate_name, self.coordinate)])
