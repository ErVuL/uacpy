"""Catalogue of the external data sources, their licences and citations.

The record types and the catalogue are defined in
:mod:`uacpy.core.provenance`, beside the carriers that hold them, and are
these same objects here; this module adds :func:`citations`.

Two levels, one renderer — deliberately not three parallel classes:

* :class:`DataSource` — a **catalogue entry**: one immutable record per dataset
  (GEBCO, WOA23, …) holding its identity, licence, **attribution and citation
  text**. (So "citation" is a *field* here, not its own class.) :data:`SOURCES`
  is the single source of truth; the README licensing table mirrors it. One
  ``DataSource`` is shared by every fetch that used that dataset.
* :class:`DataProvenance` — one **fetch instance**: references a ``DataSource``
  (``.source``) and adds the *actual* date/coordinates that fetch returned. The
  two levels stay distinct — read the dataset's identity/licence/citation
  through ``prov.source`` and this fetch's specifics off ``prov`` directly.

Carriers and environments carry provenance **uniformly as a tuple of
``DataProvenance``** (``carrier.data_sources`` / ``env.data_sources``); an
un-stamped/literal layer is a bare ``DataProvenance(source=…)`` with no
date/coords. :func:`uacpy.data.fetch_environment` aggregates the union across a
built env's carriers; :func:`citations` renders the licence/attribution/citation
(plus the fetched date/coords when present) for an environment, a carrier, a
list of ids/sources, or the whole catalogue.
"""

from typing import List

from uacpy.core._export import require_extra
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.provenance import (DataProvenance, DataSource, SOURCES,
                                   _fetch_summary_line)

__all__ = ['DataSource', 'DataProvenance', 'SOURCES', 'citations',
           'provenance_table']


def _resolve(obj, who='citations') -> List[DataProvenance]:
    """Normalise any accepted input to a uniform list of :class:`DataProvenance`.

    A bare :class:`DataSource` or a catalogue id is wrapped in a
    ``DataProvenance`` with no fetch specifics, so every consumer reads the
    same type (``.source`` for the dataset, the rest for the fetch). A
    carrier gives its ``.data_sources``; a record a fetcher returns
    (``TSProfile``, ``BathyGrid``, ``SeabedSample``, ...) gives its
    ``.provenance``, none when that is ``None`` (user-supplied data), and an
    ``AlongTrack`` its tuple of per-waypoint records. Anything else is
    refused in ``who``'s name, a model (its ``.model_source`` is the
    engine's record) and an object whose ``.provenance`` is not a data
    record included."""
    def wrap(x):
        if isinstance(x, DataProvenance):
            return x
        if isinstance(x, DataSource):
            return DataProvenance(source=x)
        if isinstance(x, str) and x in SOURCES:
            return DataProvenance(source=SOURCES[x])
        raise ConfigurationError(
            f"{who}: unknown source id {x!r}; valid ids: {sorted(SOURCES)}."
        )

    if obj is None:
        return [DataProvenance(source=s) for s in SOURCES.values()]
    if hasattr(obj, 'data_sources'):       # an Environment / carrier
        return list(obj.data_sources)
    if hasattr(obj, 'provenance_id'):      # a model: the engine's record
        raise ConfigurationError(
            f"{who}: a {type(obj).__name__} carries no data sources; its "
            f".model_source is the engine's record.",
            remediation=(
                "A model's own reference is its .citation. Pass an "
                "Environment or carrier (its .data_sources), a record a "
                "fetcher returned, a DataProvenance or DataSource, a "
                "source id, or an iterable of those."))
    if hasattr(obj, 'provenance'):         # a record a fetcher returned
        prov = obj.provenance
        if prov is None:
            return []
        if isinstance(prov, tuple) and all(
                isinstance(p, DataProvenance) for p in prov):
            return list(prov)              # an AlongTrack: one per waypoint
        if not isinstance(prov, (DataProvenance, DataSource, str)):
            raise ConfigurationError(
                f"{who}: a {type(obj).__name__} carries no data sources; its "
                f".provenance is a {type(prov).__name__}.",
                remediation=(
                    "Pass an Environment or carrier (its .data_sources), a "
                    "record a fetcher returned, a DataProvenance or "
                    "DataSource, a source id, or an iterable of those."))
        return [wrap(prov)]
    if isinstance(obj, (str, DataSource, DataProvenance)):  # a single id/source
        obj = [obj]
    try:
        items = list(obj)
    except TypeError:
        raise ConfigurationError(
            f"{who}: a {type(obj).__name__} carries no data sources.",
            remediation=(
                "Pass an Environment or carrier (its .data_sources), a "
                "record a fetcher returned (its .provenance), a "
                "DataProvenance or DataSource, a source id, or an iterable "
                "of those."),
        ) from None
    return [wrap(s) for s in items]


def citations(obj=None) -> str:
    """Render the attribution and citation text the sources require.

    One block per source (name, licence, attribution, citation, what was
    fetched when known), flagged where commercial use is not confirmed.

    Parameters
    ----------
    obj : object, optional
        An ``Environment`` or carrier (its ``.data_sources``), a record a
        fetcher returned (its ``.provenance``), a source id, a
        :class:`DataSource` or :class:`DataProvenance`, or an iterable of
        them. Default is None: the whole catalogue.

    Returns
    -------
    str
        The text. A source read at several points (a transect's columns) gets
        one block whose ``Fetched:`` line gives the count, the span of their
        offsets and where the largest is.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown source id; a model, or an object carrying
        no data sources.

    See Also
    --------
    provenance_table : The same as a table.
    DataSource : One catalogue entry.

    Examples
    --------
    >>> import uacpy
    >>> print(uacpy.data.citations('gebco').splitlines()[0])
    GEBCO grid  [Public domain (attribution requested)]
    """
    by_source = {}
    for prov in _resolve(obj):
        by_source.setdefault(prov.source.id, []).append(prov)
    blocks = []
    for records in by_source.values():
        src = records[0].source
        lines = [f"{src.name}  [{src.license}]",
                 f"  Attribution: {src.attribution}",
                 f"  Cite:        {src.citation}"]
        fetched = _fetch_summary_line(records)
        if fetched is not None:
            lines.append(fetched)
        if not src.commercial_use:
            lines.append("  ⚠ Commercial use not confirmed — verify licence terms")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def provenance_table(*objs):
    """Return every dataset and engine behind ``objs`` as a table.

    A ``pandas.DataFrame``, one row each; needs the optional extra
    ``uacpy[xarray]``. A transect has
    one row per column read.

    Parameters
    ----------
    *objs : object
        What :func:`citations` takes, and results: a result adds a row for
        its engine (``model_source``), one per engine for a result of
        several. No argument tabulates the data catalogue.

    Returns
    -------
    pandas.DataFrame
        Columns ``kind`` (``'data'`` or ``'engine'``), ``id``, ``name``,
        ``license``, ``commercial_use``, ``citation``, ``product``,
        ``data_date``, ``requested_date``, ``data_point``,
        ``requested_point``, ``offset_km``, ``offset_days``, ``point_kind``,
        ``cell_size_deg``, ``from_neighbour_cell`` and ``range`` (None for an
        engine).

    Raises
    ------
    ConfigurationError
        Without a code: pandas not installed; what :func:`citations` refuses.

    See Also
    --------
    citations : The same as text.
    DataProvenance : One row's record.

    Examples
    --------
    >>> import uacpy
    >>> table = uacpy.data.provenance_table('gebco')  # doctest: +SKIP
    >>> uacpy.data.SOURCES['gebco'].name
    'GEBCO grid'
    """
    pandas = require_extra('pandas', 'provenance_table')
    rows = []
    for obj in (objs or (None,)):
        model_source = getattr(obj, 'model_source', None)
        if model_source is not None:
            # A result derived from several models (a tl_difference) holds
            # a tuple of records: one engine row each.
            records = (model_source if isinstance(model_source, tuple)
                       else (model_source,))
            for record in records:
                rows.append({
                    'kind': 'engine', 'id': record.id,
                    'name': record.name, 'license': record.license,
                    'commercial_use': record.commercial_use,
                    'citation': record.citation_for(obj.model),
                    'product': None, 'data_date': None,
                    'requested_date': None, 'data_point': None,
                    'requested_point': None, 'offset_km': None,
                    'offset_days': None, 'point_kind': None,
                    'cell_size_deg': None, 'from_neighbour_cell': None,
                    'range': None})
            continue
        for prov in _resolve(obj, who='provenance_table'):
            src = prov.source
            rows.append({
                'kind': 'data', 'id': src.id, 'name': src.name,
                'license': src.license,
                'commercial_use': src.commercial_use,
                'citation': src.citation, 'product': prov.product,
                'data_date': prov.data_date,
                'requested_date': prov.requested_date,
                'data_point': prov.data_point,
                'requested_point': prov.requested_point,
                'offset_km': prov.offset_km,
                'offset_days': prov.offset_days,
                'point_kind': prov.point_kind,
                'cell_size_deg': prov.cell_size_deg,
                'from_neighbour_cell': prov.from_neighbour_cell,
                'range': prov.range})
    return pandas.DataFrame(rows)

