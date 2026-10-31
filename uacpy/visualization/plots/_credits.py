"""The credit line under a figure: the data sources and the models a figure
draws from."""

from __future__ import annotations

import contextlib
from typing import NamedTuple, Optional

from uacpy.core.exceptions import ProvenanceWarning
from uacpy.visualization.plots._figure import _plot_warn


# ─────────────────────────────────────────────────────────────────────────────
# Provenance footnotes — data-source and model credits
# ─────────────────────────────────────────────────────────────────────────────


def _credit_attributions(show_data_credit, *, carrier=None):
    """Resolve a ``show_data_credit`` plotter argument to attribution strings.

    Accepts ``None`` / ``False`` (no credit), ``True`` (use ``carrier`` — the
    plot's own provenance object), an object with a ``.data_sources`` attribute
    (an ``Environment`` or ``Result``), an iterable of ``DataSource`` / str, or a
    single ``DataSource`` / str. Returns the de-duplicated attribution texts.
    """
    if not show_data_credit:
        return []
    if show_data_credit is True:                       # use the plot's own provenance
        items = list(getattr(carrier, 'data_sources', None) or [])
    else:
        items = getattr(show_data_credit, 'data_sources', None)
        if items is None:                         # an explicit list / DataSource / str
            items = (list(show_data_credit)
                     if isinstance(show_data_credit, (list, tuple, set))
                     else [show_data_credit])
    out, seen = [], set()
    for s in items:
        # An item is a DataProvenance (→ its .source), a bare DataSource, or a
        # plain string the caller passed.
        src = getattr(s, 'source', s)
        attr = (getattr(src, 'attribution', None)
                or (src if isinstance(src, str) else getattr(src, 'name', None)))
        if attr and attr not in seen:
            seen.add(attr)
            out.append(attr)
    return out


class _ModelCredit(NamedTuple):
    """One model credit of a figure: its text, the engine record it names
    (``None`` for a credit given as text), and ``derived``: whether it names
    the engine by its record only — an operand of a result derived from
    several runs (a member of a tuple ``model_source``), or a result naming
    no model of its own — rather than as a model's own result."""

    text: str
    record: Optional[object] = None
    derived: bool = False


def _model_attribution(result):
    """The texts of :func:`_model_credits`: the one-line model credits of
    ``result``."""
    return [credit.text for credit in _model_credits(result)]


def _model_credits(result):
    """The one-line model credits ``"<model> (<backend>) — <author>"`` of a
    result, one per :class:`~uacpy.models.provenance.ModelProvenance` its
    ``model_source`` holds: a list of :class:`_ModelCredit`, empty when the
    result carries none. A
    result derived from two runs (``metrics.tl_difference``) holds the tuple
    of both engines' records and is credited with both, each by its record's
    name. A result read from a file, and a record derived from a result
    (``ModeDispersion``, ``ExcitationPattern``), name the engine(s) by
    ``model_source_id`` and are credited as the result was.
    ``(<backend>)`` names the binary that ran (``result.backend``) when it
    is not the model's own name: Bellhop's
    ``cuda`` / ``cxx`` / ``fortran``, Kraken's ``krakenc``, RAM's
    ``mpirams`` / ``ramgeo`` / ``rams`` / ``ramsurf``. The model-side
    counterpart of the data-source attributions resolved by
    :func:`_credit_attributions`."""
    src = getattr(result, 'model_source', None)
    source_id = getattr(result, 'model_source_id', None)
    if src is None and source_id is not None:
        # A result read from a file names its engine(s) by id only.
        # An id the catalogue does not hold is credited by itself.
        from uacpy.models.provenance import MODEL_PROVENANCE
        src = (tuple(MODEL_PROVENANCE.get(i, i) for i in source_id)
               if isinstance(source_id, tuple)
               else MODEL_PROVENANCE.get(source_id, source_id))
    if src is None:
        return []
    if isinstance(src, tuple):
        return [_ModelCredit(record) if isinstance(record, str)
                else _ModelCredit(f"{record.name} — {record.attribution}",
                                  record, derived=True)
                for record in src]
    if isinstance(src, str):
        return [_ModelCredit(src)]
    model = getattr(result, 'model', '') or ''
    name = model or src.name
    backend = getattr(result, 'backend', '') or ''
    if backend and backend.lower() != name.lower():
        name = f"{name} ({backend})"
    # A result naming no model of its own (a difference of two runs of one
    # engine family) is credited by its record, as an operand is.
    return [_ModelCredit(f"{name} — {src.attribution}", src,
                         derived=not model)]


def _add_model_credit(credits, new):
    """Add ``new`` to a figure's model ``credits`` (a list of
    :class:`_ModelCredit`) so that each engine is listed once: a credit with
    the same text is not repeated; an operand of a derived result (a
    ``tl_difference``) whose engine a result of its own already credits adds
    nothing; and a result's own credit takes the place of an earlier operand
    credit naming the same engine, so the engine is spelled the way its own
    panel spells it."""
    if any(credit.text == new.text for credit in credits):
        return
    if new.record is not None:
        same = [i for i, credit in enumerate(credits)
                if credit.record is not None and credit.record == new.record]
        if new.derived and same:
            return
        operands = [i for i in same if credits[i].derived]
        if not new.derived and operands:
            credits[operands[0]] = new
            for i in reversed(operands[1:]):
                del credits[i]
            return
    credits.append(new)


def _credit_lines(data_attributions, model_attributions):
    """Compose the footnote rows from data + model provenance.

    One citation per line, stacked, the ``Model`` group above the ``Data``
    group. Each group is labelled on its first line; further lines are
    padded with spaces to align under it, which holds in the fixed-pitch
    font :func:`_draw_credit` sets. One harmonised layout for environment
    plots (data only), result plots (model, plus data when an env is
    supplied), maps and figures holding several models.
    """
    groups = [(label, list(items)) for label, items in
              (("Model:", model_attributions), ("Data:", data_attributions))
              if items]
    if not groups:
        return []
    width = max(len(label) for label, _ in groups)
    indent = " " * (width + 1)
    lines = []
    for label, items in groups:
        lines.append(f"{label.ljust(width)} {items[0]}")
        lines.extend(f"{indent}{item}" for item in items[1:])
    return lines


class _FigureCredit:
    """The credit footnote of one figure: every model and data source drawn
    into it, each once, in the order they arrived; the axes it is centred
    under, if any; the text it last wrote; and ``held``, the number of
    composite plotters drawing their panels into it (while one is, the
    plotters it calls add nothing)."""

    def __init__(self):
        self.models, self.data = [], []
        self.center_ax, self.text, self.held = None, '', 0


def _figure_credit(fig):
    """``(root, record)``: the figure ``fig`` belongs to — a SubFigure's
    footnote is its figure's, one per figure — and the :class:`_FigureCredit`
    it carries, made on first use. A SubFigure's ``figure`` is its root
    figure, and a Figure's is itself."""
    root = fig.figure
    record = getattr(root, '_uacpy_credit', None)
    if record is None:
        record = root._uacpy_credit = _FigureCredit()
    return root, record


@contextlib.contextmanager
def _credit_held(fig):
    """Hold ``fig``'s credit footnote while a composite plotter draws its
    panels with the single-panel plotters: inside the block they add
    nothing, and the composite then credits the figure itself, by its own
    ``show_data_credit=``."""
    _, record = _figure_credit(fig)
    record.held += 1
    try:
        yield
    finally:
        record.held -= 1


def _draw_credit(fig, data_attributions=(), *, model=None,
                 center_ax=None, reserve=True):
    """Add data sources and models to the grey provenance footnote along the
    bottom of ``fig``'s figure, and draw it.

    Draws the licence-**required attribution** for the data **and** the
    models drawn into the figure — the way a scientific figure credits its
    sources. The credit follows the result: a plotter drawing into a
    caller's axes or figure adds what it drew to that figure's footnote, as
    one that opened its own figure does. The footnote is rebuilt from
    everything drawn into the figure, each model (``model``: one attribution
    or a list) and each data source once; several models are listed one per
    line under ``Model:``. Centred under ``center_ax`` when one is given
    (e.g. the map panel; later additions keep it there), else bottom-left.

    The footnote is the figure's ``supxlabel``, the bottom label matplotlib's
    layout engines lay out: a constrained figure and a later
    ``fig.tight_layout()`` both keep the panels' labels clear of it. On a
    figure with no layout engine, ``reserve`` raises the subplot bottom until
    every axes' tick and axis labels clear it (``False`` when the caller lays
    the figure out with ``tight_layout`` after drawing it). A ``supxlabel``
    the caller wrote is not drawn over: a
    :class:`~uacpy.core.exceptions.ProvenanceWarning` hands them the
    footnote's text instead.
    """
    root, record = _figure_credit(fig)
    if record.held:
        return
    for credit in ([model] if isinstance(model, str) else model or ()):
        if credit:
            _add_model_credit(record.models, credit
                              if isinstance(credit, _ModelCredit)
                              else _ModelCredit(credit))
    for attribution in data_attributions:
        if attribution not in record.data:
            record.data.append(attribution)
    if center_ax is not None:
        record.center_ax = center_ax
    text = "\n".join(_credit_lines(record.data,
                                   [credit.text for credit in record.models]))
    if not text:
        return
    caller_label = root.get_supxlabel()
    if caller_label and caller_label != record.text:
        _plot_warn(
            f"The figure's supxlabel {caller_label!r} is the caller's, so the "
            f"credit footnote is not drawn over it; credit the figure "
            f"yourself (fig.text(...)): {text}", ProvenanceWarning)
        return
    if record.center_ax is not None:
        # The axes' position is a fraction of its own (Sub)Figure; the
        # footnote's x is a fraction of the root figure.
        pos = record.center_ax.get_position()
        x_px = record.center_ax.figure.transSubfigure.transform(
            (pos.x0 + pos.width / 2.0, 0.0))[0]
        x, ha = root.transFigure.inverted().transform((x_px, 0.0))[0], 'center'
    else:
        x, ha = 0.012, 'left'
    # The column under each label is padded with spaces (_credit_lines): a
    # fixed-pitch font sets them as wide as the label, and the lines are
    # left-aligned inside a centred block.
    credit = root.supxlabel(text, x=x, ha=ha, va='bottom', multialignment='left',
                            family='monospace', fontsize='x-small',
                            color='0.45', linespacing=1.5)
    record.text = text
    if reserve and root.get_layout_engine() is None:
        _reserve_credit_margin(root, credit)


def _reserve_credit_margin(fig, credit, pad_px=4.0):
    """Raise the subplot bottom by the measured overlap between the credit
    and the lowest axis label, so the footnote never runs into an x-label.

    Measured, not a per-line constant: a fixed ``0.06 + 0.025/line`` margin
    puts a one-line credit 7 px inside plot_overview's longitude label and a
    two-line one 22 px inside it.
    """
    renderer = fig.canvas.get_renderer()
    top = credit.get_window_extent(renderer).y1 + pad_px
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    lowest = min((b.y0 for b in boxes if b is not None), default=top)
    if top > lowest:
        fig.subplots_adjust(
            bottom=fig.subplotpars.bottom + (top - lowest) / fig.bbox.height)


def _draw_result_credit(fig, *results, env=None, show_data_credit=True,
                        **draw_kw):
    """Add the models that produced ``results`` and the data sources of
    ``results`` and ``env`` to ``fig``'s credit footnote
    (:func:`_draw_credit`).

    The single call every result plotter makes, on a figure it opened or a
    caller's — keeps data + model credit rendering identical across
    :func:`plot_field`, `plot_rays`, … . A result with no model provenance
    (a Field built from the caller's arrays) adds no model; one derived from
    two runs adds both, each engine once in the figure
    (:func:`_add_model_credit`). With ``show_data_credit=True`` the data
    credited are each result's own ``data_sources`` (the environment its
    run read), then those of ``env`` when one is drawn, each attribution
    once."""
    if show_data_credit is True:
        show_data_credit = [record for r in (*results, env)
                            for record in getattr(r, 'data_sources', ())
                            or ()]
    _draw_credit(fig, _credit_attributions(show_data_credit),
                 model=[credit for r in results
                        for credit in _model_credits(r)], **draw_kw)
