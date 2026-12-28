"""Figures and axes of the plotters: the typed-error decorator and the
warnings a plotter gives, a new figure or axes pair, the constrained-layout
figure of a grid and its colorbar, titles."""

from __future__ import annotations

import difflib
import functools
import inspect
import re
import warnings

import numpy as np
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine

from uacpy.core._warn_frames import USER_FRAME_SKIP
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.visualization.style import COLORBAR_FRACTION, COLORBAR_PAD


def _close_figures_since(before) -> None:
    """Close every pyplot figure opened after the ``before`` snapshot."""
    import matplotlib.pyplot as plt
    for num in set(plt.get_fignums()) - before:
        plt.close(num)


#: How alike a refused keyword and one of the plotter's own must be
#: (``difflib``'s ratio) before the refusal offers it. Above the 0.6 the
#: carriers use for an unknown field: a refused keyword is as often a
#: matplotlib property misspelt (``colour=``) as one of the plotter's dozen,
#: and a loose match would then name the wrong one (``contours=``).
_KEYWORD_HINT_CUTOFF = 0.75


def _keyword_names(function) -> list:
    """The keywords ``function`` names, as a refusal lists them: every named
    parameter after the drawn object, but the internal ``who``."""
    return [name for name, param
            in list(inspect.signature(function).parameters.items())[1:]
            if name != 'who' and param.kind in (param.POSITIONAL_OR_KEYWORD,
                                                param.KEYWORD_ONLY)]


def _mark_keywords_not_taken(exc, keywords) -> None:
    """Record on ``exc`` — matplotlib's error for a keyword no artist takes,
    on its way out of a plotter — the plotter keywords the view being drawn
    does not take (a line cut takes no ``show_colorbar=``), so the refusal
    :func:`typed_plot_error` words lists and suggests none of them."""
    exc._keywords_not_taken = (frozenset(keywords)
                               | getattr(exc, '_keywords_not_taken',
                                         frozenset()))


def typed_plot_error(plotter=None, *, who=None, keywords_of=()):
    """Decorator: surface a plotter's raw degenerate-input exceptions as a typed
    :class:`~uacpy.core.exceptions.ConfigurationError`, leaving no figure behind.

    Used bare (``@typed_plot_error``) on a public plotter, whose own name is
    the call the user made. A private plotter reached through a result's
    ``.plot()`` — the labelled twins of ``Rays``, ``Arrivals``, ``Modes``,
    ``ReflectionCoefficient``, ``Covariance``, ``Replicas``, and a Field's
    own views and its panels per source depth — names that call instead: ``who`` is that name, or
    a callable of the plotter's arguments — ``who=lambda *args, who, **kwargs:
    who`` on a labelled twin, which is handed the call's name (``Rays.plot``,
    ``plot_result``), or a carrier-class reading for a private plotter that
    several carrier classes share. Every other ``.plot()`` (a Field's sonar
    maps, difference map, ambiguity surface and views from above,
    ``GreensFunction``, the signal and comms results) calls its public
    plotter directly, so a refusal there names that plotter — the function
    the ``.plot()`` docstring says it calls.

    Many plotters pass arrays straight to matplotlib (or index ``[0]``/``[-1]``
    for axis limits, subscript result dicts like an arrival's ``['delay']``,
    or reduce with ``.max()``), so empty / mismatched-length / out-of-range /
    wrong-shape / missing-key input leaks a bare
    ``IndexError``/``KeyError``/``ValueError`` instead of the typed error the
    result-consuming plotters raise. This converts those (and only those) into
    a clear ``ConfigurationError`` while letting an already-typed
    ``ConfigurationError`` pass through unchanged. ``TypeError`` is
    deliberately not caught — a genuine wrong-type call should surface as
    itself, not be relabelled an input error. A call a plotter named by
    ``who`` does not admit (``rc.plot(value='dB')``) stays a ``TypeError``,
    but names ``who`` and lists the keywords the view takes, instead of the
    private function Python's own message names.

    A keyword that neither the plotter nor the matplotlib call it forwards
    to takes is refused with the plotter's own keywords listed, the one
    close to it named: matplotlib's message names its artist
    (``QuadMesh.set()``), not ``show_colorbar=``. ``keywords_of`` names the
    plotters whose keywords this one hands on through its ``**kwargs``
    (:func:`plot_field` for a Field's ``.plot()``), which its own signature
    does not list; the ones the view drawn does not take
    (:func:`_mark_keywords_not_taken`) are left out, so the refusal never
    answers with a keyword that view would refuse in turn.

    Several plotters build their figure before the operation that can raise, so
    any figure opened during a failed call is closed before the exception
    propagates — a rejected call leaves pyplot's registry exactly as it found
    it."""
    if plotter is None:
        return functools.partial(typed_plot_error, who=who,
                                 keywords_of=keywords_of)

    def _name(args, kwargs):
        if who is None:
            return plotter.__name__
        return who(*args, **kwargs) if callable(who) else who

    signature = inspect.signature(plotter)
    # The keywords a view takes, as its refusal lists them: its own, then
    # those of the plotters it hands its ``**kwargs`` to.
    own = list(dict.fromkeys(
        name for function in (plotter, *keywords_of)
        for name in _keyword_names(function)))
    taken = ', '.join(f'{name}=' for name in own)

    @functools.wraps(plotter)
    def wrapper(*args, **kwargs):
        import matplotlib.pyplot as plt
        if who is not None:
            try:
                signature.bind(*args, **kwargs)
            except TypeError as exc:
                # ``bind`` words the problem without a function name.
                raise TypeError(f"{_name(args, kwargs)}() {exc}; it takes "
                                f"{taken}.") from None
        before = set(plt.get_fignums())
        try:
            return plotter(*args, **kwargs)
        except (IndexError, KeyError, ValueError) as exc:
            _close_figures_since(before)
            # An index past the end is what an empty or mismatched array
            # raises, so that one gets the array remedy; a bad value or key
            # (a colormap name, a keyword's value) explains itself.
            remedy = (". Check the arrays are non-empty and their "
                      "lengths/shapes match the plotter's expected inputs"
                      if isinstance(exc, IndexError) else "")
            raise ConfigurationError(
                f"{_name(args, kwargs)}: invalid plot input "
                f"({type(exc).__name__}: {exc}){remedy}."
            ) from exc
        except AttributeError as exc:
            _close_figures_since(before)
            # matplotlib reports a keyword no artist takes as
            # "Artist.set() got an unexpected keyword argument 'x'"; that is
            # a keyword the plotter forwarded, so name it as the caller's.
            refused = re.search(r"unexpected keyword argument '(\w+)'",
                                str(exc))
            if refused is None:
                raise
            not_taken = getattr(exc, '_keywords_not_taken', ())
            here = [name for name in own if name not in not_taken]
            close = difflib.get_close_matches(
                refused[1], here, n=1, cutoff=_KEYWORD_HINT_CUTOFF)
            listed = ', '.join(f'{name}=' for name in here)
            raise ConfigurationError(
                f"{_name(args, kwargs)}: a keyword was passed that neither this "
                f"plotter nor the matplotlib call it forwards to takes "
                f"({exc}).",
                remediation=(
                    (f"Did you mean {close[0]!r}? " if close else "")
                    + (f"This plotter's own keywords are {listed}; any "
                       f"other is handed to matplotlib." if here else
                       "Every keyword of this plotter is handed to "
                       "matplotlib."))
            ) from exc
        except Exception:
            _close_figures_since(before)
            raise
    return wrapper


def _plot_warn(message, category) -> None:
    """Warn ``message`` as ``category`` (a :class:`~uacpy.core.exceptions.UACPYWarning`
    subclass) from inside a plotter, attributed to the **user's** call line.

    Every plotter is decorated, so a raw ``warnings.warn`` lands one frame
    short and blames this module: the user is told to change a knob and handed
    a line in uacpy, and a ``-W`` filter keyed on their own module never
    matches.

    Attribution walks out to the first frame outside the package rather than
    counting frames, so a plotter, a helper the plotter calls, and a public
    function reached without any plotter at all (:func:`land_polygons`) all
    name the user's own line. Counting cannot cover the last of those: a
    count that suits the decorated plotter chain overshoots the direct call
    by the two frames the chain contributes."""
    warnings.warn(message, category, skip_file_prefixes=USER_FRAME_SKIP)


def fig_ax(ax, figsize):
    """Return ``(fig, ax)``: a fresh figure of ``figsize`` when ``ax is None``,
    else the supplied axis and its parent figure. Shared by the DSP / comms /
    noise plotters so they all honour the ``ax=None`` convention identically."""
    import matplotlib.pyplot as plt
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def _axes_colorbar(fig, mappable, *, ax, **colorbar_kw):
    """``fig.colorbar(mappable, ax=ax, **colorbar_kw)`` at the house
    geometry of a bar beside one axes (``COLORBAR_FRACTION``,
    ``COLORBAR_PAD``), so plotters drawn side by side through ``ax=`` keep
    plot areas of one size."""
    return fig.colorbar(mappable, ax=ax, fraction=COLORBAR_FRACTION,
                        pad=COLORBAR_PAD, **colorbar_kw)


#: Gap between a heatmap and its colorbar, as a fraction of the panel's
#: width (the family's ``pad=0.02``).
_PANEL_BAR_PAD = 0.02


#: matplotlib's colorbar long-to-short ratio for a bar one panel tall.
_PANEL_BAR_ASPECT = 20.0


def _grid_colorbar(fig, mappable, panels, nrows, ncols, **colorbar_kw):
    """One colorbar beside an ``(nrows, ncols)`` grid of ``panels``, its room
    taken from them by the figure's layout engine.

    The bar runs the grid's full height: its long-to-short ratio is
    matplotlib's ``_PANEL_BAR_ASPECT`` per row, inside matplotlib's default
    slot (measured: at the fixed ratio and a slot sized for one panel, a bar
    beside two rows spans about one). Its gap is one panel's
    ``_PANEL_BAR_PAD`` of the grid width."""
    return fig.colorbar(mappable, ax=list(panels), pad=_PANEL_BAR_PAD / ncols,
                        aspect=_PANEL_BAR_ASPECT * nrows, **colorbar_kw)


class _ConstrainedFigure(Figure):
    """The figure a multi-panel plotter opens: laid out by matplotlib's
    constrained engine, whose ``tight_layout()`` re-runs that engine.

    matplotlib refuses to switch a figure holding a colorbar from the
    constrained engine to the tight one ("Colorbar layout of new layout
    engine not compatible with old engine, and a colorbar has been
    created"), so the ``fig.tight_layout()`` or ``plt.tight_layout()`` a
    user calls on such a figure would raise; here it lays the figure out
    again and leaves every panel where the constrained engine put it.
    ``pad``, ``h_pad``, ``w_pad`` and ``rect`` are tight-layout settings
    this engine does not read, so passing one gives a notice. On a figure
    whose engine was changed, ``tight_layout()`` is matplotlib's own."""

    def tight_layout(self, *, pad=1.08, h_pad=None, w_pad=None, rect=None):
        engine = self.get_layout_engine()
        if not isinstance(engine, ConstrainedLayoutEngine):
            return super().tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad,
                                        rect=rect)
        given = ([] if pad == 1.08 else ['pad']) + [
            name for name, value in (('h_pad', h_pad), ('w_pad', w_pad),
                                     ('rect', rect)) if value is not None]
        if given:
            _plot_warn(
                f"tight_layout(): {', '.join(given)} "
                f"{'is' if len(given) == 1 else 'are'} not used, because "
                f"this figure is laid out by matplotlib's constrained "
                f"engine, which tight_layout() re-runs. Set its padding "
                f"with fig.get_layout_engine().set(w_pad=…, h_pad=…, "
                f"rect=…).", FallbackWarning)
        engine.execute(self)


def _grid_figure(fig, nrows, ncols, figsize, default_figsize, *, who,
                 **subplots_kw):
    """``(fig, axes, owns_fig)`` for a multi-panel plotter's ``fig=`` argument.

    ``fig=None`` opens a new :class:`_ConstrainedFigure` of ``figsize``
    (``default_figsize`` when that is ``None``), which the plotter owns,
    laid out by matplotlib's constrained layout: the panels' labels, a
    colorbar added with ``fig.colorbar(mappable, ax=panels)``, the figure
    title and the credit footnote all take their room without a measuring
    pass, and a ``tight_layout()`` call lays it out again.
    A ``Figure`` or ``SubFigure`` handed in takes the ``(nrows, ncols)`` grid
    via its own ``subplots``, so the panels can sit inside a larger
    publication figure; the caller owns that one's size and layout, so
    ``figsize=`` alongside it is refused rather than ignored, and what the
    panels draw is credited in its figure's footnote. ``axes`` is always the
    2-D ``(nrows, ncols)`` array."""
    import matplotlib.pyplot as plt
    if fig is None:
        fig, axes = plt.subplots(
            nrows, ncols, figsize=default_figsize if figsize is None else figsize,
            squeeze=False, layout='constrained',
            FigureClass=_ConstrainedFigure, **subplots_kw)
        return fig, axes, True
    if not hasattr(fig, 'subplots') or not hasattr(fig, 'add_axes'):
        raise ConfigurationError(
            f"{who}: fig= must be a matplotlib Figure or SubFigure; got "
            f"{type(fig).__name__}.",
            remediation="fig = plt.figure(layout='constrained'), or one "
                        "panel of fig.subfigures(...).")
    if figsize is not None:
        raise ConfigurationError(
            f"{who}: figsize= sizes a new figure, and fig= hands in one that "
            f"already has its size — give one of them.")
    return fig, fig.subplots(nrows, ncols, squeeze=False, **subplots_kw), False


def invert_yaxis_once(ax) -> None:
    """Point the y axis downward (depth, or TL in dB), idempotently.

    ``Axes.invert_yaxis`` toggles, so calling a plotter twice into the same
    ``ax=`` would flip the axis back to increasing-upward. Every plotter goes
    through here so overlays compose."""
    if not ax.yaxis_inverted():
        ax.invert_yaxis()


def _axes_pair(who: str, ax, panels: str, layout: str):
    """``ax`` unpacked as the two axes ``panels`` of a two-panel plotter.

    Every single-panel plotter takes one ``Axes``, so a single one is the
    natural thing to hand a two-panel plotter too; unpacking it fails inside
    the plotter with a ``TypeError`` that names neither the argument nor what
    it wants. The test is the two-target unpack itself, so it admits exactly
    what unpacks into two Axes and cannot narrow it: a tuple, a list, the
    ndarray ``plt.subplots`` returns, ``axs.ravel()``, ``axs.flat``.
    ``panels`` names the pair (``'(ax_mag, ax_phase)'``) and ``layout`` the
    ``plt.subplots`` call the remediation hands back, one whose second
    return value the test admits."""
    try:
        first, second = ax
    except (TypeError, ValueError):
        try:
            given = str(len(ax))
        except TypeError:
            given = '1'
    else:
        if hasattr(first, 'plot') and hasattr(second, 'plot'):
            return first, second
        given = f"a {type(first).__name__} and a {type(second).__name__}"
    raise ConfigurationError(
        f"{who}: draws two panels {panels}, so it needs a pair of Axes; "
        f"got {given}.",
        remediation=f"Pass ax=(a, b) — the second return value of {layout} "
                    f"is one; or leave ax=None for a new figure.")


def _label_shared_x_outer(ax) -> None:
    """Drop the x-axis label of a panel whose x axis is shared with another
    and that has a row below it in its grid, as matplotlib's ``sharex=True``
    hides its tick labels: only the bottom row of a shared stack is labelled,
    so an inner label does not print into the next panel's title. A panel
    sharing nothing keeps its label. The row is read in the caller's grid
    (the topmost subplot spec): a colorbar beside the panel nests it in a
    grid of its own."""
    spec = ax.get_subplotspec()
    if spec is None or spec.get_topmost_subplotspec().is_last_row():
        return
    if len(ax.get_shared_x_axes().get_siblings(ax)) > 1:
        ax.set_xlabel('')


def _colorbar_extend(levels, clim) -> str:
    """The colorbar ``extend`` of a map whose drawn ``levels`` are mapped on
    ``clim``: an arrow at each end of the window a level runs past, so a
    saturated colour reads as "at least this", not as the end value. A
    no-energy cell (``±inf``) is past every window; a NaN is not drawn."""
    lo, hi = clim
    drawn = np.asarray(np.ma.filled(levels, np.nan), dtype=float)
    drawn = drawn[~np.isnan(drawn)]
    if drawn.size == 0 or lo is None or hi is None:
        return 'neither'
    below, above = bool(drawn.min() < lo), bool(drawn.max() > hi)
    if below and above:
        return 'both'
    return 'min' if below else 'max' if above else 'neither'


def _title_or(title, default):
    """The title to draw: ``default`` only when the caller gave none.

    ``title=None`` is "not given"; ``title=''`` is a caller asking for **no**
    title, and is a legitimate value that must be honoured. ``title or
    default`` conflates the two because the empty string is falsy, so
    ``plot_field(f, title='')`` would come back captioned ``Depth = 50 m``.
    """
    return default if title is None else title


#: The keywords ``Axes.stem`` itself takes; it forwards no other.
_STEM_KEYWORDS = ('linefmt', 'markerfmt', 'basefmt', 'bottom', 'label',
                  'orientation')


def _stem(ax, x, y, mpl_kw, *, who, **stem_kw):
    """``ax.stem(x, y)`` with the caller's matplotlib keywords: those
    ``Axes.stem`` takes go to it (over ``stem_kw``, the plotter's own), and
    every other one is set on the stem lines and the head markers, each
    artist taking those it has a setter for; a keyword neither has is
    refused naming ``who``."""
    own = {k: v for k, v in mpl_kw.items() if k in _STEM_KEYWORDS}
    rest = {k: v for k, v in mpl_kw.items() if k not in _STEM_KEYWORDS}
    container = ax.stem(x, y, **{**stem_kw, **own})
    artists = (container.stemlines, container.markerline)
    unknown = [k for k in rest
               if not any(hasattr(a, f'set_{k}') for a in artists)]
    if unknown:
        raise ConfigurationError(
            f"{who}: {', '.join(unknown)} is not a keyword of the stems or "
            f"their markers.",
            remediation="Pass Line2D / LineCollection properties (color=, "
                        "alpha=, lw=, …) or Axes.stem's own (linefmt=, "
                        "markerfmt=, …).")
    for artist in artists:
        artist.set(**{k: v for k, v in rest.items()
                      if hasattr(artist, f'set_{k}')})
    return container
