"""Vector plotters: the views of a :class:`~uacpy.core.results.VectorField`
the books draw — one :func:`~uacpy.plot.plot_field` panel per part, the
particle velocity at phase snapshots (Fahy, *Sound Intensity*, Fig. 3.11),
and intensity vectors and power-flux streamlines over a level map (Fahy
Figs 4.13-4.16 and 10.15; Williams, *Fourier Acoustics*, Figs 5.14 and
5.16). A vector sensor's stacked traces beside its hodographs are
:mod:`.vector_traces`'. None of these books draws a map of particle-motion
ellipses, and none is drawn here."""

from __future__ import annotations

from typing import Optional, Tuple, cast

import numpy as np

from uacpy.core._validate import (canonical_choice, require_finite,
                                  require_real_array)
from uacpy.core.acoustics.velocity import _vector_magnitude
from uacpy.core.environment import Environment
from uacpy.core.exceptions import ConfigurationError
from uacpy.core.results import VectorField
from uacpy.core.results.quantities import (_FLOW_FAMILIES,
                                           _INTENSITY_FAMILIES)
from uacpy.core.results.quantities import label as quantity_label
from uacpy.core.results.quantities import quantity
from uacpy.core.results.vector import (_NORTH_EAST_DOWN_WORDS,
                                       _is_north_east_down, _quantity_words)
from uacpy.core.units import m_to_km
from uacpy.visualization.plots._credits import _draw_result_credit
from uacpy.visualization.plots._figure import (_grid_colorbar, _grid_figure,
                                               _title_or, fig_ax,
                                               invert_yaxis_once,
                                               typed_plot_error)
from uacpy.visualization.plots._inputs import (_checked_decimation,
                                               _checked_dynamic_range_dB)
from uacpy.visualization.plots._overlays import (ZORDER_RAYS, _lattice,
                                                 _overlay_seafloor)
from uacpy.visualization.plots._values import (_coord_label,
                                               _pinned_subtitle,
                                               _value_symbol)
from uacpy.visualization.plots.fields import _draw_field, _drop_singleton_axes

#: The views :func:`plot_vector_field` draws of a vector: ``'levels'``, each
#: part as :func:`~uacpy.plot.plot_field` draws it, and ``'arrows'``, the
#: particle velocity at phase snapshots over its level. ``style=None``
#: chooses one by what the vector holds (:func:`_default_style`).
_STYLES = ('levels', 'arrows')

#: The views :func:`plot_intensity` draws of an intensity: its vectors, or
#: the streamlines of the power flux.
_INTENSITY_STYLES = ('arrows', 'streamlines')

#: Each arrow scale that is a power law: its exponent, and the exponent as
#: the caption writes it. Fahy draws intensity at |I|^¼ (Figs 4.13-4.16)
#: and |I|^½ (Fig. 4.26), so a field over several decades stays readable.
_ARROW_POWERS = {'fourth_root': (0.25, '^{1/4}'), 'sqrt': (0.5, '^{1/2}'),
                 'linear': (1.0, '')}

#: Every arrow scale: the power laws, and ``'dB'``, a length linear in
#: level over ``dynamic_range_dB`` below the longest vector (Williams'
#: visible vector length of 20-25 dB).
_ARROW_SCALES = (*_ARROW_POWERS, 'dB')

#: What :func:`plot_intensity` draws under the vectors: the intensity
#: level, or the transmission loss of the pressure beside a velocity.
_BACKGROUNDS = ('level', 'tl')

#: The most arrows drawn along each axis of a section (uacpy guidance): a
#: denser lattice paints the panel solid.
_MAX_ARROWS_PER_AXIS = 25

#: The least spacing (inches) of two arrows on the page (uacpy guidance):
#: closer, the arrows of a field spanning a few decades shrink to their
#: heads. A small panel (one of eight phases) draws fewer arrows for it.
_ARROW_PITCH_INCHES = 0.3

#: The fraction of the arrow pitch the longest arrow spans, so neighbours
#: do not touch.
_ARROW_FILL = 0.9

#: The arrows' shaft width (inches), and their heads in shaft widths: thin
#: enough that a short arrow keeps its direction legible.
_ARROW_STYLE = dict(units='inches', width=0.015, headwidth=3.0,
                    headlength=3.5, headaxislength=3.0, minlength=0.5)

#: The phase panels :func:`plot_vector_field` draws per row: Fahy's eight
#: snapshots read as two rows of four.
_PHASE_COLUMNS = 4

#: The defaults of the arrow keywords, which a view that does not read one
#: refuses it at any other value.
_DEFAULT_PHASE_DEG = 0.0
_DEFAULT_ARROW_SCALE = 'fourth_root'
_DEFAULT_DYNAMIC_RANGE_DB = 20.0


def _shared_axes(part, env) -> dict:
    """The ``plt.subplots`` sharing of the panels of a vector whose parts
    are drawn as :func:`plot_field` draws ``part``: the axes that carry a
    coordinate, never the one that carries values, which each panel scales
    for its own quantity (a loss runs down, a level up). A two-axis panel
    carries a coordinate on each; a line cut carries its coordinate on y
    for a depth cut (drawn downward, its values on x) and on x for any
    other."""
    drawn = list(_drop_singleton_axes(
        part, keep_cross_section=env is not None).coords)
    if len(drawn) == 2:
        return {'sharex': True, 'sharey': True}
    if drawn == ['depth']:
        return {'sharey': True}
    return {'sharex': True} if len(drawn) == 1 else {}


#: What reads each arrow keyword, as the refusal of one a view ignores
#: says it.
_KEYWORD_READERS = {'phase_deg': "style='arrows' reads it",
                    'arrow_scale': "the arrows read it",
                    'dynamic_range_dB': "arrow_scale='dB' reads it",
                    'arrow_depth_decimation': "the arrows read it",
                    'arrow_range_decimation': "the arrows read it"}


def _refuse_unread(who: str, view: str, **given) -> None:
    """Refuse each keyword of ``given`` (``name=(value, default)``) set to
    other than its default: ``view`` does not read it, and accepting it
    silently would look like it had an effect. The refusal names each such
    keyword and what reads it."""
    unread = [name for name, (value, default) in given.items()
              if value != default]
    if unread:
        raise ConfigurationError(
            f"{who}: {', '.join(f'{name}=' for name in unread)} "
            f"{'has' if len(unread) == 1 else 'have'} no effect on {view}.",
            remediation="Drop " + ' and '.join(
                f"{name}= ({_KEYWORD_READERS[name]})"
                for name in unread) + ".",
            code='plot.keyword_unused', parameter=unread[0])


def _check_vector(vf, who: str) -> None:
    """Refuse a ``vf`` that is not a VectorField, naming ``who``."""
    if not isinstance(vf, VectorField):
        raise ConfigurationError(
            f"{who}: expected VectorField, got {type(vf).__name__}.")


def _check_env(env, who: str) -> None:
    """Refuse an ``env`` that is neither None nor an Environment."""
    if env is not None and not isinstance(env, Environment):
        raise ConfigurationError(
            f"{who}: env must be an Environment; got {type(env).__name__}.")


#: Why a vector is not drawn as its vectors, by the cause
#: ``VectorField._vector_section`` names: the clause a refusal (and the
#: reason ``style=None`` draws levels) states.
_NOT_A_SECTION = {
    'sensor_frame': ("this vector is in a sensor's axes (x, y, z), and the "
                     "vectors are drawn from the radial and vertical "
                     "components"),
    'not_a_section': ("this vector is on no (depth, range) section of "
                      "several depths and several ranges"),
    'not_linear': ("this vector holds levels in dB, which keep neither "
                   "sign nor phase"),
}


def _section(vf: VectorField, who: str, view: str) -> VectorField:
    """``vf`` drawn as vectors in the plane of range and depth: the section
    ``VectorField._vector_section`` gives (its length-1 axes other than
    depth and range pinned), refused with the cause that rule names.
    ``view`` names what is drawn, for the refusals."""
    section, why = vf._vector_section()
    if section is not None:
        return section
    # No section comes with the cause it was refused for.
    refused = (f"{who}: {view} cannot be drawn: "
               f"{_NOT_A_SECTION[cast(str, why)]}")
    if why == 'sensor_frame':
        raise ConfigurationError(
            f"{refused}.",
            remediation="Draw the vector before to_sensor_axes() or "
                        "to_north_east_down(), or its parts with "
                        "plot_vector_field(style='levels').",
            code='plot.sensor_frame', parameter='vf')
    if why == 'not_linear':
        raise ConfigurationError(
            f"{refused}.",
            remediation="Draw the linear vector, or its levels with "
                        "plot_vector_field(style='levels').",
            code='plot.not_linear', parameter='vf')
    coords = vf.coords
    extra = [name for name, values in coords.items()
             if name not in ('depth', 'range') and values.size > 1]
    at = ', '.join(f'{name}=…' for name in extra)
    held = ' × '.join(f"{values.size} {name}" for name, values
                      in coords.items())
    raise ConfigurationError(
        f"{refused} ({held}).",
        remediation=(f"Take one value of {', '.join(extra)} first, "
                     f"vf.at({at}); an intensity may be averaged instead, "
                     f"intensity(average='band') over a band or "
                     f"average='time' over a record." if extra else
                     "Draw a grid of several receiver depths and ranges, "
                     "or the levels with plot_vector_field(style='levels')."),
        code='plot.not_a_section', parameter='vf')


def _level_caption(vector_quantity: str, component) -> str:
    """The colorbar label of the level of a vector's size, ``'Velocity
    level (dB re 1 nm/s)'``, ``'Reactive intensity level (dB re 1
    pW/m²)'``: the vector's quantity (:attr:`VectorField.quantity`) and the
    unit its components' level is registered in, the part of a component's
    dB label that follows its long name (the label without its unit, the
    same for every component of the quantity)."""
    registered = quantity(component.kind)
    unit = quantity_label(component.kind, 'dB')[
        len(registered.long_names['dB']):]
    name = vector_quantity.replace('_', ' ')
    return f"{name[:1].upper()}{name[1:]} level{unit}"


def _arrow_caption(component, arrow_scale: str, dynamic_range_dB: float,
                   longest: float) -> str:
    """What the arrows' length means, the scale named, and the size of the
    longest one: ``'arrows ∝ |I|^{1/4}, longest 3.2e-06 W/m²'``,
    ``'arrows linear in level over 20 dB, longest …'``."""
    if arrow_scale == 'dB':
        law = f"arrows linear in level over {dynamic_range_dB:g} dB"
    else:
        # The quantity's own symbol with no axis: |I| of every component.
        power = _ARROW_POWERS[arrow_scale][1]
        law = (rf"arrows $\propto$ |{_value_symbol(component, subscript=False)}|"
               + (f"${power}$" if power else ""))
    return f"{law}, longest {longest:.2g} {component.unit}"


def _level_factor(component) -> float:
    """The ``factor`` of ``component``'s registered level, ``factor·log10``
    of a ratio of magnitudes being their level difference: 20 for a
    particle velocity, 10 for an intensity. Every component kind registers
    one (:attr:`~uacpy.core.results.quantities.Quantity.level`)."""
    return cast(Tuple[float, float], quantity(component.kind).level)[1]


def _arrow_lengths(magnitude, peak: float, arrow_scale: str,
                   dynamic_range_dB: float, factor: float) -> np.ndarray:
    """The length of each arrow of ``magnitude`` as a fraction of the
    longest, whose magnitude is ``peak``: the power law of ``arrow_scale``,
    or for ``'dB'`` ``1 + L/dynamic_range_dB`` with ``L`` the level re the
    peak (``factor·log10``: 20 for a velocity, 10 for an intensity). NaN
    where no arrow is drawn: no magnitude, or (``'dB'``) a level
    ``dynamic_range_dB`` or more below the peak."""
    if not peak > 0.0:
        return np.full(np.shape(magnitude), np.nan)
    ratio = np.asarray(magnitude, dtype=float) / peak
    with np.errstate(divide='ignore', invalid='ignore'):
        if arrow_scale == 'dB':
            length = 1.0 + factor * np.log10(ratio) / dynamic_range_dB
        else:
            length = ratio ** _ARROW_POWERS[arrow_scale][0]
    return np.where(length > 0.0, length, np.nan)


def _panel_inches(ax) -> Tuple[float, float]:
    """The width and height (inches) of the panel ``ax``."""
    box = ax.get_window_extent()
    dpi = ax.figure.dpi
    return box.width / dpi, box.height / dpi


def _arrow_lattice(values, cap: int, every: Optional[int]) -> np.ndarray:
    """The indices into the axis ``values`` where arrows are drawn along
    it: the receiver dots' rule (:func:`_lattice`: every ``every``-th
    sample from the first, or at most ``cap`` evenly spaced in sample
    order) over the samples far enough from the panel's edges, half a cell
    beyond the end samples, that an arrow centred on each, at most
    :data:`_ARROW_FILL` of the lattice's median step long, lies whole in
    the panel. That distance, in the axis's own units, and the step it
    leaves depend on each other, so it grows until it holds the step it
    gives. A lattice of one sample is drawn at the sample nearest the
    panel's centre (:func:`_lattice_pitch` sizes its arrow to fit)."""
    order = np.argsort(values)
    ordered = np.asarray(values, dtype=float)[order]
    if ordered.size < 2:
        return order
    low = ordered[0] - (ordered[1] - ordered[0]) / 2.0
    high = ordered[-1] + (ordered[-1] - ordered[-2]) / 2.0
    room = np.minimum(ordered - low, high - ordered)
    # A sample whose room equals the inset is far enough in; rounding must
    # not turn that tie (common on an even grid) into an uneven lattice.
    tie = 1e-9 * (high - low)
    inset = 0.0
    while True:
        usable = np.flatnonzero(room >= inset - tie)
        if usable.size == 0:
            break
        picked = usable[_lattice(usable.size, cap, every)]
        if picked.size < 2:
            break
        needed = _ARROW_FILL / 2.0 * float(np.median(np.diff(ordered[picked])))
        if needed <= inset + tie:
            return np.sort(order[picked])
        inset = needed
    return order[[int(np.argmax(room))]]


def _arrow_cells(section: VectorField, env, ax,
                 depth_every: Optional[int] = None,
                 range_every: Optional[int] = None
                 ) -> Tuple[np.ndarray, ...]:
    """``(i, j, rows, columns)``: the depth and range indices of the arrows
    drawn on ``section`` in the panel ``ax``, and the lattice they lie on
    (its depth and range indices), none below the seafloor of ``env``. Each
    axis takes :func:`_arrow_lattice`: every ``depth_every``-th /
    ``range_every``-th sample, or with none given at most
    :data:`_MAX_ARROWS_PER_AXIS` no closer than :data:`_ARROW_PITCH_INCHES`
    on the page, evenly spaced as the receiver dots are and inset from the
    panel's edges."""
    depths, ranges = section.coords['depth'], section.coords['range']
    width, height = _panel_inches(ax)

    def cap(extent):
        return int(np.clip(extent / _ARROW_PITCH_INCHES, 2,
                           _MAX_ARROWS_PER_AXIS))

    rows = _arrow_lattice(depths, cap(height), depth_every)
    columns = _arrow_lattice(ranges, cap(width), range_every)
    i, j = (grid.ravel() for grid in np.meshgrid(rows, columns,
                                                 indexing='ij'))
    if env is not None:
        # An arrow in the seabed sits where the map below it is covered.
        water = depths[i] <= np.atleast_1d(env.bathymetry.eval(
            range=ranges[j]))
        i, j = i[water], j[water]
    return i, j, rows, columns


def _lattice_pitch(ax, section: VectorField, rows, columns) -> float:
    """The spacing (inches) of the arrow lattice on the page: the smaller
    of its median steps across and down, a lone column or row taking twice
    its distance to the nearer edge of the panel, so its arrow fits."""
    width, height = _panel_inches(ax)

    def step(values, limits, extent):
        values = np.unique(values)
        if values.size < 2:
            return (2.0 * min(abs(values[0] - limits[0]),
                              abs(limits[1] - values[0])) * extent
                    / abs(limits[1] - limits[0]))
        return (float(np.median(np.diff(values))) * extent
                / abs(limits[1] - limits[0]))

    return min(step(m_to_km(section.coords['range'][columns]),
                    ax.get_xlim(), width),
               step(section.coords['depth'][rows], ax.get_ylim(), height))


def _draw_arrows(ax, section: VectorField, i, j, along_range, along_depth,
                 lengths, lattice) -> None:
    """Arrows at the cells ``(i, j)`` of ``section``, each pointing along
    ``(along_range, along_depth)`` — a vector's radial component and its
    vertical one, positive down — in the drawn coordinates (range in km,
    depth in m, depth drawn downward), so an arrow runs parallel to the
    streamlines and to a ray drawn on the same axes. ``lengths`` are
    fractions of the longest arrow, which spans :data:`_ARROW_FILL` of the
    spacing of ``lattice`` (its depth and range indices) on the page
    (:func:`_lattice_pitch`); a NaN length draws none. Black on a white
    edge, to read over both ends of a colour map."""
    x = m_to_km(section.coords['range'][j])
    y = section.coords['depth'][i]
    across, down = np.asarray(along_range) / 1e3, np.asarray(along_depth)
    size = np.hypot(across, down)
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v = lengths * across / size, lengths * down / size
    drawn = np.isfinite(u) & np.isfinite(v)
    pitch = _lattice_pitch(ax, section, *lattice)
    ax.quiver(x[drawn], y[drawn], u[drawn], v[drawn], angles='xy',
              scale_units='inches', scale=1.0 / (_ARROW_FILL * pitch),
              pivot='mid', color='k', edgecolor='w', linewidth=0.25,
              zorder=ZORDER_RAYS, **_ARROW_STYLE)


def _new_mesh(ax, before):
    """The value mesh a heatmap added to ``ax`` since ``before`` (the
    collections it held)."""
    from matplotlib.collections import QuadMesh
    return next(c for c in ax.collections
                if isinstance(c, QuadMesh) and c not in before)


def _draw_level(field, ax, *, who, env, figsize, show_colorbar, title):
    """``field``'s dB view as :func:`plot_field` draws it, the seabed of
    ``env`` over it; ``(fig, ax, mesh)``."""
    before = list(ax.collections) if ax is not None else []
    fig, ax = _draw_field(field, ax, who=who, env=env, value='dB',
                          title=title, figsize=figsize,
                          show_colorbar=show_colorbar)
    return fig, ax, _new_mesh(ax, before)


def _phases(phase_deg, who: str) -> np.ndarray:
    """``phase_deg``, one phase or a sequence, as a flat array of finite
    degrees, refused when it holds no phase."""
    phases = np.atleast_1d(require_real_array(
        phase_deg, f"{who}: phase_deg", hint=" degrees")).ravel()
    require_finite(phases, f"{who}: phase_deg")
    if phases.size == 0:
        raise ConfigurationError(
            f"{who}: phase_deg holds no phase to draw.",
            code='value.empty', parameter='phase_deg')
    return phases


@typed_plot_error
def plot_vector_field(vf, ax=None, *, style: Optional[str] = None,
                      phase_deg=_DEFAULT_PHASE_DEG,
                      arrow_scale: str = _DEFAULT_ARROW_SCALE,
                      dynamic_range_dB: float = _DEFAULT_DYNAMIC_RANGE_DB,
                      arrow_depth_decimation: Optional[int] = None,
                      arrow_range_decimation: Optional[int] = None,
                      env: Optional[Environment] = None,
                      title: Optional[str] = None,
                      figsize: Optional[Tuple[float, float]] = None):
    """A :class:`~uacpy.core.results.VectorField`, its parts side by side
    or its particle velocity as arrows, the view chosen by what the vector
    holds unless ``style`` names one: what ``vf.plot()`` draws of every
    vector that is no intensity section (:func:`plot_intensity`) and no
    record of traces
    (:func:`~uacpy.visualization.plots.vector_traces.plot_vector_traces`),
    so the two calls draw one picture.

    ``style=None`` (the default) draws the arrows at phase 0 of a velocity
    on a (depth, range) section — the axes of one frequency
    (``vf.at(frequency=…)``) or one time sample (``vf.at(time=…)``), in the
    cylindrical frame, its components linear — and the levels of any other
    vector.

    ``style='levels'`` draws one :func:`plot_field` panel per part (the
    pressure first where there is one, then the components in the frame's
    order), each titled by what the part holds (``'Radial particle
    velocity'``) and drawn in its default view, a level in dB for a complex
    part, its values for a real one. The panels of a new figure share their
    coordinate axes (both on a map, the range or depth of a line cut),
    never the axis of values: each panel scales its own quantity, a loss
    running down and a level up.

    ``style='arrows'`` draws the particle velocity of a cylindrical vector
    on a (depth, range) section as the instantaneous vectors
    ``Re(V·exp(iφ))`` at ``phase_deg=φ``, over the level of its amplitude
    (dB re 1 nm/s); a sequence of phases draws one panel per phase, four
    per row, on one arrow scale and one colour scale, and
    ``phase_deg=(0, 45, …, 315)`` is the eight snapshots of Fahy, *Sound
    Intensity*, Fig. 3.11. A time-domain vector is drawn at one time
    sample, taken first with ``vf.at(time=…)``, and takes no phase. The
    arrows are thinned to at most 25 along each axis and one per 0.3 inch
    of the panel, evenly spaced in sample order as the receiver markers are
    (evenly on the page on an evenly sampled axis) and inset so none is cut
    by the frame, unless ``arrow_depth_decimation`` /
    ``arrow_range_decimation`` set that axis; each points along the vector
    in the drawn
    coordinates (range in km, depth in m drawn downward, so a vertical
    component positive down is drawn down), and its length follows
    ``arrow_scale``, the scale named in the colorbar's caption with the
    size of the longest arrow.

    Parameters
    ----------
    vf : VectorField
        The vector. For ``'levels'``, sliced to at most two axes of several
        values (``vf.at(frequency=...)``), as :func:`plot_field` draws one
        panel; for ``'arrows'``, a cylindrical velocity on a (depth, range)
        section of several depths and ranges, at one frequency or one time
        sample.
    ax : Axes or sequence of Axes, optional
        One Axes per panel to draw into: per part for ``'levels'``
        (``plt.subplots(1, 3)[1]``), per phase for ``'arrows'``; a new
        figure when omitted.
    style : {None, 'levels', 'arrows'}, optional
        The view: ``None`` (default) chooses it by what ``vf`` holds, as
        above; ``'levels'`` or ``'arrows'`` forces one, ``'arrows'`` refused
        where it cannot be drawn (a vector off a section, in a sensor's
        axes, held in dB, or no velocity).
    phase_deg : float or sequence of float, optional
        The phase (degrees) of each ``'arrows'`` snapshot, the instant
        ``ωt = φ`` of ``exp(+iωt)``. Default ``0.0``; refused at another
        value on the levels (asked for, or chosen by ``style=None``) or on
        a time-domain vector.
    arrow_scale : {'fourth_root', 'sqrt', 'linear', 'dB'}, optional
        The length of an arrow against its magnitude ``|v|``:
        ``∝ |v|^¼`` (default, the scale of Fahy's figures), ``∝ |v|^½``,
        ``∝ |v|``, or ``'dB'``, linear in level over ``dynamic_range_dB``
        below the longest, a shorter vector not drawn. ``'arrows'`` only.
    dynamic_range_dB : float, optional
        The span (dB) of ``arrow_scale='dB'``. Default ``20.0``; refused at
        another value on any other scale.
    arrow_depth_decimation, arrow_range_decimation : int, optional
        An arrow on every n-th computed depth / range (``1``: every one),
        on the samples themselves, from the first far enough from the edge
        for its arrow to lie whole in the panel, as the receiver markers'
        ``receiver_depth_decimation`` / ``receiver_range_decimation`` take
        every n-th receiver. A decimation that leaves one sample on an axis
        draws the sample nearest the panel's centre, its arrow sized to
        fit. ``None`` (default) thins that axis
        automatically, as above. ``'arrows'`` only.
    env : Environment, optional
        Draws the seabed on every (depth, range) panel; no arrow is drawn
        below it.
    title : str, optional
        Titles the whole figure. ``None`` titles a figure this plotter
        opens with the coordinates the parts are pinned at (``Frequency =
        100 Hz``); ``''`` draws no title.
    figsize : tuple, optional
        Size (inches) of a new figure. ``None`` (default) sizes it by its
        panels: 3.5 inches a panel across and one for the colour scale, 10
        at least, and 4 inches a row (10 × 4 for one or two panels, 15 × 8
        for eight phases).

    Returns
    -------
    fig, axes : Figure, ndarray of Axes
        The figure and its panels: one per part, in the order of
        ``vf.parts``, or one per phase.
    """
    return _plot_vector_field(vf, ax, who='plot_vector_field', style=style,
                              phase_deg=phase_deg, arrow_scale=arrow_scale,
                              dynamic_range_dB=dynamic_range_dB,
                              arrow_depth_decimation=arrow_depth_decimation,
                              arrow_range_decimation=arrow_range_decimation,
                              env=env, title=title, figsize=figsize)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_vector_field(vf, ax=None, *, who: str,
                       style: Optional[str] = None,
                       phase_deg=_DEFAULT_PHASE_DEG,
                       arrow_scale: str = _DEFAULT_ARROW_SCALE,
                       dynamic_range_dB: float = _DEFAULT_DYNAMIC_RANGE_DB,
                       arrow_depth_decimation: Optional[int] = None,
                       arrow_range_decimation: Optional[int] = None,
                       env: Optional[Environment] = None,
                       title: Optional[str] = None,
                       figsize: Optional[Tuple[float, float]] = None):
    """:func:`plot_vector_field`, its refusals naming ``who``, the call the
    user made (``VectorField.plot``, ``plot_result``)."""
    _check_vector(vf, who)
    why = ''
    if style is None:
        style, why = _default_style(vf)
    else:
        style = canonical_choice(style, _STYLES, who, 'style')
    arrow_scale = canonical_choice(arrow_scale, _ARROW_SCALES, who,
                                   'arrow_scale')
    dynamic_range_dB = _checked_dynamic_range_dB(who, dynamic_range_dB)
    depth_every = _checked_decimation(who, 'arrow_depth_decimation',
                                      arrow_depth_decimation)
    range_every = _checked_decimation(who, 'arrow_range_decimation',
                                      arrow_range_decimation)
    phases = _phases(phase_deg, who)
    _check_env(env, who)
    if style == 'levels':
        _refuse_unread(
            who, (f"the level maps style=None draws of this vector "
                  f"({why})" if why else "style='levels'"),
            phase_deg=(float(phases[0]) if phases.size == 1 else None,
                       _DEFAULT_PHASE_DEG),
            arrow_scale=(arrow_scale, _DEFAULT_ARROW_SCALE),
            dynamic_range_dB=(dynamic_range_dB, _DEFAULT_DYNAMIC_RANGE_DB),
            arrow_depth_decimation=(depth_every, None),
            arrow_range_decimation=(range_every, None))
        return _draw_levels(vf, ax, who=who, env=env, title=title,
                            figsize=figsize)
    if arrow_scale != 'dB':
        _refuse_unread(who, f"arrow_scale={arrow_scale!r}",
                       dynamic_range_dB=(dynamic_range_dB,
                                         _DEFAULT_DYNAMIC_RANGE_DB))
    return _draw_velocity_arrows(vf, ax, who=who, phases=phases,
                                 arrow_scale=arrow_scale,
                                 dynamic_range_dB=dynamic_range_dB,
                                 depth_every=depth_every,
                                 range_every=range_every, env=env,
                                 title=title, figsize=figsize)


def _panels_figsize(rows: int, columns: int) -> Tuple[float, float]:
    """The size (inches) of a new figure of ``rows`` × ``columns`` panels
    when ``figsize=`` is not given: 3.5 inches a panel across and one for
    the colour scale, 10 at least, and 4 inches a row — 10 × 4 for one row
    of up to two panels, 15 × 8 for Fahy's eight phases."""
    return (max(10.0, 3.5 * columns + 1.0), 4.0 * rows)


def _largest(values) -> float:
    """The largest finite value of ``values``, ``0.0`` when it holds none
    (a section no number reached)."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    return float(values[finite].max()) if finite.any() else 0.0


def _default_style(vf) -> Tuple[str, str]:
    """``(style, why)``: the view ``style=None`` draws of ``vf``,
    ``'arrows'`` for a velocity drawn as its vectors (the section rule its
    own view reads, ``VectorField._vector_section``) and ``'levels'`` for
    any other vector, with the reason the levels were chosen (``''`` for
    the arrows), for the refusal of an arrow keyword."""
    section, why = vf._vector_section()
    if section is None:
        return 'levels', _NOT_A_SECTION[why]
    if vf.quantity in _INTENSITY_FAMILIES:
        # A section plot_intensity draws, by the same rule.
        return 'levels', (f"this vector is {_quantity_words(vf.quantity)}, "
                          f"whose vectors plot_intensity draws")
    if vf.quantity != 'velocity':
        return 'levels', (f"this vector is {_quantity_words(vf.quantity)}, "
                          f"which has no arrows to draw")
    return 'arrows', ''


def _panel_axes(ax, count: int, who: str, what: str, layout: str):
    """The ``count`` Axes the caller handed in (a single one when
    ``count`` is one), as a flat array, or the refusal naming ``what`` each
    panel draws."""
    axes = np.ravel(np.asarray(ax, dtype=object))
    if axes.size != count or not all(hasattr(a, 'plot') for a in axes):
        raise ConfigurationError(
            f"{who}: draws one panel per {what}, so ax= needs {count} "
            f"Axes; got {axes.size}.",
            remediation=f"Pass ax={layout}, or leave ax=None for a new "
                        f"figure.",
            code='plot.axes_count', parameter='ax')
    return axes


def _north_east_down_caption(caption: str, name: str) -> str:
    """``caption``, a component's long name led by its sensor axis
    (``'x particle velocity'``, ``'z (down) intensity'``), led by the
    north, east or down of ``name``'s axis instead."""
    lead = {'x': 'x ', 'y': 'y ', 'z': 'z (down) '}.get(name)
    if lead is None or not caption.startswith(lead):
        return caption
    return f"{_NORTH_EAST_DOWN_WORDS[name]} {caption[len(lead):]}"


def _rename_colorbar(panel, name: str) -> None:
    """The colourbar of ``panel``'s map, its label led by the sensor axis
    of component ``name`` (``'x velocity level (dB re 1 nm/s)'``), led by
    North, East or Down instead."""
    for artist in (*panel.collections, *panel.images):
        bar = getattr(artist, 'colorbar', None)
        if bar is None:
            continue
        label = bar.ax.get_ylabel() or bar.ax.get_xlabel()
        renamed = _north_east_down_caption(label, name)
        bar.set_label(renamed[:1].upper() + renamed[1:])


def _draw_levels(vf, ax, *, who, env, title, figsize):
    """One :func:`plot_field` panel per part of ``vf``."""
    parts = list(vf.parts.items())
    rows, columns = 1, len(parts)
    owns = ax is None
    if owns:
        size = (_panels_figsize(rows, columns) if figsize is None
                else figsize)
        fig, grid, _ = _grid_figure(None, rows, columns, size, size,
                                    who=who,
                                    **_shared_axes(parts[0][1], env))
        axes = grid.ravel()
    else:
        axes = _panel_axes(ax, len(parts), who,
                           f"part ({[n for n, _ in parts]})",
                           f"plt.subplots({rows}, {columns})[1]")
        fig = axes[0].figure
    for panel, (name, part) in zip(axes, parts):
        caption = quantity(part.kind).long_names.get(part.unit, name)
        if _is_north_east_down(vf.orientation):
            caption = _north_east_down_caption(caption, name)
        caption = caption[:1].upper() + caption[1:]
        _draw_field(part, panel, who=who, env=env, title=caption)
        if _is_north_east_down(vf.orientation):
            _rename_colorbar(panel, name)
    heading = _title_or(title, _pinned_subtitle(parts[0][1]) if owns else '')
    if heading:
        fig.suptitle(heading, fontweight='bold')
    return fig, axes


def _draw_velocity_arrows(vf, ax, *, who, phases, arrow_scale,
                          dynamic_range_dB, depth_every, range_every, env,
                          title, figsize):
    """The particle velocity of ``vf`` at each phase of ``phases``, one
    panel each, over the level of its amplitude."""
    if vf.quantity != 'velocity':
        raise ConfigurationError(
            f"{who}: style='arrows' draws a particle velocity; this vector "
            f"is {_quantity_words(vf.quantity)}.",
            remediation="Draw it with plot_intensity(), its vectors over "
                        "its level.",
            code='plot.not_velocity', parameter='vf')
    section = _section(vf, who, 'the velocity arrows')
    radial, vertical = section.radial, section.vertical
    complex_held = radial.is_complex
    if not complex_held and not (phases.size == 1
                                 and phases[0] == _DEFAULT_PHASE_DEG):
        raise ConfigurationError(
            f"{who}: this velocity is real, one time sample of its traces "
            f"(the instant it holds), so it takes no phase.",
            remediation="Drop phase_deg=, and pick the instant with "
                        "vf.at(time=…).",
            code='plot.time_domain_phase', parameter='phase_deg')
    count = phases.size
    owns = ax is None
    columns = min(count, _PHASE_COLUMNS)
    rows = -(-count // columns)
    if owns:
        size = _panels_figsize(rows, columns) if figsize is None else figsize
        fig, grid, _ = _grid_figure(None, rows, columns, size, size,
                                    who=who, sharex=True, sharey=True)
        for spare in grid.ravel()[count:]:
            spare.remove()
        axes = grid.ravel()[:count]
    else:
        axes = _panel_axes(ax, count, who, 'phase',
                           f"plt.subplots(1, {count})[1]")
        fig = axes[0].figure
    level = radial.replace(
        data=_vector_magnitude(radial.data, vertical.data))
    label = _level_caption(vf.quantity, radial)

    def snapshot(cells, phase):
        return np.real(cells * np.exp(1j * np.radians(phase)))

    # The caption as drawn, its longest arrow read off the whole section
    # until the lattice is known, so the layout below leaves it its room.
    whole = max((_largest(_vector_magnitude(
        snapshot(radial.data, phase), snapshot(vertical.data, phase)))
        for phase in phases), default=0.0)
    meshes = []
    for panel, phase in zip(axes, phases):
        _, _, mesh = _draw_level(
            level, panel, who=who, env=env, figsize=figsize,
            show_colorbar=not owns,
            title=f"φ = {phase:g}°" if complex_held else None)
        meshes.append(mesh)
    bars = ([_grid_colorbar(fig, meshes[-1], axes, rows, columns)] if owns
            else [mesh.colorbar for mesh in meshes])
    caption = f"{label}\n" + _arrow_caption(radial, arrow_scale,
                                            dynamic_range_dB, whole)
    for bar in bars:
        bar.set_label(caption)
    heading = _title_or(title, _pinned_subtitle(radial)
                        if owns and complex_held else '')
    if heading:
        fig.suptitle(heading, fontweight='bold')
    if owns:
        # The arrows are sized in inches on the page, so the panels take
        # their final size first.
        fig.get_layout_engine().execute(fig)
    # One lattice, one arrow scale and one colour scale for every panel:
    # the longest arrow is the largest velocity of any snapshot drawn.
    i, j, *lattice = _arrow_cells(section, env, axes[0], depth_every,
                                  range_every)
    snapshots =[(snapshot(radial.data[i, j], phase),
                  snapshot(vertical.data[i, j], phase)) for phase in phases]
    sizes = [_vector_magnitude(r, z) for r, z in snapshots]
    peak = max((_largest(s) for s in sizes), default=0.0)
    factor = _level_factor(radial)
    for panel, (along_r, along_z), size in zip(axes, snapshots, sizes):
        lengths = _arrow_lengths(size, peak, arrow_scale, dynamic_range_dB,
                                 factor)
        _draw_arrows(panel, section, i, j, along_r, along_z, lengths,
                     lattice)
    caption = f"{label}\n" + _arrow_caption(radial, arrow_scale,
                                            dynamic_range_dB, peak)
    for bar in bars:
        bar.set_label(caption)
    return fig, axes


# ── intensity ──────────────────────────────────────────────────────────────

@typed_plot_error
def plot_intensity(iv, ax=None, *, style: str = 'arrows',
                   arrow_scale: str = _DEFAULT_ARROW_SCALE,
                   dynamic_range_dB: float = _DEFAULT_DYNAMIC_RANGE_DB,
                   arrow_depth_decimation: Optional[int] = None,
                   arrow_range_decimation: Optional[int] = None,
                   background: Optional[str] = 'level',
                   env: Optional[Environment] = None,
                   title: Optional[str] = None,
                   figsize: Tuple[float, float] = (8, 5)):
    """The mean (active) intensity of a cylindrical
    :class:`~uacpy.core.results.VectorField` on a (depth, range) section,
    as the books draw it: its vectors over its level (Fahy, *Sound
    Intensity*, Figs 4.13-4.16 and 10.8-10.12; Williams, *Fourier
    Acoustics*, Figs 5.14 and 5.16), or the streamlines of the power flux
    (Fahy Fig. 10.15). A reactive intensity is drawn the same way (Fahy
    Figs 4.13b and 4.22); a velocity, with the pressure beside it, is
    drawn as its active intensity (``vf.intensity()``). The band average
    of a duct's intensity reads far better than one frequency (Fahy
    Fig. 4.16): pass ``vf.intensity(average='band')``.

    The arrows are thinned to at most 25 along each axis and one per 0.3
    inch of the panel, evenly spaced in sample order as the receiver markers
    are (evenly on the page on an evenly sampled axis) and inset so none is
    cut by the frame, unless ``arrow_depth_decimation`` /
    ``arrow_range_decimation`` set that axis; each points along the flow in
    the drawn coordinates (range in km, depth in m drawn downward, so a
    flow down the
    water column is drawn down and an arrow runs parallel to the
    streamlines and to a ray drawn on the same axes), and its length
    follows ``arrow_scale``, named with the size of the longest arrow in
    the colorbar's caption (or the legend's, with no background). What
    ``iv.plot()`` draws of an intensity on such a section.

    Parameters
    ----------
    iv : VectorField
        An active or reactive intensity (or a velocity with its pressure),
        cylindrical, on a (depth, range) section of several depths and
        ranges: one frequency (``.at(frequency=…)``), a band average, a
        time average or one time sample.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure when omitted.
    style : {'arrows', 'streamlines'}, optional
        The vectors (default), or the streamlines of the flow, its
        direction marked along each.
    arrow_scale : {'fourth_root', 'sqrt', 'linear', 'dB'}, optional
        The length of an arrow against its magnitude ``|I|``: ``∝ |I|^¼``
        (default, Fahy's scale), ``∝ |I|^½``, ``∝ |I|``, or ``'dB'``,
        linear in level over ``dynamic_range_dB`` below the longest, a
        weaker vector not drawn. Arrows only.
    dynamic_range_dB : float, optional
        The span (dB) of ``arrow_scale='dB'``. Default ``20.0``; refused at
        another value on any other scale.
    arrow_depth_decimation, arrow_range_decimation : int, optional
        An arrow on every n-th computed depth / range (``1``: every one),
        on the samples themselves, from the first far enough from the edge
        for its arrow to lie whole in the panel, as the receiver markers'
        ``receiver_depth_decimation`` / ``receiver_range_decimation`` take
        every n-th receiver. A decimation that leaves one sample on an axis
        draws the sample nearest the panel's centre, its arrow sized to
        fit. ``None`` (default) thins that axis
        automatically, as above. Arrows only.
    background : {'level', 'tl', None}, optional
        What the flow is drawn over: the level of its magnitude in dB re
        1 pW/m² (default), the transmission loss of the pressure part of a
        velocity ``'tl'`` (an intensity holds no pressure, and is refused),
        or nothing.
    env : Environment, optional
        Draws the seabed; no arrow or streamline is drawn below it.
    title : str, optional
        Title of the axes. ``None`` captions it, over every background, as
        :func:`plot_field` captions the intensity's level map: the
        coordinates the section is pinned at (``Frequency = 200 Hz``);
        ``''`` draws no title.
    figsize : tuple, optional
        Size (inches) of a new figure. Default ``(8, 5)``.

    Returns
    -------
    fig, ax : Figure, Axes
    """
    return _plot_intensity(iv, ax, who='plot_intensity', style=style,
                           arrow_scale=arrow_scale,
                           dynamic_range_dB=dynamic_range_dB,
                           arrow_depth_decimation=arrow_depth_decimation,
                           arrow_range_decimation=arrow_range_decimation,
                           background=background, env=env, title=title,
                           figsize=figsize)


@typed_plot_error(who=lambda *args, who, **kwargs: who)
def _plot_intensity(iv, ax=None, *, who: str, style: str = 'arrows',
                    arrow_scale: str = _DEFAULT_ARROW_SCALE,
                    dynamic_range_dB: float = _DEFAULT_DYNAMIC_RANGE_DB,
                    arrow_depth_decimation: Optional[int] = None,
                    arrow_range_decimation: Optional[int] = None,
                    background: Optional[str] = 'level',
                    env: Optional[Environment] = None,
                    title: Optional[str] = None,
                    figsize: Tuple[float, float] = (8, 5)):
    """:func:`plot_intensity`, its refusals naming ``who``, the call the
    user made (``VectorField.plot``, ``plot_result``)."""
    _check_vector(iv, who)
    if iv.quantity not in _FLOW_FAMILIES:
        raise ConfigurationError(
            f"{who}: draws an intensity, or a velocity's; this vector is "
            f"{_quantity_words(iv.quantity)}.",
            remediation="Draw its levels with plot_vector_field(vf, "
                        "style='levels').",
            code='plot.not_an_intensity', parameter='iv')
    style = canonical_choice(style, _INTENSITY_STYLES, who, 'style')
    arrow_scale = canonical_choice(arrow_scale, _ARROW_SCALES, who,
                                   'arrow_scale')
    dynamic_range_dB = _checked_dynamic_range_dB(who, dynamic_range_dB)
    depth_every = _checked_decimation(who, 'arrow_depth_decimation',
                                      arrow_depth_decimation)
    range_every = _checked_decimation(who, 'arrow_range_decimation',
                                      arrow_range_decimation)
    if background is not None:
        background = canonical_choice(background, _BACKGROUNDS, who,
                                      'background')
    _check_env(env, who)
    if style == 'streamlines':
        _refuse_unread(who, "style='streamlines'",
                       arrow_scale=(arrow_scale, _DEFAULT_ARROW_SCALE),
                       dynamic_range_dB=(dynamic_range_dB,
                                         _DEFAULT_DYNAMIC_RANGE_DB),
                       arrow_depth_decimation=(depth_every, None),
                       arrow_range_decimation=(range_every, None))
    elif arrow_scale != 'dB':
        _refuse_unread(who, f"arrow_scale={arrow_scale!r}",
                       dynamic_range_dB=(dynamic_range_dB,
                                         _DEFAULT_DYNAMIC_RANGE_DB))
    if ax is not None and not hasattr(ax, 'plot'):
        raise ConfigurationError(
            f"{who}: draws one panel, so ax= takes one Axes; got "
            f"{type(ax).__name__}.",
            code='plot.axes_count', parameter='ax')
    velocity = iv if iv.quantity == 'velocity' else None
    pressure = None
    if background == 'tl':
        if velocity is None or velocity.pressure is None:
            raise ConfigurationError(
                f"{who}: background='tl' draws the transmission loss of the "
                f"pressure part, and this "
                f"{iv.quantity.replace('_', ' ')} holds none.",
                remediation="Pass the velocity with its pressure (what "
                            "Field.particle_velocity returns), whose "
                            "intensity is drawn over its TL, or "
                            "background='level'.",
                code='vector.no_pressure', parameter='background')
        pressure = _section(velocity, who, 'the intensity vectors').pressure
    if velocity is not None:
        iv = velocity.intensity()
    section = _section(iv, who, 'the intensity vectors')
    radial, vertical = section.radial, section.vertical

    # One caption whatever is drawn under the flow: plot_field's of the
    # intensity's level map, the coordinates the section is pinned at.
    heading = _title_or(title, _pinned_subtitle(radial))
    if background is None:
        fig, ax = fig_ax(ax, figsize)
        _frame_section(ax, section, env)
        if heading:
            ax.set_title(heading)
        _draw_result_credit(fig, radial, env=env)
        mesh = None
    elif background == 'level':
        level = radial.replace(
            data=_vector_magnitude(radial.data, vertical.data))
        fig, ax, mesh = _draw_level(level, ax, who=who, env=env,
                                    figsize=figsize, show_colorbar=True,
                                    title=heading)
        label = _level_caption(iv.quantity, radial)
        mesh.colorbar.set_label(label)
    else:
        fig, ax, mesh = _draw_level(pressure, ax, who=who, env=env,
                                    figsize=figsize, show_colorbar=True,
                                    title=heading)
        label = mesh.colorbar.ax.get_ylabel()

    if style == 'streamlines':
        _draw_streamlines(ax, section, env)
        return fig, ax
    i, j, *lattice = _arrow_cells(section, env, ax, depth_every,
                                  range_every)
    along_r, along_z = radial.data[i, j], vertical.data[i, j]
    size = _vector_magnitude(along_r, along_z)
    peak = _largest(size)
    lengths = _arrow_lengths(size, peak, arrow_scale, dynamic_range_dB,
                             _level_factor(radial))
    _draw_arrows(ax, section, i, j, along_r, along_z, lengths, lattice)
    caption = _arrow_caption(radial, arrow_scale, dynamic_range_dB, peak)
    if mesh is not None:
        mesh.colorbar.set_label(f"{label}\n{caption}")
    else:
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color='k', linestyle='None',
                          marker=r'$\rightarrow$', markersize=12)],
                  [caption], loc='upper right', fontsize='small')
    return fig, ax


def _frame_section(ax, section: VectorField, env) -> None:
    """The axes of a (depth, range) section drawn with no map under it:
    range in km across, depth down, spanning the cells, the seabed of
    ``env`` over it."""
    x = m_to_km(section.coords['range'])
    y = section.coords['depth']

    def edges(values):
        half = np.diff(values).min() / 2.0
        return float(values.min() - half), float(values.max() + half)

    ax.set_xlim(*edges(x))
    ax.set_ylim(*edges(y))
    invert_yaxis_once(ax)
    ax.set_xlabel(_coord_label('range'))
    ax.set_ylabel(_coord_label('depth'))
    ax.grid(True, alpha=0.3, zorder=0)
    if env is not None:
        _overlay_seafloor(ax, env, section.coords['range'])


def _draw_streamlines(ax, section: VectorField, env) -> None:
    """The streamlines of ``section``'s flow, in the drawn coordinates
    (range in km, depth in m): its components onto an evenly spaced grid of
    as many cells (linearly, the grid matplotlib's streamplot integrates
    on), the radial one in km per metre, so a streamline follows the flow
    in metres; nothing below the seafloor of ``env``."""
    ranges, depths = section.coords['range'], section.coords['depth']
    by_range, by_depth = np.argsort(ranges), np.argsort(depths)
    ranges, depths = ranges[by_range], depths[by_depth]
    even_r = np.linspace(ranges[0], ranges[-1], ranges.size)
    even_z = np.linspace(depths[0], depths[-1], depths.size)

    def regrid(values):
        values = np.asarray(values, dtype=float)[by_depth][:, by_range]
        along_r = np.array([np.interp(even_r, ranges, row)
                            for row in values])
        return np.array([np.interp(even_z, depths, column)
                         for column in along_r.T]).T

    across = regrid(section.radial.data) / 1e3
    down = regrid(section.vertical.data)
    if env is not None:
        below = even_z[:, None] > np.atleast_1d(
            env.bathymetry.eval(range=even_r))[None, :]
        across[below] = np.nan
        down[below] = np.nan
    ax.streamplot(m_to_km(even_r), even_z, np.ma.masked_invalid(across),
                  np.ma.masked_invalid(down), color='k', linewidth=0.8,
                  arrowsize=1.0, zorder=ZORDER_RAYS)
