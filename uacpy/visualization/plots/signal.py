"""Plots for the signal-processing toolkits (acoustic_signal).

All DSP plotting lives here, not in the computation modules: ``acoustic_signal``
is pure computation and never imports matplotlib. Each function takes the
arrays a transform/estimator returns as its leading positional arguments, or,
for most, the result carrier itself in their place (``plot_psd(welch(x, fs))``).
The target ``ax`` follows the data arrays, so its position depends on how many
there are — pass it by keyword; a new figure is made when it is ``None``. Each
returns ``(fig, ax)``, as :func:`plot_field` does, except the multi-panel
:func:`plot_frf`, which returns ``fig`` and the ``(ax_mag, ax_phase)`` pair,
and :func:`plot_lsfir_diagnostics`, which takes no ``ax`` and returns ``fig``
and its three panels — each as a numpy array of Axes, as every multi-panel
plotter on this surface returns them.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from uacpy.core.constants import (REFERENCE_PRESSURE_AIR,
                                  REFERENCE_PRESSURE_WATER)
from uacpy.core.acoustics import power_to_dB
from uacpy.acoustic_signal._results import POWER_UNITS, squared_reference_text
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.core.units import m_to_km
from uacpy.visualization.plots._credits import _draw_result_credit
from uacpy.visualization.plots._figure import (_axes_colorbar, _axes_pair,
                                               _ConstrainedFigure,
                                               fig_ax, invert_yaxis_once,
                                               _plot_warn, _title_or,
                                               typed_plot_error)
from uacpy.visualization.plots._grids import (_cell_edge_extent, _cell_edges,
                                              _flip_y, _is_uniform_axis,
                                              _log_cell_edges)
from uacpy.visualization.plots._inputs import (_carrier_or_arrays,
                                               _checked_dynamic_range_dB,
                                               _refuse_axes_after_carrier,
                                               _refuse_spread_carrier,
                                               _require_nonempty)
from uacpy.visualization.plots._overlays import (_overlay_seafloor,
                                                 ZORDER_LEGEND, ZORDER_SOURCE)
from uacpy.visualization.plots._values import (_ENVELOPE_VALUES,
                                               _envelope_view, _floored_dB,
                                               _frame_wrapped_phase,
                                               _no_energy_as_gap,
                                               _silent_on_floor,
                                               _VALUE_LABELS)
from uacpy.core.results.quantities import label as quantity_label
from uacpy.visualization.style import (
    INFORMATION_MATRIX_COLORMAP, LEVEL_IMAGE_COLORMAP, LINEAR_VIEW_COLORMAP,
    PPSD_COLORMAP, SLANT_STACK_COLORMAP, SOURCE_MARKER_STYLE, cmap_for_field)


def _require_image_grid(arr, n0, n1, who, name0, name1):
    """Guard an ``imshow`` panel against a coordinate/array mismatch.

    ``imshow`` only reads the first/last coordinate for its ``extent`` and
    stretches the whole array onto it, so a length mismatch yields a
    plausible-but-wrong figure with no error (unlike the pcolormesh plotters,
    which raise). Require the data array to be exactly ``(n0, n1)`` and raise a
    typed error naming the mismatch otherwise."""
    a = np.asarray(arr)
    if a.ndim != 2 or a.shape != (n0, n1):
        raise ConfigurationError(
            f"{who}: data array shape {a.shape} does not match the "
            f"coordinate lengths ({name0}={n0}, {name1}={n1}). Pass the "
            f"transform's own output unmodified — a mismatch would render a "
            f"wrong image (imshow) or raise matplotlib's own shading error "
            f"(pcolormesh).")
    return a


def _clamped_freq_limits(frequencies, clamp, hi):
    """``(lo, hi)`` frequency-axis limits that keep the axis ascending.

    A fixed low clamp keeps panels comparable and holds the near-DC bins off
    the axis, but a record whose whole band sits below the clamp (infrasound,
    or a very long window) cannot take it: the low limit would land above the
    high one and the axis would silently reverse, putting the record outside
    its own window. Such a band starts at its first positive bin instead —
    never DC, which a log axis cannot render at all."""
    f = np.asarray(frequencies, dtype=float)
    if hi > clamp:
        return (max(float(f[0]), float(clamp)), hi)
    positive = f[f > 0]
    return ((float(positive[0]) if positive.size else float(f[0])), hi)


def _log_freq_xlim(frequencies):
    """``(lo, hi)`` x-limits for a log frequency axis.

    A log axis cannot render DC and every FFT / Welch grid starts at f = 0, so
    the low end is clamped to 1 Hz; below that the first bin would drag the
    whole decade scale toward -inf."""
    f = np.asarray(frequencies, dtype=float)
    return _clamped_freq_limits(f, 1.0, float(f[-1]))


def _all_outside(values, lo, hi):
    """``(vmin, vmax, lo, hi)`` when every finite sample of ``values`` lies
    outside the window ``[lo, hi]``, else ``None``.

    An empty or all-NaN record is outside nothing and yields ``None``; the
    window is sorted, so a reversed pair is read as the interval it spans."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if not v.size or lo is None or hi is None:
        return None
    lo, hi = sorted((float(lo), float(hi)))
    if v.min() > hi or v.max() < lo:
        return (float(v.min()), float(v.max()), lo, hi)
    return None


#: The level axis of a dB plotter reaches at least this far (dB) beyond the
#: finite plotted levels, and its edges sit on multiples of
#: ``_LEVEL_WINDOW_STEP_DB``.
_LEVEL_WINDOW_MARGIN_DB = 5.0
_LEVEL_WINDOW_STEP_DB = 10.0


def _held_window(ax):
    """The y-limits ``ax`` shows when it already holds data drawn before this
    call (an overlay onto a caller's axes), else ``None``. Read before the
    plotter draws, since its own artists would count as data too."""
    return tuple(sorted(ax.get_ylim())) if ax.has_data() else None


def _level_window_dB(levels, ymin=None, ymax=None, held=None):
    """``(lo, hi)`` limits (dB) of a level axis: ``ymin`` / ``ymax`` where
    given, and each edge left ``None`` fitted to the finite plotted
    ``levels`` — the lowest level less ``_LEVEL_WINDOW_MARGIN_DB`` rounded
    down, the highest plus it rounded up, both to a multiple of
    ``_LEVEL_WINDOW_STEP_DB``. A fitted edge then widens to the ``held``
    window (:func:`_held_window`) of the data the axes already showed, so a
    second curve overlaid on a shared axes keeps the first on screen. An
    edge with no finite level to fit stays ``None``, which leaves that end to
    matplotlib; a fitted edge that would meet or cross the given one sits a
    step beyond it instead."""
    v = np.asarray(levels, dtype=float).ravel()
    v = v[np.isfinite(v)]
    step, margin = _LEVEL_WINDOW_STEP_DB, _LEVEL_WINDOW_MARGIN_DB
    lo = None if ymin is None else float(ymin)
    hi = None if ymax is None else float(ymax)
    if v.size:
        if lo is None:
            lo = float(step * np.floor((v.min() - margin) / step))
            if held is not None:
                lo = min(lo, held[0])
            if hi is not None and lo >= hi:
                lo = hi - step
        if hi is None:
            hi = float(step * np.ceil((v.max() + margin) / step))
            if held is not None:
                hi = max(hi, held[1])
            if hi <= lo:
                hi = lo + step
    return lo, hi


def _warn_if_offscreen(ax, values, who, knob):
    """Warn when a fixed y window excludes every finite sample.

    Several of these plotters pin the ordinate to the range their quantity
    normally occupies, which keeps panels comparable but renders a record
    outside that range as an empty panel — a silent, easily-missed failure that
    looks like "no data". Say so, and name the knob that widens the window."""
    outside = _all_outside(values, *ax.get_ylim())
    if outside is not None:
        v_min, v_max, lo, hi = outside
        _plot_warn(
            f"{who}: every sample ({v_min:.4g} … {v_max:.4g}) lies "
            f"outside the plotted y range ({lo:g}, {hi:g}), so the panel is "
            f"empty. Pass {knob}= to widen it.", FallbackWarning)


def _warn_if_colour_saturated(values, vmin, vmax, who, knob):
    """Warn when a fixed colour window excludes every finite sample.

    A pinned dB window keeps panels comparable, but a record entirely above or
    below it maps to one end of the colormap everywhere: a flat single-colour
    image that reads as a valid featureless record rather than as a window
    problem. Say so, and name the knobs that move the window."""
    outside = _all_outside(values, vmin, vmax)
    if outside is not None:
        v_min, v_max, lo, hi = outside
        _plot_warn(
            f"{who}: every sample ({v_min:.4g} … {v_max:.4g} dB) lies "
            f"outside the colour window ({lo:g}, {hi:g}) dB, so the panel is a "
            f"single flat colour. Pass {knob}= to move it.", FallbackWarning)


def _level_unit(ref, power_unit):
    """``power_unit`` (``'Pa²/Hz'``, ``'Pa²'``, ``'Pa²·s'``) referenced to
    ``ref``: ``'1 µPa²/Hz'``, ``'(20 µPa)²/Hz'``."""
    return power_unit.replace("Pa²", squared_reference_text(ref), 1)


def _panel_reference(who, reference, ref=REFERENCE_PRESSURE_WATER):
    """Refuse a ``reference=`` a time-frequency panel does not draw:
    ``None`` (its own level scale) or ``'peak'`` (dB re the panel's largest
    value), and a ``ref=`` set beside ``'peak'``, which has no effect on a
    level read against the panel's own peak."""
    if reference not in (None, 'peak'):
        raise ConfigurationError(
            f"{who}: reference must be None (the panel's own level scale) or "
            f"'peak' (dB re the panel's largest value); got {reference!r}.")
    if reference == 'peak' and ref != REFERENCE_PRESSURE_WATER:
        raise ConfigurationError(
            f"{who}: ref={ref!r} sets the reference of an absolute level, "
            f"and reference='peak' draws dB re the panel's own peak, where "
            f"ref has no effect; pass one of them.")


def _re_peak(levels_dB):
    """``levels_dB`` less its largest finite level, so the peak reads 0 dB."""
    levels = np.asarray(levels_dB, dtype=float)
    finite = levels[np.isfinite(levels)]
    return levels - finite.max() if finite.size else levels


# ── f-k / Radon / tau-p gather transforms ───────────────────────────────────

#: How :func:`plot_fk` labels its abscissa per wavenumber unit, and the factor
#: that turns :func:`fk_transform`'s angular ``k`` (rad/m) into that unit.
_FK_WAVENUMBER_AXIS = {
    "rad/m": ("Wavenumber k (rad/m)", 1.0),
    "cycles/m": ("Wavenumber ν (cycles/m)", 1.0 / (2.0 * np.pi)),
}


def draw_sound_cone(ax, freq_max, k_max, sound_speed, *, color="w", ls="--",
                    lw=1.1, alpha=0.85, annotate=True,
                    wavenumber_unit="rad/m"):
    """Draw the acoustic cone of a speed on f-k axes.

    In ``'rad/m'`` the cone is ``f = c·k/2π``, in ``'cycles/m'`` ``f = c·ν``;
    ``k_max`` is the axis edge in the same unit.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The f-k axes drawn on.
    freq_max : float
        Top of the frequency axis (Hz).
    k_max : float
        Edge of the wavenumber axis, in ``wavenumber_unit``.
    sound_speed : float
        Speed (m/s) of the cone.
    color : color, optional
        Line and text colour. Default is ``'w'``.
    ls : str, optional
        Line style. Default is ``'--'``.
    lw : float, optional
        Line width (points). Default is 1.1.
    alpha : float, optional
        Opacity. Default is 0.85.
    annotate : bool, optional
        Write the speed beside the line. Default is True.
    wavenumber_unit : {'rad/m', 'cycles/m'}, optional
        Unit of the wavenumber axis. Default is ``'rad/m'``.

    Raises
    ------
    ConfigurationError
        Without a code: an unknown ``wavenumber_unit``, and input or a
        keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_fk : The f-k panel it overlays.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import fk_transform, ricker_wavelet
    >>> t = np.arange(256) / 1000.0
    >>> offsets = 5.0 * np.arange(32)
    >>> gather = ricker_wavelet(t[:, None] - offsets / 3000.0, 60.0, delay=0.05)
    >>> fig, ax = uacpy.plot.plot_fk(fk_transform(gather, 1000.0, 5.0))
    >>> before = len(ax.lines)
    >>> uacpy.plot.draw_sound_cone(ax, 500.0, 0.6, 1500.0)
    >>> len(ax.lines) - before
    2
    >>> plt.show()
    """
    c = float(sound_speed)
    if wavenumber_unit not in _FK_WAVENUMBER_AXIS:
        raise ConfigurationError(
            f"draw_sound_cone: wavenumber_unit must be one of "
            f"{tuple(_FK_WAVENUMBER_AXIS)}; got {wavenumber_unit!r}.")
    # The angular wavenumber 2π·freq_max/c, scaled into the axis unit.
    k_at_fmax = 2.0 * np.pi * freq_max / c * _FK_WAVENUMBER_AXIS[wavenumber_unit][1]
    k = min(k_at_fmax, k_max)   # cone reaches freq_max or the axis edge
    f = freq_max * k / k_at_fmax
    ax.plot([0, k], [0, f], color=color, ls=ls, lw=lw, alpha=alpha)
    ax.plot([0, -k], [0, f], color=color, ls=ls, lw=lw, alpha=alpha)
    if annotate:
        ax.text(k, f, f" {c:.0f} m/s", color=color, fontsize='small',
                va="top", ha="right")


def _fk_scaling(power, scaling):
    """The unit the f-k panel is in: the ``scaling`` an :class:`FKResult`
    carries, or the explicit knob, and both must agree when both are given."""
    carried = getattr(power, "scaling", None)
    if scaling is None:
        if carried is None:
            raise ConfigurationError(
                "plot_fk: scaling= is required with a bare power array, "
                "because a density (fk_transform(..., scaling='density')) "
                "and the raw |FK|² panel (scaling='raw') "
                "are labelled differently and nothing in "
                "the array says which it is. Pass scaling='density' or "
                "scaling='raw', or hand plot_fk the FKResult itself.")
        return carried
    # Imported here, not at module level: ``arrays`` pulls in scipy.signal,
    # which the plotting surface leaves unloaded until a DSP plot is drawn.
    from uacpy.acoustic_signal.gathers import FK_SCALINGS
    if scaling not in FK_SCALINGS:
        raise ConfigurationError(
            f"plot_fk: scaling must be one of {FK_SCALINGS}; got {scaling!r}.")
    if carried is not None and carried != scaling:
        raise ConfigurationError(
            f"plot_fk: scaling={scaling!r} contradicts the FKResult, whose "
            f"panel is scaling={carried!r}. Drop scaling= to use the "
            f"result's own, or re-run fk_transform with "
            f"scaling={scaling!r}.")
    return scaling


def _fk_colorbar_label(scaling, wavenumber_unit, ref):
    """What the colour axis measures, per panel scaling and wavenumber unit.

    A density is per Hz and per wavenumber unit, so its unit follows the
    abscissa: x²·m/(Hz·rad) over rad/m, x²·m/Hz over cycles/m (a cycle is
    dimensionless), ``x`` the gather's unit. The raw panel is a sum over the
    gather with no unit. The gather carries no unit of its own, so ``ref``
    names it: the water (1 µPa) and air (20 µPa) references are pressures,
    and ``x`` reads Pa; any other ``ref`` is in the gather's own unit."""
    squared = squared_reference_text(
        ref, "Pa" if ref in (REFERENCE_PRESSURE_WATER, REFERENCE_PRESSURE_AIR)
        else "(gather unit)")
    if scaling == "raw":
        return f"|FK|² (dB re {squared}, unnormalised)"
    if wavenumber_unit == "cycles/m":
        return f"PSD (dB re {squared}·m/Hz)"
    return f"PSD (dB re {squared}·m/(Hz·rad))"


# The colour window hangs from the panel's peak, the spectrogram's window
# (_level_window): vmax the largest finite level, vmin dynamic_range_dB below
# it. The default level goes through power_to_dB(power, ref), an ABSOLUTE dB
# re 1 µPa². On the fk_transform output this function documents itself as
# consuming, for a 1 Pa plane-wave gather at fs = 2 kHz, dx = 2 m, the panel
# spans 107.3 .. 196.9 dB with a median of 122.2: under a fixed -60..+20 dB
# window every pixel sits above vmax and the figure is one uniform block — the
# transform sums over the gather, so the level moves with its size. Scaled to
# the data min..max instead, the window reaches the cells hundreds of dB under
# the peak (rounding) and the signal sits in its top tenth. A cell with no
# energy (-inf) is drawn at the window's floor.
@typed_plot_error
def plot_fk(frequencies, wavenumbers=None, power=None, ax=None, *,
            scaling=None, wavenumber_unit="rad/m",
            ref=REFERENCE_PRESSURE_WATER, reference=None, vmin=None,
            vmax=None, dynamic_range_dB=None, cmap=None,
            sound_speed=None, title=None, figsize=(10, 6), show_colorbar=True,
            **mpl_kw):
    """Image an f-k panel in dB; the output of :func:`uacpy.acoustic_signal.fk_transform`.

    Parameters
    ----------
    frequencies : FKResult or array_like
        The result, or its frequency axis (Hz).
    wavenumbers : array_like, optional
        Wavenumbers ``k`` (rad/m), with array input. Default is None.
    power : array_like, optional
        The ``(n_frequencies, n_wavenumbers)`` panel, with array input.
        Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    scaling : {'density', 'raw'}, optional
        What ``power`` holds. Default is None: the result's.
    wavenumber_unit : {'rad/m', 'cycles/m'}, optional
        Abscissa unit; ``'cycles/m'`` rescales density by 2π. Default is
        ``'rad/m'``.
    ref : float, optional
        Reference for dB, in the gather's unit. Default is 1e-06.
    reference : {'peak', None}, optional
        Decibels re the panel's peak (``'peak'``) or re ``ref`` (None). Default
        is None.
    vmin : float, optional
        Lower colour limit (dB). Default is None: ``vmax - dynamic_range_dB``.
    vmax : float, optional
        Upper colour limit (dB). Default is None: the peak level.
    dynamic_range_dB : float, optional
        Default window depth (dB) below ``vmax``. Default is None: 60 dB.
    cmap : str, optional
        Colormap. Default is None: matplotlib's default.
    sound_speed : float, optional
        Speed (m/s) of an acoustic cone drawn. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, ``scaling``
        missing with arrays or contradicting the result, an unknown
        ``scaling`` or ``wavenumber_unit``, ``ref`` with
        ``reference='peak'``, the result spread into ``ax``
        (``plot_fk(*result)``), and input or a keyword matplotlib cannot
        take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.fk_transform : The panel drawn.
    uacpy.plot.draw_sound_cone : A speed's cone.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import fk_transform, ricker_wavelet
    >>> t = np.arange(256) / 1000.0
    >>> offsets = 5.0 * np.arange(32)
    >>> gather = ricker_wavelet(t[:, None] - offsets / 3000.0, 60.0, delay=0.05)
    >>> fig, ax = uacpy.plot.plot_fk(fk_transform(gather, 1000.0, 5.0))
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Wavenumber k (rad/m)', 'Frequency (Hz)')
    >>> plt.show()
    """
    # One FKResult in place of the three arrays: read the axes, the panel and
    # its scaling from it. The result's fourth element is the spectrum, so
    # plot_fk(*result) would land it in ax=; say so instead of failing inside
    # matplotlib.
    result = None
    _unpacked = _carrier_or_arrays(
        frequencies, (wavenumbers, power), count=3, who="plot_fk",
        carrier=(('FKResult',), ('frequencies', 'wavenumbers', 'power')),
        fields=('frequencies', 'wavenumbers', 'power'))
    if _unpacked is not None:
        result = frequencies
        frequencies, wavenumbers, power = _unpacked
    elif isinstance(ax, np.ndarray):
        raise ConfigurationError(
            "plot_fk: ax= received an array — plot_fk(*result) spreads the "
            "spectrum into ax=. Pass the result itself: plot_fk(result).")
    if wavenumbers is None or power is None:
        raise ConfigurationError(
            "plot_fk: pass (frequencies, wavenumbers, power) or one FKResult.")
    scaling = _fk_scaling(result if result is not None else power, scaling)
    if wavenumber_unit not in _FK_WAVENUMBER_AXIS:
        raise ConfigurationError(
            f"plot_fk: wavenumber_unit must be one of "
            f"{tuple(_FK_WAVENUMBER_AXIS)}; got {wavenumber_unit!r}.")
    xlabel, k_scale = _FK_WAVENUMBER_AXIS[wavenumber_unit]
    panel = np.asarray(power, dtype=float)
    _require_image_grid(panel, len(frequencies), len(wavenumbers),
                        "plot_fk", "frequencies", "wavenumbers")
    # A density per rad/m is 2π times larger per cycle/m (dν = dk/2π); the raw
    # panel has no per-wavenumber unit and is not rescaled.
    if scaling == "density":
        panel = panel / k_scale
    k_axis = np.asarray(wavenumbers, dtype=float) * k_scale
    _panel_reference("plot_fk", reference, ref)
    fk_dB = power_to_dB(panel, ref)
    if reference == 'peak':
        fk_dB = _re_peak(fk_dB)
    vmin, vmax = _level_window(
        fk_dB, vmin, vmax,
        None if dynamic_range_dB is None
        else _checked_dynamic_range_dB("plot_fk", dynamic_range_dB))
    fig, ax = fig_ax(ax, figsize)
    # Edge-aligned: the axes are FFT bin centres, and draw_sound_cone below
    # places the cone at true coordinates, so a half-bin shift would offset
    # the image against the very line used to read it.
    im = ax.imshow(_silent_on_floor(fk_dB, vmin),
                   extent=_cell_edge_extent(k_axis, frequencies),
                   origin="lower", aspect="auto",
                   vmin=vmin, vmax=vmax, cmap=cmap, **mpl_kw)
    if sound_speed is not None:
        draw_sound_cone(ax, frequencies[-1], k_axis[-1], sound_speed,
                        wavenumber_unit=wavenumber_unit)
    ax.set_title(_title_or(title, "f–k spectrum"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency (Hz)")
    ax.grid(alpha=0.3)
    if show_colorbar:
        # With the reference: `power_to_dB(panel, ref)` above makes this an
        # ABSOLUTE level, so the number is meaningless without saying what it
        # is referred to — as every sibling axis in this module does.
        _axes_colorbar(fig, im, ax=ax,
                            label=(_fk_colorbar_label(scaling, wavenumber_unit, ref)
                                   if reference is None else
                                   f"{'PSD' if scaling == 'density' else '|FK|²'} "
                                   f"(dB re peak)"))
    return fig, ax


# Axis label and SI → display scale per Radon moveout family.
# ``radon_transform`` scans moveout in SI units of the offset in metres:
# curvature s/m² (×1e6 → s/km²), velocity m/s (already the display unit,
# ×1). The linear family is a tau-p panel, drawn by plot_taup.
_RADON_AXIS = {
    "parabolic": ("Curvature q (s/km²)", 1e6),
    "hyperbolic": ("Velocity v (m/s)", 1.0),
}


def _plot_tau_panel(x, taus, amp, ax, *, vmin, vmax, cmap, figsize,
                    show_colorbar, **mpl_kw):
    """Image a stack ``amp`` (x, tau) with the largest tau at the bottom, so
    intercept time runs downward: the seismic gather convention."""
    fig, ax = fig_ax(ax, figsize)
    im = ax.imshow(amp.T, aspect="auto", origin="upper",
                   extent=_flip_y(_cell_edge_extent(x, taus)),
                   vmin=0.0 if vmin is None else vmin,
                   vmax=amp.max() if vmax is None else vmax,
                   cmap=cmap, **mpl_kw)
    ax.set_ylabel("Intercept time tau (s)")
    if show_colorbar:
        _axes_colorbar(fig, im, ax=ax, label="Stack amplitude")
    return fig, ax


@typed_plot_error
def plot_radon(moveout, taus=None, R=None, ax=None, *, kind=None,
               vmin=None,
               vmax=None, cmap=None, title=None, figsize=(8, 6),
               show_colorbar=True, **mpl_kw):
    """Image a Radon panel ``|R|``, moveout against intercept time; the output of :func:`uacpy.acoustic_signal.radon_transform`.

    ``kind`` names the moveout family and scales its axis: a parabolic
    curvature in s/km², a hyperbolic velocity in m/s. A linear (slant-stack)
    panel is :func:`~uacpy.plot.plot_taup`'s.

    Parameters
    ----------
    moveout : RadonResult or array_like
        The result, or its moveout axis.
    taus : array_like, optional
        Intercept times (s), with array input. Default is None.
    R : array_like, optional
        The ``(n_moveout, n_tau)`` panel, with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    kind : {'parabolic', 'hyperbolic'}, optional
        The moveout family; required with arrays, must agree with a result.
        Default is None: the result's.
    vmin : float, optional
        Lower colour limit of the amplitude. Default is None: 0.
    vmax : float, optional
        Upper colour limit of the amplitude. Default is None: the panel's peak.
    cmap : str, optional
        Colormap. Default is None: ``'jet'``.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, ``kind``
        missing with arrays, unknown, or contradicting the result, and input
        or a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.radon_transform : The panel drawn.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import radon_transform, ricker_wavelet
    >>> t = np.arange(256) / 1000.0
    >>> offsets = 5.0 * np.arange(32)
    >>> gather = ricker_wavelet(t[:, None] - 4e-6 * offsets ** 2, 60.0, delay=0.05)
    >>> panel = radon_transform(gather, 1000.0, 5.0, kind='parabolic',
    ...                         moveout=np.linspace(0.0, 8e-6, 81))
    >>> fig, ax = uacpy.plot.plot_radon(panel)
    >>> ax.get_xlabel()
    'Curvature q (s/km²)'
    >>> plt.show()
    """
    # One RadonResult in place of the arrays — the same call
    # ``RadonResult.plot()`` makes, so the two spellings agree.
    carried = getattr(moveout, 'kind', None)
    _unpacked = _carrier_or_arrays(
        moveout, (taus, R,), count=3, who="plot_radon",
        carrier=(('RadonResult',), ('moveout', 'taus', 'panel')),
        fields=('moveout', 'taus', 'R'))
    if _unpacked is not None:
        moveout, taus, R = _unpacked
    else:
        carried = None
    if taus is None or R is None:
        raise ConfigurationError(
            "plot_radon: pass every array, or one RadonResult.")
    if kind is not None and kind not in _RADON_AXIS:
        raise ConfigurationError(
            f"plot_radon: kind={kind!r} is not a Radon moveout family; pass "
            f"one of {tuple(_RADON_AXIS)} — the one radon_transform scanned.")
    if kind is not None and carried is not None and kind != carried:
        raise ConfigurationError(
            f"plot_radon: kind={kind!r} contradicts the RadonResult, which "
            f"was scanned with kind={carried!r}. Drop kind= to use the "
            f"result's own.")
    if kind is None and carried is None:
        raise ConfigurationError(
            f"plot_radon: bare arrays carry no moveout family; pass kind= "
            f"(one of {tuple(_RADON_AXIS)}, the one radon_transform "
            f"scanned), or the RadonResult itself.")
    kind = kind or carried
    if kind not in _RADON_AXIS:
        raise ConfigurationError(
            f"plot_radon: the RadonResult carries kind={kind!r}, which is not "
            f"one of {tuple(_RADON_AXIS)}.")
    amp = _require_image_grid(np.abs(np.asarray(R)), len(moveout), len(taus),
                              "plot_radon", "moveout", "taus")
    xlabel, scale = _RADON_AXIS[kind]
    fig, ax = _plot_tau_panel(np.asarray(moveout) * scale, taus, amp, ax,
                              vmin=vmin, vmax=vmax,
                              cmap=SLANT_STACK_COLORMAP if cmap is None else cmap,
                              figsize=figsize,
                              show_colorbar=show_colorbar, **mpl_kw)
    ax.set_title(_title_or(title, f"Radon ({kind})"))
    ax.set_xlabel(xlabel)
    return fig, ax


def draw_slowness_line(ax, tau_max, sound_speed, *, color="w", ls="--",
                       lw=1.1, alpha=0.85, annotate=True):
    """Draw the slowness ``p = ±1/c`` (s/km) of a speed on tau-p axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The tau-p axes drawn on.
    tau_max : float
        Intercept time (s) the annotation sits at.
    sound_speed : float
        Reference speed (m/s).
    color : color, optional
        Line and text colour. Default is ``'w'``.
    ls : str, optional
        Line style. Default is ``'--'``.
    lw : float, optional
        Line width (points). Default is 1.1.
    alpha : float, optional
        Opacity. Default is 0.85.
    annotate : bool, optional
        Write the speed beside the ``+1/c`` line, on its ``p = 0`` side.
        Default is True.

    Raises
    ------
    ConfigurationError
        Without a code: input or a keyword matplotlib cannot take, leaving
        no figure.

    See Also
    --------
    uacpy.plot.plot_taup : The tau-p panel it overlays.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import ricker_wavelet, taup_transform
    >>> t = np.arange(256) / 1000.0
    >>> offsets = 5.0 * np.arange(32)
    >>> gather = ricker_wavelet(t[:, None] - offsets / 3000.0, 60.0, delay=0.05)
    >>> fig, ax = uacpy.plot.plot_taup(taup_transform(gather, 1000.0, 5.0, p_max=8e-4))
    >>> before = len(ax.lines)
    >>> uacpy.plot.draw_slowness_line(ax, 0.25, 1500.0)
    >>> len(ax.lines) - before
    2
    >>> plt.show()
    """
    p_skm = 1000.0 / float(sound_speed)          # 1/c in s/m → s/km
    for sgn in (-1.0, 1.0):
        ax.axvline(sgn * p_skm, color=color, ls=ls, lw=lw, alpha=alpha)
    if annotate:
        ax.text(p_skm, tau_max, f"{sound_speed:.0f} m/s ", color=color,
                fontsize='small', va="bottom", ha="right")


@typed_plot_error
def plot_taup(slownesses, taus=None, taup=None, ax=None, *, vmin=None,
              vmax=None,
              cmap=None, sound_speed=None, title=None,
              figsize=(8, 6),
              show_colorbar=True, **mpl_kw):
    """Image a tau-p panel, slowness (s/km) against intercept time; the output of :func:`uacpy.acoustic_signal.taup_transform`.

    Parameters
    ----------
    slownesses : TauPResult or array_like
        The result, or its slowness axis (s/m).
    taus : array_like, optional
        Intercept times (s), with array input. Default is None.
    taup : array_like, optional
        The ``(n_slownesses, n_tau)`` panel, with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    vmin : float, optional
        Lower colour limit of the amplitude. Default is None: 0.
    vmax : float, optional
        Upper colour limit of the amplitude. Default is None: the panel's peak.
    cmap : str, optional
        Colormap. Default is None: ``'jet'``.
    sound_speed : float, optional
        Marks ``p = ±1/c`` of this speed (m/s). Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, and input
        or a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.taup_transform : The panel drawn.
    uacpy.plot.draw_slowness_line : The slowness of a speed, drawn over it.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import ricker_wavelet, taup_transform
    >>> t = np.arange(256) / 1000.0
    >>> offsets = 5.0 * np.arange(32)
    >>> gather = ricker_wavelet(t[:, None] - offsets / 3000.0, 60.0, delay=0.05)
    >>> fig, ax = uacpy.plot.plot_taup(taup_transform(gather, 1000.0, 5.0, p_max=8e-4))
    >>> ax.get_xlabel()
    'Slowness p (s/km)'
    >>> plt.show()
    """
    # One TauPResult in place of the arrays — the same call
    # ``TauPResult.plot()`` makes, so the two spellings agree.
    _unpacked = _carrier_or_arrays(
        slownesses, (taus, taup,), count=3, who="plot_taup",
        carrier=(('TauPResult',), ('slownesses', 'taus', 'panel')),
        fields=('slownesses', 'taus', 'taup'))
    if _unpacked is not None:
        slownesses, taus, taup = _unpacked
    if taus is None or taup is None:
        raise ConfigurationError(
            "plot_taup: pass every array, or one TauPResult.")
    p_skm = np.asarray(slownesses) * 1000.0      # taup_transform returns s/m
    amp = _require_image_grid(np.abs(np.asarray(taup)), len(slownesses),
                              len(taus), "plot_taup", "slownesses", "taus")
    fig, ax = _plot_tau_panel(p_skm, taus, amp, ax, vmin=vmin, vmax=vmax,
                              cmap=SLANT_STACK_COLORMAP if cmap is None else cmap,
                              figsize=figsize,
                              show_colorbar=show_colorbar, **mpl_kw)
    if sound_speed is not None:
        draw_slowness_line(ax, taus[-1], sound_speed)
    ax.set_title(_title_or(title, "tau-p"))
    ax.set_xlabel("Slowness p (s/km)")
    return fig, ax


# ── Spectral / level estimators (analysis) ──────────────────────────────────

#: What each scaling's panel is called; the unit it puts on a level axis is
#: POWER_UNITS'. An exposure carries the record's duration and a density the
#: band's width, so a plot that names the wrong one is out by that factor and
#: says nothing.
_SCALING_KIND = {"density": "Power spectral density",
                 "spectrum": "Power spectrum",
                 "exposure": "Sound exposure"}
#: What a level HISTOGRAM is called, per scaling. "PPSD" is the name the
#: density one goes by (McNamara & Buland 2004); the other two have no
#: acronym, and calling them PPSD would put "density" over band power.
_HISTOGRAM_KIND = {"density": "PPSD", "spectrum": "Band-power histogram",
                   "exposure": "SEL histogram"}


#: How a standard band ladder is named on a frequency axis.
_BAND_NAMES = {"decidecade": "decidecade", "octave": "octave",
               "linear": "linear"}

#: The mantissas of the standardised nominal decidecade (one-third octave)
#: and octave centre frequencies, in reasonable agreement with 10^(n/10)
#: (Jacobsen & Juhl, *Fundamentals of General Linear Acoustics*, §4.2,
#: Table 4.1 and its note 7; Pierce, *Acoustics*, §2.2.1): 31.5, 63, 125,
#: 400, 1600, 3150 … where the exact centres are 31.6, 63.1, 126, 398, 1585,
#: 3162.
_NOMINAL_BAND_MANTISSAS = np.array(
    [1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0, 6.3, 8.0, 10.0])

#: Largest relative distance between a band centre and the nominal value it
#: is labelled with (uacpy guidance): the exact base-10 centres lie within
#: 0.9 % of theirs, and a centre farther off keeps its own value.
_NOMINAL_LABEL_TOLERANCE = 0.02


def _band_centre_label(centre):
    """The tick label of a band centred at ``centre`` Hz: its standardised
    nominal frequency (``_NOMINAL_BAND_MANTISSAS``) when the centre sits on
    the base-10 ladder, else the centre itself to three significant
    digits."""
    decade = 10.0 ** np.floor(np.log10(centre))
    nominal = decade * _NOMINAL_BAND_MANTISSAS[
        np.argmin(np.abs(_NOMINAL_BAND_MANTISSAS - centre / decade))]
    if abs(centre / nominal - 1.0) <= _NOMINAL_LABEL_TOLERANCE:
        return f"{nominal:g}"
    return f"{centre:.3g}"


def _band_axis_label(band_type):
    """Frequency-axis label for values sitting on ``band_type`` bands."""
    return f"Frequency, {_BAND_NAMES.get(band_type, band_type)} bands (Hz)"


def _scaling_unit(who, scaling):
    """The level unit of ``scaling``, refused by name when it is not one.

    Looked up bare, a typo reached the generic "check the arrays" message
    of :func:`typed_plot_error` as a ``KeyError``."""
    if scaling not in POWER_UNITS:
        raise ConfigurationError(
            f"{who}: scaling={scaling!r} is not a spectral scaling; pass one "
            f"of {tuple(POWER_UNITS)} — the one the estimator used.")
    return POWER_UNITS[scaling]


def _histogram_title(result):
    """The panel's own name: the statistic, and the segment it summarises."""
    kind = _HISTOGRAM_KIND[getattr(result, "scaling", "density")]
    seg = getattr(result, "segment_duration", None)
    return f"{kind} ({seg:g} s)" if seg is not None else kind


@typed_plot_error
def plot_waveform(signal, sample_rate, ax=None, *, value='real',
                  t_start=0.0, reference='peak', dynamic_range_dB=None,
                  time_unit='s',
                  label=None, title=None, figsize=(10, 4), **mpl_kw):
    """Plot a signal against time: the waveform, its envelope, or the envelope in dB.

    For a bare array and its rate; a time Field draws itself.

    Parameters
    ----------
    signal : array_like
        The real 1-D waveform.
    sample_rate : float
        Sample rate (Hz), positive and finite.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    value : {'real', 'envelope', 'envelope_dB'}, optional
        The samples, ``|analytic signal|``, or the same in dB. Default is
        ``'real'``.
    t_start : float, optional
        Time (s) of the first sample, signed. Default is 0.0.
    reference : {'peak', None} or float, optional
        ``'envelope_dB'`` only: re each trace's peak, absolute (dB re 1 µPa²
        in Pa), or re this amplitude. Default is ``'peak'``.
    dynamic_range_dB : float, optional
        ``'envelope_dB'`` only: reach (dB) of the axis under the peak level.
        Default is None: 60 dB.
    time_unit : {'s', 'ms'}, optional
        Time-axis unit. Default is ``'s'``.
    label : str, optional
        Legend label, adding a legend. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 4).
    **mpl_kw
        Matplotlib keywords for the line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: an empty, complex or non-1-D signal, a
        ``sample_rate`` not positive and finite, an
        unknown ``value`` or ``time_unit``, a non-finite ``t_start``,
        ``dynamic_range_dB`` not positive or ``reference`` not ``'peak'``,
        None or a positive amplitude, either of them without
        ``value='envelope_dB'``, an all-zero signal in dB, and input or a
        keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.envelope : The envelope drawn.
    uacpy.plot.plot_spectrogram : The signal in time and frequency.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> burst = uacpy.acoustic_signal.tone_burst(50.0, 10, sample_rate=1000.0)
    >>> fig, ax = uacpy.plot.plot_waveform(burst, 1000.0, value='envelope_dB')
    >>> len(ax.lines), ax.get_ylabel()
    (1, 'Envelope (dB re peak)')
    >>> plt.show()
    """
    who = "plot_waveform"
    raw = np.asarray(signal)
    if np.iscomplexobj(raw):
        # Cast to float would drop the imaginary part behind a bare numpy
        # ComplexWarning — no uacpy guard, and wrong for the one caller who
        # would pass complex deliberately: an analytic signal, whose real
        # part is the waveform and whose modulus is the envelope. Which of
        # those they want is not ours to guess.
        raise ConfigurationError(
            f"{who}: signal is complex. Casting it would silently discard "
            f"the imaginary part. Pass signal.real for the waveform, or "
            f"np.abs(signal) for the envelope of an analytic signal.")
    x = np.asarray(raw, dtype=float)
    if x.ndim > 1:
        # Flattening a 2-D or higher array would draw one long "waveform":
        # a (3, 100) array as 300 samples.
        raise ConfigurationError(
            f"{who}: signal must be 1-D; got shape {x.shape}. Flattening it "
            f"would draw {x.size} samples end to end as one waveform. Pick "
            f"the channel or trace you meant, e.g. signal[0].")
    x = x.ravel()
    _require_nonempty(who, signal=x)
    fs = float(sample_rate)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ConfigurationError(
            f"{who}: sample_rate must be positive and finite (Hz); got "
            f"{sample_rate!r}.")
    if value not in ('real',) + _ENVELOPE_VALUES:
        raise ConfigurationError(
            f"{who}: value must be 'real' (the waveform), 'envelope' "
            f"(|analytic signal|) or 'envelope_dB' (the same in decibels); "
            f"got {value!r}.")
    if time_unit not in ('s', 'ms'):
        raise ConfigurationError(
            f"{who}: time_unit must be 's' or 'ms'; got {time_unit!r}.")
    if dynamic_range_dB is not None and value != 'envelope_dB':
        raise ConfigurationError(
            f"{who}: dynamic_range_dB= floors the dB axis of "
            f"value='envelope_dB'; value={value!r} draws a linear axis with "
            f"nothing to floor.")
    if value != 'envelope_dB' and not (isinstance(reference, str)
                                       and reference == 'peak'):
        raise ConfigurationError(
            f"{who}: reference= is the dB reference of value='envelope_dB'; "
            f"value={value!r} draws a linear axis, which has none; got "
            f"reference={reference!r}.")

    if value == 'real':
        y, ylabel = x, "p(t)"
    else:
        y, ylabel, floor_dB = _envelope_view(
            x, value, who=who, reference=reference,
            dynamic_range_dB=dynamic_range_dB)

    start = float(t_start)
    if not np.isfinite(start):
        raise ConfigurationError(
            f"{who}: t_start must be a finite time in seconds; got "
            f"{t_start!r}.")
    scale = 1.0 if time_unit == 's' else 1e3
    t = (start + np.arange(x.size) / fs) * scale
    fig, ax = fig_ax(ax, figsize)
    ax.plot(t, y, label=label, **mpl_kw)
    ax.set_xlabel(f"Time ({time_unit})")
    ax.set_ylabel(ylabel)
    ax.set_title(_title_or(title, "Waveform"))
    ax.grid(alpha=0.3)
    if value == 'envelope_dB':
        ax.set_ylim(floor_dB, None)
    return fig, ax


@typed_plot_error
def plot_psd(frequencies, psd_linear=None, ax=None, *,
             ref=REFERENCE_PRESSURE_WATER, scaling=None, label=None, ymin=None,
             ymax=None, title=None, figsize=(10, 6), freq_scale="log",
             **mpl_kw):
    """Plot a power spectral density or band power in dB against frequency.

    Draws :func:`uacpy.acoustic_signal.welch` or
    :func:`uacpy.acoustic_signal.constant_q` output; the axis follows its
    scaling (Pa²/Hz for a density, Pa² for band power), which bare arrays state
    with ``scaling``.

    Parameters
    ----------
    frequencies : SpectralEstimate or array_like
        The estimate, or its frequency axis (Hz).
    psd_linear : array_like, optional
        Power per bin, linear, with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    ref : float, optional
        Reference pressure (Pa) for dB. Default is 1e-06.
    scaling : {'density', 'spectrum'}, optional
        What arrays hold; must agree with an estimate. Default is None: the
        estimate's, else ``'density'``.
    label : str, optional
        Legend label, adding a legend. Default is None.
    ymin : float, optional
        Lower level-axis limit (dB). Default is None: fitted, at least 5 dB
        under the levels, on a multiple of 10 dB.
    ymax : float, optional
        Upper level-axis limit (dB). Default is None: fitted likewise.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    freq_scale : {'log', 'linear'}, optional
        Frequency-axis scale. Default is ``'log'``.
    **mpl_kw
        Matplotlib keywords for the line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and an estimate mixed or incomplete,
        ``scaling`` unknown or contradicting the estimate, an unknown
        ``freq_scale``, and input or a keyword matplotlib cannot take,
        leaving no figure.

    Warns
    -----
    FallbackWarning
        Every sample outside the plotted y range.

    See Also
    --------
    uacpy.acoustic_signal.welch : A density estimate to draw.
    uacpy.plot.plot_ppsd : The spread of the levels over time.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import make_bandlimited_noise, welch
    >>> noise = make_bandlimited_noise(200.0, 100.0, 10.0, sample_rate=1000.0,
    ...                                psd_level_dB=90.0, rng=np.random.default_rng(0))
    >>> fig, ax = uacpy.plot.plot_psd(welch(noise, 1000.0, nperseg=256))
    >>> ax.get_xscale(), ax.get_ylabel()
    ('log', 'Level (dB re 1 µPa²/Hz)')
    >>> plt.show()
    """
    method = None
    _unpacked = _carrier_or_arrays(
        frequencies, (psd_linear,), count=2, who="plot_psd",
        carrier=(('SpectralEstimate',), ('frequencies', 'power')),
        fields=('frequencies', 'psd_linear'))
    if _unpacked is not None:
        carried = getattr(frequencies, "scaling", None)
        if (scaling is not None and carried is not None
                and str(scaling) != str(carried)):
            raise ConfigurationError(
                f"plot_psd: scaling={scaling!r} contradicts the "
                f"SpectralEstimate, whose power is scaling={carried!r}. Drop "
                f"scaling= to use the estimate's own, or re-run the "
                f"estimator with scaling={scaling!r}.")
        scaling = carried if carried is not None else scaling
        method = getattr(frequencies, "method", None)
        frequencies, psd_linear = _unpacked
    elif psd_linear is None:
        raise ConfigurationError(
            "plot_psd: pass both arrays, plot_psd(frequencies, psd_linear), "
            "or one SpectralEstimate, plot_psd(welch(x, fs)).")
    scaling = "density" if scaling is None else str(scaling)
    unit = _scaling_unit("plot_psd", scaling)
    # The estimate carries the method too, so the title names the bins the
    # reader is looking at: equal-width from Welch, geometric from constant-Q.
    kind = _SCALING_KIND[scaling]
    if method == "constant_q":
        kind = f"Constant-Q {kind[0].lower()}{kind[1:]}"
    if freq_scale not in ("log", "linear"):
        raise ConfigurationError(
            f"plot_psd: unknown freq_scale {freq_scale!r}.",
            remediation="Use 'log' (the default, and the only one that spaces "
                        "constant-Q's geometric bins evenly) or 'linear', "
                        "which reads a narrow band the way a spectrum "
                        "analyser does.")
    psd_dB = _no_energy_as_gap(power_to_dB(np.asarray(psd_linear), ref))
    frequencies = np.asarray(frequencies, dtype=float)
    if freq_scale == "log" and np.any(frequencies > 0.0):
        # A log axis has no place for the DC bin; drawn, matplotlib clips it
        # to the axis edge and the line runs flat from there to the first
        # positive bin, a curve over frequencies the estimate has no bin for.
        positive = frequencies > 0.0
        frequencies, psd_dB = frequencies[positive], psd_dB[positive]
    fig, ax = fig_ax(ax, figsize)
    held = _held_window(ax)
    ax.plot(frequencies, psd_dB, label=label, **mpl_kw)
    ax.set_xscale(freq_scale)
    ax.set_title(_title_or(title, kind))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(f"Level (dB re {_level_unit(ref, unit)})")
    ax.set_ylim(_level_window_dB(psd_dB, ymin, ymax, held))
    # A log axis cannot show DC, so its lower limit is the first positive
    # bin; a linear one spans the record's own band.
    ax.set_xlim(_log_freq_xlim(frequencies) if freq_scale == "log"
                else (float(frequencies[0]), float(frequencies[-1])))
    _warn_if_offscreen(ax, psd_dB, "plot_psd", "ymin=/ymax")
    ax.grid(which="both", alpha=0.75)
    if label:
        ax.legend()
    return fig, ax


#: The statistics lines a level histogram can draw over its mesh.
_HISTOGRAM_STATISTICS = ('mean', 'std')


def _plot_level_histogram(result, ax, *, y_label, default_title, who,
                          ymin, ymax, vmin, vmax, cmap, title, figsize,
                          show_colorbar, statistics=_HISTOGRAM_STATISTICS,
                          **mpl_kw):
    """Render one PPSD-style level histogram: the density mesh, the
    ``statistics`` lines over it (the mean, the ±1 STD pair), and a log
    frequency axis.

    :func:`plot_ppsd`'s drawing, for either estimator: the default title
    names the estimator. Any result carrying ``frequencies``,
    ``level_edges_dB``, ``pdf``, ``mean_dB``, ``std_dB`` and ``level_step_dB``
    renders here; a caller's own shape guards run before it, so nothing that
    would raise gets a figure allocated first."""
    if vmax is None:
        # Each frequency column integrates to 1 over the level axis, so the
        # largest attainable density is 1/binwidth (all mass in one bin) —
        # the natural top of the colour scale.
        vmax = 1 / result.level_step_dB
    fig, ax = fig_ax(ax, figsize)
    held = _held_window(ax)
    # ``level_edges_dB`` are bin EDGES and ``pdf`` has one row per bin; shift by
    # half a bin so each row is centred on its own level. Empty bins (0) and
    # columns with no level in the window (NaN) render as the axes
    # background.
    align = result.level_step_dB / 2
    shown = np.asarray(result.pdf, dtype=float)
    shown = np.ma.masked_where(~(shown > 0), shown)
    pcm = ax.pcolormesh(result.frequencies, result.level_edges_dB[:-1] + align,
                        shown, cmap=cmap, shading="auto",
                        vmin=vmin, vmax=vmax, **mpl_kw)
    if show_colorbar:
        _axes_colorbar(fig, pcm, ax=ax,
                            label=f"Probability density (1/dB), "
                                  f"{result.level_step_dB:.1f} dB bins")
    # Thin and half-transparent: on fine bins the statistics lines run
    # over every column, and the histogram stays readable under them.
    drawn = [np.ravel(result.mean_dB)] if 'mean' in statistics else []
    if 'mean' in statistics:
        ax.plot(result.frequencies, result.mean_dB, "k-", label="Mean level",
                lw=1.0, alpha=0.7)
    if 'std' in statistics:
        ax.plot(result.frequencies, result.mean_dB + result.std_dB, "k--",
                label="Mean level ± STD", lw=0.8, alpha=0.5)
        ax.plot(result.frequencies, result.mean_dB - result.std_dB, "k--",
                lw=0.8, alpha=0.5)
        drawn += [np.ravel(result.mean_dB + result.std_dB),
                  np.ravel(result.mean_dB - result.std_dB)]
    ax.set_title(_title_or(title, default_title))
    # A banded histogram's values sit on whole bands, so the axis names
    # the ladder, as the bar plot does — the two result types answer
    # "what are these sitting on?" the same way.
    _band_type = getattr(result, "band_type", None)
    ax.set_xlabel(_band_axis_label(_band_type) if _band_type
                  else "Frequency (Hz)")
    ax.set_ylabel(y_label)
    ax.set_xscale("log")
    ax.set_xlim(_log_freq_xlim(result.frequencies))
    # The levels drawn: every row holding any density, and the statistics
    # lines.
    occupied = np.any(np.nan_to_num(np.asarray(result.pdf, dtype=float)) > 0,
                      axis=1)
    rows = (result.level_edges_dB[:-1] + align)[occupied]
    ax.set_ylim(_level_window_dB(
        np.concatenate([np.ravel(rows), *drawn]), ymin, ymax, held))
    # The level axis carries the histogram, not the density: level_edges_dB spans
    # every row the mesh draws.
    _warn_if_offscreen(ax, result.level_edges_dB, who, "ymin=/ymax")
    ax.grid(which="both", alpha=0.5)
    if statistics:
        ax.legend(loc="upper right")
    return fig, ax


@typed_plot_error
def plot_ppsd(result, ax=None, *, ymin=None, ymax=None, vmin=0, vmax=None,
              statistics=_HISTOGRAM_STATISTICS, cmap=None, title=None,
              figsize=(10, 6), show_colorbar=True,
              **mpl_kw):
    """Draw a probabilistic spectrum: the histogram of spectral levels over a log frequency axis.

    Draws a ProbabilisticSpectralEstimate (``probabilistic_welch``,
    ``probabilistic_sound_exposure``, ``probabilistic_constant_q``); the level
    axis is named from the reference it carries.

    Parameters
    ----------
    result : ProbabilisticSpectralEstimate
        A Welch, sound-exposure or constant-Q histogram.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    ymin : float, optional
        Lower level-axis limit (dB). Default is None: fitted, at least 5 dB
        under the levels, on a multiple of 10 dB.
    ymax : float, optional
        Upper level-axis limit (dB). Default is None: fitted likewise.
    vmin : float, optional
        Lower colour limit of the probability density. Default is 0.
    vmax : float, optional
        Upper colour limit. Default is None: ``1/level_step_dB``, the largest
        attainable.
    statistics : tuple of {'mean', 'std'}, optional
        Lines over the histogram, the mean and the ±1 STD pair; ``()`` for
        none. Default is ('mean', 'std').
    cmap : str, optional
        Colormap. Default is None: ``'jet'``.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a probabilistic estimate, unknown
        ``statistics``, and input or a keyword matplotlib cannot take,
        leaving no figure.

    Warns
    -----
    FallbackWarning
        Every sample outside the plotted y range.

    See Also
    --------
    uacpy.acoustic_signal.probabilistic_welch : A histogram to draw.
    uacpy.plot.plot_psd : One spectrum.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import probabilistic_welch
    >>> x = np.random.default_rng(0).normal(size=4000)
    >>> fig, ax = uacpy.plot.plot_ppsd(probabilistic_welch(x, 1000.0,
    ...                                                    segment_duration=0.5))
    >>> ax.get_xscale(), len(ax.lines)
    ('log', 3)
    >>> plt.show()
    """
    if not hasattr(result, 'frequencies') or not hasattr(result, 'level_edges_dB'):
        raise ConfigurationError(
            f"plot_ppsd: expected a probabilistic_welch() or "
            f"probabilistic_sound_exposure() result (with .frequencies and "
            f".level_edges_dB); got {type(result).__name__}.")
    # The estimator takes ``ref=`` and carries it on the result, so the axis
    # names
    # the caller's reference rather than assuming the package default; a
    # hardcoded "µPa²" would be 120 dB out for anyone working in Pa. A dB axis
    # without a reference is an incomplete unit on a published figure.
    # It also takes ``scaling=``, and the result carries which was used:
    # 'density' levels are per hertz, 'spectrum' levels are per band, so the
    # axis cannot claim /Hz over a spectrum.
    if isinstance(statistics, str) or not set(
            np.atleast_1d(np.asarray(statistics, dtype=object)).tolist()
            ) <= set(_HISTOGRAM_STATISTICS):
        raise ConfigurationError(
            f"plot_ppsd: statistics must be a tuple of "
            f"{_HISTOGRAM_STATISTICS} (() for the histogram alone); got "
            f"{statistics!r}.")
    statistics = tuple(statistics)
    ref = getattr(result, 'ref', REFERENCE_PRESSURE_WATER)
    unit = _scaling_unit("plot_ppsd", getattr(result, 'scaling', 'density'))
    # Both histogram estimators return the one type; the method names the
    # bins in the title (constant-Q's are geometric).
    title_auto = _histogram_title(result)
    if getattr(result, 'method', 'welch') == 'constant_q':
        title_auto = f"Constant-Q {title_auto}"
    return _plot_level_histogram(
        result, ax, y_label=f"Level (dB re {_level_unit(ref, unit)})",
        default_title=title_auto, who="plot_ppsd",
        ymin=ymin, ymax=ymax, vmin=vmin, vmax=vmax,
        cmap=PPSD_COLORMAP if cmap is None else cmap, title=title,
        figsize=figsize, show_colorbar=show_colorbar, statistics=statistics,
        **mpl_kw)


# ── Time-frequency (timefreq) ───────────────────────────────────────────────

#: Depth (dB) below its loudest level that a spectrogram's default colour
#: window spans: a chirp and the noise under it both stay on the scale.
SPECTROGRAM_DYNAMIC_RANGE_DB = 60.0


def _level_window(levels_dB, vmin, vmax, dynamic_range_dB):
    """``(vmin, vmax)``: ``vmax=None`` is the largest finite level,
    ``vmin=None`` is ``vmax - dynamic_range_dB`` (``None``:
    :data:`SPECTROGRAM_DYNAMIC_RANGE_DB`)."""
    if vmax is None:
        finite = np.asarray(levels_dB, dtype=float)
        finite = finite[np.isfinite(finite)]
        vmax = float(finite.max()) if finite.size else 0.0
    if vmin is None:
        vmin = vmax - float(SPECTROGRAM_DYNAMIC_RANGE_DB
                            if dynamic_range_dB is None else dynamic_range_dB)
    return vmin, vmax


@typed_plot_error
def plot_spectrogram(frequencies, times=None, Sxx=None, ax=None, *,
                     ref=REFERENCE_PRESSURE_WATER, freq_min=1, freq_max=None,
                     vmin=None, vmax=None,
                     dynamic_range_dB=None,
                     cmap=None, title=None, figsize=(10, 6),
                     show_colorbar=True, scaling=None, mode=None,
                     reference=None, **mpl_kw):
    """Image a spectrogram in dB: ``spectrogram`` output, or ``|stft|²``.

    Parameters
    ----------
    frequencies : SpectrogramResult or array_like
        The result, or its frequency axis (Hz).
    times : array_like, optional
        Frame times (s), with array input. Default is None.
    Sxx : array_like, optional
        The ``(n_frequencies, n_times)`` panel, with array input. Default is
        None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    ref : float, optional
        Reference pressure (Pa) for dB. Default is 1e-06.
    freq_min : float, optional
        Lowest frequency (Hz), None the first bin. Default is 1.
    freq_max : float, optional
        Highest frequency (Hz). Default is None: the last bin.
    vmin : float, optional
        Lower colour limit (dB). Default is None: ``vmax - dynamic_range_dB``.
    vmax : float, optional
        Upper colour limit (dB). Default is None: the peak level.
    dynamic_range_dB : float, optional
        Default window depth (dB) below ``vmax``. Default is None: 60 dB.
    cmap : str, optional
        Colormap. Default is None: ``'viridis'``.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    scaling : {'density', 'spectrum'}, optional
        Pa²/Hz or Pa². Default is None: the result's, else ``'density'``.
    mode : str, optional
        Spectrogram mode. Default is None: the result's, else ``'psd'``.
    reference : {'peak', None}, optional
        Decibels re the panel's peak (``'peak'``) or re ``ref`` (None). Default
        is None.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, a phase
        ``mode``, an unknown ``scaling``, ``ref`` with ``reference='peak'``,
        and input or a keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    FallbackWarning
        Samples outside the plotted y range or colour window.

    See Also
    --------
    uacpy.acoustic_signal.spectrogram : The panel.
    uacpy.plot.plot_constant_q_spectrogram : Geometric bins.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> from uacpy.acoustic_signal import lfm_chirp, spectrogram
    >>> chirp = lfm_chirp(50.0, 400.0, 1.0, sample_rate=1000.0)
    >>> fig, ax = uacpy.plot.plot_spectrogram(spectrogram(chirp, 1000.0, nperseg=128))
    >>> ax.get_ylabel()
    'Frequency (Hz)'
    >>> plt.show()
    """
    # One SpectrogramResult in place of the arrays — the same call
    # ``SpectrogramResult.plot()`` makes, so the two spellings agree.
    # Recognised only when the other positional arguments are
    # None, so an explicit array call is never reinterpreted.
    if scaling is None:
        scaling = getattr(frequencies, 'scaling', 'density')
    if mode is None:
        mode = getattr(frequencies, 'mode', 'psd')
    stft = 'STFTResult' in {k.__name__ for k in type(frequencies).__mro__}
    _unpacked = _carrier_or_arrays(
        frequencies, (times, Sxx,), count=3, who="plot_spectrogram",
        carrier=((('STFTResult',), ('frequencies', 'times', 'coefficients'))
                 if stft else
                 (('SpectrogramResult',), ('frequencies', 'times', 'power'))),
        fields=('frequencies', 'times', 'Sxx'))
    if _unpacked is not None:
        frequencies, times, Sxx = _unpacked
    if times is None or Sxx is None:
        raise ConfigurationError(
            "plot_spectrogram: pass every array, or one SpectrogramResult.")
    if mode in ('angle', 'phase'):
        raise ConfigurationError(
            f"plot_spectrogram: a mode={mode!r} panel holds a phase in "
            f"radians, not a level to draw in dB.",
            remediation="Draw the phase of an stft result as a Field, "
                        "on the cyclic phase map: uacpy.Field(data="
                        "r.coefficients, coords={'frequency': r.frequencies, "
                        "'time': r.times}).plot(value='phase').")
    if scaling not in ('density', 'spectrum'):
        raise ConfigurationError(
            f"plot_spectrogram: scaling must be 'density' or 'spectrum'; "
            f"got {scaling!r}.")
    _panel_reference("plot_spectrogram", reference, ref)
    power = np.asarray(Sxx)
    unit = "Pa²/Hz" if scaling == 'density' else "Pa²"
    if mode in ('magnitude', 'complex'):
        # scipy doubles the one-sided bins in mode='psd' only, so |STFT|² is
        # the two-sided value at each non-negative frequency.
        power = np.abs(power) ** 2
        unit = f"{unit}, two-sided"
    Sxx_dB = _require_image_grid(power_to_dB(power, ref),
                                 len(frequencies), len(times),
                                 'plot_spectrogram', 'frequencies', 'times')
    if reference == 'peak':
        Sxx_dB = _re_peak(Sxx_dB)
    vmin, vmax = _level_window(Sxx_dB, vmin, vmax, dynamic_range_dB)
    fig, ax = fig_ax(ax, figsize)
    if _is_uniform_axis(times) and _is_uniform_axis(frequencies):
        # Thousands of frequency rows share each screen pixel. Drawn as a
        # mesh, a row thinner than a pixel is kept or lost by where the pixel
        # grid falls (a tonal 43 dB above the noise is lost at 72-150 dpi);
        # matplotlib's antialiased image rendering filters every row into
        # the pixels it covers, blended in colour (the 'rgba' stage).
        t_edges, f_edges = _cell_edges(times, 0.5), _cell_edges(frequencies, 0.5)
        mpl_kw.setdefault('interpolation', 'antialiased')
        mpl_kw.setdefault('interpolation_stage', 'rgba')
        pcm = ax.imshow(_silent_on_floor(Sxx_dB, vmin), origin='lower',
                        aspect='auto',
                        extent=(t_edges[0], t_edges[-1],
                                f_edges[0], f_edges[-1]),
                        cmap=LEVEL_IMAGE_COLORMAP if cmap is None else cmap,
                        vmin=vmin, vmax=vmax, **mpl_kw)
    else:
        # imshow spaces rows evenly (``_is_uniform_axis``); a mesh puts each
        # cell on its own sample.
        pcm = ax.pcolormesh(times, frequencies, _silent_on_floor(Sxx_dB, vmin),
                            cmap=LEVEL_IMAGE_COLORMAP if cmap is None else cmap,
                            shading="auto", vmin=vmin, vmax=vmax, **mpl_kw)
    if show_colorbar:
        _axes_colorbar(fig, pcm, ax=ax, label=(
                   f"Level (dB re {_level_unit(ref, unit)})" if reference is None
                   else "Level (dB re peak)"))
    ax.set_title(_title_or(title, "Spectrogram"))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    hi = float(frequencies[-1] if freq_max is None else freq_max)
    ax.set_ylim((float(frequencies[0]), hi) if freq_min is None
                else _clamped_freq_limits(frequencies, freq_min, hi))
    _warn_if_offscreen(ax, frequencies, "plot_spectrogram", "freq_min/freq_max")
    _warn_if_colour_saturated(Sxx_dB, vmin, vmax, "plot_spectrogram", "vmin/vmax")
    ax.grid(which="both", alpha=0.25, color="black")
    return fig, ax


# ── Constant-Q (Brown 1991) ─────────────────────────────────────────────────

@typed_plot_error
def plot_constant_q_transform(frequencies, coefficients=None, ax=None, *,
                              label=None, title=None, figsize=(10, 6),
                              **mpl_kw):
    """Plot one constant-Q frame's magnitude against log frequency; the output of ``constant_q_transform``.

    Linear amplitude, the analytic band amplitude ``A/2``: levels are read
    from :func:`~uacpy.plot.plot_psd` of a ``constant_q`` estimate.

    Parameters
    ----------
    frequencies : CQTResult or array_like
        The result, or its bin centres (Hz).
    coefficients : array_like, optional
        One complex coefficient per bin, with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    label : str, optional
        Legend label, adding a legend. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    **mpl_kw
        Matplotlib keywords for the line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, not one
        coefficient per bin, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.plot.plot_constant_q_spectrogram : Every frame.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> from uacpy.acoustic_signal import constant_q_transform, lfm_chirp
    >>> chirp = lfm_chirp(50.0, 400.0, 1.0, sample_rate=1000.0)
    >>> fig, ax = uacpy.plot.plot_constant_q_transform(
    ...     constant_q_transform(chirp, 1000.0, freq_min=50.0))
    >>> ax.get_xscale(), len(ax.lines)
    ('log', 1)
    >>> plt.show()
    """
    # One CQTResult in place of the arrays — the same call
    # ``CQTResult.plot()`` makes, so the two spellings agree.
    _unpacked = _carrier_or_arrays(
        frequencies, (coefficients,), count=2, who="plot_constant_q_transform",
        carrier=(('CQTResult',), ('frequencies', 'coefficients')),
        fields=('frequencies', 'coefficients'))
    if _unpacked is not None:
        frequencies, coefficients = _unpacked
    if coefficients is None:
        raise ConfigurationError(
            "plot_constant_q_transform: pass every array, or one CQTResult.")
    magnitude = np.abs(np.asarray(coefficients))
    if magnitude.ndim != 1 or magnitude.size != len(frequencies):
        raise ConfigurationError(
            f"plot_constant_q_transform: coefficients has shape "
            f"{magnitude.shape}; expected one value per frequency "
            f"(len(frequencies)={len(frequencies)}) — pass "
            f"constant_q_transform()'s own output.")
    fig, ax = fig_ax(ax, figsize)
    ax.semilogx(frequencies, magnitude, label=label, **mpl_kw)
    ax.set_title(_title_or(title, "Constant-Q transform"))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|X_cq| (Pa)")
    ax.set_xlim(_log_freq_xlim(frequencies))
    ax.grid(which="both", alpha=0.75)
    if label:
        ax.legend()
    return fig, ax


@typed_plot_error
def plot_constant_q_spectrogram(frequencies, times=None, power=None,
                                ax=None, *,
                                ref=REFERENCE_PRESSURE_WATER, scaling=None,
                                reference=None, vmin=None, vmax=None,
                                dynamic_range_dB=None,
                                cmap=None, title=None,
                                figsize=(10, 6), show_colorbar=True, **mpl_kw):
    """Image a constant-Q spectrogram in dB on a log frequency axis; the output of ``constant_q_spectrogram``.

    Parameters
    ----------
    frequencies : CQSpectrogramResult or array_like
        The result, or its bin centres (Hz).
    times : array_like, optional
        Frame times (s), with array input. Default is None.
    power : array_like, optional
        The ``(n_frequencies, n_times)`` power, with array input. Default is
        None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    ref : float, optional
        Reference pressure (Pa) for dB. Default is 1e-06.
    scaling : {'density', 'spectrum'}, optional
        The unit, Pa²/Hz or Pa²; pass the estimator's with arrays. Default is
        None: the result's, else ``'density'``.
    reference : {'peak', None}, optional
        Decibels re the panel's peak (``'peak'``) or re ``ref`` (None). Default
        is None.
    vmin : float, optional
        Lower colour limit (dB). Default is None: ``vmax - dynamic_range_dB``.
    vmax : float, optional
        Upper colour limit (dB). Default is None: the peak level.
    dynamic_range_dB : float, optional
        Default window depth (dB) below ``vmax``. Default is None: 60 dB.
    cmap : str, optional
        Colormap. Default is None: ``'viridis'``.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, an unknown
        ``scaling``, ``ref`` with ``reference='peak'``, and input or a
        keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    FallbackWarning
        Every level outside the colour window.

    See Also
    --------
    uacpy.plot.plot_spectrogram : Linear frequency bins.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> from uacpy.acoustic_signal import constant_q_spectrogram, lfm_chirp
    >>> chirp = lfm_chirp(50.0, 400.0, 1.0, sample_rate=1000.0)
    >>> fig, ax = uacpy.plot.plot_constant_q_spectrogram(
    ...     constant_q_spectrogram(chirp, 1000.0, freq_min=50.0))
    >>> ax.get_yscale()
    'log'
    >>> plt.show()
    """
    _panel_reference("plot_constant_q_spectrogram", reference, ref)
    # One CQSpectrogramResult in place of the arrays — the same call
    # ``CQSpectrogramResult.plot()`` makes, so the two spellings agree.
    given = frequencies
    _unpacked = _carrier_or_arrays(
        frequencies, (times, power,), count=3, who="plot_constant_q_spectrogram",
        carrier=(('CQSpectrogramResult',), ('frequencies', 'times', 'power')),
        fields=('frequencies', 'times', 'power'))
    if _unpacked is not None:
        frequencies, times, power = _unpacked
    if scaling is None:
        # Read off the result when one was passed whole (the carrier guard
        # above has already refused anything else); bare arrays take the
        # estimator's own default.
        scaling = (getattr(given, 'scaling', 'density')
                   if _unpacked is not None else 'density')
    unit = _level_unit(ref, _scaling_unit('plot_constant_q_spectrogram',
                                          scaling))
    if times is None or power is None:
        raise ConfigurationError(
            "plot_constant_q_spectrogram: pass every array, or one CQSpectrogramResult.")
    power_dB = _require_image_grid(power_to_dB(np.asarray(power), ref),
                                   len(frequencies), len(times),
                                   'plot_constant_q_spectrogram',
                                   'frequencies', 'times')
    if reference == 'peak':
        power_dB = _re_peak(power_dB)
    vmin, vmax = _level_window(power_dB, vmin, vmax, dynamic_range_dB)
    fig, ax = fig_ax(ax, figsize)
    x, y, shading = _log_axis_mesh(times, frequencies)
    pcm = ax.pcolormesh(x, y, _silent_on_floor(power_dB, vmin),
                        cmap=LEVEL_IMAGE_COLORMAP if cmap is None else cmap,
                        shading=shading, vmin=vmin, vmax=vmax, **mpl_kw)
    if show_colorbar:
        _axes_colorbar(fig, pcm, ax=ax, label=(f"Level (dB re {unit})"
                                               if reference is None
                                               else "Level (dB re peak)"))
    ax.set_title(_title_or(title, "Constant-Q spectrogram"))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_yscale("log")
    ax.set_ylim((frequencies[0], frequencies[-1]))
    _warn_if_colour_saturated(power_dB, vmin, vmax,
                              "plot_constant_q_spectrogram", "vmin/vmax")
    ax.grid(which="both", alpha=0.25, color="black")
    return fig, ax


@typed_plot_error
def plot_cwt(frequencies, W=None, sample_rate=None, ax=None, *,
             reference=None, dynamic_range_dB=None, cmap=None,
             title=None, figsize=(10, 6), show_colorbar=True, **mpl_kw):
    """Image a scalogram ``|W|``, time against log frequency; the output of :func:`uacpy.acoustic_signal.cwt`.

    A CWTResult is drawn on its own time axis (``CWTResult.plot()``); arrays
    with a rate on ``arange(n) / fs``.

    Parameters
    ----------
    frequencies : CWTResult or array_like
        The result, or its analysis frequencies (Hz).
    W : array_like, optional
        The ``(n_frequencies, n_samples)`` coefficients, with array input.
        Default is None.
    sample_rate : float, optional
        Sample rate (Hz) of the time axis, with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    reference : {'peak', None}, optional
        ``'peak'`` draws ``20·log10(|W| / max|W|)``, floored; None the linear
        ``|W|``. Default is None.
    dynamic_range_dB : float, optional
        ``reference='peak'`` only: depth (dB) of the window. Default is None:
        60 dB.
    cmap : str, optional
        Colormap. Default is None: ``'viridis'``.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, ``W`` of
        another shape, ``sample_rate`` with a result, ``dynamic_range_dB``
        on the linear view, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.cwt : The scalogram drawn.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> from uacpy.acoustic_signal import cwt, lfm_chirp
    >>> chirp = lfm_chirp(50.0, 400.0, 1.0, sample_rate=1000.0)
    >>> fig, ax = uacpy.plot.plot_cwt(cwt(chirp, 1000.0))
    >>> ax.get_yscale(), ax.get_xlabel()
    ('log', 'Time (s)')
    >>> plt.show()
    """
    _panel_reference('plot_cwt', reference)
    if dynamic_range_dB is not None and reference != 'peak':
        raise ConfigurationError(
            "plot_cwt: dynamic_range_dB= floors the dB view of "
            "reference='peak'; the default view is the linear |W|, with "
            "nothing to floor.")
    _unpacked = _carrier_or_arrays(
        frequencies, (W,), count=3, who='plot_cwt',
        carrier=(('CWTResult',), ('frequencies', 'times', 'coefficients')),
        fields=('frequencies', 'times', 'coefficients'))
    if _unpacked is not None:
        if sample_rate is not None:
            raise ConfigurationError(
                "plot_cwt: a CWTResult carries its own time axis (.times); "
                "sample_rate= belongs to the arrays form plot_cwt(f, W, fs).")
        frequencies, t, W = _unpacked
    else:
        if W is None or sample_rate is None:
            raise ConfigurationError(
                "plot_cwt: pass one CWTResult, or (frequencies, W, "
                "sample_rate).")
        t = None
    amp = np.abs(np.asarray(W))
    if amp.ndim != 2 or amp.shape[0] != len(frequencies):
        raise ConfigurationError(
            f"plot_cwt: W has shape {amp.shape}; expected (len(frequencies)="
            f"{len(frequencies)}, n_samples) — pass cwt()'s own output.")
    if t is None:
        t = np.arange(amp.shape[1]) / float(sample_rate)
    label = "|W|"
    if reference == 'peak':
        span = (SPECTROGRAM_DYNAMIC_RANGE_DB if dynamic_range_dB is None
                else _checked_dynamic_range_dB('plot_cwt', dynamic_range_dB))
        amp = _re_peak(_floored_dB(amp, dynamic_range_dB=span, who='plot_cwt'))
        mpl_kw.setdefault('vmin', -span)
        mpl_kw.setdefault('vmax', 0.0)
        label = "|W| (dB re peak)"
    fig, ax = fig_ax(ax, figsize)
    x, y, shading = _log_axis_mesh(t, frequencies)
    pcm = ax.pcolormesh(x, y, amp,
                        cmap=LEVEL_IMAGE_COLORMAP if cmap is None else cmap,
                        shading=shading, **mpl_kw)
    if show_colorbar:
        _axes_colorbar(fig, pcm, ax=ax, label=label)
    ax.set_title(_title_or(title, "CWT scalogram"))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_yscale("log")
    return fig, ax


def _log_axis_mesh(times, frequencies):
    """``pcolormesh``'s ``X``, ``Y`` and ``shading`` for a heatmap of
    ``times`` (s) by a frequency ladder (Hz) drawn on a log axis: cell edges
    with each cell centred on its frequency on that axis
    (:func:`_log_cell_edges`, as :func:`plot_absorption` draws its rows);
    a ladder holding a frequency at or below zero, which a log axis cannot
    place, keeps matplotlib's own cells."""
    f = np.asarray(frequencies, dtype=float)
    if np.all(f > 0.0):
        return _cell_edges(times, 0.5), _log_cell_edges(f), 'flat'
    return times, f, 'auto'


@typed_plot_error
def plot_wigner_ville(frequencies, times=None, W=None, ax=None, *,
                      cmap=None, title=None,
                      figsize=(10, 6), show_colorbar=True, **mpl_kw):
    """Image a Wigner-Ville distribution; the output of :func:`uacpy.acoustic_signal.wigner_ville`.

    The distribution is signed, so it is drawn on a diverging map within
    ``±max|W|`` unless ``vmin``, ``vmax`` or ``norm`` are passed.

    Parameters
    ----------
    frequencies : WignerVilleResult or array_like
        The result, or its frequency axis (Hz).
    times : array_like, optional
        Times (s), with array input. Default is None.
    W : array_like, optional
        The ``(n_frequencies, n_times)`` distribution, with array input.
        Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    cmap : str, optional
        Colormap. Default is None: ``'seismic'``.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete, and input
        or a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.wigner_ville : The distribution drawn.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> from uacpy.acoustic_signal import lfm_chirp, wigner_ville
    >>> chirp = lfm_chirp(50.0, 400.0, 0.25, sample_rate=1000.0)
    >>> fig, ax = uacpy.plot.plot_wigner_ville(wigner_ville(chirp, 1000.0))
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Time (s)', 'Frequency (Hz)')
    >>> plt.show()
    """
    # One WignerVilleResult in place of the arrays — the same call
    # ``WignerVilleResult.plot()`` makes, so the two spellings agree.
    # Recognised only when the other positional arguments are
    # None, so an explicit array call is never reinterpreted.
    _unpacked = _carrier_or_arrays(
        frequencies, (times, W,), count=3, who="plot_wigner_ville",
        carrier=(('WignerVilleResult',), ('frequencies', 'times', 'distribution')),
        fields=('frequencies', 'times', 'W'))
    if _unpacked is not None:
        frequencies, times, W = _unpacked
    if times is None or W is None:
        raise ConfigurationError(
            "plot_wigner_ville: pass every array, or one WignerVilleResult.")
    W_real = _require_image_grid(np.real(np.asarray(W)), len(frequencies),
                                 len(times), 'plot_wigner_ville',
                                 'frequencies', 'times')
    # Limits symmetric about zero, so zero takes the map's centre colour and
    # a cross-term's negative lobe reads as negative; a user's limits or norm
    # are passed through as given.
    limits = {}
    if 'norm' not in mpl_kw:
        finite = np.abs(W_real[np.isfinite(W_real)])
        vabs = float(finite.max()) if finite.size else 1.0
        limits = {'vmin': -vabs, 'vmax': vabs}
    fig, ax = fig_ax(ax, figsize)
    pcm = ax.pcolormesh(times, frequencies, W_real,
                        **{'cmap': (LINEAR_VIEW_COLORMAP if cmap is None
                                    else cmap),
                           'shading': "auto", **limits, **mpl_kw})
    if show_colorbar:
        _axes_colorbar(fig, pcm, ax=ax, label="WVD")
    ax.set_title(_title_or(title, "Wigner-Ville"))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    return fig, ax


@typed_plot_error
def plot_cepstrum(cepstrum, ax=None, *, sample_rate=None, title=None,
                  figsize=(9, 4), **mpl_kw):
    """Plot a cepstrum against quefrency.

    A Cepstrum or ComplexCepstrum is drawn on its own quefrency axis
    (``.plot()``); a bare array in seconds with ``sample_rate``, else in
    samples. ``plot_cepstrum(*result)`` is refused by name.

    Parameters
    ----------
    cepstrum : Cepstrum, ComplexCepstrum or array_like
        The cepstrum.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    sample_rate : float, optional
        Sample rate (Hz) of a bare array's quefrency axis. Default is None:
        samples.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (9, 4).
    **mpl_kw
        Matplotlib keywords for the line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: ``sample_rate`` with a carrier, a carrier spread
        into ``ax``, and input or a keyword matplotlib cannot take, leaving
        no figure.

    See Also
    --------
    uacpy.acoustic_signal.cepstrum : The cepstrum drawn.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> noise = np.random.default_rng(0).normal(size=1000)
    >>> echo = noise + 0.8 * np.roll(noise, 20)
    >>> fig, ax = uacpy.plot.plot_cepstrum(
    ...     uacpy.acoustic_signal.cepstrum(echo, 1000.0))
    >>> ax.get_xlabel()
    'Quefrency (s)'
    >>> plt.show()
    """
    _refuse_spread_carrier(
        ax, 'plot_cepstrum', 'second field',
        also=('sample_rate=, which is keyword-only: '
              'plot_cepstrum(cepstrum, sample_rate=...)'))
    quefrencies = None
    if (isinstance(cepstrum, tuple) and hasattr(cepstrum, '_fields')
            and 'Cepstrum' in {k.__name__ for k in type(cepstrum).__mro__}):
        if sample_rate is not None:
            raise ConfigurationError(
                "plot_cepstrum: a Cepstrum carries its own quefrency axis "
                "(.quefrencies); sample_rate= belongs to a bare cepstrum "
                "array.")
        seconds = cepstrum.sample_rate is not None
        quefrencies, cepstrum = cepstrum.quefrencies, cepstrum.cepstrum
    else:
        _unpacked = _carrier_or_arrays(
            cepstrum, (), count=1, who='plot_cepstrum',
            carrier=(('ComplexCepstrum',), ('cepstrum',)),
            fields=('cepstrum',))
        if _unpacked is not None:
            (cepstrum,) = _unpacked
    _require_nonempty('plot_cepstrum', cepstrum=cepstrum)
    cepstrum = np.real(np.asarray(cepstrum))
    fig, ax = fig_ax(ax, figsize)
    if quefrencies is not None:
        ax.plot(quefrencies, cepstrum, **mpl_kw)
        ax.set_xlabel("Quefrency (s)" if seconds
                      else "Quefrency (samples)")
    elif sample_rate is not None:
        q = np.arange(cepstrum.size) / float(sample_rate)
        ax.plot(q, cepstrum, **mpl_kw)
        ax.set_xlabel("Quefrency (s)")
    else:
        ax.plot(cepstrum, **mpl_kw)
        ax.set_xlabel("Quefrency (samples)")
    ax.set_ylabel("Amplitude")
    ax.set_title(_title_or(title, "Cepstrum"))
    ax.grid(alpha=0.3)
    return fig, ax


# ── Decidecade bands / array spectra / ambiguity ────────────────────────────

@typed_plot_error
def plot_band_levels(centers, levels_dB=None, ax=None, *, lower=None,
                     upper=None, ref=None, band_type=None, duration=None,
                     ymin=None, ymax=None, title=None, figsize=(10, 5),
                     **mpl_kw):
    """Draw band levels in dB as bars, each spanning its band's edges on a log frequency axis.

    Parameters
    ----------
    centers : BandLevels, SpectralEstimate or array_like
        A band record, or the band centres (Hz).
    levels_dB : array_like, optional
        Band levels (dB re ``ref²``), with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    lower : array_like, optional
        Lower band edges (Hz), with array input. Default is None.
    upper : array_like, optional
        Upper band edges (Hz), with array input. Default is None.
    ref : float, optional
        Reference pressure (Pa); must agree with a record. Default is None:
        the record's, else 1 µPa.
    band_type : str, optional
        The band ladder; must agree with a record. Default is None: the
        record's, else ``'decidecade'``.
    duration : float, optional
        Record duration (s), named in the default title. Default is None.
    ymin : float, optional
        Lower level-axis limit (dB). Default is None: fitted, at least 5 dB
        under the levels, on a multiple of 10 dB.
    ymax : float, optional
        Upper level-axis limit (dB). Default is None: fitted likewise.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 5).
    **mpl_kw
        Matplotlib keywords for the bars.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays not one value per band, no band edges with
        arrays, an estimate with no ``band_type``, ``ref`` or ``band_type``
        contradicting the record, neither a record nor arrays, and input or
        a keyword matplotlib cannot take, leaving no figure.

    Warns
    -----
    FallbackWarning
        Every sample outside the plotted y range.

    See Also
    --------
    uacpy.acoustic_signal.band_levels : A record to draw.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> from uacpy.acoustic_signal import band_levels, make_bandlimited_noise, welch
    >>> noise = make_bandlimited_noise(200.0, 300.0, 10.0, sample_rate=1000.0,
    ...                                psd_level_dB=90.0, rng=np.random.default_rng(0))
    >>> psd = welch(noise, 1000.0, nperseg=1024)
    >>> fig, ax = uacpy.plot.plot_band_levels(band_levels(psd.power, psd.frequencies,
    ...                                                   freq_min=10.0))
    >>> ax.get_xscale(), len(ax.patches)
    ('log', 17)
    >>> plt.show()
    """
    who = 'plot_band_levels'
    given = centers
    scaling = None
    if hasattr(given, 'power') and hasattr(given, 'bands'):
        _refuse_axes_after_carrier(who, given, [('levels_dB', levels_dB)])
    if (levels_dB is None and hasattr(given, 'power')
            and hasattr(given, 'bands')):
        if given.bands is None:
            raise ConfigurationError(
                f"{who}: this estimate was asked for no band_type, so its "
                f"values sit on {given.method!r} bins and there are no "
                f"band edges to draw bars between.",
                remediation="Use plot_psd(result), or result.plot(), which "
                            "picks the plotter from the estimate itself; or "
                            "compute it with sound_exposure(), whose values "
                            "sit on bands.")
        if band_type is not None and given.band_type is not None \
                and band_type != given.band_type:
            raise ConfigurationError(
                f"{who}: band_type={band_type!r} contradicts the estimate, "
                f"whose values sit on {given.band_type!r} bands.")
        scaling = given.scaling
        unit = _scaling_unit(who, scaling)
        band_type = given.band_type or band_type
        bands = np.asarray(given.bands, dtype=float)
        lower, centers, upper = bands[:, 0], bands[:, 1], bands[:, 2]
        ref = REFERENCE_PRESSURE_WATER if ref is None else ref
        levels_dB = power_to_dB(np.asarray(given.power), ref)
    else:
        _unpacked = _carrier_or_arrays(
            centers, (levels_dB,), count=2, who=who,
            carrier=(('BandLevels',), ('centers', 'levels_dB')),
            fields=('centers', 'levels_dB'))
        if _unpacked is not None:
            for name, value in (('ref', ref), ('band_type', band_type)):
                carried = getattr(given, name, None)
                if (value is not None and carried is not None
                        and value != carried):
                    raise ConfigurationError(
                        f"{who}: {name}={value!r} contradicts the "
                        f"BandLevels, whose levels were computed with "
                        f"{name}={carried!r}. Drop {name}= to use the "
                        f"result's own, or recompute the levels with "
                        f"{name}={value!r}.")
            ref = getattr(given, 'ref', None) if ref is None else ref
            band_type = (getattr(given, 'band_type', None)
                         if band_type is None else band_type)
            lower = getattr(given, 'lower', None) if lower is None else lower
            upper = getattr(given, 'upper', None) if upper is None else upper
            centers, levels_dB = _unpacked
        elif levels_dB is None:
            raise ConfigurationError(
                f"{who}: pass a band record, plot_band_levels(band_levels(...))"
                f" or plot_band_levels(sound_exposure(...)), or the arrays, "
                f"plot_band_levels(centers, levels_dB, lower=..., upper=...).")
        if lower is None or upper is None:
            raise ConfigurationError(
                f"{who}: each bar spans its band, so the band edges are "
                f"needed: pass lower= and upper= (Hz) with the arrays.",
                remediation="Pass the BandLevels itself (it carries them), "
                            "or the edges of uacpy.acoustic_signal."
                            "decidecade_bands / octave_bands.")
        ref = REFERENCE_PRESSURE_WATER if ref is None else ref
        unit = '²'
    band_type = "decidecade" if band_type is None else band_type
    _require_nonempty(who, centers=centers, levels_dB=levels_dB)
    c = np.asarray(centers, dtype=float)
    lv = _no_energy_as_gap(levels_dB)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (lo.shape == hi.shape == c.shape == lv.shape):
        raise ConfigurationError(
            f"{who}: centers, levels_dB and the band edges need one value per "
            f"band; got shapes {c.shape}, {lv.shape}, {lo.shape} and "
            f"{hi.shape}.")
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    held = _held_window(ax)
    mpl_kw.setdefault('edgecolor', 'black')
    # Each bar spans its own band, so a list with gaps (every other band,
    # dropped bands) keeps them.
    ax.bar(lo, lv, width=hi - lo, align='edge', **mpl_kw)
    ladder = _BAND_NAMES.get(band_type, band_type)
    if band_type != 'linear':
        ax.set_xscale('log')
        ticks = c[:: max(1, c.size // 12)]      # ~12 labelled bands
        ax.set_xticks(ticks, [_band_centre_label(v) for v in ticks],
                      rotation=45)
        ax.set_xticks([], minor=True)
    ax.set_xlabel(_band_axis_label(band_type))
    if scaling is None:
        ax.set_ylabel(f"Band level (dB re {_level_unit(ref, 'Pa' + unit)})")
        default = f"{ladder.capitalize()} band levels"
    else:
        ax.set_ylabel(f"Level (dB re {_level_unit(ref, unit)})")
        default = {"exposure": "SEL", "spectrum": "Band power",
                   "density": "Band density"}[scaling]
    # ``duration`` is the caller's own note about the record; without it the
    # title states the quantity alone rather than "(Nones)".
    ax.set_title(_title_or(title, f"{default} ({float(duration):g} s)"
                           if duration is not None else default))
    ax.set_ylim(_level_window_dB(lv, ymin, ymax, held))
    _warn_if_offscreen(ax, lv, who, "ymin=/ymax")
    ax.grid(which="both", alpha=0.3, axis="y")
    ax.set_axisbelow(True)
    if own_fig:
        # Lay the plotter's own figure out around its labels, as
        # plot_constellation does: on the default figsize the x label
        # otherwise ends below the canvas.
        fig.tight_layout()
    return fig, ax


#: Depth (dB) under the peak the matched-field surface spans when
#: ``dynamic_range_dB`` is unset (uacpy guidance).
_MATCHED_FIELD_DYNAMIC_RANGE_DB = 20.0


@typed_plot_error
def plot_matched_field(field, ax=None, *, dynamic_range_dB=None,
                       cmap=None, true_position=None, mark_peak=True,
                       title=None, figsize=(8, 5), show_colorbar=True,
                       show_legend=True, env=None, **mpl_kw):
    """Draw a matched-field ambiguity surface over its candidate grid, in dB re its peak.

    The Field of :func:`uacpy.sonar.mfp_bartlett`, :func:`uacpy.sonar.mfp_mvdr`,
    ``Covariance.bartlett`` or :func:`~uacpy.core.results.ambiguity_field`: depth
    against its horizontal axis (``'range'`` or OASN's ``'x'``); any other axis
    holds one value. A NaN candidate is the bad colour, ``-inf`` the floor.

    Parameters
    ----------
    field : Field
        An ambiguity Field on one ``(depth, range)`` or ``(depth, x)`` plane.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    dynamic_range_dB : float, optional
        Span (dB) of the colour scale below the peak. Default is None: 20 dB.
    cmap : str, optional
        Colormap. Default is None: the registered ambiguity map.
    true_position : (float, float), optional
        ``(horizontal, depth)`` (m) marked with the source star. Default is
        None.
    mark_peak : bool, optional
        Mark the surface's peak. Default is True.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 5).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    show_legend : bool, optional
        Draw the marker key. Default is True.
    env : Environment, optional
        Draws the seabed over the surface. Default is None.
    **mpl_kw
        Matplotlib keywords for ``pcolormesh``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not an ambiguity Field, a surface off one candidate
        plane, ``vmin`` or ``vmax`` (use ``dynamic_range_dB``), and input or
        a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.sonar.mfp_bartlett : A surface to draw.
    uacpy.plot.plot_replicas : The replicas behind it, on the same axes.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> source = uacpy.Source(depths=np.linspace(5.0, 195.0, 39), frequencies=250.0)
    >>> receiver = uacpy.Receiver(depths=np.linspace(20.0, 180.0, 9),
    ...                           ranges=np.linspace(20.0, 2000.0, 100))
    >>> replicas = uacpy.sonar.replica_bank_from_field(
    ...     uacpy.analytic.lloyd_mirror(source, receiver))
    >>> data = replicas.replicas[0, 10, 50]
    >>> surface = uacpy.sonar.mfp_bartlett(uacpy.sonar.csdm(data[:, None]), replicas)
    >>> fig, ax = uacpy.plot.plot_matched_field(surface)
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Candidate range (km)', 'Candidate depth (m)')
    >>> plt.show()
    """
    span_dB = _checked_dynamic_range_dB(
        'plot_matched_field',
        _MATCHED_FIELD_DYNAMIC_RANGE_DB if dynamic_range_dB is None
        else dynamic_range_dB)
    if {'vmin', 'vmax'} & set(mpl_kw):
        raise ConfigurationError(
            "plot_matched_field: the colour window runs from 0 dB at the peak "
            "down to -dynamic_range_dB; pass dynamic_range_dB= instead of "
            "vmin=/vmax=, or draw with plot_field for a free window.")
    if getattr(field, 'kind', None) != 'ambiguity':
        raise ConfigurationError(
            f"plot_matched_field: expected an ambiguity Field "
            f"(sonar.mfp_bartlett / sonar.mfp_mvdr, Covariance.bartlett / "
            f".mvdr, or ambiguity_field); got {type(field).__name__} of kind "
            f"{getattr(field, 'kind', None)!r}.")
    axes = [name for name in field.coords if field.coords[name].size > 1]
    horizontal = [name for name in axes if name in ('range', 'x')]
    if (sorted(axes) != sorted(['depth'] + horizontal)
            or len(horizontal) != 1):
        raise ConfigurationError(
            f"plot_matched_field: the surface spans {axes}, which is not one "
            f"(depth, range) or (depth, x) plane. Select the other axes first "
            f"-- e.g. field.at(frequency=..., y=...) -- before plotting.")
    x = np.asarray(field.coords[horizontal[0]], dtype=float)
    z = np.asarray(field.coords['depth'], dtype=float)
    # The dB values on (depth, horizontal), whatever order the Field holds
    # them in; the length-1 axes drop.
    order = [list(field.coords).index('depth'),
             list(field.coords).index(horizontal[0])]
    rest = [i for i in range(field.data.ndim) if i not in order]
    SdB = np.transpose(np.asarray(field.data, dtype=float),
                       order + rest).reshape(z.size, x.size)
    # A matched-field processor carries no absolute reference -- MVDR's
    # pseudo-power least of all -- so 0 dB is the best-matching candidate
    # position, not a level. Clipped to the floor so bartlett's -inf (a
    # candidate with zero power) draws on it.
    SdB = np.clip(SdB, -span_dB, None)
    # One colormap for one quantity: both ambiguity surfaces ask the
    # style registry rather than naming a literal, so they cannot drift
    # apart from each other or from ``plot_field(kind='ambiguity')``.
    if cmap is None:
        cmap = cmap_for_field('ambiguity', dB=True)
    fig, ax = fig_ax(ax, figsize)
    im = ax.pcolormesh(m_to_km(x), z, SdB, cmap=cmap, vmin=-span_dB,
                       vmax=0.0, shading='auto', **mpl_kw)
    if true_position is not None:
        # A known source position is a source: same red star every other uacpy
        # plot marks one with, so it reads the same across the package.
        tx, tz = true_position
        ax.plot(m_to_km(float(tx)), float(tz), zorder=ZORDER_SOURCE,
                label='true position', **SOURCE_MARKER_STYLE)
    if mark_peak:
        # The estimate, kept visually distinct from the truth marker: black
        # reads on the bright cell a peak sits in, on any of the sequential
        # colormaps this plot is used with. Drawn ABOVE the star and after it,
        # because the case worth reading is the one where they coincide: a
        # star drawn over the cross would hide the estimate exactly when it
        # has landed on the truth.
        iz, ix = np.unravel_index(int(np.nanargmax(SdB)), SdB.shape)
        ax.plot(m_to_km(x[ix]), z[iz], '+', color='black', ms=13, mew=2.2,
                zorder=ZORDER_SOURCE + 1, label='peak')
    if show_colorbar:
        # The registry's label, the one plot_field gives the same quantity.
        _axes_colorbar(fig, im, ax=ax, label=quantity_label('ambiguity', 'dB'))
    ax.set_xlabel(f'Candidate {horizontal[0]} (km)')
    ax.set_ylabel('Candidate depth (m)')
    ax.set_title(_title_or(title, 'Matched-field ambiguity surface'))
    # Depth downward, idempotently: a shared-y pair calls this once per
    # axis, and the edge cells keep their whole height.
    invert_yaxis_once(ax)
    if env is not None:
        _overlay_seafloor(ax, env, x, painted=im)
    if show_legend and (mark_peak or true_position is not None):
        # One row, not a block: a heatmap fills its axes, so 'best' has no
        # empty corner to find and any multi-row box lands on the surface,
        # on a deck-sized panel over a third of it, over the peak.
        ax.legend(loc='upper center', ncol=2, fontsize='small',
                  framealpha=0.85).set_zorder(ZORDER_LEGEND)
    _draw_result_credit(fig, field, env=env)
    return fig, ax


#: Default reach of ``plot_ambiguity``'s dB view below its peak.
_AMBIGUITY_DYNAMIC_RANGE_DB = 40.0


@typed_plot_error
def plot_ambiguity(delays, doppler_shifts=None, chi=None, ax=None, *,
                   reference=None,
                   dynamic_range_dB=None, cmap=None,
                   title=None, figsize=(8, 6), show_colorbar=True, **mpl_kw):
    """Image a range-Doppler ambiguity surface ``|chi|``; the output of :func:`uacpy.acoustic_signal.ambiguity_function`.

    Parameters
    ----------
    delays : AmbiguityResult or array_like
        The result, or its delay axis (s).
    doppler_shifts : array_like, optional
        Doppler shifts (Hz), with array input. Default is None.
    chi : array_like, optional
        The ``(n_doppler_shifts, n_delays)`` surface, with array input.
        Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    reference : {'peak', None}, optional
        ``'peak'`` draws dB re the surface's peak; None the linear ``|chi|``.
        Default is None.
    dynamic_range_dB : float, optional
        Span (dB) of the re-peak view; refused on the linear one. Default is
        None: 40 dB.
    cmap : str, optional
        Colormap. Default is None: the registered ambiguity map.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 6).
    show_colorbar : bool, optional
        Draw the colorbar. Default is True.
    **mpl_kw
        Matplotlib keywords for the image.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays and a result mixed or incomplete,
        ``dynamic_range_dB`` on the linear view, a peak not positive with
        ``reference='peak'``, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.ambiguity_function : The surface drawn.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> from uacpy.acoustic_signal import ambiguity_function, lfm_chirp
    >>> chirp = lfm_chirp(50.0, 400.0, 0.25, sample_rate=1000.0)
    >>> fig, ax = uacpy.plot.plot_ambiguity(
    ...     ambiguity_function(chirp, 1000.0, n_doppler_shifts=81))
    >>> ax.get_xlabel(), ax.get_ylabel()
    ('Delay (ms)', 'Doppler (Hz)')
    >>> plt.show()
    """
    # One AmbiguityResult in place of the arrays — the same call
    # ``AmbiguityResult.plot()`` makes, so the two spellings agree.
    # Recognised only when the other positional arguments are
    # None, so an explicit array call is never reinterpreted.
    _unpacked = _carrier_or_arrays(
        delays, (doppler_shifts, chi,), count=3, who="plot_ambiguity",
        carrier=(('AmbiguityResult',), ('delays', 'doppler_shifts', 'amplitude')),
        fields=('delays', 'doppler_shifts', 'chi'))
    if _unpacked is not None:
        delays, doppler_shifts, chi = _unpacked
    if doppler_shifts is None or chi is None:
        raise ConfigurationError(
            "plot_ambiguity: pass every array, or one AmbiguityResult.")
    _panel_reference("plot_ambiguity", reference)
    if dynamic_range_dB is not None and reference != 'peak':
        raise ConfigurationError(
            f"plot_ambiguity: dynamic_range_dB={dynamic_range_dB!r} bounds the "
            f"dB view of reference='peak'; the linear |chi| panel has nothing "
            f"to bound. Pass reference='peak', or drop dynamic_range_dB=.")
    span_dB = (_AMBIGUITY_DYNAMIC_RANGE_DB if dynamic_range_dB is None
               else _checked_dynamic_range_dB('plot_ambiguity',
                                              dynamic_range_dB))
    amp = _require_image_grid(np.abs(np.asarray(chi)), len(doppler_shifts),
                              len(delays), "plot_ambiguity",
                              "doppler_shifts", "delays")
    label = "|χ|"
    if reference == 'peak':
        # The sidelobe structure IS the reason to draw an ambiguity surface,
        # and it sits tens of dB down, where a linear |chi| is uniformly black.
        peak = float(np.max(amp))
        if not np.isfinite(peak) or peak <= 0.0:
            raise ConfigurationError(
                f"plot_ambiguity: the surface peaks at {peak}, so a dB scale "
                f"relative to it is undefined.")
        floor = 10.0 ** (-span_dB / 20.0)
        amp = 20.0 * np.log10(np.maximum(amp / peak, floor))
        mpl_kw.setdefault("vmin", -span_dB)
        mpl_kw.setdefault("vmax", 0.0)
        label = "|χ| (dB re peak)"
    # One colormap for one quantity: both ambiguity surfaces ask the style
    # registry rather than naming a literal, so they cannot drift from each
    # other or from ``plot_field(kind='ambiguity')``. style.py states why the
    # map is perceptually ordered rather than diverging.
    #
    # ``cmap_for_field(..., dB=True)`` for both views, the linear default
    # included, and that is not a description of the view: |chi| is a
    # magnitude, unsigned at either scaling, so it wants the quantity's own
    # ordered map both times. cmap_for_field's dB=False arm returns, for a
    # kind with no linear map of its own, LINEAR_VIEW_COLORMAP, the signed
    # diverging map of a signed Field's linear views, which would spend half
    # its range on negative values this surface cannot hold. The flag selects
    # the map, not the axis.
    if cmap is None:
        cmap = cmap_for_field('ambiguity', dB=True)
    fig, ax = fig_ax(ax, figsize)
    im = ax.imshow(amp, aspect="auto", origin="lower",
                   extent=_cell_edge_extent(np.asarray(delays) * 1e3,
                                            doppler_shifts),
                   cmap=cmap, **mpl_kw)
    if show_colorbar:
        _axes_colorbar(fig, im, ax=ax, label=label)
    ax.set_title(_title_or(title, "Ambiguity surface"))
    ax.set_xlabel("Delay (ms)")
    ax.set_ylabel("Doppler (Hz)")
    return fig, ax


# ── System identification (FRF) ─────────────────────────────────────────────

@typed_plot_error
def plot_frf(frequencies, tf=None, ax=None, *, label=None, ymin=None,
             ymax=None, title=None, figsize=(8, 6), dynamic_range_dB=None,
             **mpl_kw):
    """Plot a measured frequency response: magnitude in dB over wrapped phase, on a log frequency axis.

    The convention :func:`~uacpy.plot.plot_transfer_function` draws a modelled
    ``H(f)`` in, so the two share one pair of axes; an FRFResult or its
    ``(frequencies, transfer_function)``.

    Parameters
    ----------
    frequencies : FRFResult or array_like
        The result, or its frequencies (Hz).
    tf : array_like, optional
        The complex transfer function, with array input. Default is None.
    ax : (Axes, Axes), optional
        The ``(ax_mag, ax_phase)`` pair. Default is None: a new two-panel
        figure.
    label : str, optional
        Legend label, adding a legend. Default is None.
    ymin : float, optional
        Lower magnitude-axis limit (dB). Default is None: autoscaled.
    ymax : float, optional
        Upper magnitude-axis limit (dB). Default is None: autoscaled.
    title : str, optional
        Title of the magnitude panel, ``''`` for none. Default is None:
        ``'Frequency response'``.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 6).
    dynamic_range_dB : float, optional
        Floor (dB) below the peak ``|tf|``, where a null is drawn. Default is
        None: 120 dB.
    **mpl_kw
        Matplotlib keywords for both lines.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure drawn in.
    axes : numpy.ndarray of matplotlib.axes.Axes
        The ``(ax_mag, ax_phase)`` pair.

    Raises
    ------
    ConfigurationError
        Without a code: neither a result nor both arrays, an ``ax`` that is
        not a pair, and input or a keyword matplotlib cannot take, leaving
        no figure.

    Warns
    -----
    FallbackWarning
        Every sample outside the plotted y range.

    See Also
    --------
    uacpy.plot.plot_transfer_function : A modelled response on the same axes.
    uacpy.plot.plot_coherence : The coherence of a ``frf_welch`` estimate.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> x = np.random.default_rng(0).normal(size=8000)
    >>> y = np.convolve(x, [1.0, 0.0, 0.0, 0.5])[:x.size]
    >>> fig, axes = uacpy.plot.plot_frf(uacpy.acoustic_signal.frf_welch(x, y, 1000.0))
    >>> axes.shape
    (2,)
    >>> plt.show()
    """
    _unpacked = _carrier_or_arrays(
        frequencies, (tf,), count=2, who="plot_frf",
        carrier=(('FRFResult',), ('frequencies', 'transfer_function')),
        fields=('frequencies', 'tf'))
    if _unpacked is not None:
        frequencies, tf = _unpacked
    elif tf is None:
        raise ConfigurationError(
            "plot_frf: pass both arrays, plot_frf(frequencies, tf), or one "
            "FRFResult, plot_frf(frf_welch(x, y, fs)).")
    if ax is None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    else:
        ax1, ax2 = _axes_pair("plot_frf", ax, "(ax_mag, ax_phase)",
                              "plt.subplots(2, 1, sharex=True)")
        fig = ax1.figure
    _draw_frf_pair(
        ax1, ax2, frequencies,
        _floored_dB(tf, dynamic_range_dB=dynamic_range_dB, who='plot_frf'),
        np.angle(tf), value_label=_VALUE_LABELS['level'],
        title=_title_or(title, "Frequency response"), label=label,
        ymin=ymin, ymax=ymax, who='plot_frf', **mpl_kw)
    return fig, np.array([ax1, ax2], dtype=object)


def _draw_frf_pair(ax_mag, ax_phase, frequencies, level_dB, phase, *,
                   value_label, title, label=None, ymin=None, ymax=None,
                   who, **mpl_kw):
    """The one picture of a transfer function, shared by :func:`plot_frf`
    and :func:`~uacpy.visualization.plots.fields.plot_transfer_function`:
    ``level_dB`` (already floored) over the wrapped ``phase`` (rad), on a
    shared log frequency axis, ``label=`` naming both lines in one legend on
    the magnitude panel, so a model and a measurement overlay on one pair.
    ``ymin`` / ``ymax`` set the magnitude axis, with a notice when they leave
    the curve off screen."""
    lbl = label or None
    ax_mag.plot(frequencies, level_dB, label=lbl, **mpl_kw)
    ax_mag.set_title(title)
    ax_mag.set_ylabel(value_label)
    if ymin is not None or ymax is not None:
        ax_mag.set_ylim(bottom=ymin, top=ymax)
        _warn_if_offscreen(ax_mag, level_dB, who, "ymin=/ymax")
    ax_phase.plot(frequencies, phase, label=lbl, **mpl_kw)
    _frame_wrapped_phase(ax_phase)
    ax_phase.set_xlabel("Frequency (Hz)")
    for panel in (ax_mag, ax_phase):
        panel.set_xscale("log")
        panel.set_xlim(_log_freq_xlim(frequencies))
        panel.grid(True, which="both", alpha=0.3)
    if lbl:
        ax_mag.legend(fontsize='small')


@typed_plot_error
def plot_coherence(frequencies, coherence=None, ax=None, *, label=None,
                   title=None, ymin=0.75, ymax=1.01, figsize=(10, 4),
                   **mpl_kw):
    """Plot coherence against frequency, of an FRFResult that carries one or of two arrays.

    Parameters
    ----------
    frequencies : FRFResult or array_like
        The result (``frf_welch``), or the frequencies (Hz).
    coherence : array_like, optional
        Coherence per frequency, 0 to 1, with array input. Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    label : str, optional
        Legend label, adding a legend. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    ymin : float, optional
        Lower axis limit; ``0`` shows a poorly coherent band. Default is 0.75.
    ymax : float, optional
        Upper axis limit. Default is 1.01.
    figsize : (float, float), optional
        New figure size (inches). Default is (10, 4).
    **mpl_kw
        Matplotlib keywords for the line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: a result with no coherence, neither a result nor
        both arrays, and input or a keyword matplotlib cannot take, leaving
        no figure.

    Warns
    -----
    FallbackWarning
        Every sample outside the plotted y range.

    See Also
    --------
    uacpy.plot.plot_frf : The response the coherence qualifies.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=8000)
    >>> y = np.convolve(x, [1.0, 0.0, 0.0, 0.5])[:x.size]
    >>> y = y + 0.3 * rng.normal(size=x.size)
    >>> fig, ax = uacpy.plot.plot_coherence(
    ...     uacpy.acoustic_signal.frf_welch(x, y, 1000.0, nperseg=256))
    >>> tuple(float(v) for v in ax.get_ylim())
    (0.75, 1.01)
    >>> plt.show()
    """
    if _is_frf_result(frequencies):
        _refuse_axes_after_carrier('plot_coherence', frequencies,
                                   [('coherence', coherence)])
    if _is_frf_result(frequencies) and coherence is None:
        result = frequencies
        if result.coherence is None:
            raise ConfigurationError(
                f"plot_coherence: this FRFResult (method {result.method!r}) "
                f"carries no coherence; frf_welch measures one.",
                remediation="Estimate with uacpy.acoustic_signal.frf_welch, "
                            "or pass the frequencies and a coherence array.")
        frequencies, coherence = result.frequencies, result.coherence
    elif coherence is None:
        raise ConfigurationError(
            "plot_coherence: pass an FRFResult, plot_coherence(frf_welch(x, "
            "y, fs)), or both arrays, plot_coherence(frequencies, "
            "coherence).")
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    ax.plot(frequencies, coherence, label=label, **mpl_kw)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Coherence")
    ax.set_xscale("log")
    ax.set_ylim((ymin, ymax))
    ax.set_xlim(_log_freq_xlim(frequencies))
    _warn_if_offscreen(ax, coherence, "plot_coherence", "ymin=/ymax")
    ax.grid(which="both", alpha=0.5)
    ax.set_title(_title_or(title, "Coherence"))
    if label:
        ax.legend()
    if own_fig:
        # Lay the plotter's own figure out around its labels, as
        # plot_constellation does: on the default figsize the x label
        # otherwise ends below the canvas.
        fig.tight_layout()
    return fig, ax


def _is_frf_result(value) -> bool:
    """Whether ``value`` is an ``FRFResult`` (by class name, as the other
    carrier checks of this module, which import no carrier class)."""
    return 'FRFResult' in {klass.__name__ for klass in type(value).__mro__}


@typed_plot_error
def plot_lsfir_diagnostics(information_matrix, information_vector=None,
                           impulse_response=None, *, title=None,
                           figsize=None, fig=None):
    """Draw the LS-FIR diagnostics: the information matrix, the information vector and the fitted impulse response.

    Of an ``lsfir`` FRFResult, or its three arrays, named as its attributes.

    Parameters
    ----------
    information_matrix : FRFResult or array_like
        An ``lsfir`` result, or its ``information_matrix``.
    information_vector : array_like, optional
        The ``information_vector``, with array input. Default is None.
    impulse_response : array_like, optional
        The ``impulse_response``, with array input. Default is None.
    title : str, optional
        Title of the matrix panel. Default is None: the default caption.
    figsize : (float, float), optional
        Size (inches) of a new figure. Default is None: (12, 8).
    fig : matplotlib.figure.Figure or SubFigure, optional
        Figure the panels are drawn into. Default is None: a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure drawn in.
    axes : numpy.ndarray of matplotlib.axes.Axes
        The matrix, vector and impulse-response panels.

    Raises
    ------
    ConfigurationError
        Without a code: a result of another method or of several
        measurements, neither a result nor the three arrays, ``figsize``
        beside ``fig``, and input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.plot.plot_frf : The fitted response.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> x = np.random.default_rng(0).normal(size=8000)
    >>> y = np.convolve(x, [1.0, 0.0, 0.0, 0.5])[:x.size]
    >>> fig, axes = uacpy.plot.plot_lsfir_diagnostics(
    ...     uacpy.acoustic_signal.lsfir(x, y, 1000.0, order=8))
    >>> axes.shape
    (3,)
    >>> plt.show()
    """
    who = 'plot_lsfir_diagnostics'
    if (_is_frf_result(information_matrix) and information_vector is None
            and impulse_response is None):
        result = information_matrix
        if result.information_matrix is None:
            raise ConfigurationError(
                f"{who}: this FRFResult (method {result.method!r}) carries no "
                f"normal equations; lsfir fits them.")
        if isinstance(result.information_matrix, tuple):
            raise ConfigurationError(
                f"{who}: this lsfir result fitted "
                f"{len(result.information_matrix)} measurements, one FIR "
                f"each, so it holds one set of normal equations per "
                f"measurement.",
                remediation="Pick one: plot_lsfir_diagnostics("
                            "r.information_matrix[i], "
                            "r.information_vector[i], r.impulse_response[i]).")
        information_matrix = result.information_matrix
        information_vector = result.information_vector
        impulse_response = result.impulse_response
    elif information_vector is None or impulse_response is None:
        raise ConfigurationError(
            f"{who}: pass an lsfir FRFResult, or the three arrays "
            f"information_matrix, information_vector, impulse_response.")
    if fig is None:
        # Laid out by the constrained engine, as every multi-panel plotter's
        # own figure is (_grid_figure), so titles, labels and the colorbar
        # take their room.
        fig = plt.figure(figsize=(12, 8) if figsize is None else figsize,
                         layout='constrained', FigureClass=_ConstrainedFigure)
    elif figsize is not None:
        raise ConfigurationError(
            f"{who}: figsize= sizes a new figure, and fig= hands in one that "
            f"already has its size — give one of them.")
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], height_ratios=[2, 1])
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(information_matrix, cmap=INFORMATION_MATRIX_COLORMAP,
                    aspect="equal")
    ax1.set_title(_title_or(title, "Information matrix"))
    ax1.set_xlabel("Index j")
    ax1.set_ylabel("Index i")
    _axes_colorbar(fig, im, ax=ax1, shrink=0.8, label="Correlation value")
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(np.arange(len(information_vector)), information_vector,
            color="skyblue", edgecolor="navy")
    ax2.set_title("Information vector")
    ax2.set_xlabel("Index i")
    ax2.set_ylabel("Cross-correlation value")
    # Whole indices only, as the mode plotters' axes: index 2.5 does not
    # exist.
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(impulse_response, color="red", linestyle="-", marker="o",
             markersize=4)
    ax3.set_title("Impulse response")
    ax3.set_xlabel("Time index")
    ax3.set_ylabel("Amplitude")
    ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax3.grid(True)
    return fig, np.array([ax1, ax2, ax3], dtype=object)
