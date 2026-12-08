"""Plots for the sonar toolkit (uacpy.sonar).

All sonar plotting lives here; the ``uacpy.sonar`` modules are pure
computation and import no matplotlib. Each function takes what it draws as
its leading arguments (a ``RocCurve`` or its two arrays, the ranges of a
budget and its terms, the grazing angles of a scattering law and its
strengths); a new figure is made when ``ax`` is ``None``. Each returns
``(fig, ax)``, as :func:`plot_field` does.
"""
import matplotlib.lines as mlines
import numpy as np
from matplotlib import cbook

from uacpy.core.exceptions import ConfigurationError
from uacpy.core.units import m_to_km
from uacpy.visualization.plots._figure import (fig_ax, _title_or,
                                               typed_plot_error)
from uacpy.visualization.plots._inputs import (_carrier_or_arrays,
                                               _require_nonempty)
from uacpy.visualization.plots._values import _no_energy_as_gap
from uacpy.visualization.style import (REVERBERATION_COLOURS,
                                       SONAR_BUDGET_COLOURS)


@typed_plot_error
def plot_roc(pfa, pd=None, ax=None, *, label=None, title=None,
             figsize=(6.5, 5), **mpl_kw):
    """Plot a receiver operating characteristic: ``P_D`` against ``P_F`` on a log axis.

    A RocCurve (``uacpy.sonar.roc_curve(d).plot()`` is this call) or two
    arrays; ``ax`` overlays several curves.

    Parameters
    ----------
    pfa : RocCurve or array_like
        The curve, or the false-alarm probability of each point.
    pd : array_like, optional
        The detection probability of each point, with array input. Default is
        None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    label : str, optional
        Legend label. Default is None: a RocCurve's deflection
        (``d'=2 (d=4.0)``), none for arrays.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (6.5, 5).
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
        Without a code: neither a RocCurve nor both arrays, and input or a
        keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.sonar.roc_curve : The curve drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_roc(uacpy.sonar.roc_curve(4.0))
    >>> ax.get_xscale(), [t.get_text() for t in ax.get_legend().get_texts()]
    ('log', ["d'=4 (d=16.0)"])
    >>> plt.close(fig)
    """
    given = pfa
    _unpacked = _carrier_or_arrays(
        pfa, (pd,), count=2, who='plot_roc',
        carrier=(('RocCurve',), ('pfa', 'pd')), fields=('pfa', 'pd'))
    if _unpacked is not None:
        pfa, pd = _unpacked
        deflection = getattr(given, 'deflection', None)
        if label is None and deflection is not None:
            label = f"d'={deflection:.2g} (d={deflection ** 2:.1f})"
    elif pd is None:
        raise ConfigurationError(
            "plot_roc: pass one RocCurve, plot_roc(uacpy.sonar.roc_curve(d)), "
            "or both arrays, plot_roc(pfa, pd).")
    _require_nonempty('plot_roc', pfa=pfa, pd=pd)
    fig, ax = fig_ax(ax, figsize)
    ax.semilogx(np.asarray(pfa, float), np.asarray(pd, float), label=label,
                **mpl_kw)
    ax.set_xlabel("Probability of false alarm  $P_F$")
    ax.set_ylabel("Probability of detection  $P_D$")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(_title_or(title, "Receiver operating characteristic"))
    ax.grid(which="both", alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower right", fontsize='small')
    return fig, ax


def _budget_term(name, value, n_ranges):
    """One term of :func:`plot_sonar_budget` as a per-range line: a number
    is flat over the ranges, an array must have one level per range."""
    level = np.asarray(value, dtype=float)
    if level.ndim == 0:
        return np.full(n_ranges, float(level))
    if level.shape != (n_ranges,):
        raise ConfigurationError(
            f"plot_sonar_budget: {name} has shape {level.shape} for "
            f"{n_ranges} ranges; pass one level per range, or one number "
            f"for a level flat with range.")
    return level


@typed_plot_error
def plot_sonar_budget(ranges, *, echo_level_dB=None,
                      reverberation_level_dB=None, noise_background_dB=None,
                      ax=None, title=None, figsize=(9, 4.5), **mpl_kw):
    """Plot the terms of the active sonar equation against range: the echo, the reverberation and the noise.

    Each term as the ``uacpy.sonar`` function of its name returns it, one
    level per range or one number; nothing is summed or differenced. A
    no-energy sample breaks its line; the terms share one band reference.

    Parameters
    ----------
    ranges : array_like
        Range (m) of each level, drawn in km.
    echo_level_dB : float or array_like, optional
        Echo level (dB), ``SL - 2·TL + TS``. Default is None.
    reverberation_level_dB : float, array_like or dict, optional
        Reverberation level (dB), or ``{label: levels}``, a line per
        component. Default is None.
    noise_background_dB : float or array_like, optional
        Noise background ``NL - DI`` (dB). Default is None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (9, 4.5).
    **mpl_kw
        Matplotlib keywords for every line, over the default colours and
        styles.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: ``ranges`` not 1-D, a term not one level per range
        or one number, no term, an empty mapping, and input or a keyword
        matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.sonar.echo_level : The echo term.
    uacpy.sonar.noise_background : The noise term.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_sonar_budget(
    ...     np.array([1000.0, 2000.0, 4000.0]),
    ...     echo_level_dB=np.array([120.0, 108.0, 96.0]),
    ...     reverberation_level_dB=np.array([110.0, 100.0, 90.0]),
    ...     noise_background_dB=80.0)
    >>> ax.get_xlabel(), len(ax.lines)
    ('Range (km)', 3)
    >>> plt.close(fig)
    """
    _require_nonempty('plot_sonar_budget', ranges=ranges)
    ranges = np.asarray(ranges, dtype=float)
    if ranges.ndim != 1:
        raise ConfigurationError(
            f"plot_sonar_budget: ranges has shape {ranges.shape}; pass one "
            f"range per level (m), a 1-D array.")
    if (echo_level_dB is None and reverberation_level_dB is None
            and noise_background_dB is None):
        raise ConfigurationError(
            "plot_sonar_budget: no term to draw.",
            remediation="Pass at least one of echo_level_dB=, "
                        "reverberation_level_dB=, noise_background_dB=.")
    if isinstance(reverberation_level_dB, dict):
        reverberation = dict(reverberation_level_dB)
        if not reverberation:
            raise ConfigurationError(
                "plot_sonar_budget: reverberation_level_dB is an empty "
                "mapping; there is nothing to draw.")
    elif reverberation_level_dB is None:
        reverberation = {}
    else:
        reverberation = {'reverberation  RL': reverberation_level_dB}
    lines = []
    if echo_level_dB is not None:
        lines.append(('echo_level_dB', echo_level_dB, 'echo level  EL',
                      {'color': SONAR_BUDGET_COLOURS['echo']}))
    for k, (label, levels) in enumerate(reverberation.items()):
        lines.append((f"reverberation_level_dB[{label!r}]"
                      if isinstance(reverberation_level_dB, dict)
                      else 'reverberation_level_dB', levels, str(label),
                      {'color': REVERBERATION_COLOURS[
                          k % len(REVERBERATION_COLOURS)]}))
    if noise_background_dB is not None:
        lines.append(('noise_background_dB', noise_background_dB,
                      'noise background  NL − DI',
                      {'color': SONAR_BUDGET_COLOURS['noise'],
                       'linestyle': '--'}))
    # Every term is checked before anything is drawn, so a refusal leaves
    # no half-drawn axes behind.
    levels = [_budget_term(name, value, ranges.size)
              for name, value, _, _ in lines]
    # Aliases ('ls', 'c') spelled out, so a caller's style replaces the
    # default one instead of colliding with it.
    mpl_kw = cbook.normalize_kwargs(mpl_kw, mlines.Line2D)
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    r_km = m_to_km(ranges)
    for (_, _, label, style), level in zip(lines, levels):
        ax.plot(r_km, _no_energy_as_gap(level), label=label,
                **{'linewidth': 1.4, **style, **mpl_kw})
    ax.set_xlabel('Range (km)')
    ax.set_ylabel('Level (dB)')
    ax.set_title(_title_or(title, 'Active sonar budget'))
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize='small')
    if own_fig:
        # Lay the plotter's own figure out around its labels, as
        # plot_source_level does.
        fig.tight_layout()
    return fig, ax


@typed_plot_error
def plot_scattering_strength(grazing_deg, strength_dB, ax=None, *,
                             label=None, title=None, figsize=(7, 4),
                             **mpl_kw):
    """Plot a boundary scattering strength against grazing angle.

    The law a reverberation budget is built on (``lambert_bottom``,
    ``apl_uw_bottom_backscatter``, ``chapman_harris_surface``); ``label``
    with ``ax`` overlays several.

    Parameters
    ----------
    grazing_deg : array_like
        Grazing angle (°) of each strength.
    strength_dB : array_like
        Scattering strength (dB), one per angle.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    label : str, optional
        Legend label, adding a legend. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 4).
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
        Without a code: not one strength per angle, and input or a keyword
        matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.sonar.lambert_bottom : A law to draw.
    uacpy.plot.plot_reflection_coefficient : The specular counterpart.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> grazing = np.linspace(1.0, 40.0, 40)
    >>> fig, ax = uacpy.plot.plot_scattering_strength(
    ...     grazing, uacpy.sonar.lambert_bottom(grazing), label='Lambert')
    >>> ax.get_xlabel()
    'Grazing angle (°)'
    >>> plt.close(fig)
    """
    _require_nonempty('plot_scattering_strength', grazing_deg=grazing_deg,
                      strength_dB=strength_dB)
    angles = np.asarray(grazing_deg, dtype=float)
    strength = np.asarray(strength_dB, dtype=float)
    if angles.ndim != 1 or strength.shape != angles.shape:
        raise ConfigurationError(
            f"plot_scattering_strength: grazing_deg has shape "
            f"{angles.shape} and strength_dB {strength.shape}; pass one "
            f"strength per angle, two 1-D arrays of one length.")
    mpl_kw = cbook.normalize_kwargs(mpl_kw, mlines.Line2D)
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    ax.plot(angles, strength, label=label, **{'linewidth': 1.4, **mpl_kw})
    ax.set_xlabel('Grazing angle (°)')
    ax.set_ylabel('Scattering strength (dB)')
    ax.set_title(_title_or(title, 'Boundary scattering strength'))
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize='small')
    if own_fig:
        # Lay the plotter's own figure out around its labels, as
        # plot_source_level does.
        fig.tight_layout()
    return fig, ax
