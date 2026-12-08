"""Plots for the digital-communications toolkit (uacpy.comms).

All comms plotting lives here; ``uacpy.comms`` modules are pure computation and
do not import matplotlib. Each function takes the arrays a comms routine
returns as its leading positional arguments, or the result record itself in
their place (a ``ChannelTaps``, ``ChannelResponse``, ``BerCurve``,
``BerTheory`` or ``DopplerEstimate``). The
target ``ax`` follows the data, so its position depends on how many arguments
there are — pass it by keyword; a new figure is made when it is ``None``. Each
returns ``(fig, ax)``, as :func:`plot_field` does.
"""
import numpy as np

from uacpy.core._validate import require_whole_count
from uacpy.core.exceptions import ConfigurationError, FallbackWarning
from uacpy.visualization.style import ENERGY_SPAN_ALPHA, ENERGY_SPAN_COLOR
from uacpy.visualization.plots._figure import (fig_ax, _plot_warn, _stem,
                                               _title_or, typed_plot_error)
from uacpy.visualization.plots._inputs import (_carrier_or_arrays,
                                               _refuse_spread_carrier,
                                               _require_nonempty)
from uacpy.visualization.plots._values import _floored_dB, _VALUE_LABELS


#: Decades the BER axis reaches below the lowest rate a run on the axes
#: resolved (its lowest measured BER, or 1/n_bits) when a theory curve is
#: overlaid (uacpy guidance): the closed-form curve keeps falling, tens of
#: decades past anything a run could measure.
_BER_AXIS_DECADES_BELOW = 1.0


def _ber_curve_label(curve) -> str:
    """The legend label a :class:`~uacpy.comms.BerCurve` names itself by:
    its scheme and what the link carried (a channel, the equalizer's and the
    code's types), so two curves on one axes read apart."""
    parts = [str(getattr(curve, 'scheme', None) or 'measured')]
    if getattr(curve, 'channel', None) is not None:
        parts.append('channel')
    for attribute in ('equalizer', 'code'):
        value = getattr(curve, attribute, None)
        if value is not None:
            parts.append(type(value).__name__)
    return ', '.join(parts)


@typed_plot_error
def plot_channel(h, sample_rate=None, ax=None, *, delays=None, title=None,
                 figsize=(7, 4), **mpl_kw):
    """Stem-plot the channel taps ``|h|`` against delay; what ``taps.plot()`` draws.

    A ChannelTaps carries its delays, which need not start at zero (the grid
    of ``Arrivals.channel_taps`` opens half a pulse before the first arrival);
    array taps without ``delays`` get the index axis.

    Parameters
    ----------
    h : ChannelTaps or array_like
        The channel, or its taps (``sample_rate`` then required).
    sample_rate : float, optional
        Tap rate (Hz) of array taps; a ChannelTaps carries its own. Default is
        None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    delays : array_like, optional
        Delay (s) of each tap. Default is None: the carrier's, else the index.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 4).
    **mpl_kw
        Matplotlib keywords: those of ``Axes.stem`` (``markerfmt``,
        ``linefmt``) go to it, any other (``color``) to the stems and markers.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: neither a ChannelTaps nor taps with a rate, not one
        delay per tap, a keyword neither the stems nor their markers take,
        and input or a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.plot.plot_channel_response : The frequency response of the taps.
    uacpy.plot.plot_delay_profile : The power at each delay.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_channel(np.array([1.0, 0.5, 0.25]), 1000.0)
    >>> ax.get_xlabel()
    'Delay (ms)'
    >>> plt.close(fig)
    """
    _unpacked = _carrier_or_arrays(
        h, (sample_rate,), count=1, who="plot_channel",
        carrier=(('ChannelTaps',), ('taps',)), fields=('taps',),
        slots=('sample_rate',))
    if _unpacked is not None:
        carrier, (h,) = h, _unpacked
        sample_rate = float(carrier.symbol_rate) * int(carrier.sps)
        if delays is None:
            delays = carrier.delays
    elif sample_rate is None:
        raise ConfigurationError(
            "plot_channel: pass the ChannelTaps itself, plot_channel(taps), "
            "or the taps and their sample rate, plot_channel(h, fs).")
    # Outside the carrier branch, because the spread that lands here is
    # ``plot_channel(taps.taps, taps.delays, taps.symbol_rate)``: three
    # positionals, so the signature accepts it, ``sample_rate`` is not None
    # so the carrier branch is not taken, and the rate ends up in ``ax``.
    _refuse_spread_carrier(ax, "plot_channel", 'symbol_rate',
                           also="plot_channel(taps, sample_rate)")
    h = np.asarray(h, dtype=complex)
    fs = float(sample_rate)
    fig, ax = fig_ax(ax, figsize)
    if delays is None:
        t = np.arange(h.size) / fs * 1e3
    else:
        t = np.asarray(delays, dtype=float) * 1e3
        if t.size != h.size:
            raise ConfigurationError(
                f"plot_channel: delays has {t.size} entries for "
                f"{h.size} taps; one delay per tap.")
    # No baseline, as every stem plotter here (plot_mode_excitation).
    _stem(ax, t, np.abs(h), mpl_kw, who='plot_channel', basefmt=' ')
    ax.set_xlabel("Delay (ms)")
    ax.set_ylabel("|h|")
    ax.set_title(_title_or(title, "Channel impulse response"))
    ax.grid(alpha=0.3)
    return fig, ax


@typed_plot_error
def plot_delay_profile(delays, powers, ax=None, *, energy_span=None,
                       title=None, figsize=(7, 4), **mpl_kw):
    """Stem-plot a power delay profile: the power arriving at each delay.

    The input of :func:`uacpy.acoustic_signal.rms_delay_spread`,
    :func:`uacpy.acoustic_signal.energy_support` and
    :func:`uacpy.acoustic_signal.channel_regime`; ``energy_span`` is shaded
    from the first arrival.

    Parameters
    ----------
    delays : array_like
        Arrival delays (s), drawn in ms, in any order.
    powers : array_like
        Power at each delay, linear and non-negative (``|a|**2``).
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    energy_span : float, optional
        Delay span (s) shaded from the first arrival. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 4).
    **mpl_kw
        Matplotlib keywords: those of ``Axes.stem`` (``markerfmt``,
        ``linefmt``) go to it, any other (``color``) to the stems and markers.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: arrays not 1-D of one length, a negative power, an
        ``energy_span`` not finite and non-negative, and input or a keyword
        matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.energy_support : The span to shade.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_delay_profile(np.array([0.0, 0.002, 0.005]),
    ...                                         np.array([1.0, 0.5, 0.1]),
    ...                                         energy_span=0.004)
    >>> ax.get_xlabel()
    'Delay (ms)'
    >>> plt.close(fig)
    """
    _require_nonempty('plot_delay_profile', delays=delays, powers=powers)
    t = np.asarray(delays, dtype=float)
    p = np.asarray(powers, dtype=float)
    if t.ndim != 1 or p.shape != t.shape:
        raise ConfigurationError(
            f"plot_delay_profile: delays has shape {t.shape} and powers "
            f"{p.shape}; pass one power per delay, two 1-D arrays of one "
            f"length.")
    if np.any(p < 0.0):
        raise ConfigurationError(
            "plot_delay_profile: powers must be non-negative — this is a "
            "POWER delay profile, so pass |a|**2, not the complex "
            "amplitudes.")
    if energy_span is not None and not (np.isfinite(energy_span)
                                        and energy_span >= 0.0):
        raise ConfigurationError(
            f"plot_delay_profile: energy_span={energy_span!r} is not a "
            f"delay span; pass a finite span >= 0 s "
            f"(energy_support(delays, powers, fraction)).")
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    t_ms = t * 1e3
    _stem(ax, t_ms, p, mpl_kw, who='plot_delay_profile', basefmt=' ')
    if energy_span is not None:
        first = float(np.nanmin(t_ms))
        ax.axvspan(first, first + float(energy_span) * 1e3,
                   color=ENERGY_SPAN_COLOR, alpha=ENERGY_SPAN_ALPHA,
                   label=f"energy span {float(energy_span) * 1e3:.3g} ms")
        ax.legend(fontsize='small')
    ax.set_xlabel("Delay (ms)")
    ax.set_ylabel("Power")
    ax.set_title(_title_or(title, "Power delay profile"))
    ax.grid(alpha=0.3)
    if own_fig:
        # Lay the plotter's own figure out around its labels, as
        # plot_constellation does.
        fig.tight_layout()
    return fig, ax


@typed_plot_error
def plot_channel_response(frequencies, response=None, ax=None, *,
                          dynamic_range_dB=None, title=None, figsize=(7, 4),
                          **mpl_kw):
    """Plot ``|H(f)|`` in dB of a baseband channel, two-sided about 0 Hz; ``r.plot()``.

    The ChannelResponse :func:`uacpy.acoustic_signal.channel_response`
    returns, or its two arrays; a null is drawn on the floor.

    Parameters
    ----------
    frequencies : ChannelResponse or array_like
        The response, or its frequencies (Hz).
    response : array_like, optional
        The complex response at each frequency, with array input. Default is
        None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    dynamic_range_dB : float, optional
        Floor (dB) below the peak ``|H|``. Default is None: 120 dB.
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
        Without a code: neither a ChannelResponse nor both arrays, and input
        or a keyword matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.acoustic_signal.channel_response : The response drawn.
    uacpy.plot.plot_subcarriers : The response per OFDM subcarrier.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_channel_response(np.array([-10.0, 0.0, 10.0]),
    ...                                            np.array([0.5, 1.0, 0.5 + 0j]))
    >>> ax.get_xlabel()
    'Frequency (Hz)'
    >>> plt.close(fig)
    """
    _unpacked = _carrier_or_arrays(
        frequencies, (response,), count=2, who="plot_channel_response",
        carrier=(('ChannelResponse',), ('frequencies', 'response')),
        fields=('frequencies', 'response'))
    if _unpacked is not None:
        frequencies, response = _unpacked
    elif response is None:
        raise ConfigurationError(
            "plot_channel_response: pass one ChannelResponse, "
            "plot_channel_response(channel_response(h, fs)), or both arrays, "
            "plot_channel_response(frequencies, response).")
    _require_nonempty('plot_channel_response', frequencies=frequencies,
                      response=response)
    fig, ax = fig_ax(ax, figsize)
    ax.plot(np.asarray(frequencies, dtype=float),
            _floored_dB(response, dynamic_range_dB=dynamic_range_dB,
                        who='plot_channel_response'), **mpl_kw)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(_VALUE_LABELS['level'])
    ax.set_title(_title_or(title, "Frequency response"))
    ax.grid(alpha=0.3)
    return fig, ax


@typed_plot_error
def plot_doppler_ambiguity(estimate, ax=None, *, title=None, figsize=(7, 4),
                           **mpl_kw):
    """Plot a Doppler-scale ambiguity curve, peak correlation against scale, the estimate marked.

    Parameters
    ----------
    estimate : DopplerEstimate
        What :func:`uacpy.comms.estimate_doppler_scale` returns: its
        ``peak_metric`` over ``scales``, a dashed line at ``best_scale``.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 4).
    **mpl_kw
        Matplotlib keywords for the curve.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: not a DopplerEstimate, and input or a keyword
        matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.comms.estimate_doppler_scale : The estimate drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> estimate = uacpy.comms.DopplerEstimate(
    ...     best_scale=1.001, scales=np.array([0.999, 1.0, 1.001, 1.002]),
    ...     peak_metric=np.array([0.2, 0.5, 0.9, 0.4]))
    >>> fig, ax = uacpy.plot.plot_doppler_ambiguity(estimate)
    >>> len(ax.lines)
    2
    >>> plt.close(fig)
    """
    if not (hasattr(estimate, '_fields') and tuple(estimate._fields) == (
            'best_scale', 'scales', 'peak_metric')):
        raise ConfigurationError(
            f"plot_doppler_ambiguity: needs the DopplerEstimate "
            f"estimate_doppler_scale returns; got "
            f"{type(estimate).__name__}.",
            remediation="Pass the estimate whole: "
                        "plot_doppler_ambiguity(estimate_doppler_scale(rx, "
                        "probe)), or call .plot() on it.")
    s = np.asarray(estimate.scales, dtype=float)
    p = np.asarray(estimate.peak_metric, dtype=float)
    best = float(estimate.best_scale) * 1e3
    fig, ax = fig_ax(ax, figsize)
    # Normalised to its own peak; an all-zero metric has none and is drawn
    # as it is. A candidate not evaluated (NaN) is a gap in the curve.
    peak = float(np.nanmax(p)) if np.any(np.isfinite(p)) else 0.0
    ax.plot(s * 1e3, p / peak if peak > 0.0 else p, **mpl_kw)
    ax.axvline(best, color="r", ls="--", lw=1, label=f"a = {best:.2f} e-3")
    ax.set_xlabel("Doppler scale a (×10⁻³)")
    ax.set_ylabel("Norm. peak correlation")
    ax.set_title(_title_or(title, "Doppler ambiguity"))
    ax.grid(alpha=0.3)
    ax.legend()
    return fig, ax


@typed_plot_error
def plot_convergence(mse, ax=None, *, label=None, title=None, figsize=(7, 4),
                     dynamic_range_dB=None, **mpl_kw):
    """Plot an equalizer's learning curve, MSE in dB against symbol index.

    Parameters
    ----------
    mse : array_like
        Squared error per symbol, linear (an equalizer's ``mse``).
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    label : str, optional
        Legend label, adding a legend. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 4).
    dynamic_range_dB : float, optional
        Floor (dB) below the largest MSE, where a zero error is drawn. Default
        is None: 120 dB.
    **mpl_kw
        Matplotlib keywords for the curve.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: input or a keyword matplotlib cannot take, leaving
        no figure.

    See Also
    --------
    uacpy.comms.DFE : An equalizer that records its ``mse``.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_convergence(np.array([1.0, 0.1, 0.01, 0.001]))
    >>> ax.get_ylabel()
    'MSE (dB)'
    >>> plt.close(fig)
    """
    _require_nonempty('plot_convergence', mse=mse)
    m = np.asarray(mse, dtype=float)
    fig, ax = fig_ax(ax, figsize)
    ax.plot(_floored_dB(m, power=True, dynamic_range_dB=dynamic_range_dB,
                        who='plot_convergence'), label=label, **mpl_kw)
    ax.set_xlabel("Symbol index")
    ax.set_ylabel("MSE (dB)")
    ax.set_title(_title_or(title, "Equalizer convergence"))
    ax.grid(alpha=0.3)
    if label:
        ax.legend()
    return fig, ax


@typed_plot_error
def plot_sync_metric(metric, ax=None, *, threshold=None, title=None,
                     figsize=(8, 3.5), **mpl_kw):
    """Plot a synchronization metric against sample index, or a JANUS detection statistic against time.

    Parameters
    ----------
    metric : array_like or JanusDetection
        The metric per sample, or what :func:`uacpy.comms.janus_detect`
        returns, its GO-CFAR statistic against its ``times`` (s).
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    threshold : float, optional
        A detection threshold drawn at this level. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 3.5).
    **mpl_kw
        Matplotlib keywords for the metric line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: input or a keyword matplotlib cannot take, leaving
        no figure.

    See Also
    --------
    uacpy.comms.janus_detect : A detection to draw.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_sync_metric(np.array([0.1, 0.2, 0.9, 0.3]),
    ...                                       threshold=0.5)
    >>> len(ax.lines)
    2
    >>> plt.close(fig)
    """
    # Deferred: the plotting layer loads comms only when handed its record.
    from uacpy.comms.janus import JanusDetection
    detection = isinstance(metric, JanusDetection)
    if detection:
        x, metric = metric.times, metric.statistic
    _require_nonempty('plot_sync_metric', metric=metric)
    m = np.asarray(metric, dtype=float)
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    if detection:
        ax.plot(np.asarray(x, dtype=float), m, **mpl_kw)
    else:
        ax.plot(m, **mpl_kw)
    if threshold is not None:
        ax.axhline(threshold, color="r", ls="--", lw=1,
                   label=f"threshold {threshold:g}")
        ax.legend()
    ax.set_xlabel("Time (s)" if detection else "Sample index")
    ax.set_ylabel("GO-CFAR statistic" if detection else "Norm. correlation")
    ax.set_title(_title_or(title, "Preamble detection statistic" if detection
                           else "Sync metric"))
    ax.grid(alpha=0.3)
    if own_fig:
        # Lay the plotter's own figure out around its labels, as
        # plot_constellation does: on the default figsize the x label
        # otherwise ends below the canvas.
        fig.tight_layout()
    return fig, ax


@typed_plot_error
def plot_subcarriers(response, ax=None, *, title=None, figsize=(8, 3.5),
                     dynamic_range_dB=None, **mpl_kw):
    """Plot the channel magnitude ``|H[k]|`` in dB across the OFDM subcarriers.

    Against the subcarrier index ``k``, unshifted, as ``ofdm_modulate``
    addresses it: the response :func:`uacpy.comms.subcarrier_response`
    returns, or a channel estimate.

    Parameters
    ----------
    response : array_like
        Complex (or magnitude) response, one value per subcarrier.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (8, 3.5).
    dynamic_range_dB : float, optional
        Floor (dB) below the peak ``|H|``, where a null subcarrier is drawn.
        Default is None: 120 dB.
    **mpl_kw
        Matplotlib keywords for the response line.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: a subcarrier count passed as ``ax``
        (``plot_subcarriers(channel, 64)``), and input or a keyword
        matplotlib cannot take, leaving no figure.

    See Also
    --------
    uacpy.comms.subcarrier_response : The response drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_subcarriers(np.array([1.0, 0.5, 0.25, 1.0 + 0j]))
    >>> ax.get_xlabel()
    'Subcarrier index'
    >>> plt.close(fig)
    """
    if isinstance(ax, (int, np.integer)) and not isinstance(ax, bool):
        raise ConfigurationError(
            "plot_subcarriers: draws a per-subcarrier response it is handed, "
            f"not a channel and a subcarrier count (got {int(ax)} where the "
            "axes go).",
            remediation="Compute it first: plot_subcarriers("
                        "uacpy.comms.subcarrier_response(channel, "
                        "n_subcarriers)).")
    _require_nonempty('plot_subcarriers', response=response)
    H = np.asarray(response).ravel()
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    ax.plot(np.arange(H.size),
            _floored_dB(H, dynamic_range_dB=dynamic_range_dB,
                        who='plot_subcarriers'), **mpl_kw)
    ax.set_xlabel("Subcarrier index")
    ax.set_ylabel(_VALUE_LABELS['level'])
    ax.set_title(_title_or(title, "OFDM subcarrier response"))
    ax.grid(alpha=0.3)
    if own_fig:
        # Lay the plotter's own figure out around its labels, as
        # plot_sync_metric does on the same (8, 3.5) default: the x label
        # otherwise ends below the canvas.
        fig.tight_layout()
    return fig, ax


#: The margin an I/Q plane keeps past its outermost point, as a fraction of
#: that point's distance from the axes' centre: matplotlib's own 5 % of a
#: symmetric span, so a symmetric constellation keeps the limits autoscale
#: gave it (uacpy guidance).
_IQ_MARGIN = 0.10


def _iq_axes(ax) -> None:
    """Furnish an I/Q plane: square limits centred on the origin and
    holding everything drawn, zero lines, equal aspect, grid, axis names.

    Square and centred: a real-only constellation (BPSK) would otherwise
    keep the y-range of its imaginary rounding (±1e-16), a plane flattened
    to a strip at equal aspect with its points out of sight."""
    drawn = ax.dataLim
    corners = np.abs([drawn.x0, drawn.x1, drawn.y0, drawn.y1])
    corners = corners[np.isfinite(corners)]
    half = float(corners.max()) if corners.size else 0.0
    half = (1.0 + _IQ_MARGIN) * half if half > 0.0 else 1.0
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("In-phase")
    ax.set_ylabel("Quadrature")


@typed_plot_error
def plot_received_symbols(symbols, ax=None, *, ideal=None, title=None,
                          figsize=(5, 5), **mpl_kw):
    """Scatter received symbols on the I/Q plane, the ideal constellation over them.

    Parameters
    ----------
    symbols : array_like
        Received complex symbols.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    ideal : array_like, optional
        The constellation, overlaid as crosses. Default is None.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (5, 5).
    **mpl_kw
        Matplotlib keywords for the scatter, over ``s=6`` and ``alpha=0.4``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: input or a keyword matplotlib cannot take, leaving
        no figure.

    See Also
    --------
    uacpy.plot.plot_constellation : The ideal points with their bits.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> qpsk = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2)
    >>> fig, ax = uacpy.plot.plot_received_symbols(1.1 * qpsk, ideal=qpsk)
    >>> len(ax.collections)
    2
    >>> plt.close(fig)
    """
    _require_nonempty('plot_received_symbols', symbols=symbols)
    s = np.asarray(symbols, dtype=complex).ravel()
    fig, ax = fig_ax(ax, figsize)
    mpl_kw.setdefault("s", 6)
    mpl_kw.setdefault("alpha", 0.4)
    ax.scatter(s.real, s.imag, **mpl_kw)
    if ideal is not None:
        ideal = np.asarray(ideal, dtype=complex).ravel()
        ax.scatter(ideal.real, ideal.imag, marker="x", s=80, color="k",
                   zorder=5, label="ideal")
        ax.legend()
    _iq_axes(ax)
    ax.set_title(_title_or(title, "Constellation"))
    return fig, ax


@typed_plot_error
def plot_constellation(constellation, ax=None, *, scheme="", annotate=True,
                       title=None, figsize=(5, 5), **mpl_kw):
    """Plot an ideal Gray-labelled constellation, each point with its bits.

    Parameters
    ----------
    constellation : array_like
        The constellation points, indexed by bit label.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    scheme : str, optional
        Scheme name for the default title. Default is ``''``.
    annotate : bool, optional
        Label each point with its bits. Default is True.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (5, 5).
    **mpl_kw
        Matplotlib keywords for the points.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        Without a code: input or a keyword matplotlib cannot take, leaving
        no figure.

    See Also
    --------
    uacpy.plot.plot_received_symbols : Received symbols against it.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> qpsk = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2)
    >>> fig, ax = uacpy.plot.plot_constellation(qpsk, scheme='QPSK')
    >>> ax.get_title(), len(ax.texts)
    ('QPSK constellation', 4)
    >>> plt.close(fig)
    """
    _require_nonempty('plot_constellation', constellation=constellation)
    c = np.asarray(constellation, dtype=complex)
    own_fig = ax is None
    fig, ax = fig_ax(ax, figsize)
    ax.scatter(c.real, c.imag, marker="o", s=60, **mpl_kw)
    if annotate and len(c) >= 2:
        bps = int(np.ceil(np.log2(len(c))))
        # Each label sits to the right of its point, except on the rightmost
        # column, whose labels go to its left: to their right is the spine.
        span = float(np.ptp(c.real)) or 1.0
        rightmost = np.isclose(c.real, c.real.max(), rtol=0.0,
                               atol=1e-6 * span)
        for label, pt in enumerate(c):
            ax.annotate(format(label, f"0{bps}b"), (pt.real, pt.imag),
                        textcoords="offset points",
                        xytext=(-6, 4) if rightmost[label] else (6, 4),
                        ha='right' if rightmost[label] else 'left',
                        fontsize='small')
    _iq_axes(ax)
    ax.set_title(_title_or(title, f"{scheme} constellation".strip()))
    if own_fig:
        # Lay the plotter's own figure out around its labels: four-digit tick
        # labels need more left margin than the square panel's default.
        fig.tight_layout()
    return fig, ax


@typed_plot_error
def plot_eye_diagram(signal, sps, ax=None, *, n_symbols=2,
                     title=None, figsize=(7, 4), **mpl_kw):
    """Draw an eye diagram: the real signal in overlaid windows of ``n_symbols`` symbols.

    Parameters
    ----------
    signal : array_like
        The sampled signal; its real part is drawn.
    sps : int
        Samples per symbol, as ``pulse_shape`` and ``symbol_sync`` take it.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    n_symbols : int, optional
        Symbols per overlaid window. Default is 2.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 4).
    **mpl_kw
        Matplotlib keywords for every trace.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    ax : matplotlib.axes.Axes
        The axes.

    Raises
    ------
    ConfigurationError
        ``count.not_whole`` (``sps`` or ``n_symbols`` not a whole number, at
        least 1); without a code: input or a keyword matplotlib cannot take,
        leaving no figure.

    See Also
    --------
    uacpy.plot.plot_received_symbols : The symbols after sampling.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_eye_diagram(np.sin(np.arange(64) * np.pi / 4), 8)
    >>> len(ax.lines)
    7
    >>> plt.close(fig)
    """
    _require_nonempty('plot_eye_diagram', signal=signal)
    x = np.real(np.asarray(signal)).ravel()
    # int() would draw sps=2.5 at 2 in silence, and 0 divides by zero below.
    sps = require_whole_count(sps, 'plot_eye_diagram', 'sps',
                              'samples per symbol')
    n_symbols = require_whole_count(n_symbols, 'plot_eye_diagram',
                                    'n_symbols', 'symbols')
    span = sps * n_symbols
    fig, ax = fig_ax(ax, figsize)
    mpl_kw.setdefault("color", "#1f77b4")
    mpl_kw.setdefault("alpha", 0.15)
    mpl_kw.setdefault("lw", 0.7)
    t = np.arange(span) / sps
    # Floor division keeps n <= 0 for signals shorter than one window.
    n = (x.size - span) // sps + 1
    for k in range(max(n, 0)):
        ax.plot(t, x[k * sps: k * sps + span], **mpl_kw)
    ax.set_xlabel("Symbol intervals")
    ax.set_ylabel("Amplitude")
    ax.set_title(_title_or(title, "Eye diagram"))
    ax.grid(alpha=0.3)
    return fig, ax


#: The ``gid`` of a measured BER line (its points and its 1/n_bits carets)
#: and of a theory line, so the axis rule reads every curve already on the
#: axes, not only the one being drawn.
_MEASURED_BER_GID = 'uacpy-ber-measured'
_THEORY_BER_GID = 'uacpy-ber-theory'


def _bound_ber_axis(ax) -> None:
    """Rescale the BER axis to everything on ``ax``, its top at most 1 (a
    rate above 1 is not a value; the log axis' own margin over a theory
    curve many decades deep reaches 10¹); with a theory line on it, stop
    the axis one decade below the lowest rate any measured line on ``ax``
    resolved (its lowest BER, or a 1/n_bits caret). Reading every measured
    line, not the last one drawn, keeps a second curve from clipping the
    first."""
    ax.relim()
    ax.autoscale(enable=True, axis='y')
    ax.autoscale_view(scalex=False)
    if ax.get_ylim()[1] > 1.0:
        ax.set_ylim(top=1.0)
    if not any(line.get_gid() == _THEORY_BER_GID for line in ax.lines):
        return
    measured = [np.asarray(line.get_ydata(), dtype=float)
                for line in ax.lines if line.get_gid() == _MEASURED_BER_GID]
    rates = np.concatenate(measured) if measured else np.array([])
    rates = rates[np.isfinite(rates) & (rates > 0.0)]
    if rates.size:
        bottom = float(rates.min()) * 10.0 ** -_BER_AXIS_DECADES_BELOW
        ax.set_ylim(bottom=max(ax.get_ylim()[0], bottom))


@typed_plot_error
def plot_ber_curve(ebn0_dB, ber_measured=None, ax=None, *, label=None,
                   n_bits=None, title=None, figsize=(7, 5), **mpl_kw):
    """Plot bit error rate against Eb/N0 on a log axis: a measured curve, or a theory curve dashed.

    A BerCurve (``ber_sweep``), its arrays, or a BerTheory
    (``ber_theory_curve``); ``ax`` overlays them. A point with no error
    measured no rate: marked as a caret at ``1/n_bits`` given ``n_bits``,
    else left out. Beside a theory curve the axis stops a decade under the
    lowest measured rate.

    Parameters
    ----------
    ebn0_dB : BerCurve, BerTheory or array_like
        The curve, or the Eb/N0 (dB) of each measured point.
    ber_measured : array_like, optional
        Measured bit error rate at each point, with array input. Default is
        None.
    ax : matplotlib.axes.Axes, optional
        Target axes. Default is None: a new figure.
    label : str, optional
        Legend label. Default is None: a BerCurve's scheme and link
        (``'qpsk, channel, DFE'``), ``'qpsk theory'``, or ``'measured'``.
    n_bits : int or array_like, optional
        Bits sent per point, to mark error-free points. Default is None: a
        BerCurve's own.
    title : str, optional
        Axes title, ``''`` for none. Default is None: automatic.
    figsize : (float, float), optional
        New figure size (inches). Default is (7, 5).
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
        Without a code: ``n_bits`` with a BerTheory, neither a curve nor
        both arrays, and input or a keyword matplotlib cannot take, leaving
        no figure.

    Warns
    -----
    FallbackWarning
        Error-free points without ``n_bits``: not drawn.

    See Also
    --------
    uacpy.comms.ber_sweep : A measured curve.
    uacpy.comms.ber_theory_curve : The theory to compare.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import uacpy
    >>> fig, ax = uacpy.plot.plot_ber_curve(np.array([0.0, 4.0, 8.0]),
    ...                                     np.array([0.08, 0.01, 2e-4]))
    >>> ax.get_yscale()
    'log'
    >>> plt.close(fig)
    """
    given = ebn0_dB
    _unpacked = _carrier_or_arrays(
        ebn0_dB, (ber_measured,), count=2, who="plot_ber_curve",
        carrier=(('BerCurve', 'BerTheory'), ('ebn0_dB', 'ber')),
        fields=('ebn0_dB', 'ber_measured'))
    is_theory = _unpacked is not None and 'BerTheory' in {
        klass.__name__ for klass in type(given).__mro__}
    if is_theory:
        theory = _unpacked
        if n_bits is not None:
            raise ConfigurationError(
                "plot_ber_curve: n_bits= marks the error-free points of a "
                "measured curve; a BerTheory is computed, not counted.",
                remediation="Drop n_bits=, or pass it with the measured "
                            "curve.")
        _require_nonempty('plot_ber_curve', ebn0_dB=theory[0], ber=theory[1])
        fig, ax = fig_ax(ax, figsize)
        mpl_kw.setdefault('color', 'k')
        mpl_kw.setdefault('linestyle', '--')
        ax.semilogy(np.asarray(theory[0], dtype=float),
                    np.asarray(theory[1], dtype=float),
                    label=f"{given.scheme} theory" if label is None else label,
                    gid=_THEORY_BER_GID, **mpl_kw)
    else:
        if _unpacked is not None:
            ebn0_dB, ber_measured = _unpacked
            if n_bits is None:
                n_bits = getattr(given, 'n_bits', None)
            if label is None:
                label = _ber_curve_label(given)
        elif ber_measured is None:
            raise ConfigurationError(
                "plot_ber_curve: pass both arrays, plot_ber_curve(ebn0_dB, "
                "ber_measured), or one curve, plot_ber_curve(ber_sweep(...)) "
                "or plot_ber_curve(comms.ber_theory_curve(scheme, ebn0_dB)).")
        _require_nonempty('plot_ber_curve', ebn0_dB=ebn0_dB,
                          ber_measured=ber_measured)
        ebn0 = np.atleast_1d(np.asarray(ebn0_dB, dtype=float))
        ber = np.atleast_1d(np.asarray(ber_measured, dtype=float))
        label = 'measured' if label is None else label
        fig, ax = fig_ax(ax, figsize)
        mpl_kw.setdefault("marker", "o")
        error_free = ber == 0.0
        line, = ax.semilogy(ebn0[~error_free], ber[~error_free], label=label,
                            gid=_MEASURED_BER_GID, **mpl_kw)
        if np.any(error_free):
            if n_bits is None:
                _plot_warn(
                    f"plot_ber_curve: {int(error_free.sum())} point(s) have "
                    f"zero errors, which measure no BER, and are not drawn. "
                    f"Pass n_bits= (bits sent per point) to mark each at the "
                    f"1/n_bits the run could resolve.", FallbackWarning)
            else:
                floor = 1.0 / np.broadcast_to(
                    np.asarray(n_bits, dtype=float), ber.shape)[error_free]
                ax.semilogy(ebn0[error_free], floor, linestyle="none",
                            marker="v", color=line.get_color(),
                            markerfacecolor="none", gid=_MEASURED_BER_GID,
                            label=f"{label}: no errors (1/n_bits)")
    _bound_ber_axis(ax)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("BER")
    ax.set_title(_title_or(title, "Bit error rate"))
    ax.grid(which="both", alpha=0.3)
    ax.legend()
    return fig, ax
