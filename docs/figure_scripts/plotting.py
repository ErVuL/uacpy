"""Figures for ``docs/guide/plotting.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import (deep_water, shallow_water,
                                    source_beam_pattern)

import uacpy
from uacpy.acoustic_signal import lfm_chirp, spectrogram, welch
from uacpy.plot import shared_colorbar
from uacpy.comms import Modulator, awgn, constellation
from uacpy.models import Bellhop, Kraken, RunMode

GUIDE = True

CUT_DEPTH = 60.0        # m — the depth the range cut is taken at
CUT_RANGE = 3000.0      # m — the range the depth cut is taken at


def _time_series():
    """``p(depth, range, time)`` — the field every render branch is drawn from."""
    env, _, _ = shallow_water()
    # A Hann-shaded chirp, as a projector transmits it: the abrupt ends of an
    # unshaded one leave sinc skirts that stay above -40 dB out to 1.5 kHz.
    # Shaded, it is 40 dB down by 87 and 511 Hz, inside the 80-520 Hz band
    # H is computed over, so the band's edges cut nothing.
    _, chirp = lfm_chirp(150.0, 450.0, 0.04, sample_rate=4000.0)
    waveform = chirp * np.hanning(chirp.size)
    source = uacpy.Source(depths=25.0,
                          frequencies=np.arange(80.0, 520.1, 0.5))
    receiver = uacpy.Receiver(depths=CUT_DEPTH,
                              ranges=np.linspace(1000.0, 3000.0, 9))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        H = Bellhop(n_beams=3000).run(env, source, receiver,
                                      run_mode=RunMode.BROADBAND)
    # Δf = 0.5 Hz makes the record 1/Δf = 2 s long; opened at 0.5 s it holds
    # every arrival, from the first at 1 km (0.67 s) to the 3 km tail (2.29 s).
    return H.synthesize_time_series(source_waveform=waveform,
                                    sample_rate=4000.0, t_start=0.5)


def dispatch():
    """Carriers and results, one convention: every object has ``.plot()``."""
    env, source, receiver = shallow_water()
    tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
    rays = Bellhop(n_beams=25, launch_angles_deg=(-12.0, 12.0)).run(
        env, source, receiver, run_mode=RunMode.RAYS)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.4))
    env.plot(ax=axes[0][0], title='env.plot()  —  Environment')
    env.ssp.plot(ax=axes[0][1], title='env.ssp.plot()  —  SoundSpeedProfile')
    tl.plot(env=env, ax=axes[1][0], title='tl.plot(env=env)  —  Field')
    rays.plot(env=env, ax=axes[1][1], show_receivers=False, show_legend=False,
              title='rays.plot(env=env)  —  Rays')
    for ax in axes.ravel():
        ax.title.set_fontsize(10)
    fig.suptitle('Carriers and results plot themselves — .plot() everywhere',
                 fontweight='bold', fontsize=13)
    fig.tight_layout()
    # The TL panel's colourbar is taken out of ITS cell alone, so the
    # panel above it (whose speed bars are insets, by design) ended up
    # wider and the same range printed at two x positions. Invisible
    # bars take the identical slice out of the other cells.
    im = axes[1][0].collections[0]
    for ax in (axes[0][0], axes[0][1], axes[1][1]):
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.set_visible(False)
    return fig


def render_branches():
    """One Field, three render branches — chosen from ``coords`` alone.

    ``series`` is ``p(depth, range, time)``. Reducing it to two axes gives a
    heatmap, to one axis a line cut; ``stacked=True`` asks the same two-axis
    field for the waterfall instead.
    """
    series = _time_series()
    panel = series.isel(depth=0)                 # coords {range, time}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    # Constrained layout spaces the heatmap's colorbar with its label, which
    # tight_layout does not: the bar's 'p(t) (Pa)' ran into the next panel's
    # y label.
    fig.set_layout_engine('constrained', wspace=0.12)
    panel.plot(ax=axes[0],
               title="2 axes  →  heatmap")
    panel.at(range=CUT_RANGE).plot(ax=axes[1],
                                   title="1 axis  →  line cut")
    panel.plot(stacked=True, ax=axes[2],
               title="stacked=True  →  offset traces")
    for ax in axes:
        ax.title.set_fontsize(10)
    fig.suptitle('plot_field picks its branch from Field.coords',
                 fontweight='bold', fontsize=13)
    return fig


def heatmap_knobs():
    """The knobs only the 2-D heatmap branch reads."""
    env, source, receiver = deep_water()
    model = Bellhop(n_beams=3000)
    p = model.run(env, source, receiver)
    incoherent = model.run(env, source, receiver,
                           run_mode=RunMode.INCOHERENT_TL)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    p.plot(env=env, ax=axes[0][0],
           title='default — limits fitted to the map')
    p.plot(env=env, ax=axes[0][1], vmin=70.0, vmax=110.0, cmap='viridis',
           title="vmin=70, vmax=110, cmap='viridis'")
    p.plot(env=env, ax=axes[1][0], value='phase',
           title="value='phase' — twilight, ±π")
    incoherent.plot(env=env, ax=axes[1][1], contours=(80.0, 90.0, 100.0),
                    title='contours=(80, 90, 100) — on the incoherent run')
    for ax in axes.ravel():
        ax.title.set_fontsize(10)
    fig.suptitle('vmin / vmax / cmap / contours / show_colorbar — '
                 'heatmap only', fontweight='bold', fontsize=13)
    fig.tight_layout()
    return fig


def overlays():
    """What ``env=``, ``source=`` and ``receiver=`` add to a cross-section.

    The receiver grid stops at 60 m in a 100 m channel, so the bare plot spans
    only the data. ``env=`` extends the depth axis past the seafloor and draws
    it; ``source=`` puts the source back at ``r = 0``, off the data grid.
    """
    env, source, _ = shallow_water()
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 60.0, 80),
                              ranges=np.linspace(50.0, 5000.0, 250))
    tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 9.0))
    tl.plot(ax=axes[0], show_colorbar=False,
            title='tl.plot()  —  depth axis spans the receiver grid')
    tl.plot(env=env, ax=axes[1], show_colorbar=False,
            title='tl.plot(env=env)  —  seafloor drawn, axis extended')
    tl.plot(env=env, source=source, receiver=receiver, ax=axes[2],
            show_colorbar=False,
            title='+ source=, receiver=  —  the run geometry')
    # Say what the empty band is. `env=` extends the axis to the whole water
    # column while the receiver grid stops at 60 m, so 60-100 m is blank
    # because nothing was ASKED for there -- which is the figure's point, and
    # which an unlabelled white strip reads as missing data instead.
    # get_YaxisTransform: x in axes fraction (centre it), y in DATA (the
    # middle of the blank band). The x-axis transform is the other way round
    # and printed the note at 0.5 km, half of it outside the panel.
    axes[1].text(0.5, 80.0,
                 'blank because the receiver grid stops at 60 m — '
                 'no data was asked for here',
                 transform=axes[1].get_yaxis_transform(),
                 ha='center', va='center', fontsize='small', style='italic',
                 color='0.35')
    for ax in axes:
        ax.title.set_fontsize(10)
    fig.suptitle('A result carries no Environment — overlays are explicit',
                 fontweight='bold', fontsize=12)
    fig.tight_layout()
    # None of the three TL panels drew a bar, so the figure had no colour
    # key at all; the shared bar puts them on one scale.
    shared_colorbar(fig, axes, label='TL (dB)')
    return fig


def tl_scale():
    """One window against a window per map: the same two fields."""
    env_s, src_s, rcv_s = shallow_water()
    env_d, src_d, rcv_d = deep_water()
    shallow = Bellhop(n_beams=3000).run(env_s, src_s, rcv_s).to_dB()
    deep = Bellhop(n_beams=3000).run(env_d, src_d, rcv_d).to_dB()

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6))
    for col, (field, env, name) in enumerate(
            [(shallow, env_s, 'Shallow, 200 Hz, 5 km'),
             (deep, env_d, 'Deep (Munk), 50 Hz, 100 km')]):
        field.plot(env=env, ax=axes[0][col], vmin=20.0, vmax=120.0,
                   title=f'{name} — one window, vmin=20, vmax=120')
        field.plot(env=env, ax=axes[1][col],
                   title=f'{name} — default, fitted to the map')
    for ax in axes.ravel():
        ax.title.set_fontsize(10)
    fig.suptitle('Top: one window (vmin=20, vmax=120), the panels are '
                 'comparable.  Bottom: the default fits each map and hides a '
                 '~28 dB level difference.',
                 fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig


def composition():
    """A figure built by hand: carrier, result and overlay share one canvas."""
    env, source, receiver = shallow_water()
    bellhop = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
    kraken = Kraken().run(env, source, receiver).to_dB()

    fig = plt.figure(figsize=(11.0, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.2],
                          hspace=0.38, wspace=0.24)

    env.ssp.plot(ax=fig.add_subplot(gs[:, 0]), title='env.ssp.plot()')
    ax_tl = fig.add_subplot(gs[0, 1])
    bellhop.plot(env=env, source=source, ax=ax_tl, title='Bellhop TL')
    ax_tl.axhline(CUT_DEPTH, color='white', lw=1.2, ls='--')

    ax_cut = fig.add_subplot(gs[1, 1])
    uacpy.plot.compare(
        [bellhop.at(depth=CUT_DEPTH), kraken.at(depth=CUT_DEPTH)],
        labels=['Bellhop', 'Kraken'], ax=ax_cut,
        title=f'compare() — TL at {CUT_DEPTH:g} m')
    for ax in fig.axes:
        ax.title.set_fontsize(10)
    fig.suptitle('ax= composes: every plotter draws into axes you own',
                 fontweight='bold', fontsize=13)
    # The cut below the map is the map's own row at CUT_DEPTH, so their range
    # axes have to line up -- and the TL colourbar was taken out of the map's
    # width alone. This figure lays itself out with an explicit gridspec and
    # never calls tight_layout, so the invisible-bar trick the other composites
    # use does not equalise here (a real bar also reserves room for its ticks
    # and label; an empty one does not). Copy the map's x-extent onto the cut.
    fig.canvas.draw()
    b_map, b_cut = ax_tl.get_position(), ax_cut.get_position()
    ax_cut.set_position([b_map.x0, b_cut.y0, b_map.width, b_cut.height])
    return fig


def dsp_plotters():
    """The free plotters: arrays in, no uacpy object required."""
    rng = np.random.default_rng(0)
    sample_rate = 4000.0
    trace = _time_series().isel(depth=0).at(range=1000.0)
    # Model pressure is referenced to a unit source at 1 m; scale it to a
    # 170 dB re 1 µPa² m² projector so the dB axes read physically.
    p_t = 316.0 * np.asarray(trace.data, dtype=float)

    # detrend=False on both: the synthesised pressure has no DC to remove,
    # and taking each segment's mean off a segment holding part of the
    # pulse leaves a Hann-shaped residue in the lowest bins.
    f_s, t_s, S = spectrogram(p_t, sample_rate, nperseg=256, detrend=False)
    t_s = t_s + float(trace.coords['time'][0])   # from the record's own start
    f_p, P = welch(p_t, sample_rate, nperseg=1024, detrend=False)

    mod = Modulator('16qam')
    bits = rng.integers(0, 2, size=4 * 600)
    symbols = awgn(mod.modulate(bits), 18.0, rng=rng)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    uacpy.plot.plot_spectrogram(f_s, t_s, S, ax=axes[0][0], vmin=30, vmax=85,
                                freq_max=800.0,
                                title='plot_spectrogram — chirp at 1 km')
    uacpy.plot.plot_psd(f_p, P, ax=axes[0][1], ymin=0, ymax=80,
                        title='plot_psd — same trace')
    uacpy.plot.plot_constellation(constellation('16qam'), ax=axes[1][0],
                                  scheme='16qam',
                                  title='plot_constellation — 16-QAM map')
    uacpy.plot.plot_received_symbols(symbols, ax=axes[1][1],
                                     ideal=constellation('16qam'),
                                     title='plot_received_symbols — received, 18 dB SNR')
    for ax in axes.ravel():
        ax.title.set_fontsize(10)
    fig.suptitle('Free plotters take arrays — there is no object to hang '
                 '.plot() on', fontweight='bold', fontsize=13)
    fig.tight_layout()
    return fig


def beam_pattern_views():
    """Two renderings of one table, on the sector a launch fan can reach."""
    # Defined over the horizon-to-horizon fan and no further: past +/-90 a
    # launch traces to negative range, so a table has nothing to say there —
    # and that same fan is the axes, for every pattern. One table across the
    # top row and one across the bottom, so a difference within a row can
    # only be the rendering and a difference down a column only the table.
    steered = source_beam_pattern(np.linspace(-90.0, 90.0, 721),
                                  beamwidth_deg=24.0, tilt_deg=20.0)
    downward = source_beam_pattern(np.linspace(0.0, 90.0, 361),
                                   beamwidth_deg=24.0, tilt_deg=20.0)

    panels = ((steered, dict(), '-90-90° table · polar (default)'),
              (steered, dict(polar=False), '-90-90° table · polar=False'),
              (downward, dict(), '0-90° table · polar'),
              (downward, dict(polar=False), '0-90° table · polar=False'))
    # 2x2 rather than 1x4: a polar panel squeezed into a quarter of the width
    # runs its radial labels into one another.
    fig = plt.figure(figsize=(10.5, 8.6))
    for index, (pattern, kwargs, label) in enumerate(panels):
        projection = None if kwargs.get('polar') is False else 'polar'
        ax = fig.add_subplot(2, 2, index + 1, projection=projection)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            uacpy.plot.plot_beam_pattern(pattern, ax=ax, title=label, **kwargs)
        ax.title.set_fontsize(9)
    # The plotter pads its title clear of the radial labels, which lands it
    # under an unreserved suptitle; rect keeps the top strip for the suptitle.
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.suptitle('plot_beam_pattern — a 24°-wide beam at +20°, two tables in both '
                 'renderings',
                 fontweight='bold', fontsize=13)
    return fig


def _velocity_section():
    """The particle velocity of a 50 Hz tone on a (depth, range) section,
    a quarter wavelength between display cells in range and 3 m in depth,
    each cell on a λ/50 stencil, with the environment Kraken ran on."""
    env, _, _ = shallow_water()
    source = uacpy.Source(depths=25.0, frequencies=50.0)
    wavelength = 1490.0 / 50.0                 # at the slowest water speed
    display = uacpy.Receiver(depths=np.arange(3.0, 98.0, 3.0),
                             ranges=np.arange(300.0, 2100.0, wavelength / 4))
    grid = display.with_gradient_stencil(depth_spacing=wavelength / 50,
                                         range_spacing=wavelength / 50)
    kraken = Kraken()
    p = kraken.run(env, source, grid)
    env_run = kraken.projected_environment(env, source, grid)
    return p.particle_velocity(env_run, receiver=display), env_run


def velocity_levels():
    """Every part of a velocity as a level map, side by side."""
    vf, env_run = _velocity_section()
    fig, _ = uacpy.plot.plot_vector_field(vf, style='levels', env=env_run)
    fig.suptitle("plot_vector_field(vf, style='levels') — the pressure and "
                 "both velocity components", fontweight='bold', fontsize=12)
    return fig


def velocity_arrows():
    """The particle velocity at four instants of its cycle."""
    vf, env_run = _velocity_section()
    near = vf.window(range=(300.0, 900.0))
    fig, _ = uacpy.plot.plot_vector_field(near, phase_deg=(0, 45, 90, 135),
                                          env=env_run)
    fig.suptitle('plot_vector_field(vf, phase_deg=(0, 45, 90, 135)) — '
                 'the motion of the water at four instants',
                 fontweight='bold', fontsize=12)
    return fig


def intensity_maps():
    """Active intensity over its level, and over the TL of its pressure."""
    vf, env_run = _velocity_section()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), layout='constrained')
    uacpy.plot.plot_intensity(vf, ax=axes[0], env=env_run,
                              title="background='level' (default)")
    uacpy.plot.plot_intensity(vf, ax=axes[1], background='tl', env=env_run,
                              title="background='tl'")
    for ax in axes:
        ax.title.set_fontsize(10)
    fig.suptitle('plot_intensity(vf) — where the power flows, 50 Hz',
                 fontweight='bold', fontsize=12)
    return fig


def intensity_streamlines():
    """The intensity averaged over a band, as power-flux streamlines."""
    env, _, _ = shallow_water()
    band = np.arange(100.0, 301.0, 1.0)                    # 1 Hz bins
    source = uacpy.Source(depths=25.0, frequencies=band)
    display = uacpy.Receiver(depths=np.arange(5.0, 96.0, 5.0),
                             ranges=np.arange(250.0, 6001.0, 250.0))
    h = 1490.0 / band[-1] / 50                             # λ/50 at the top
    grid = display.with_gradient_stencil(depth_spacing=h, range_spacing=h)
    # The mesh at the band's foot, 100 Hz, holds a 300 Hz stencil: the count
    # particle_velocity names when the default mesh is too coarse for it.
    kraken = Kraken(n_mesh=1131)
    H = kraken.run(env, source, grid, RunMode.BROADBAND, frequencies=band)
    env_run = kraken.projected_environment(env, source, grid,
                                           RunMode.BROADBAND, frequencies=band)
    iv = H.particle_velocity(env_run, receiver=display).intensity(
        average='band')
    fig, _ = uacpy.plot.plot_intensity(iv, style='streamlines', env=env_run)
    fig.suptitle("plot_intensity(iv, style='streamlines') — "
                 "iv = vf.intensity(average='band'), 100-300 Hz",
                 fontweight='bold', fontsize=12)
    return fig


def vector_traces():
    """A vector sensor's record: its four channels and the particle motion."""
    env, _, _ = shallow_water()
    band = np.arange(100.0, 200.5, 0.5)
    source = uacpy.Source(depths=25.0, frequencies=band)
    sensor = uacpy.Receiver(depths=50.0, ranges=2000.0)
    grid = sensor.with_gradient_stencil(depth_spacing=0.15,
                                        range_spacing=0.15)
    kraken = Kraken(n_mesh=753)              # the count the derivation names
    H = kraken.run(env, source, grid, RunMode.BROADBAND, frequencies=band)
    env_run = kraken.projected_environment(env, source, grid,
                                           RunMode.BROADBAND, frequencies=band)
    vs = H.particle_velocity(env_run, receiver=sensor)
    _, chirp = lfm_chirp(110.0, 190.0, 0.08, sample_rate=2000.0)
    traces = vs.synthesize_time_series(
        source_waveform=chirp * np.hanning(chirp.size), sample_rate=2000.0)
    xyz = traces.to_sensor_axes(bearing_deg=30.0)
    fig, _ = uacpy.plot.plot_vector_traces(xyz.window(time=(1.30, 1.55)),
                                           show_hodograph=True,
                                           figsize=(14.0, 7.0))
    fig.suptitle('plot_vector_traces(xyz, show_hodograph=True) — '
                 'p, v_x, v_y, v_z at 2 km', fontweight='bold', fontsize=12)
    return fig


FIGURES = {
    'plot_dispatch': dispatch,
    'plot_branches': render_branches,
    'plot_heatmap_knobs': heatmap_knobs,
    'plot_overlays': overlays,
    'plot_tl_scale': tl_scale,
    'plot_composition': composition,
    'plot_dsp': dsp_plotters,
    'plot_beam_pattern': beam_pattern_views,
    'plot_velocity_levels': velocity_levels,
    'plot_velocity_arrows': velocity_arrows,
    'plot_intensity_maps': intensity_maps,
    'plot_intensity_streamlines': intensity_streamlines,
    'plot_vector_traces': vector_traces,
}
