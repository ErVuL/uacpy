"""Figures for ``docs/guide/plotting.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations

import contextlib
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy.acoustic_signal import lfm_chirp, spectrogram, welch
from uacpy.metrics import tl_difference
from uacpy.plot import shared_colorbar
from uacpy.models import Bellhop, Kraken, RunMode

GUIDE = True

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


def field_values():
    """A pressure map drawn as |p|; the page's two cuts draw figures of their
    own."""
    env, source, receiver = shallow_water()
    tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
    pressure = Bellhop(n_beams=3000).run(env, source, receiver)
    pressure.plot(env=env, value='magnitude')   # |p| rather than TL
    fig = plt.gcf()
    pressure.at(depth=60.0).plot()              # one depth: TL against range
    tl.at(range=3000.0).plot()                  # one range: TL against depth
    return fig


def _overlay_run():
    """The 60 m receiver grid of the overlays section and its Bellhop map,
    which the sections after it on the page go on using."""
    env, source, _ = shallow_water()
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 60.0, 80),
                              ranges=np.linspace(50.0, 5000.0, 250))
    tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
    return env, source, receiver, tl


def colour_scale():
    """Two engines' maps on one colour window, with one colour bar."""
    env, source, receiver, tl = _overlay_run()
    kraken = Kraken().run(env, source, receiver).to_dB()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    tl.plot(env=env, ax=axes[0], vmin=40.0, vmax=90.0, show_colorbar=False,
            title='Bellhop')
    kraken.plot(env=env, ax=axes[1], vmin=40.0, vmax=90.0, show_colorbar=False,
                title='Kraken')
    shared_colorbar(fig, axes, label='TL (dB)')
    return fig


def model_difference():
    """The Bellhop - Kraken difference map, the last of the page's three
    comparison figures."""
    env, source, receiver, tl = _overlay_run()
    kraken = Kraken().run(env, source, receiver).to_dB()
    uacpy.plot.compare([tl.at(depth=40.0), kraken.at(depth=40.0)],
                       labels=['Bellhop', 'Kraken'])
    uacpy.plot.compare_models([tl, kraken], labels=['Bellhop', 'Kraken'],
                              env=env)
    uacpy.plot.plot_field_difference(tl_difference(tl, kraken), env=env)
    return plt.gcf()


def composition():
    """A profile and a loss map laid out in one figure."""
    env, source, receiver, tl = _overlay_run()
    fig, (ax_ssp, ax_tl) = plt.subplots(1, 2, figsize=(11.0, 4.0),
                                        width_ratios=(1, 3))
    env.ssp.plot(ax=ax_ssp)
    tl.plot(env=env, source=source, ax=ax_tl)
    ax_tl.axhline(40.0, color='white', lw=1.0, ls='--')
    # The page's own save, done in a scratch directory so that regenerating
    # the figures leaves no file behind.
    with tempfile.TemporaryDirectory() as scratch, contextlib.chdir(scratch):
        fig.savefig('tl_and_profile.png')
    return fig


def array_plots():
    """A chirp drawn by the three free plotters for arrays."""
    sample_rate = 4000.0
    chirp = lfm_chirp(150.0, 450.0, 0.5, sample_rate=sample_rate)
    f_s, t_s, S = spectrogram(chirp, sample_rate, nperseg=256)
    f_p, P = welch(chirp, sample_rate, nperseg=1024)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.6))
    uacpy.plot.plot_waveform(chirp, sample_rate, axes[0], time_unit='ms')
    uacpy.plot.plot_spectrogram(f_s, t_s, S, ax=axes[1], freq_max=800.0)
    uacpy.plot.plot_psd(f_p, P, ax=axes[2])
    fig.tight_layout()
    return fig


def vector_field():
    """A tone's particle velocity as arrows over its level; the page's
    intensity plot draws a figure of its own."""
    env, _, _ = shallow_water()
    wavelength = 1490.0 / 50.0
    tone = uacpy.Source(depths=25.0, frequencies=50.0)
    display = uacpy.Receiver(depths=np.arange(3.0, 98.0, 3.0),
                             ranges=np.arange(300.0, 1500.0, wavelength / 4))
    grid = display.with_gradient_stencil(depth_spacing=wavelength / 50,
                                         range_spacing=wavelength / 50)
    model = Kraken()
    vf = model.run(env, tone, grid).particle_velocity(
        model.projected_environment(env, tone, grid), receiver=display)
    vf.plot(env=env)                            # arrows at phase 0, over |v|
    fig = plt.gcf()
    vf.intensity().plot(env=env)                # the power flow
    return fig


FIGURES = {
    'plot_dispatch': dispatch,
    'plot_overlays': overlays,
    'plot_field_values': field_values,
    'plot_colour_scale': colour_scale,
    'plot_model_difference': model_difference,
    'plot_composition': composition,
    'plot_arrays': array_plots,
    'plot_vector_field': vector_field,
}
