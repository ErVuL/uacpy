"""Figures for ``docs/guide/plotting.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy.plot import shared_colorbar
from uacpy.models import Bellhop, RunMode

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


FIGURES = {
    'plot_dispatch': dispatch,
    'plot_overlays': overlays,
}
