"""Figures for ``docs/guide/source-receiver.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy.models import Bellhop, Kraken, RAM
from uacpy.plot import compare

# Write into docs/guide/figures/ rather than docs/models/figures/.
GUIDE = True


def geometry():
    """The source and the receiver grid drawn over the environment."""
    env, source, _ = shallow_water()
    grid = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 50),
                          ranges=np.linspace(100.0, 5000.0, 100))
    array = uacpy.Receiver(depths=np.linspace(10.0, 90.0, 9), ranges=3000.0)

    model = Bellhop(n_beams=3000)
    print(model.run(env, source, grid).data.shape)     # (50, 100)
    print(model.run(env, source, array).data.shape)    # (9, 1)
    env.plot(source=source, receiver=grid)
    return plt.gcf()


def beam_pattern():
    """A 30° beam aimed 10° down; the page's loss map of it draws a figure of
    its own."""
    env, _, _ = shallow_water()
    grid = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 50),
                          ranges=np.linspace(100.0, 5000.0, 100))
    model = Bellhop(n_beams=3000)
    angles = np.linspace(-90.0, 90.0, 181)
    levels = np.where(np.abs(angles - 10.0) < 15.0, 0.0, -30.0)   # a 30° beam, 10° down
    beamed = uacpy.Source(depths=25.0, frequencies=200.0,
                          beam_pattern=np.column_stack([angles, levels]))
    beamed.plot_beam_pattern()
    fig = plt.gcf()
    model.run(env, beamed, grid).plot(env=env, source=beamed)
    return fig


def below_the_domain():
    """A receiver under the seabed is accepted; the answer is model-specific."""
    env, source, _ = shallow_water()
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 160.0, 160),
                              ranges=3000.0)

    cuts = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for model in (Bellhop(n_beams=4000), Kraken(), RAM()):
            cuts[model.model_name] = model.run(env, source,
                                               receiver).isel(range=0)

    fig, ax = compare(list(cuts.values()), list(cuts), figsize=(6.6, 5.6),
                      lw=1.3)
    ax.axhline(env.depth, color='saddlebrown', lw=2.0)
    ax.text(0.985, env.depth - 2.0, 'seabed, 100 m',
            transform=ax.get_yaxis_transform(), color='saddlebrown',
            fontsize=9, va='bottom', ha='right')
    ax.legend(fontsize=9)
    ax.set_title('Receivers below the seabed, 200 Hz at 3 km\n'
                 '(a source down there raises InvalidDepthError instead)',
                 fontweight='bold', fontsize=11)
    fig.tight_layout()
    return fig


FIGURES = {
    'srcrcv_geometry': geometry,
    'srcrcv_beam_pattern': beam_pattern,
    'srcrcv_below_domain': below_the_domain,
}
