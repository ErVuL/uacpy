"""Figures for ``docs/index.md``, the landing page.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import uacpy

# Write into docs/guide/figures/, beside the guides' figures.
GUIDE = True


def quick_start():
    """The quick start: a Pekeris waveguide run by Bellhop."""
    env = uacpy.Environment(
        bathymetry=100.0,                     # flat seabed at 100 m
        ssp=1500.0,                           # isovelocity water, m/s
        bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                        attenuation=0.5),
    )
    source = uacpy.Source(depths=50.0, frequencies=100.0)
    receiver = uacpy.Receiver(depths=np.linspace(0, 100, 101),
                              ranges=np.linspace(100, 10_000, 200))

    field = uacpy.Bellhop().run(env, source, receiver)
    field.plot(env=env, source=source)
    print(field.dB.shape)                     # (101, 200): TL on depth x range
    return plt.gcf()


FIGURES = {
    'quickstart_tl': quick_start,
}
