"""Figures for ``docs/reference/models/ram.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import numpy as np

from figure_scripts._common import WIDE, shallow_water

import uacpy
from uacpy.models import RAM, RunMode


def tl_field():
    """Coherent TL over the shallow-water channel, with the seabed drawn."""
    env, source, receiver = shallow_water()
    tl = RAM().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
    fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                      title='RAM — coherent transmission loss, 200 Hz')
    return fig


def sloping_shelf():
    """The shelf break: bathymetry the PE marches straight through."""
    shelf = uacpy.Environment(
        bathymetry=[(0.0, 100.0), (8000.0, 120.0), (12000.0, 220.0),
                    (20000.0, 400.0)],
        ssp=[(0.0, 1520.0), (50.0, 1505.0), (200.0, 1490.0), (400.0, 1485.0)],
        bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.9,
                                        attenuation=0.5),
    )
    low = uacpy.Source(depths=50.0, frequencies=100.0)
    section = uacpy.Receiver(depths=np.linspace(1.0, 395.0, 110),
                             ranges=np.linspace(100.0, 20_000.0, 260))
    tl = RAM().run(shelf, low, section, run_mode=RunMode.COHERENT_TL)
    fig, ax = tl.plot(env=shelf, source=low, figsize=WIDE,
                      title='RAM — 100 m shelf falling to 400 m over 20 km, 100 Hz')
    return fig


FIGURES = {
    'ram_tl': tl_field,
    'ram_shelf': sloping_shelf,
}
