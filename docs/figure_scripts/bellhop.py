"""Figures for ``docs/reference/models/bellhop.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations



from figure_scripts._common import WIDE, shallow_water

import uacpy
from uacpy.models import Bellhop, RunMode


def tl_field():
    """Coherent TL over the shallow-water channel, with the seabed drawn."""
    env, source, receiver = shallow_water()
    tl = Bellhop(n_beams=3000).run(
        env, source, receiver, run_mode=RunMode.COHERENT_TL)
    fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                      title='Bellhop — coherent transmission loss, 200 Hz')
    return fig


def ray_fan():
    """A ray fan coloured by boundary interaction."""
    env, source, receiver = shallow_water()
    rays = Bellhop(n_beams=41, launch_angles_deg=(-20.0, 20.0)).run(
        env, source, receiver, run_mode=RunMode.RAYS)
    fig, ax = rays.plot(env=env, show_receivers=False, figsize=WIDE,
                        title='Bellhop — ray fan, launch_angles_deg=(-20°, +20°)')
    return fig


def arrivals():
    """The impulse structure at that receiver: amplitude vs delay."""
    env, source, _ = shallow_water()
    point = uacpy.Receiver(depths=60.0, ranges=3000.0)
    arr = Bellhop(n_beams=4000, launch_angles_deg=(-45.0, 45.0)).run(
        env, source, point, run_mode=RunMode.ARRIVALS)
    fig, ax = arr.plot(figsize=WIDE,
                       title='Bellhop — arrivals at (3 km, 60 m)')
    return fig


FIGURES = {
    'bellhop_tl': tl_field,
    'bellhop_rays': ray_fan,
    'bellhop_arrivals': arrivals,
}
