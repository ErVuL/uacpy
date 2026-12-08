"""Figures for ``docs/reference/models/sparc.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.

SPARC marches a pulse, so every run costs real time. The receivers below are
kept deliberately sparse and the record end is always given through
``run(output_duration=)`` — the auto window (2.5 x the travel time to the
farthest receiver) is far longer than these figures need.
"""

from __future__ import annotations


import numpy as np

from figure_scripts._common import TALL, shallow_water

import uacpy
from uacpy.models import SPARC



def rigid_floor_channel():
    """The shared shallow-water channel with a rigid floor in place of its
    sand half-space: SPARC's deck carries only vacuum and rigid boundaries
    and refuses a half-space, so the seabed is chosen here, explicitly. The
    pulse is centred on 100 Hz, not the channel's 200 Hz: SPARC's cost grows
    as the cube of the band it marches, and the figures read the same.
    """
    env, _, _ = shallow_water()
    env = uacpy.Environment(
        name='Shallow-water channel, rigid floor',
        bathymetry=env.depth, ssp=env.ssp,
        bottom=uacpy.BoundaryProperties(acoustic_type='rigid'),
    )
    source = uacpy.Source(depths=25.0, frequencies=100.0)
    return env, source

def record_section():
    """``output_mode='R'``: a horizontal array, drawn as a record section.

    Traces are scaled by ``sqrt(r)`` to undo cylindrical spreading — the
    standard record-section gain, without which the near traces swamp the
    far ones and the moveout is invisible.
    """
    env, source = rigid_floor_channel()
    array = uacpy.Receiver(depths=50.0, ranges=np.linspace(200.0, 1200.0, 24))
    p = SPARC(n_time_samples=2048).run(env, source, array, output_duration=1.0)

    section = p.at(depth=50.0)
    gained = section.replace(data=section.data * np.sqrt(section.ranges)[:, None])
    fig, ax = gained.plot(
        stacked=True, figsize=TALL,
        title='SPARC — horizontal array at 50 m, gained by √r')
    # km, not m: the stacked view reads a range axis in km, as every
    # other view of a range axis does. The override said metres over
    # ticks reading 0.2 to 1.157 for an array spanning 200 to 1200 m.
    ax.set_ylabel('Range (km, stacked)')
    return fig


FIGURES = {
    'sparc_record_section': record_section,
}
