"""Figures for ``docs/reference/models/star.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import numpy as np

from figure_scripts._common import WIDE

import uacpy
from uacpy.models import STAR


def tl_field():
    """Coherent TL under a wavy sea surface, in front of a rock step."""
    rock = uacpy.BoundaryProperties(sound_speed=3000.0, density=2.2,
                                    attenuation=0.1, shear_speed=1700.0,
                                    shear_attenuation=0.2)
    x = np.linspace(0.0, 4000.0, 401)
    env = uacpy.Environment(
        bathymetry=[(0.0, 200.0), (2500.0, 160.0), (2510.0, 70.0),
                    (4000.0, 70.0)],
        altimetry=np.column_stack([x, 2.0 * np.sin(2 * np.pi * x / 150.0)]),
        ssp=[(0.0, 1500.0), (200.0, 1485.0)],
        bottom=uacpy.SeabedColumn(
            layers=[uacpy.SedimentLayer(thickness=15.0, sound_speed=1650.0,
                                        density=1.7, attenuation=0.5)],
            halfspace=rock),
    )
    source = uacpy.Source(depths=100.0, frequencies=50.0)
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 219.0, 110),
                              ranges=np.linspace(20.0, 4000.0, 400))
    tl = STAR().run(env, source, receiver)
    fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                      title='STAR — wavy surface and rock step, 50 Hz')
    return fig


FIGURES = {
    'star_tl': tl_field,
}
