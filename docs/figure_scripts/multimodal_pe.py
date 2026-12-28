"""Figures for ``docs/reference/models/multimodal_pe.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import numpy as np

from figure_scripts._common import WIDE

import uacpy
from uacpy.models import MultimodalPE


def tl_field():
    """Coherent TL of a directional source up a layered slope."""
    angles = np.linspace(-90.0, 90.0, 181)
    level = 20 * np.log10(np.exp(-((angles - 10.0) / 15.0)**2) + 1e-3)
    rock = uacpy.BoundaryProperties(sound_speed=2200.0, density=2.2,
                                    attenuation=0.2)
    env = uacpy.Environment(
        bathymetry=[(0.0, 200.0), (8000.0, 80.0)],
        ssp=[(0.0, 1500.0), (200.0, 1485.0)],
        bottom=uacpy.SeabedColumn(
            layers=[uacpy.SedimentLayer(thickness=20.0, sound_speed=1600.0,
                                        density=1.7, attenuation=0.5)],
            halfspace=rock),
    )
    source = uacpy.Source(depths=50.0, frequencies=100.0,
                          beam_pattern=np.column_stack([angles, level]))
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 219.0, 110),
                              ranges=np.linspace(50.0, 8000.0, 260))
    tl = MultimodalPE().run(env, source, receiver)
    fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                      title='MultimodalPE — source aimed 10° down, 100 Hz')
    return fig


FIGURES = {
    'multimodal_pe_tl': tl_field,
}
