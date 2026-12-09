"""Figures for ``docs/reference/models/oases.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import numpy as np

from figure_scripts._common import SQUARE

import uacpy
from uacpy.models import OASN


def elastic_stack():
    """The shared ``layered_elastic`` seabed with its shear speeds kept
    (``layered_elastic()`` builds the same stack fluid, ``elastic=False``).
    """
    return uacpy.Environment(
        name='Sand over granite (elastic)',
        bathymetry=100.0,
        ssp=[(0.0, 1500.0), (100.0, 1490.0)],
        bottom=uacpy.SeabedColumn.from_presets(
            layers=[('sand', 8.0)], halfspace='granite', elastic=True,
        ),
    )


def oasn_covariance():
    """Surface-generated noise as seen by a 24-element vertical array."""
    env = elastic_stack()
    source = uacpy.Source(depths=40.0, frequencies=100.0)
    array = uacpy.Receiver(depths=np.linspace(20.0, 90.0, 24), ranges=0.0)

    cov = OASN(surface_noise_level_dB=60.0,
               white_noise_level_dB=20.0).compute_covariance(env, source, array)
    fig, ax = cov.plot(figsize=SQUARE,
                       title='OASN — surface-noise |C|, 24-element VLA')
    return fig


FIGURES = {
    'oases_oasn_covariance': oasn_covariance,
}
