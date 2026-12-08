"""Figures for ``docs/reference/models/bounce.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations


from figure_scripts._common import WIDE

import uacpy
from uacpy.models import Bounce

# One angular grid for every figure. ``c_high=1e9`` zeroes BOUNCE's minimum
# wavenumber, which is what buys coverage all the way down to 0° grazing; a
# pinned ``rmax`` makes the sample count independent of the receiver.
GRID = dict(c_low=1400.0, c_high=1e9, rmax=10_000.0)

# BOUNCE reads no source or receiver geometry. A Receiver is still required by
# the uniform ``run()`` signature — it is consulted only for ``range_max``,
# which ``rmax`` above has already pinned.

WATER_SPEED = 1500.0


def seabed(bottom):
    """100 m of isovelocity water over ``bottom`` — the one thing that varies."""
    return uacpy.Environment(
        name='Reflection test case',
        bathymetry=100.0,
        ssp=[(0.0, WATER_SPEED), (100.0, WATER_SPEED)],
        bottom=bottom,
    )


def reflection(bottom, frequency=200.0):
    """Plane-wave reflection coefficient of ``bottom`` at ``frequency``."""
    source = uacpy.Source(depths=25.0, frequencies=frequency)
    return Bounce(**GRID).compute_reflection(seabed(bottom), source)


def reflection_coefficient():
    """The canonical one-liner: |R(θ)| and its phase, from ``.plot()``."""
    sand = uacpy.BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1650.0, density=1.9, attenuation=0.0,
    )
    rc = reflection(sand)
    fig, ax = rc.plot(
        show_phase=True, figsize=WIDE,
        title='Bounce — lossless sand half-space, 200 Hz')
    return fig


FIGURES = {
    'bounce_reflection': reflection_coefficient,
}
