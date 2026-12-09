"""Figures for ``docs/reference/models/ram.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations



from figure_scripts._common import WIDE, shallow_water

from uacpy.models import RAM, RunMode


def tl_field():
    """Coherent TL over the shallow-water channel, with the seabed drawn."""
    env, source, receiver = shallow_water()
    tl = RAM().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
    fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                      title='RAM — coherent transmission loss, 200 Hz')
    return fig


FIGURES = {
    'ram_tl': tl_field,
}
