"""Figures for ``docs/reference/models/kraken.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations



from figure_scripts._common import TALL, WIDE, shallow_water

from uacpy.models import Kraken, RunMode


def mode_functions():
    """The first five depth eigenfunctions of the shallow-water channel."""
    env, source, _ = shallow_water()
    modes = Kraken().compute_modes(env, source)
    fig, ax = modes.plot(
        n_modes=5, figsize=TALL,
        title=f'Kraken — mode functions ψ$_m$(z), 200 Hz '
              f'({modes.n_modes} modes)')
    return fig


def tl_field():
    """Coherent TL over the shallow-water channel, with the seabed drawn."""
    env, source, receiver = shallow_water()
    tl = Kraken().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
    fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                      title='Kraken — coherent transmission loss, 200 Hz')
    return fig


FIGURES = {
    'kraken_modes': mode_functions,
    'kraken_tl': tl_field,
}
