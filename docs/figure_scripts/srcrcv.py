"""Figures for ``docs/guide/source-receiver.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.
"""

from __future__ import annotations

import warnings

import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy.models import Bellhop, Kraken, RAM
from uacpy.plot import compare

# Write into docs/guide/figures/ rather than docs/models/figures/.
GUIDE = True


def below_the_domain():
    """A receiver under the seabed is accepted; the answer is model-specific."""
    env, source, _ = shallow_water()
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 160.0, 160),
                              ranges=3000.0)

    cuts = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for model in (Bellhop(n_beams=4000), Kraken(), RAM()):
            cuts[model.model_name] = model.run(env, source,
                                               receiver).isel(range=0)

    fig, ax = compare(list(cuts.values()), list(cuts), figsize=(6.6, 5.6),
                      lw=1.3)
    ax.axhline(env.depth, color='saddlebrown', lw=2.0)
    ax.text(0.985, env.depth - 2.0, 'seabed, 100 m',
            transform=ax.get_yaxis_transform(), color='saddlebrown',
            fontsize=9, va='bottom', ha='right')
    ax.legend(fontsize=9)
    ax.set_title('Receivers below the seabed, 200 Hz at 3 km\n'
                 '(a source down there raises InvalidDepthError instead)',
                 fontweight='bold', fontsize=11)
    fig.tight_layout()
    return fig


FIGURES = {
    'srcrcv_below_domain': below_the_domain,
}
