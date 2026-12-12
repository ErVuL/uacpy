"""Figures for ``docs/guide/utilities.md``.

A page section marked ``<!-- figure-script: NAME.py -->`` shows a builder's
code, held to it line by line, so a figure cannot drift from its snippet.

The cross-model metric figure runs on :func:`figure_scripts._common.shallow_water`
— the same 100 m channel every model page uses — so the numbers it prints are
comparable with the TL images on those pages.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy import acoustics
from uacpy.metrics import tl_bias, tl_max_error, tl_rmse
from uacpy.models import Bellhop, Kraken, RunMode

# Write into docs/guide/figures/ rather than docs/models/figures/.
GUIDE = True


def cross_model_metrics():
    """Two models on one environment, scored with uacpy.metrics."""
    env, source, receiver = shallow_water()
    window = (1000.0, 5000.0)

    bellhop = Bellhop(n_beams=3000).run(env, source, receiver,
                                        run_mode=RunMode.COHERENT_TL)
    kraken = Kraken().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)

    rmse = tl_rmse(bellhop, kraken, range_window=window)
    bias = tl_bias(bellhop, kraken, range_window=window)
    peak = tl_max_error(bellhop, kraken, range_window=window)

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 9.0), sharex=True, sharey=True)
    bellhop.plot(env=env, ax=axes[0], show_colorbar=True)
    axes[0].set_title('Bellhop — hat beams', fontweight='bold', fontsize=11)
    kraken.plot(env=env, ax=axes[1], show_colorbar=True)
    axes[1].set_title('Kraken — normal modes', fontweight='bold', fontsize=11)

    # The package's own residual panel rather than a hand-rolled pcolormesh:
    # that version's colourbar took matplotlib's default fraction/pad, roughly
    # three times the width plot_field gives its own, so the difference panel
    # came out narrower than the two TL panels it sits under and the ranges
    # did not line up down the column.
    uacpy.metrics.tl_difference(bellhop, kraken).plot(
        ax=axes[2], env=env, vmax=20.0, title='Bellhop − Kraken (dB)')
    axes[2].set_title('Bellhop − Kraken (dB)', fontweight='bold',
                      fontsize=11)
    for ax in axes:
        ax.axvline(window[0] / 1000.0, color='k', linestyle='--', linewidth=1.0)
        if ax is not axes[-1]:
            ax.set_xlabel('')
    axes[2].text(
        0.99, 0.06,
        f'1–5 km:  RMSE {rmse:.1f} dB   bias {bias:+.1f} dB   max {peak:.1f} dB',
        transform=axes[2].transAxes, ha='right', va='bottom', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    fig.suptitle('uacpy.metrics — scoring one model against another',
                 fontweight='bold', fontsize=13)
    fig.tight_layout()
    return fig


def bottom_loss():
    """The reflection coefficient of a sand seabed against grazing angle."""
    print(acoustics.sound_speed_mackenzie(10.0, 35.0, depth=1000.0))
    print(acoustics.density(10.0, 35.0))                   # g/cm³
    print(acoustics.critical_angle_deg(1650.0))            # degrees, grazing
    loss = acoustics.bottom_loss_curve('sand')
    loss.plot()
    print(acoustics.sum_levels_dB(60.0, 60.0))             # two equal levels: +3 dB
    print(acoustics.spl(np.full(1000, 2.0)))               # 2 Pa rms, dB re 1 µPa
    return plt.gcf()


FIGURES = {
    'util_metrics': cross_model_metrics,
    'util_bottom_loss': bottom_loss,
}
