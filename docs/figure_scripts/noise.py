"""Figures for ``docs/guide/noise.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import uacpy
from uacpy.noise import WenzNoise, apply_weighting, weighted_level

GUIDE = True

# Colours matching uacpy.plot.plot_wenz, so the shaded regime bands on the
# composite figure agree with the component lines they sit under.
REGIME_COLOURS = {'turbulence': 'purple', 'shipping': 'blue',
                  'wind': 'green', 'thermal': 'red'}


def _shade_regimes(ax, wenz):
    """Shade the band each physical source dominates, read off the components."""
    names = list(REGIME_COLOURS)
    dominant = np.argmax(np.stack([getattr(wenz, n) for n in names]), axis=0)
    f = wenz.frequencies
    breaks = np.flatnonzero(np.diff(dominant)) + 1
    for lo, hi in zip(np.r_[0, breaks], np.r_[breaks, f.size]):
        name = names[dominant[lo]]
        ax.axvspan(f[lo], f[hi - 1], color=REGIME_COLOURS[name], alpha=0.07,
                   zorder=0)
        ax.text(np.sqrt(f[lo] * f[hi - 1]), 141.0, name, ha='center', va='top',
                fontsize=9, fontweight='bold', color=REGIME_COLOURS[name])


def wenz_composite():
    """The Wenz composite with every component drawn under the envelope."""
    f = np.logspace(0.0, 5.3, 1200)              # 1 Hz - 200 kHz
    wenz = WenzNoise(f, wind_speed_kn=10.0, shipping_level='medium')

    fig, ax = uacpy.plot.plot_wenz(
        wenz, figsize=(9.6, 5.6),
        title='Wenz ambient noise — 10 kn wind, medium shipping, no rain')
    _shade_regimes(ax, wenz)
    return fig


def weighted_soundscape():
    """What weighting changes: the same ambient spectrum, six ways of hearing it."""
    f = np.logspace(1.0, 5.0, 1200)              # 10 Hz - 100 kHz
    wenz = WenzNoise(f, wind_speed_kn=10.0, shipping_level='medium')
    in_water = ['LF', 'HF', 'VHF', 'SI', 'PCW', 'OCW']

    unweighted = 10.0 * np.log10(np.trapezoid(10.0 ** (wenz.total / 10.0), f))
    weighted = {g: weighted_level(wenz.total, frequency=f, weighting=g) for g in in_water}

    fig, (ax_s, ax_b) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    ax_s.semilogx(f, wenz.total, color='black', linewidth=2.0,
                  label=f'unweighted ({unweighted:.0f} dB)')
    for i, g in enumerate(['LF', 'HF', 'VHF']):
        ax_s.semilogx(f, apply_weighting(wenz.total, frequency=f, weighting=g), color=f'C{i}',
                      label=f'{g}-weighted ({weighted[g]:.0f} dB)')
    ax_s.set_ylim(0.0, 100.0)
    ax_s.set_xlabel('Frequency [Hz]')
    ax_s.set_ylabel(r'Level density [dB re 1 µPa²/Hz]')
    ax_s.set_title('Ambient spectrum, weighted',
                   fontweight='bold', fontsize=11)
    ax_s.grid(which='both', alpha=0.3)
    ax_s.legend(fontsize=8)

    ax_b.bar(range(len(in_water)), [weighted[g] for g in in_water],
             color=[f'C{i}' for i in range(len(in_water))])
    ax_b.axhline(unweighted, color='black', linewidth=1.6)
    ax_b.text(-0.4, unweighted + 0.5, f'unweighted, {unweighted:.1f} dB',
              fontsize=8)
    for i, g in enumerate(in_water):
        ax_b.text(i, weighted[g] + 0.6, f'{weighted[g] - unweighted:+.1f}',
                  ha='center', fontsize=8)
    ax_b.set_xticks(range(len(in_water)), in_water)
    ax_b.set_ylim(75.0, 102.0)
    ax_b.set_ylabel(r'Broadband level [dB re 1 µPa²]')
    ax_b.set_title('Same ocean, per hearing group',
                   fontweight='bold', fontsize=11)
    ax_b.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    return fig


FIGURES = {
    'noise_wenz_composite': wenz_composite,
    'noise_weighted_soundscape': weighted_soundscape,
}
