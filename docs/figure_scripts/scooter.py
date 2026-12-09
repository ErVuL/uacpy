"""Figures for ``docs/reference/models/scooter.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import WIDE, shallow_water

from uacpy.io import read_grn_file
from uacpy.models import Kraken, RunMode, Scooter
from uacpy.plot import plot_greens_function



#: Phase speeds (m/s) labelled on the top axis of the wavenumber plots.
PHASE_SPEED_TICKS = (1400.0, 1500.0, 1650.0, 2000.0, 3000.0, 6000.0)


def run_with_greens_function(env, source, receiver, **knobs):
    """Run Scooter keeping its scratch dir, and read the ``.grn`` back.

    Pinning ``work_dir`` switches cleanup off, so the Green's function
    survives the run and its path lands in ``field.metadata['grn_file']``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        field = Scooter(work_dir=Path(tmp), **knobs).run(env, source, receiver)
        return field, read_grn_file(field.metadata['grn_file'])


def tl_field():
    """Coherent TL over the shallow-water channel, with the seabed drawn."""
    env, source, receiver = shallow_water()
    tl = Scooter().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
    fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                      title='Scooter — coherent transmission loss, 200 Hz')
    return fig


def greens_function():
    """The wavenumber-domain field Scooter solves before the transform.

    Top: ``|G(k, z)|``, the depth-separated Green's function on the
    horizontal-wavenumber axis. Bottom: a cut at the source depth. Every
    spike marks a pole of ``G`` — those inside the shaded band are the
    trapped modes — and Kraken's eigenvalues, found by an entirely
    different algorithm, land on them.
    """
    env, source, receiver = shallow_water()
    _, grn = run_with_greens_function(env, source, receiver)
    k = grn.wavenumbers()                            # k = 2πf / c
    modes = Kraken().compute_modes(env, source)

    freq = grn.f0
    c_water = float(np.min(env.ssp.to_pairs()[:, 1]))
    c_bottom = float(env.bottom.halfspace_at(range=0.0).sound_speed)

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.8), sharex=True,
                             gridspec_kw={'height_ratios': [1.5, 1.0]})
    plot_greens_function(grn, ax=axes[0], dynamic_range_dB=55.0,
                         cmap='inferno', show_colorbar=False,
                         title=f"$|G(k, z)|$ — {len(grn.phase_speeds)} "
                               f"wavenumbers × {len(grn.receiver_depths)} "
                               f"depths")
    axes[0].title.set(fontweight='bold', fontsize=11)
    axes[0].set_xlabel('')
    im = axes[0].collections[0]
    fig.colorbar(im, ax=axes[0], pad=0.02, label='dB re max')
    # The bar belongs to the map, so it stays on the top panel -- but it was
    # taken out of that panel's width ALONE, and these two share an x axis.
    # The k_bottom / k_water lines drawn on both below therefore printed at
    # two different x positions, one above the other. An invisible bar takes
    # the identical slice out of the lower panel, which is what makes the
    # shared axis actually shared.
    fig.colorbar(im, ax=axes[1], pad=0.02).ax.set_visible(False)
    top = axes[0].secondary_xaxis(
        'top', functions=(lambda x: 2.0 * np.pi * freq / np.maximum(x, 1e-9),
                          lambda c: 2.0 * np.pi * freq / np.maximum(c, 1e-9)))
    # The window runs to k = 0 (c_high unbounded), where c = ω/k diverges:
    # name the phase speeds worth reading rather than let the locator
    # crowd ticks into the k -> 0 end.
    top.set_xticks(PHASE_SPEED_TICKS)
    top.set_xlabel('Phase speed $c = \\omega/k$ (m/s)')

    zi = int(np.argmin(np.abs(grn.receiver_depths
                              - float(source.depths[0]))))
    k_bottom = 2.0 * np.pi * freq / c_bottom
    k_water = 2.0 * np.pi * freq / c_water
    axes[1].axvspan(k_bottom, k_water, color='0.85', zorder=0,
                    label=f'trapped: {c_bottom:.0f} > c > {c_water:.0f} m/s')
    # The cut at the source depth, Kraken's eigenvalues marked on it.
    plot_greens_function(grn, ax=axes[1], depth=grn.receiver_depths[zi],
                         modes=modes, title='')
    for ax, colour in zip(axes, ('white', '0.25')):
        for kc in (k_bottom, k_water):
            ax.axvline(kc, color=colour, linestyle='--', linewidth=1.2)
    axes[1].set_xlim(k[0], k[-1])
    axes[1].set_ylim(-60, 3)
    axes[1].set_xlabel('Horizontal wavenumber $k$ (rad/m)')
    axes[1].set_ylabel('dB re max')
    axes[1].legend(fontsize=8, loc='lower right')
    axes[1].grid(True, alpha=0.3)

    fig.suptitle('Scooter — the Green\u2019s function before the Hankel '
                 'transform, 200 Hz', fontweight='bold', fontsize=13)
    fig.tight_layout()
    return fig


FIGURES = {
    'scooter_tl': tl_field,
    'scooter_greens_function': greens_function,
}
