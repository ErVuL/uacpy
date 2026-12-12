"""Figures for ``docs/guide/sonar.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.
"""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import shallow_water

import uacpy
from uacpy import sonar
from uacpy.models import Kraken, RunMode
from uacpy.plot import (compare, plot_matched_field, plot_signal_excess,
                        plot_sonar_budget)

GUIDE = True

# ── Detection thresholds, from the (P_D, P_F) each sonar is designed for ─────
DT_ACTIVE = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=100.0, integration_time=0.5)

# ── Two passive budgets. Every level shares one band reference (dB re 1 µPa²
# per Hz here), which is what makes the differences meaningful. The target's
# radiated level is set on the Source of each run, whose TL field carries it.
SL_DEEP, SL_SHELF = 125.0, 110.0
CUT_DEPTH = 60.0        # m — the depth the shelf range cut is taken at

# ── The active budget: a 170 dB / 200 Hz sonar over the shelf ────────────────
ACTIVE_SL = 170.0
ACTIVE_NL = 60.0
DIRECTIVITY = 15.0
PULSE_LENGTH = 0.5      # s
BEAMWIDTH = 0.3         # rad
SONAR_HEIGHT = 75.0     # m above the seabed — sets the grazing angle vs range

# ── Matched-field geometry ───────────────────────────────────────────────────
TRUE_DEPTH, TRUE_RANGE = 62.0, 3200.0           # the source we have to find
# ── shared runs ──────────────────────────────────────────────────────────────


# ── figures ──────────────────────────────────────────────────────────────────


def signal_excess():
    """The passive signal excess over a Kraken field, with its 0 dB contour."""
    sand = uacpy.BoundaryProperties.from_preset('sand', elastic=False)
    shelf = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=sand)
    target = uacpy.Source(depths=25.0, frequencies=200.0, source_level_dB=125.0)
    grid = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 50),
                          ranges=np.linspace(250.0, 10_000.0, 200))
    tl_field = Kraken().run(shelf, target, grid, run_mode=RunMode.INCOHERENT_TL)
    se_field = sonar.passive_signal_excess_field(
        tl_field, noise_level_dB=75.0, directivity_index_dB=15.0,
        detection_threshold_dB=5.0)
    print(sonar.detection_ranges_field(se_field.at(depth=60.0)))
    pd = sonar.transition_probability_field(se_field, sigma_dB=5.6)  # noqa: F841
    plot_signal_excess(se_field, env=shelf)
    return plt.gcf()


def detection_threshold():
    """The thresholds of one design, and the ROC of a Gaussian detector."""
    pfa = sonar.per_look_false_alarm(1e-3, 100)         # 100 beams per scan
    dt = sonar.detection_threshold_energy(0.5, pfa, bandwidth=100.0,
                                          integration_time=1.0)
    snr = sonar.square_law_snr(0.9, pfa, fluctuation='gaussian')
    roc = sonar.roc_curve(3.0)
    print(round(dt, 2), round(snr, 2))
    roc.plot()
    return plt.gcf()


def matched_field():
    """The Bartlett ambiguity surface of a source at 62 m and 3.2 km."""
    env, source, _ = shallow_water()
    modes = Kraken().compute_modes(env, source)
    array = np.linspace(5.0, 95.0, 16)
    bank = sonar.replica_bank(modes, array_depths=array,
                              candidate_depths=np.linspace(5.0, 95.0, 91),
                              candidate_ranges=np.linspace(500.0, 5000.0, 91))
    signal = sonar.synthesize_replica(modes, source_depth=62.0, ranges=3200.0,
                                      array_depths=array)
    rng = np.random.default_rng(0)
    noise = 0.1 * np.abs(signal).mean() * (rng.standard_normal((16, 50))
                                           + 1j * rng.standard_normal((16, 50)))
    K = sonar.csdm(signal[:, None] + noise)
    surface = sonar.mfp_bartlett(K, bank)
    print(surface.max().pinned, sonar.mfp_mvdr(K, bank).max().pinned)
    plot_matched_field(surface, true_position=(3200.0, 62.0))
    return plt.gcf()


def active_budget():
    """The active sonar equation, term by term, over a modelled TL field.

    Echo level against the two competing backgrounds: ambient noise, flat with
    range, and bottom reverberation, which is a scaled copy of the echo. Inside
    the crossover the sonar is reverberation-limited, and raising the source
    level buys nothing at all.
    """
    env, source, _ = shallow_water()
    source.source_level_dB = ACTIVE_SL
    receiver = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 60),
                              ranges=np.linspace(400.0, 30_000.0, 300))
    tl_field = Kraken().run(env, source, receiver,
                            run_mode=RunMode.INCOHERENT_TL)
    ranges = receiver.ranges
    tl = tl_field.at(depth=CUT_DEPTH).data
    tl_bottom = tl_field.at(depth=99.0).data

    ts = sonar.ts_cylinder(2.0, 8.0, frequency=200.0)
    el = sonar.echo_level(ACTIVE_SL, tl, ts)
    nl_di = sonar.noise_background(ACTIVE_NL, DIRECTIVITY)

    # The scattering patch is on the seabed, so its grazing angle falls as the
    # range grows — that is what makes reverberation a near-field problem.
    grazing = np.rad2deg(np.arctan2(SONAR_HEIGHT, ranges))
    rl = sonar.boundary_reverberation(
        np.hypot(ranges, SONAR_HEIGHT), ACTIVE_SL, sonar.lambert_bottom(grazing),
        pulse_length=PULSE_LENGTH, horizontal_beamwidth=BEAMWIDTH,
        tl_dB=tl_bottom)

    # The same budget over the whole TL field, which carries the projector's
    # level, so its range cut is a Field the line plotters draw.
    budget = dict(target_strength_dB=ts, noise_level_dB=ACTIVE_NL,
                  directivity_index_dB=DIRECTIVITY,
                  detection_threshold_dB=DT_ACTIVE)
    se_noise = sonar.active_signal_excess_field(tl_field, **budget)
    se_both = sonar.active_signal_excess_field(
        tl_field, reverberation_level_dB=rl, **budget)
    crossover = float(ranges[np.argmax(rl < nl_di)])

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=True)
    plot_sonar_budget(ranges, echo_level_dB=el, reverberation_level_dB=rl,
                      noise_background_dB=nl_di, ax=axes[0],
                      title=f'Echo against its two backgrounds — TS = '
                            f'{ts:.1f} dB, reverberation-limited inside '
                            f'{crossover / 1e3:.1f} km')
    cuts = [se.at(depth=CUT_DEPTH) for se in (se_noise, se_both)]
    labels = [f'{label} — detection range '
              f'{sonar.detection_ranges_field(cut) / 1e3:.1f} km'
              for label, cut in zip(('noise only', 'noise + reverberation'),
                                    cuts)]
    compare(cuts, labels, ax=axes[1],
            title=f'Reverberation costs '
                  f'{float(cuts[0].data[0] - cuts[1].data[0]):.0f} dB of '
                  f'signal excess at {ranges[0]:.0f} m, and nothing at the '
                  f'detection range')
    axes[0].set_xlabel('')
    for ax in axes:
        ax.axvspan(ranges[0] / 1e3, crossover / 1e3, color='C3', alpha=0.08)
        ax.set_xscale('log')
        ax.grid(True, which='both', alpha=0.3)

    fig.suptitle('Active sonar equation over the shelf channel, 200 Hz',
                 fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig


FIGURES = {
    'sonar_signal_excess': signal_excess,
    'sonar_roc': detection_threshold,
    'sonar_active_budget': active_budget,
    'sonar_matched_field': matched_field,
}
