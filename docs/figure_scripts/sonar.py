"""Figures for ``docs/guide/sonar.md``.

The code here is the code shown on the page: each builder is the worked
example, so a figure cannot drift from the snippet that claims to produce it.

The model-driven budgets run over the shared ``deep_water`` and
``shallow_water`` channels from :mod:`figure_scripts._common`, so the
propagation is the same water the model pages draw. The closed-form scattering
and target-strength laws need a higher-frequency sonar than those channels use
— Chapman & Harris is fitted over 0.4-6.4 kHz and the geometric target-strength
forms need ``ka >> 1`` — so they run at 5 kHz over the same 100 m geometry.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np

from figure_scripts._common import WIDE, deep_water, shallow_water

import uacpy
from uacpy import sonar
from uacpy.models import Bellhop, Kraken, RunMode
from uacpy.plot import (
    compare,
    plot_detection_probability,
    plot_matched_field,
    plot_scattering_strength,
    plot_signal_excess,
    plot_sonar_budget,
    shared_colorbar,
)

GUIDE = True

# ── Detection thresholds, from the (P_D, P_F) each sonar is designed for ─────
DT_PASSIVE = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=50.0, integration_time=10.0)
DT_ACTIVE = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=100.0, integration_time=0.5)

# ── Two passive budgets. Every level shares one band reference (dB re 1 µPa²
# per Hz here), which is what makes the differences meaningful. The target's
# radiated level is set on the Source of each run, whose TL field carries it.
SL_DEEP, SL_SHELF = 125.0, 110.0
PASSIVE_DEEP = dict(noise_level_dB=65.0, directivity_index_dB=15.0,
                    detection_threshold_dB=DT_PASSIVE)
PASSIVE_SHELF = dict(noise_level_dB=75.0, directivity_index_dB=15.0,
                     detection_threshold_dB=DT_PASSIVE)

SIGMA_DB = 5.6          # Dyer's saturated-multipath signal-excess fluctuation
CUT_DEPTH = 60.0        # m — the depth the shelf range cut is taken at

# ── The active budget: a 170 dB / 200 Hz sonar over the shelf ────────────────
ACTIVE_SL = 170.0
ACTIVE_NL = 60.0
DIRECTIVITY = 15.0
PULSE_LENGTH = 0.5      # s
BEAMWIDTH = 0.3         # rad
SONAR_HEIGHT = 75.0     # m above the seabed — sets the grazing angle vs range

# ── Matched-field geometry ───────────────────────────────────────────────────
ARRAY_DEPTHS = np.linspace(5.0, 95.0, 16)       # 16-element vertical array
TRUE_DEPTH, TRUE_RANGE = 62.0, 3200.0           # the source we have to find
CAND_DEPTHS = np.linspace(5.0, 95.0, 181)
CAND_RANGES = np.linspace(500.0, 5000.0, 226)


# ── shared runs ──────────────────────────────────────────────────────────────


def _passive_deep():
    """Deep-water Bellhop TL turned into a passive signal-excess field."""
    env, source, receiver = deep_water()
    source.source_level_dB = SL_DEEP
    # backend='fortran' keeps the P_D / SE=0 contours byte-stable across
    # rebuilds: the parallel cxx/cuda backends sum TL contributions in
    # thread-completion order, and the ULP-level differences move contour
    # vertices.
    tl = Bellhop(beam_type='G', n_beams=0, backend='fortran').run(
        env, source, receiver, run_mode=RunMode.INCOHERENT_TL)
    return env, sonar.passive_signal_excess_field(tl, **PASSIVE_DEEP)


def _passive_shelf():
    """A passive budget over the shallow-water channel, at 200 Hz.

    Kraken rather than Bellhop: 100 m of water at 200 Hz is ``D/λ ≈ 13``, and
    over tens of kilometres the ray fan thins out where the modal sum stays
    smooth. Nothing in :mod:`uacpy.sonar` cares which model produced the TL.
    """
    env, source, receiver = shallow_water()
    source.source_level_dB = SL_SHELF
    tl = Kraken().run(env, source, receiver, run_mode=RunMode.INCOHERENT_TL)
    return env, tl, sonar.passive_signal_excess_field(tl, **PASSIVE_SHELF)


def simulated_csdm(modes, snr_dB=10.0, n_snapshots=50, seed=0):
    """A measured CSDM: one source at ``(TRUE_DEPTH, TRUE_RANGE)`` plus noise.

    ``modes`` describes the ocean the *data* came from — pass a perturbed
    environment's modes to simulate environmental mismatch. sonar.md §9
    shows it.
    """
    e = sonar.synthesize_replica(modes, source_depth=TRUE_DEPTH,
                                 ranges=TRUE_RANGE, array_depths=ARRAY_DEPTHS)
    rng = np.random.default_rng(seed)
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, n_snapshots))
    n_power = np.mean(np.abs(e) ** 2) / 10.0 ** (snr_dB / 10.0)
    noise = np.sqrt(n_power / 2.0) * (
        rng.standard_normal((ARRAY_DEPTHS.size, n_snapshots))
        + 1j * rng.standard_normal((ARRAY_DEPTHS.size, n_snapshots)))
    return sonar.csdm(e[:, None] * phases + noise)


def _draw_surface(ax, surface, title, *, extra='', show_legend=False):
    """One ambiguity surface, drawn by the package's own plotter.

    This was hand-rolled until :func:`~uacpy.plot.plot_matched_field` existed:
    its own imshow, its own dB normalisation, its own truth star and estimate
    ring, and two PRIVATE helpers imported for the extent. The page now shows
    the call a reader would make, and the markers read as they do everywhere
    else in uacpy -- the red source star, and a black cross for the estimate.
    """
    estimate = surface.max().pinned
    plot_matched_field(
        surface, ax=ax, cmap='turbo',
        dynamic_range_dB=20.0, true_position=(TRUE_RANGE, TRUE_DEPTH),
        show_colorbar=False, show_legend=show_legend,
        title=f'{title}\nestimate ({estimate["depth"]:.0f} m, '
              f'{estimate["range"] / 1e3:.2f} km){extra}')


def _outer_labels_only(axes):
    """Keep the axis labels the plotter set on the outer panels of a grid.

    ``sharex``/``sharey`` hide the tick labels, not the axis labels, so every
    panel would otherwise repeat "Candidate range (km)" over a blank strip.
    """
    grid = np.atleast_2d(axes)
    for ax in grid[:-1].ravel():
        ax.set_xlabel('')
    for ax in grid[:, 1:].ravel():
        ax.set_ylabel('')


# ── figures ──────────────────────────────────────────────────────────────────


def signal_excess_field():
    """The hero: where a passive sonar can and cannot detect.

    Signal excess is the sonar equation evaluated at every cell of a modelled
    TL grid. Warm is detectable, cool is not, and the black contour is the
    SE = 0 detection boundary.
    """
    env, se = _passive_deep()
    fig, _ = plot_signal_excess(
        se, env=env, figsize=WIDE,
        title='Passive signal excess over a Bellhop TL field — '
              'deep water, 50 Hz')
    return fig


def detection_range():
    """The figure of merit as a TL budget, and the range profile it implies."""
    env, _, se = _passive_shelf()
    fom = sonar.figure_of_merit(SL_SHELF, **PASSIVE_SHELF)
    cut = se.at(depth=CUT_DEPTH)
    r_det = sonar.detection_ranges_field(cut)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # The signal-excess view of a range cut draws SE = 0 and shades the
    # detected ranges (SE = FOM - TL).
    cut.plot(ax=axes[0],
             title=f'Signal excess at {CUT_DEPTH:.0f} m (FOM {fom:.1f} dB − '
                   f'TL): {r_det / 1e3:.2f} km')

    # The SE = 0 contour of the map is the detection range at every depth.
    plot_signal_excess(se, ax=axes[1], env=env,
                       title='Detection range at every depth (SE = 0)')
    axes[1].set_xlim(0.0, 5.0)

    fig.suptitle('Figure of merit and detection range — shelf channel, 200 Hz',
                 fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig


def detection_probability_field():
    """P_D from signal excess, for two channel-fluctuation models."""
    env, se = _passive_deep()
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.2), sharex=True)
    for ax, sigma in zip(axes, (SIGMA_DB, 9.0)):
        pd = sonar.transition_probability_field(se, sigma_dB=sigma)
        plot_detection_probability(
            pd, ax=ax, env=env,
            title=f'Detection probability, σ = {sigma:g} dB')
    axes[0].set_xlabel('')
    fig.suptitle('The SE = 0 boundary is a transition band, not an edge',
                 fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig


def detection_theory():
    """From a required (P_D, P_F) to the DT term of the sonar equation: the
    ROC. The detection index and the threshold the guide tables are the
    numbers ``detection_index`` and ``detection_threshold_energy`` return."""
    fig = None
    ax = None
    for deflection in [1.0, 2.0, 3.0, 4.0, 5.0]:
        fig, ax = sonar.roc_curve(deflection).plot(
            ax=ax, figsize=(6.5, 4.6), title='ROC — Gaussian detector')
    ax.axvline(1e-4, color='k', ls='--', lw=1.0, alpha=0.6)
    ax.text(1.3e-4, 0.06, '$P_F = 10^{-4}$', fontsize=8)
    return fig


def reverberation():
    """Boundary and volume reverberation decaying after a 5 kHz ping.

    The components fall off at different rates because their scattering cells
    grow differently — the boundary cell as ``r``, the volume cell as ``r²`` —
    and because the scattering strength itself follows the grazing angle down.
    """
    ranges = np.linspace(50.0, 8000.0, 700)          # horizontal
    slant = np.hypot(ranges, 50.0)   # sonar 50 m off each boundary
    sound_speed = 1500.0
    grazing = np.rad2deg(np.arctan2(50.0, ranges))

    bottom = sonar.boundary_reverberation(
        slant, 210.0, sonar.lambert_bottom(grazing),
        pulse_length=0.02, horizontal_beamwidth=0.15,
        sound_speed=sound_speed)
    surface = sonar.boundary_reverberation(
        slant, 210.0,
        sonar.chapman_harris_surface(frequency=5000.0,
                                     grazing_deg=grazing, wind_speed_kn=25.0),
        pulse_length=0.02, horizontal_beamwidth=0.15,
        sound_speed=sound_speed)
    volume = sonar.volume_reverberation(
        slant, 210.0, -70.0,
        pulse_length=0.02, solid_angle_beamwidth=0.01,
        sound_speed=sound_speed)
    total = uacpy.acoustics.sum_levels_dB(bottom, surface, volume)
    background = sonar.noise_background(55.0, 20.0)

    # Against slant range r; the two-way travel time is t = 2r/c.
    fig, ax = plot_sonar_budget(
        slant,
        reverberation_level_dB={
            'total (incoherent sum)': total,
            'surface — Chapman–Harris, 25 kn': surface,
            'bottom — Lambert, µ = −27 dB': bottom,
            'volume — $S_v$ = −70 dB re 1/m': volume},
        noise_background_dB=background, figsize=WIDE,
        title='Reverberation decay after a 20 ms ping at 5 kHz')
    ax.set_ylim(background - 20.0, None)
    return fig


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
                              ranges=np.linspace(200.0, 30_000.0, 300))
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
                  f'signal excess at 200 m, and nothing at the detection '
                  f'range')
    axes[0].set_xlabel('')
    for ax in axes:
        ax.axvspan(ranges[0] / 1e3, crossover / 1e3, color='C3', alpha=0.08)
        ax.set_xscale('log')
        ax.grid(True, which='both', alpha=0.3)

    fig.suptitle('Active sonar equation over the shelf channel, 200 Hz',
                 fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig


def matched_field():
    """Bartlett vs MVDR, matched and mismatched.

    The data come from a channel that is really 102 m deep; the replicas are
    built for the 100 m on the chart. Bartlett survives with a biased peak;
    MVDR keeps its peak but loses the deep suppression that made it worth
    using.
    """
    env, source, _ = shallow_water()
    modes = Kraken().compute_modes(env, source)
    bank = sonar.replica_bank(modes,
                              array_depths=ARRAY_DEPTHS,
                              candidate_depths=CAND_DEPTHS,
                              candidate_ranges=CAND_RANGES)

    true_env = uacpy.Environment(
        name='The ocean, 2 m deeper than charted',
        bathymetry=102.0,
        ssp=[(0.0, 1500.0), (30.0, 1495.0), (102.0, 1490.0)],
        bottom=uacpy.BoundaryProperties(
            acoustic_type='half-space',
            sound_speed=1650.0, density=1.8, attenuation=0.6,
        ),
    )
    k_matched = simulated_csdm(modes)
    k_mismatched = simulated_csdm(Kraken().compute_modes(true_env, source))

    panels = [
        ('Bartlett — matched', sonar.bartlett(k_matched, bank)),
        ('MVDR — matched', sonar.mvdr(k_matched, bank, diagonal_loading=1e-3)),
        ('Bartlett — 2 m depth mismatch', sonar.bartlett(k_mismatched, bank)),
        ('MVDR — 2 m depth mismatch',
         sonar.mvdr(k_mismatched, bank, diagonal_loading=1e-3)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True,
                             sharey=True)
    for i, (ax, (title, surface)) in enumerate(zip(axes.ravel(), panels)):
        # The marker key once, on the first panel: it is the same two markers
        # on all four, and all four are on the one dB-re-peak scale below.
        _draw_surface(ax, surface, title, show_legend=(i == 0))
    _outer_labels_only(axes)
    fig.suptitle('Matched-field ambiguity surfaces — 16-element VLA, 200 Hz',
                 fontweight='bold', fontsize='large')
    fig.tight_layout()
    shared_colorbar(fig, axes, label='dB re peak')
    return fig


def replica_banks():
    """The same localisation with replicas from Kraken modes and from Bellhop.

    A replica is the ocean's Green's function sampled at the array. Modes, rays
    and a PE march are different ways of evaluating it, so any coherent model
    run can fill a replica bank.
    """
    env, source, _ = shallow_water()
    modes = Kraken().compute_modes(env, source)
    modal_bank = sonar.replica_bank(modes, array_depths=ARRAY_DEPTHS, candidate_depths=CAND_DEPTHS,
                                    candidate_ranges=CAND_RANGES)

    # One Bellhop run fills the whole bank: the candidate depths are the source
    # depths, the array elements are the receivers, and the candidate ranges
    # are the range axis. The run returns one Field over source_depth.
    swept = uacpy.Source(depths=CAND_DEPTHS, frequencies=200.0)
    array = uacpy.Receiver(depths=ARRAY_DEPTHS, ranges=CAND_RANGES)
    field = Bellhop(n_beams=4000).run(env, swept, array,
                                      run_mode=RunMode.COHERENT_TL)
    ray_bank = sonar.replica_bank_from_field(field, array_depths=ARRAY_DEPTHS)

    K = simulated_csdm(modes)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for i, (ax, title, bank) in enumerate((
            (axes[0], 'replica_bank — Kraken modes', modal_bank),
            (axes[1], 'replica_bank_from_field — Bellhop', ray_bank))):
        surface = sonar.bartlett(K, bank)
        # The surface is dB re its peak; the peak Bartlett power itself
        # (1 is a perfect match) is the Field's reference.
        _draw_surface(ax, surface, title, show_legend=(i == 0),
                      extra=f' · peak {surface.reference:.2f}')
    _outer_labels_only(axes[None, :])
    fig.suptitle('Bartlett on the same data, from two replica engines',
                 fontweight='bold', fontsize='large')
    fig.tight_layout()
    shared_colorbar(fig, axes, label='dB re peak')
    return fig


def boundary_scattering():
    """The APL-UW TR 9407 boundary models beside the low-frequency laws.

    Left: bottom backscattering strength at 30 kHz for four Table 2 sediments
    against Lambert's law, which carries no sediment or frequency dependence.
    Right: the sea-surface model at 25 kHz for three wind speeds against
    Chapman-Harris read 20 kHz above its fitted band.
    """
    grazing = np.linspace(1.0, 90.0, 180)

    fig, (ax_b, ax_s) = plt.subplots(1, 2, figsize=WIDE)
    for name, style in (('rock', ':'), ('sandy gravel', '-.'),
                        ('medium sand', '-'), ('silty clay', '--')):
        params = sonar.BottomParameters.from_sediment(name)
        plot_scattering_strength(
            grazing, sonar.apl_uw_bottom_backscatter(grazing, 30e3, params),
            ax=ax_b, label=f'APL-UW {name}', ls=style, color='C1',
            title='Bottom backscatter, 30 kHz')
    shallow = grazing[grazing <= 45.0]          # Lambert's stated range
    plot_scattering_strength(shallow, sonar.lambert_bottom(shallow), ax=ax_b,
                             label='Lambert, µ = −27 dB (any f)', color='k',
                             lw=1.2, title='Bottom backscatter, 30 kHz')

    for wind_kn, style in ((6.0, ':'), (16.0, '-'), (30.0, '--')):
        plot_scattering_strength(
            grazing,
            sonar.apl_uw_surface_backscatter(
                frequency=25e3, grazing_deg=grazing, wind_speed_kn=wind_kn),
            ax=ax_s, label=f'APL-UW {wind_kn:g} kn', ls=style, color='C0',
            title='Surface backscatter, 25 kHz')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')      # 25 kHz is 20 kHz above the fit
        surface = sonar.chapman_harris_surface(
            frequency=25e3, grazing_deg=grazing[grazing <= 50.0],
            wind_speed_kn=16.0)
    plot_scattering_strength(grazing[grazing <= 50.0], surface, ax=ax_s,
                             label='Chapman–Harris 16 kn, extrapolated',
                             color='k', lw=1.2,
                             title='Surface backscatter, 25 kHz')
    for ax in (ax_b, ax_s):
        ax.set_xlim(0.0, 90.0)
        ax.set_ylim(-60.0, 10.0)
        ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    return fig


FIGURES = {
    'sonar_signal_excess': signal_excess_field,
    'sonar_detection_range': detection_range,
    'sonar_detection_probability': detection_probability_field,
    'sonar_detection_theory': detection_theory,
    'sonar_reverberation': reverberation,
    'sonar_boundary_scattering': boundary_scattering,
    'sonar_active_budget': active_budget,
    'sonar_matched_field': matched_field,
    'sonar_replica_banks': replica_banks,
}
