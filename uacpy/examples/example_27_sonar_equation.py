"""Sonar equation, reverberation and detection range.

Turning transmission loss into sonar performance. Part 1 uses a spherical-
spreading + Thorp TL so the sonar-equation mechanics are visible on their own:
passive and active signal excess, the noise-versus-reverberation crossover, and
the range where signal excess reaches zero. Part 2 replaces that curve with a
Bellhop TL field and maps the same quantities over the whole (depth, range)
grid.

Part 2's environment has a mild surface duct (sound-speed maximum near 30 m),
so the map shows real propagation structure — a low-loss surface channel over a
weaker sub-duct shadow — rather than plain spreading. Incoherent TL is the
standard basis for such maps: it keeps that geometric ray-density structure
while dropping the fine multipath fringes a coherent field would imprint.

Uses: Field · sonar.detection_threshold_energy ·
passive/active_signal_excess_field · lambert_bottom · boundary_reverberation ·
noise_background · detection_ranges_field · ts_cylinder ·
transition_probability_field · Field.plot (signal excess against range) ·
plot_signal_excess · plot_sonar_budget · plot_detection_probability ·
roc_curve · Thorp.table
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy import sonar

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

frequency = 2000.0
# Ranges past the passive SE = 0 crossing (~44 km), which detection_ranges_field
# needs to bracket
ranges = np.linspace(100.0, 60000.0, 600)
alpha_dB_per_m = float(np.ravel(
    uacpy.Thorp().table(frequency, units='dB/m').data)[0])
# The TL curve as a 1-D Field over range, the form a model returns. It
# carries its source's level, here the target's radiated level.
tl = uacpy.Field(data=20.0 * np.log10(ranges) + alpha_dB_per_m * ranges,
                 coords={'range': ranges}, kind='pressure', unit='dB',
                 source_level_dB=140.0)

# Detection threshold for Pd=0.5, Pf=1e-4 over a 100 Hz / 1 s integration.
threshold = sonar.detection_threshold_energy(0.5, 1e-4, bandwidth=100.0,
                                             integration_time=1.0)

passive_se = sonar.passive_signal_excess_field(
    tl, noise_level_dB=60.0, directivity_index_dB=15.0,
    detection_threshold_dB=threshold)

# Active: the same loss from the sonar's own 220 dB projector. The echo
# competes with bottom reverberation as well as noise. The grazing angle is
# set by a sonar 100 m above the seafloor.
grazing = np.rad2deg(np.arctan2(100.0, ranges))
reverberation = sonar.boundary_reverberation(
    ranges, 220.0, sonar.lambert_bottom(grazing), pulse_length=0.05,
    horizontal_beamwidth=0.1, tl_dB=tl.data)
active_se = sonar.active_signal_excess_field(
    tl.replace(source_level_dB=220.0), target_strength_dB=10.0,
    noise_level_dB=60.0, directivity_index_dB=15.0,
    reverberation_level_dB=reverberation, detection_threshold_dB=threshold)
print(f"  DT = {threshold:.1f} dB → passive detection range "
      f"{sonar.detection_ranges_field(passive_se) / 1000:.2f} km, active "
      f"{sonar.detection_ranges_field(active_se) / 1000:.2f} km")

# Plots: a signal excess over range marks SE = 0 and shades the detected ranges
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
tl.plot(ax=axes[0, 0], title='Transmission loss (spherical + Thorp)')
passive_se.plot(ax=axes[0, 1], title='Passive signal excess')
uacpy.plot.plot_sonar_budget(
    ranges, reverberation_level_dB=reverberation,
    noise_background_dB=sonar.noise_background(60.0, 15.0), ax=axes[1, 0],
    title='Active background: reverberation vs noise')
active_se.plot(ax=axes[1, 1], title='Active signal excess')
fig.tight_layout()
fig.savefig(OUT / 'example_27_sonar_equation.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

# ── Part 2: the same budget over a modelled TL field ────────────────────────
# Ray theory is valid here: D/λ ≈ 267, well above the D/λ ≳ 100 rule of thumb
# (modes take over below ≈ 30 — Stergiopoulos §10.2.2).
env = uacpy.Environment(
    name="SE grid demo", bathymetry=200.0,
    ssp=[(0.0, 1500.0), (30.0, 1512.0), (120.0, 1496.0), (200.0, 1500.0)],
    bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                    attenuation=0.5),
    absorption=uacpy.Thorp())       # the volume loss Part 1's curve carries
# Inside the duct. Its level is the target's radiated level, which the
# run's TL field carries to the passive budget.
source = uacpy.Source(depths=18.0, frequencies=frequency,
                      source_level_dB=125.0)
# Ranges start at 200 m, where the seafloor patch is seen at 42° grazing,
# inside the 45° Lambert's law holds to.
receiver = uacpy.Receiver(depths=np.linspace(0.0, 200.0, 201),
                          ranges=np.linspace(200.0, 20000.0, 350))
# Bellhop's defaults: geometric-hat beams with automatic beam count and step,
# the BELLHOP User Guide's recommendation for TL runs.
tl_field = uacpy.Bellhop(backend='fortran').run(
    env, source, receiver, run_mode=uacpy.RunMode.INCOHERENT_TL)

se_passive = sonar.passive_signal_excess_field(
    tl_field, noise_level_dB=75.0, directivity_index_dB=15.0,
    detection_threshold_dB=threshold)
# A geometric-regime target strength (Urick Table 9.1) instead of an assumed
# number: a 1.5 m × 5 m rigid cylinder at broadside.
target_strength = sonar.ts_cylinder(1.5, 5.0, frequency=frequency)
# The active budget reads the same TL field at the projector's 190 dB.
# Reverberation uses the same modelled TL as the echo, evaluated at the
# seafloor where the scattering patch sits. The 18 m source is 182 m above it.
se_active = sonar.active_signal_excess_field(
    tl_field.replace(source_level_dB=190.0),
    target_strength_dB=target_strength,
    noise_level_dB=75.0, directivity_index_dB=15.0,
    reverberation_level_dB=sonar.boundary_reverberation(
        np.hypot(receiver.ranges, 182.0), 190.0,        # slant range to the seabed
        sonar.lambert_bottom(np.rad2deg(np.arctan2(182.0, receiver.ranges))),
        pulse_length=0.05, horizontal_beamwidth=0.1,
        tl_dB=tl_field.at(depth=float(env.depth)).dB),
    detection_threshold_dB=threshold)

cut = se_passive.at(depth=100.0)
print(f"  target strength {target_strength:.1f} dB; passive detection range "
      f"at 100 m over the Bellhop field = "
      f"{sonar.detection_ranges_field(cut) / 1000:.2f} km")

# Mean SE → detection probability through Urick's transition curve
# (σ = 5.6 dB, Dyer's saturated-multipath fluctuation).
probability = sonar.transition_probability_field(se_passive, sigma_dB=5.6)

fig, axes = plt.subplots(2, 2, figsize=(15, 9))
uacpy.plot.plot_signal_excess(se_passive, ax=axes[0, 0], env=env,
                              title='Passive signal excess')
uacpy.plot.plot_signal_excess(
    se_active, ax=axes[0, 1], env=env,
    title='Active signal excess (noise + bottom reverb)')
uacpy.plot.plot_detection_probability(
    probability, ax=axes[1, 0], env=env,
    title='Passive detection probability (σ = 5.6 dB)')
cut.plot(ax=axes[1, 1], title='Passive signal excess at 100 m')
fig.suptitle('Sonar performance over a Bellhop TL grid', fontweight='bold')
fig.tight_layout()
fig.savefig(OUT / 'example_27_signal_excess_grid.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

# Receiver operating characteristic for a family of detector deflections d'
# (detection index d = d'²). The dashed line marks the Pfa = 1e-4 operating
# point used above.
ax = None
for deflection in [1.0, 2.0, 3.0, 4.0, 5.0]:
    fig, ax = uacpy.sonar.roc_curve(deflection).plot(
        ax=ax, title='ROC — Gaussian detector')
ax.axvline(1e-4, color='k', ls='--', lw=1, alpha=0.6)
ax.text(1.1e-4, 0.05, 'Pfa = 1e-4', fontsize='small')
fig.savefig(OUT / 'example_27_roc.png', dpi=150, bbox_inches='tight')
plt.close(fig)
