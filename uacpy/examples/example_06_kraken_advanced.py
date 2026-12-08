"""Kraken — adiabatic modes over a continental shelf.

A guide that changes along range: 100 m of shelf falling to 400 m of slope,
with the seabed hardening from sand to rock and Thorp volume attenuation
throughout. Kraken solves it by splitting the range into segments,
solving the modes in each, and propagating them adiabatically — each mode
travelling independently, with no energy transferred between them. (The
counterpart, mode_coupling='coupled', does solve for that transfer, at much
higher cost.)

The modes are also computed at each end on their own, so the shelf set and the
slope set can be compared directly. The slope bottom has shear, so it needs
krakenc, and it carries a Scholte interface wave whose phase speed sits far
below the water sound speed. Its mode window is opened low enough to find it,
and it is filtered out of the shape panel so the two sides are comparable.

A last run drives two sources in antiphase through the same segmented guide.
The mode sum is linear in the source amplitude, so the stack the run returns
adds as a vertical dipole: a mode whose shape takes the same value at both
depths is not excited at all.

Uses: uacpy.Thorp on the Environment · Bottom.from_halfspaces ·
Bottom.halfspace_at · Kraken.compute_modes · Kraken(backend='krakenc') ·
Kraken(c_low=, c_high=) · Kraken(mode_coupling='adiabatic', n_segments=) ·
Field.mask_below_seafloor ·
multi-depth Source(weights=) → one Field over source_depth · Field.superpose ·
Modes.excitation · Modes.phase_speeds · Modes.plot(show_imaginary=, mode_numbers=) ·
plot_mode_wavenumbers · plot_modes_heatmap · plot_field(contours=, source=)
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

N_SEGMENTS = 5          # read by the run, the summary and the plot markers

bathymetry = np.array([[0, 100], [8000, 120], [10000, 150],
                       [15000, 250], [20000, 400]])
# Seabed nodes on their own range vector (independent of the bathymetry's);
# the last node repeats the 18 km rock out to the 20 km end
bottom = uacpy.Bottom.from_halfspaces(
    np.array([0.0, 6000.0, 12000.0, 18000.0, 20000.0]),
    sound_speed=np.array([1600, 1650, 1750, 1800, 1800]),   # hardening
    density=np.array([1.5, 1.7, 2.0, 2.2, 2.2]),            # compacting
    attenuation=np.array([0.8, 0.5, 0.3, 0.2, 0.2]),        # less lossy
    shear_speed=np.array([0, 0, 400, 600, 600]))            # rock on the slope
ssp_pairs = np.array([[0, 1520], [50, 1505], [100, 1495],
                      [200, 1490], [400, 1485]])
# Thorp on the Environment: one volume attenuation for the mode computations
# and the segmented TL run (Francois-Garrison is fitted only above 200 Hz)
absorption = uacpy.Thorp()

env = uacpy.Environment(name="Continental shelf", bathymetry=bathymetry,
                        ssp=uacpy.SoundSpeedProfile.from_pairs(ssp_pairs),
                        bottom=bottom, absorption=absorption)
source = uacpy.Source(depths=50.0, frequencies=50.0)
# Ranges start at 1.5 km: closer in, direct and surface-reflected paths are
# steeper than the 18° the segmented runs' mode window carries (below).
receiver = uacpy.Receiver(depths=np.linspace(5, 380, 60),
                          ranges=np.linspace(1500, 20000, 96))

# The two ends of the guide, each as a range-independent environment.
shelf_env = uacpy.Environment(
    name="Shelf (100 m)", bathymetry=100.0,
    ssp=uacpy.SoundSpeedProfile.from_pairs(ssp_pairs[ssp_pairs[:, 0] <= 100]),
    bottom=bottom.halfspace_at(range=0, method='nearest'),
    absorption=absorption)
slope_env = uacpy.Environment(
    name="Slope (400 m)", bathymetry=400.0,
    ssp=uacpy.SoundSpeedProfile.from_pairs(ssp_pairs),
    bottom=bottom.halfspace_at(range=20000, method='nearest'),
    absorption=absorption)

# Mode windows: krakenc for the slope's shear, c_low under its Scholte wave;
# the segmented runs stop at the slowest seabed speed, the trapped modes only
# (leaky modes above it: docs/reference/models/kraken.md §Gotchas)
C_HIGH = 1600.0
# Two sources 20 m apart with weights [1, -1] for the last run.
dipole_source = uacpy.Source(depths=[40.0, 60.0], frequencies=50.0,
                             weights=[1, -1])
# Modes at each end, then the segmented TL runs
shelf_modes = uacpy.Kraken().compute_modes(shelf_env, source)
slope_modes = uacpy.Kraken(backend='krakenc', c_low=400.0).compute_modes(
    slope_env, source)
tl = uacpy.Kraken(mode_coupling='adiabatic', n_segments=N_SEGMENTS,
                  c_high=C_HIGH).run(env, source, receiver)
pair = uacpy.Kraken(mode_coupling='adiabatic', n_segments=N_SEGMENTS,
                    c_high=C_HIGH).run(env, dipole_source, receiver)
print(f"  shelf (cs={shelf_env.bottom.halfspace_at(range=0).shear_speed:.0f} "
      f"m/s): {len(shelf_modes.k)} modes; "
      f"slope (cs={slope_env.bottom.halfspace_at(range=0).shear_speed:.0f} "
      f"m/s): {len(slope_modes.k)} modes")

# Each field cut at the seafloor; TL read off .dB (the data is complex pressure)
tl = tl.mask_below_seafloor(env)
print(f"  adiabatic run over {N_SEGMENTS} segments: TL "
      f"{np.nanmin(tl.dB):.1f} to {np.nanmax(tl.dB):.1f} dB")

# Dipole: one Field over source_depth, superpose() sums wᵢ·pᵢ with the Source's
# weights; each mode is excited as φ_m(40) − φ_m(60)
pair = pair.mask_below_seafloor(env)
dipole = pair.superpose()                         # weights = [1, -1]
in_phase = pair.superpose(weights=[1, 1])
# Modes.excitation is Σ wᵢ·φₘ(zᵢ): shelf mode 1 under the dipole vs in phase
in_phase_source = uacpy.Source(depths=[40.0, 60.0], frequencies=50.0,
                               weights=[1, 1])
excitation_ratio = (abs(shelf_modes.excitation(dipole_source)[0])
                    / abs(shelf_modes.excitation(in_phase_source)[0]))
print(f"  antiphase pair at 40/60 m: {pair.coords['source_depth'].size} "
      f"sources superposed; "
      f"shelf mode 1 excited {20 * np.log10(excitation_ratio):.1f} dB "
      f"relative to the in-phase pair; median TL "
      f"{np.nanmedian(dipole.dB):.1f} dB vs {np.nanmedian(in_phase.dB):.1f} "
      f"dB in phase")

fig, _ = env.plot()
fig.savefig(OUT / 'example_06_bottom.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# Mode shapes at both ends; the slope's Scholte wave (slower than the water)
# is left out of its panel
phase_speed = slope_modes.phase_speeds      # ω / Re(k), m/s
c_water_min = float(np.min(ssp_pairs[:, 1]))
water_borne = np.where(phase_speed >= c_water_min)[0]
n_interface = int(np.sum(phase_speed < c_water_min))
print(f"  slope: {n_interface} interface mode(s) below {c_water_min:.0f} m/s "
      f"(Scholte type, {phase_speed.min():.0f} m/s), "
      f"{water_borne.size} water-borne")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
shelf_modes.plot(ax=axes[0], n_modes=5,
                 title=f'Shelf modes (100 m)\n{shelf_modes.n_modes} total')
slope_modes.plot(ax=axes[1], mode_numbers=water_borne[:5] + 1,
                 title=f'Slope modes (400 m)\n{slope_modes.n_modes} total '
                       f'({n_interface} interface, {water_borne.size} '
                       f'water-borne)')
fig.suptitle('Mode evolution: shelf to slope', fontsize='xx-large', fontweight='bold')
fig.tight_layout()
fig.savefig(OUT / 'example_06_modes.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, ax = uacpy.plot.plot_mode_wavenumbers(shelf_modes)
ax.set_title(f'Mode wavenumbers: Re(k) and Im(k) per mode\n'
             f'shelf — {shelf_modes.phi.shape[1]} modes', fontweight='bold')
fig.savefig(OUT / 'example_06_wavenumbers.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, ax = shelf_modes.plot(show_imaginary=True)
ax.set_title('Mode shapes with imaginary parts\n'
             'shelf (solid = real, dashed = imaginary)', fontweight='bold')
fig.savefig(OUT / 'example_06_mode_shapes.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, _ = uacpy.plot.plot_modes_heatmap(shelf_modes, figsize=(14, 8))
fig.suptitle('All shelf mode shapes', fontsize='x-large', fontweight='bold')
fig.savefig(OUT / 'example_06_modes_heatmap.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, ax = uacpy.plot.plot_field(
    tl, env=env, contours=[70, 85, 100],
    title=f'Kraken adiabatic modes over the shelf transition\n'
          f'({N_SEGMENTS} segments, contours at 70/85/100 dB)')
# the ranges the run held its profiles at (interpolated in between)
for node in np.linspace(0, 20, N_SEGMENTS)[1:-1]:
    ax.axvline(node, color='white', ls='--', alpha=0.3, lw=0.5, zorder=8)
fig.savefig(OUT / 'example_06_result.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6))
uacpy.plot.plot_field(in_phase.to_dB(), left, env=env, show_colorbar=False,
                 source=in_phase_source,
                 title='Pair in phase\nsuperpose(weights=[1, 1])')
uacpy.plot.plot_field(dipole.to_dB(), right, env=env, show_colorbar=False,
                 source=dipole_source,
                 title='Pair in antiphase\n'
                       'Source(weights=[1, -1]) → superpose()')
uacpy.plot.shared_colorbar(fig, (left, right), label='TL (dB)')
fig.suptitle('Two sources, one Field, two weightings',
             fontsize='x-large', fontweight='bold')
fig.savefig(OUT / 'example_06_superposed_pair.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
