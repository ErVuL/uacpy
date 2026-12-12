"""Bellhop — the full feature set on one continental shelf.

Six runs over the same range-dependent environment, each turning on one thing:
Gaussian beams with Thorp volume attenuation, Cerveny beams with their own
width/curvature controls and beam shift, a line source instead of a point
source, three source depths in a single binary call, a ray trace, and a
directional source driven by a beam-pattern table. The three-depth field is
then summed with complex weights as a phased vertical array.

The water column is the top 500 m of the Munk profile. Munk's sound-channel
axis is at 1300 m, below this domain, so over 0-500 m the profile only
decreases (1548.5 → 1513.2 m/s): downward refraction, no channel.

Uses: Bellhop(beam_type=, n_beams=, launch_angles_deg=, beam_shift=,
beam_width_type=, beam_curvature=, eps_multiplier=, r_loop=, n_image=, ib_win=)
· Source(source_type='line') · Source(beam_pattern=) ·
Source.plot_beam_pattern · multi-depth Source → one Field over source_depth ·
Field.superpose(weights=) ·
RunMode.RAYS · Rays.plot (rays coloured by bounces) · uacpy.Thorp ·
Bottom.from_halfspaces ·
plot_field(source=) · plot.shared_colorbar
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# Parameters: the phased array's steering, and the directional source's tilt,
# beamwidth and sidelobe floor
STEER_DEG = 5.0
TILT_DEG, BEAMWIDTH_DEG, FLOOR_DB = 20.0, 24.0, -40.0


bathymetry = np.array([[0, 100], [10000, 150], [20000, 300], [30000, 500]])
env = uacpy.Environment(
    name="Continental shelf — Munk profile (upper 500 m)",
    ssp=uacpy.SoundSpeedProfile.from_munk(500.0),
    bathymetry=bathymetry,
    bottom=uacpy.Bottom.from_halfspaces(
        bathymetry[:, 0].astype(float),
        sound_speed=np.array([1600, 1650, 1700, 1750]),   # hardening
        density=np.array([1.5, 1.7, 1.9, 2.1]),
        attenuation=np.array([0.8, 0.6, 0.4, 0.3])),       # less lossy
    absorption=uacpy.Thorp(),
)
source = uacpy.Source(depths=75.0, frequencies=100.0)
# Ranges start past one range step (~200 m), the first column a Cerveny run
# can fill (InfluenceCervenyCart never writes the first column).
receiver = uacpy.Receiver(depths=np.linspace(10, 450, 50),
                          ranges=np.linspace(300, 30000, 150))

gaussian = uacpy.Bellhop(backend='fortran', beam_type='gaussian', n_beams=500,
                         launch_angles_deg=(-85, 85)).run(env, source, receiver)

cerveny = uacpy.Bellhop(
    backend='fortran', beam_type='cerveny', n_beams=500,
    launch_angles_deg=(-85, 85),
    beam_width_type='M', beam_curvature='Z', eps_multiplier=0.7,
    r_loop=10000.0, n_image=2, ib_win=4, beam_shift=True).run(
    env, source, receiver)

# Line source: geometry lives on the Source (Cartesian spreading, not cylindrical)
line = uacpy.Bellhop(backend='fortran', beam_type='gaussian', n_beams=500).run(
    env, uacpy.Source(depths=source.depths, frequencies=source.frequencies,
                      source_type='line'),
    receiver)

# Three source depths in ONE binary call (all inside the 100 m water at r = 0);
# the default n_beams lets Bellhop count the beams (the Bellhop docstring)
array_source = uacpy.Source(depths=[20.0, 50.0, 80.0], frequencies=300.0)
multi = uacpy.Bellhop(backend='fortran', launch_angles_deg=(-85, 85)).run(
    env, array_source, receiver)
# One Field whose leading source_depth axis holds each source's field:
# multi.at(source_depth=z) is one source's 2-D Field.
print(f"  {multi!r}")
for depth in multi.coords['source_depth']:
    one = multi.at(source_depth=depth)
    tl = np.asarray(one.dB)
    # NaN = no data (r = 0, below the seafloor); +inf = no beam reached
    finite = tl[np.isfinite(tl)]
    print(f"    source depth {depth:5.1f} m → median TL "
          f"{np.median(finite):.1f} dB")

# Phased array: superpose(weights) sums wᵢ·pᵢ; exp(-i·k·n·d·sinθ) steers it θ
# down (d ≈ 6 λ at 300 Hz, so grating lobes recur every ≈10°)
array_depths = multi.coords['source_depth']
c_at_array = env.ssp.eval(depth=float(array_depths.mean())).value
k_at_array = 2 * np.pi * 300.0 / c_at_array
steering = np.exp(-1j * k_at_array * (array_depths - array_depths[0])
                  * np.sin(np.radians(STEER_DEG)))
steered = multi.superpose(weights=steering)
spacing_m = float(np.diff(array_depths)[0])
spacing_wavelengths = spacing_m * k_at_array / (2 * np.pi)
print(f"  phased array: {array_depths.size} elements {spacing_m:.0f} m apart "
      f"({spacing_wavelengths:.1f} λ), steered {STEER_DEG:.0f}° down → "
      f"median TL {np.nanmedian(steered.dB):.1f} dB")

rays = uacpy.Bellhop(backend='fortran', beam_type='hat_raycentered', n_beams=50,
                     beam_shift=True).run(
    env, source, receiver, run_mode=uacpy.RunMode.RAYS)

# Directional source: a sinc lobe BEAMWIDTH wide between its -3 dB points,
# tilted TILT_DEG below the horizontal (positive angles point down:
# source_receiver.md §Pitfalls "Beam-pattern angles are positive downward")
pattern_angles = np.linspace(-90.0, 90.0, 721)
lobe = 0.442946 * (pattern_angles - TILT_DEG) / (0.5 * BEAMWIDTH_DEG)
pattern_levels = 20.0 * np.log10(
    np.maximum(np.abs(np.sinc(lobe)), 10.0 ** (FLOOR_DB / 20.0)))
# the table covers every launch angle (a shorter one is refused)
directional_source = uacpy.Source(
    depths=source.depths, frequencies=source.frequencies,
    beam_pattern=np.column_stack([pattern_angles, pattern_levels]))
directional = uacpy.Bellhop(backend='fortran', beam_type='gaussian', n_beams=500,
                            launch_angles_deg=(-85, 85)).run(
    env, directional_source, receiver)

fig, _ = env.plot()
fig.savefig(OUT / 'example_04_environment.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6))
uacpy.plot.plot_field(gaussian, left, env=env, show_colorbar=False,
                 contours=[70, 85, 100],
                 title='Standard Gaussian beams\n(with Thorp attenuation)')
uacpy.plot.plot_field(cerveny, right, env=env, show_colorbar=False,
                 contours=[70, 85, 100],
                 title='Cerveny beams, minimum width\n(with beam shift)')
uacpy.plot.shared_colorbar(fig, (left, right), label='TL (dB)')
fig.suptitle('Gaussian vs Cerveny beams', fontsize='xx-large', fontweight='bold')
fig.savefig(OUT / 'example_04_beam_comparison.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6))
uacpy.plot.plot_field(gaussian, left, env=env, show_colorbar=False,
                 title="Point source (cylindrical)\nRunType: 'CB RR  '")
uacpy.plot.plot_field(line, right, env=env, show_colorbar=False,
                 title="Line source (Cartesian)\nRunType: 'CB XR  '")
uacpy.plot.shared_colorbar(fig, (left, right), label='TL (dB)')
fig.suptitle('Point vs line source', fontsize='xx-large', fontweight='bold')
fig.savefig(OUT / 'example_04_source_comparison.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

fig, ax = rays.plot(env=env)
ax.set_title("Ray trace with beam shift\nRunType: 'Rg RR S' — "
             "rays coloured by bounce type")
fig.savefig(OUT / 'example_04_rays.png', dpi=150, bbox_inches='tight')
plt.close(fig)

fig, axes = plt.subplots(1, array_depths.size,
                         figsize=(6 * array_depths.size, 5))
for ax, depth in zip(np.atleast_1d(axes), array_depths):
    # source= marks the panel's own source at r = 0 and its depth.
    uacpy.plot.plot_field(multi.at(source_depth=depth).to_dB(), ax, env=env,
                     show_colorbar=False,
                     source=uacpy.Source(depths=depth, frequencies=300.0),
                     title=f'Source depth = {depth:.0f} m')
uacpy.plot.shared_colorbar(fig, axes, label='TL (dB)')
fig.suptitle('Multi-source-depth: one binary call, one Field over source_depth',
             fontsize='x-large', fontweight='bold')
fig.savefig(OUT / 'example_04_multi_source.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# One source beside the phased sum of all three. The superposed Field has the
# receiver grid and phase reference, so it plots like any single-source field.
fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6))
# Each panel marks the sources it holds, at r = 0 km.
uacpy.plot.plot_field(multi.at(source_depth=50.0).to_dB(), left, env=env,
                 show_colorbar=False,
                 source=uacpy.Source(depths=50.0, frequencies=300.0),
                 title='One element\n(source depth 50 m, unit weight)')
uacpy.plot.plot_field(steered.to_dB(), right, env=env, show_colorbar=False,
                 source=array_source,
                 title=f'Three-element array, weights exp(-i·k·n·d·sinθ)\n'
                       f'(θ = {STEER_DEG:.0f}° down, d = {spacing_m:.0f} m = '
                       f'{spacing_wavelengths:.1f} λ)')
uacpy.plot.shared_colorbar(fig, (left, right), label='TL (dB)')
fig.suptitle('Field.superpose: the sources as a phased vertical array',
             fontsize='x-large', fontweight='bold')
fig.savefig(OUT / 'example_04_superposed_array.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)

# The directivity beside the field it produces (polar axes oriented like the
# TL panels: 0° along range, positive angles down)
fig = plt.figure(figsize=(18, 5.5))
directional_source.plot_beam_pattern(
    ax=fig.add_subplot(1, 3, 1, projection='polar'),
    title=f'Source directivity\n{BEAMWIDTH_DEG:.0f}° beam aimed at '
          f'{TILT_DEG:.0f}°')
omni_ax = fig.add_subplot(1, 3, 2)
uacpy.plot.plot_field(gaussian, omni_ax, env=env, show_colorbar=False,
                 title='Omnidirectional source\n(beam_pattern=None)')
dir_ax = fig.add_subplot(1, 3, 3)
uacpy.plot.plot_field(directional, dir_ax, env=env, show_colorbar=False,
                 title="Directional source\n(.sbp, RunType(3:3) = '*')")
# room for the two-line titles; before the colorbar, which takes its space
# from the panels as they stand
fig.subplots_adjust(top=0.74)
uacpy.plot.shared_colorbar(fig, (omni_ax, dir_ax), label='TL (dB)')
fig.suptitle('Source directivity shapes the field', fontsize='x-large',
             fontweight='bold')
fig.savefig(OUT / 'example_04_beam_pattern.png', dpi=150, bbox_inches='tight')
plt.close(fig)
