"""Vector sensors and acoustic intensity in a shallow-water waveguide.

A Pekeris waveguide (100 m of 1500 m/s water over a 1700 m/s seabed) seen
through the particle velocity a vector sensor measures beside the pressure.
A model returns the pressure; Field.particle_velocity takes its gradient by
Euler's equation, v = (i/(ωρ))·∇p in uacpy's exp(+iωt) convention, on a
receiver Receiver.with_gradient_stencil lays out for it: five points λ/50
apart around each output position, on each axis. v_r is positive away from
the source and v_z positive down, like depth.

1. Four vector sensors at 3 km receive a shaded LFM pulse: the pressure and
   the three velocity channels along the sensors' own axes (the sound
   travels along 30° from each sensor's x axis, so the source lies at
   210°), the direction of propagation read back from the mean intensity,
   and one sensor's particle motion in the three planes.
2. The band-averaged active intensity on a display grid: the mean flow of
   power, away from the source and along the guide.
3. The particle velocity of one tone at eight instants of its cycle: the
   pattern travels away from the source; most of the water swings back and
   forth along a nearly fixed line, and just under the surface the motion
   opens into a near circle.
4. Scooter on a sloping seafloor: it runs on a flat one, and
   projected_environment returns that seafloor, the one to draw under its
   field and to derive its velocity with.
5. The impedance check: summed over depth, band and range, |p|/(ρc|v_r|) is
   1/sqrt of the energy-weighted mean of cos²θ_n over the modes' grazing
   angles θ_n, so between 1 and c_b/c_w; the bottom loss brings it toward 1
   with range.

Uses: Receiver.with_gradient_stencil · Kraken(n_mesh=) · RunMode.BROADBAND ·
Field.particle_velocity · PropagationModel.projected_environment ·
VectorField.synthesize_time_series · VectorField.to_sensor_axes ·
VectorField.intensity(average='band' / 'time') · VectorField.window ·
VectorField.at ·
plot_vector_traces(show_hodograph=, impedance=) · plot_intensity ·
plot_vector_field(phase_deg=) · Scooter · acoustics.critical_angle_deg ·
acoustic_signal.lfm_chirp
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy.acoustic_signal import lfm_chirp
from uacpy.acoustics import critical_angle_deg
from uacpy.plot import plot_intensity, plot_vector_field, plot_vector_traces

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

C_WATER, C_SEABED, DEPTH = 1500.0, 1700.0, 100.0      # m/s, m/s, m
SOURCE_DEPTH, DECK_FREQUENCY = 25.0, 200.0            # m, Hz
env = uacpy.Environment(
    name='Pekeris waveguide', bathymetry=DEPTH, ssp=C_WATER,
    bottom=uacpy.BoundaryProperties(sound_speed=C_SEABED, density=1.5,
                                    attenuation=0.5))
RHO_C = 1000.0 * env.water_density * C_WATER          # Pa·s/m, ρ in kg/m³
band = np.arange(100.0, 301.0, 1.0)                   # Hz: a 1 s record
h = C_WATER / band.max() / 50                         # λ/50 at 300 Hz: 0.1 m


def kraken_for(deck_frequency):
    """Kraken with its mode mesh at 57 points per wavelength in the water.

    Kraken interpolates its modes linearly between mesh points, so the
    depth gradient is only as good as the mesh. 57 points per wavelength,
    the count the derivation's warning asks for, keeps it within the 0.5 dB
    target on any stencil. n_mesh counts points at the source's frequency
    and a band run scales it, so the density holds in every bin.
    """
    return uacpy.Kraken(
        n_mesh=int(np.ceil(57 * DEPTH * deck_frequency / C_WATER)))


# ── 1. Four vector sensors at 3 km, a shaded LFM pulse ──────────────────────
source = uacpy.Source(depths=SOURCE_DEPTH, frequencies=DECK_FREQUENCY)
SENSOR_RANGE = 3000.0                                 # m
sensors = uacpy.Receiver(depths=[20.0, 40.0, 60.0, 80.0],
                         ranges=[SENSOR_RANGE])
stencil = sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)
kraken = kraken_for(DECK_FREQUENCY)
H = kraken.run(env, source, stencil, uacpy.RunMode.BROADBAND,
               frequencies=band)
# The densities and the seafloor the derivation reads are those of the
# environment the engine ran on. Kraken reads this one whole, so it is a
# copy with the same content here; part 4 is a case where it is not.
env_run = kraken.projected_environment(env, source, stencil,
                                       uacpy.RunMode.BROADBAND,
                                       frequencies=band)
vs = H.particle_velocity(env_run, receiver=sensors)
print(f"  stencil h = {h * 100:.0f} cm: {stencil.depths.size} depths x "
      f"{stencil.ranges.size} ranges run for {sensors.depths.size} sensors, "
      f"Kraken n_mesh = {kraken.n_mesh} at {DECK_FREQUENCY:.0f} Hz")

# The source waveform is the source pressure in Pa at 1 m, so the channels
# come out in Pa and m/s; a waveform of your own goes in the same way. A
# Hann-shaded sweep keeps its spectrum inside the 100-300 Hz band, so the
# rectangular band edge cuts nothing; an unshaded one would ring there.
RATE = 4000.0
_, chirp = lfm_chirp(150.0, 250.0, 0.1, sample_rate=RATE)
chirp = chirp * np.hanning(chirp.size)
traces = vs.synthesize_time_series(source_waveform=chirp, sample_rate=RATE)
# bearing_deg is the direction the sound travels, source to sensor, from
# each sensor's x axis toward its y axis.
xyz = traces.to_sensor_axes(bearing_deg=30.0)
for depth in sensors.depths:
    peak = {name: np.max(np.abs(part.data))
            for name, part in xyz.at(depth=depth).parts.items()}
    print(f"  sensor at {depth:2.0f} m: peak p {peak['pressure'] * 1e3:.3f} "
          f"mPa, ρc·v x/y/z {RHO_C * peak['x'] * 1e3:.3f} / "
          f"{RHO_C * peak['y'] * 1e3:.3f} / {RHO_C * peak['z'] * 1e3:.3f} mPa")
# The mean of p(t)·v(t) over the record, the active intensity, points the
# way the energy goes; the source lies the opposite way.
flow = xyz.intensity(average='time')
heading = np.degrees(np.arctan2(np.sum(flow.y.data), np.sum(flow.x.data)))
print(f"  energy propagates along {heading:.2f}° from the sensors' x axis; "
      f"the source lies at {(heading + 180.0) % 360.0:.2f}°")

t_direct = SENSOR_RANGE / C_WATER                     # 2 s: the first arrival
fig, axes = plot_vector_traces(
    xyz.window(time=(t_direct - 0.05, t_direct + 0.35)), impedance=RHO_C,
    figsize=(12, 8),
    title='Four vector sensors at 3 km: a shaded LFM 150-250 Hz travelling '
          'along 30°')
fig.savefig(OUT / 'example_51a_vector_sensor_traces.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51a_vector_sensor_traces.png'}")

# One sensor's particle motion over 20 ms about the peak of the first
# arrival. The top view draws y downward, the view from above of a
# right-handed frame with z down, so the 30° line descends to the right.
one = xyz.at(depth=40.0)
time = one.pressure.coords['time']
first = (time >= t_direct) & (time <= t_direct + 0.1)
t_peak = time[first][np.argmax(np.abs(one.pressure.data.ravel()[first]))]
fig, axes = plot_vector_traces(
    one.window(time=(t_peak - 0.01, t_peak + 0.01)), show_hodograph=True,
    impedance=RHO_C, figsize=(13, 7),
    title='The sensor at 40 m, 20 ms of the first arrival')
fig.savefig(OUT / 'example_51b_particle_motion.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51b_particle_motion.png'}")

# ── 2. Band-averaged active intensity on a display grid ─────────────────────
# The same 1 Hz band, every bin weighing the same: the mean intensity of a
# source with a flat spectrum over 100-300 Hz. For that mean to wash out the
# interference between the modes, the bins must resolve the arrivals (1/Δf
# longer than their spread); a coarser comb keeps part of it.
display = uacpy.Receiver(depths=np.arange(5.0, 100.0, 5.0),
                         ranges=np.arange(500.0, 10001.0, 500.0))
grid = display.with_gradient_stencil(depth_spacing=h, range_spacing=h)
H_map = kraken.run(env, source, grid, uacpy.RunMode.BROADBAND,
                   frequencies=band)
env_map = kraken.projected_environment(env, source, grid,
                                       uacpy.RunMode.BROADBAND,
                                       frequencies=band)
vs_map = H_map.particle_velocity(env_map, receiver=display)
iv = vs_map.intensity(average='band')
I_r, I_z = iv.radial.data, iv.vertical.data
print(f"  band-averaged intensity on {I_r.size} cells: I_r > 0 (away from "
      f"the source) on {np.mean(I_r > 0):.0%} of them, median |I_z|/I_r "
      f"{np.median(np.abs(I_z) / I_r):.3f}")
# Each arrow points along the flow as drawn, range in km and depth in m, so
# it carries the section's vertical exaggeration, as a ray drawn on the
# same axes would. The title states it, read off the axes once laid out
# (a two-line title holds their size while the second line is filled in).
title = 'Active intensity, band average 100-300 Hz'
fig, ax = plot_intensity(iv, env=env_map, figsize=(11, 5),
                         title=f'{title}\n…')
fig.canvas.draw()
box = ax.get_window_extent()
stretch = ((abs(np.diff(ax.get_xlim())[0]) * 1e3 / box.width)
           / (abs(np.diff(ax.get_ylim())[0]) / box.height))
one_degree = np.degrees(np.arctan(stretch * np.tan(np.radians(1.0))))
ax.set_title(f'{title}\ndepth stretched {stretch:.0f}× against range: a '
             f'flow 1° off the horizontal is drawn {one_degree:.0f}° off')
fig.savefig(OUT / 'example_51c_band_averaged_intensity.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51c_band_averaged_intensity.png'}")

# ── 3. One tone's particle velocity at eight instants of its cycle ──────────
# Three trapped modes at 50 Hz. The section is 2.5 wavelengths of range by
# the water column, a quarter wavelength between arrows and drawn at about
# one scale across and down, so each arrow points the way the water moves
# (Fahy, Sound Intensity, Fig. 3.11 draws the same eight phases). The
# pattern travels away from the source. Over a cycle each cell's velocity
# traces an ellipse (Fahy §3.7.3): a flat one through most of the water,
# where the arrows swing back and forth along a nearly fixed line, and a
# near circle just under the pressure-release surface, where v_z is as
# large as v_r and the arrows turn.
TONE = 50.0
tone_source = uacpy.Source(depths=SOURCE_DEPTH, frequencies=TONE)
section = uacpy.Receiver(depths=np.arange(4.0, DEPTH, 8.0),
                         ranges=np.arange(3000.0, 3076.0, 7.5))
h_tone = C_WATER / TONE / 50                          # λ/50 at 50 Hz: 0.6 m
tone_grid = section.with_gradient_stencil(depth_spacing=h_tone,
                                          range_spacing=h_tone)
tone_kraken = kraken_for(TONE)
p_tone = tone_kraken.run(env, tone_source, tone_grid)
env_tone = tone_kraken.projected_environment(env, tone_source, tone_grid)
vs_tone = p_tone.particle_velocity(env_tone, receiver=section)


def roundness(velocity):
    """Minor over major semi-axis of the ellipse each cell's velocity
    traces over a cycle: Re(V·exp(iφ)) has the singular values of
    [Re V, Im V] as its semi-axes, and motion along a line has no minor
    axis."""
    V = np.stack([velocity.radial.data, velocity.vertical.data], axis=-1)
    semi_axes = np.linalg.svd(np.stack([V.real, V.imag], axis=-1),
                              compute_uv=False)
    return semi_axes[..., 1] / semi_axes[..., 0]


shallow = np.median(roundness(vs_tone.at(depth=4.0)))
deep = np.median(roundness(vs_tone.window(depth=(40.0, DEPTH))))
print(f"  {TONE:.0f} Hz at 3 km: the motion's minor axis is {shallow:.2f} of "
      f"its major one at 4 m, {deep:.2f} below 40 m (medians)")
# At 18 x 10 inches each of the eight panels is wide enough for all 11 x 12
# arrows: the plotter drops arrows closer than 0.3 inch on the page.
fig, axes = plot_vector_field(
    vs_tone, phase_deg=(0, 45, 90, 135, 180, 225, 270, 315), env=env_tone,
    figsize=(18, 10),
    title=f'Particle velocity at {TONE:.0f} Hz over one cycle, 3 km')
fig.savefig(OUT / 'example_51d_velocity_over_a_cycle.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51d_velocity_over_a_cycle.png'}")

# ── 4. Scooter on a sloping seafloor: the environment it ran on ─────────────
# Scooter solves a range-independent guide. Given a seafloor rising from
# 100 m to 60 m it runs on one flat seafloor and says so: one
# FallbackWarning from run, and the same one from projected_environment,
# which repeats run's first two stages without launching. Drawn over the
# slope, the map hides water the engine solved in and shows none of the
# slope's effects; over projected_environment the seafloor is where the
# engine's water ends. That is also the environment to give
# Field.particle_velocity for this field.
sloping = uacpy.Environment(
    name='Sloping seafloor', bathymetry=[(0.0, DEPTH), (6000.0, 60.0)],
    ssp=C_WATER, bottom=env.bottom)
scooter = uacpy.Scooter()
tl_grid = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 99),
                         ranges=np.linspace(100.0, 6000.0, 300))
tl = scooter.run(sloping, source, tl_grid)
seen = scooter.projected_environment(sloping, source, tl_grid)
print(f"  Scooter ran on a flat seafloor at {seen.depth:.0f} m, given one "
      f"from {DEPTH:.0f} m to 60 m")
fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
tl.plot(env=sloping, ax=axes[0], vmin=40.0, vmax=80.0,
        title='Scooter over the slope it was given')
tl.plot(env=seen, ax=axes[1], vmin=40.0, vmax=80.0,
        title='Scooter over projected_environment: the seafloor it ran on')
fig.tight_layout()
fig.savefig(OUT / 'example_51e_projected_environment.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51e_projected_environment.png'}")

# ── 5. |p| against ρc|v_r|: the modes' grazing angles ───────────────────────
# A mode is a pair of plane waves at its grazing angle θ_n, its horizontal
# wavenumber k·cos θ_n (Brekhovskikh & Lysanov, Fundamentals of Ocean
# Acoustics, §6.7.1), so its v_r is p·cos θ_n/(ρc): |p|/(ρc|v_r|) is
# 1/cos θ_n, not 1. A trapped mode lies below the critical grazing angle,
# cos θ_c = c_w/c_b (Jensen et al., Computational Ocean Acoustics,
# §2.4.5.1, eq. 2.187: k_seabed < k_r < k_water). Cell by cell the modes
# interfere, and near the nulls the ratio runs far under 1 and far over it.
# Summed over the water column, the band and a range window, the cross
# terms average out (the incoherent mode sum, Jensen et al. §5.2.1,
# eq. 5.18), leaving 1/sqrt(mean cos²θ_n), each mode weighted by its
# energy: between 1 and c_b/c_w. The bottom loss strips the steep modes
# first, so the ratio falls toward 1 with range. Kraken's default
# phase-speed window reaches past c_b, where kraken.exe solves a few
# steeper modes over a rigid floor; they lose their energy within the
# first kilometres (without them, c_high=1700, the 0.5-2 km ratio is 0.2 %
# lower).
print(f"  1 <= sqrt(Σ|p|² / Σ(ρc|v_r|)²) <= c_b/c_w = "
      f"{C_SEABED / C_WATER:.4f} = 1/cos θ_c, θ_c = "
      f"{critical_angle_deg(C_SEABED, C_WATER):.1f}°")
for near, far in ((500.0, 2000.0), (2500.0, 5000.0), (5500.0, 10000.0)):
    cut = vs_map.window(range=(near, far))
    p, rho_c_v = cut.pressure.p, RHO_C * cut.radial.data
    ratio = np.sqrt(np.sum(np.abs(p) ** 2) / np.sum(np.abs(rho_c_v) ** 2))
    cells = np.abs(p) / np.abs(rho_c_v)
    print(f"  {near / 1e3:4.1f}-{far / 1e3:4.1f} km: {ratio:.4f} (cell by "
          f"cell {cells.min():.2f} to {cells.max():.2f})")
