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
   and one sensor's particle motion in the three planes. The
   same traces in north, east and down along the environment's transect, and
   the 40 m sensor pitched 10° nose up, whose flow reads 10° more downward.
2. The band-averaged active intensity on a display grid: the mean flow of
   power, away from the source and along the guide.
3. One tone on a plain fine grid, derived without a stencil: the pressure
   and the two velocity components as level maps, the active intensity
   drawn over the transmission loss, its arrows bending around the nulls of
   the modes' interference that part 2's band average washes out, and the
   reactive intensity, pointing into those nulls.
4. Scooter on a sloping seafloor: it runs on a flat one, and
   projected_environment returns that seafloor, the one to draw under its
   field and to derive its velocity with.
5. The impedance check: summed over depth, band and range, |p|/(ρc|v_r|) is
   1/sqrt of the energy-weighted mean of cos²θ_n over the modes' grazing
   angles θ_n, so between 1 and c_b/c_w; the bottom loss brings it toward 1
   with range. The velocity records the medium of its cells, so the ρc·v of
   every sensor and the ratio p/v_r need no impedance of their own.

Uses: Receiver.with_gradient_stencil · Kraken(n_mesh=) · RunMode.BROADBAND ·
Field.particle_velocity · PropagationModel.projected_environment ·
VectorField.synthesize_time_series · VectorField.to_sensor_axes ·
VectorField.to_north_east_down · Environment(transect=) ·
VectorField.intensity(average='band' / 'time') ·
VectorField.reactive_intensity · VectorField.azimuth · VectorField.window ·
VectorField.at ·
VectorField.in_pressure_units · VectorField.specific_impedance ·
VectorField.characteristic_impedance ·
plot_vector_traces(show_hodograph=) ·
plot_intensity(background='tl') · plot_vector_field(style='levels') ·
Scooter · acoustics.critical_angle_deg ·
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
SOURCE_DEPTH = 25.0                                   # m
env = uacpy.Environment(
    name='Pekeris waveguide', bathymetry=DEPTH, ssp=C_WATER,
    bottom=uacpy.BoundaryProperties(sound_speed=C_SEABED, density=1.5,
                                    attenuation=0.5),
    transect=((45.0, -5.0), (45.0, -3.73)))           # 99.9 km due east
band = np.arange(100.0, 301.0, 1.0)                   # Hz: a 1 s record
h = C_WATER / band.max() / 50                         # λ/50 at 300 Hz: 0.1 m

# ── 1. Four vector sensors at 3 km, a shaded LFM pulse ──────────────────────
source = uacpy.Source(depths=SOURCE_DEPTH,
                      frequencies=band)               # the BROADBAND band
SENSOR_RANGE = 3000.0                                 # m
sensors = uacpy.Receiver(depths=[20.0, 40.0, 60.0, 80.0],
                         ranges=[SENSOR_RANGE])
stencil = sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)
# Kraken interpolates its modes between mesh points: 57 points per wavelength
# keep the depth gradient within the derivation's 0.5 dB in every bin. n_mesh
# is the count at the deck's frequency, the band's lowest; Kraken scales it
# with f across the band.
kraken = uacpy.Kraken(n_mesh=int(np.ceil(57 * DEPTH * band[0] / C_WATER)))
H = kraken.run(env, source, stencil, uacpy.RunMode.BROADBAND)
# The derivation reads the environment the engine ran on (part 4 shows why)
env_run = kraken.projected_environment(env, source, stencil,
                                       uacpy.RunMode.BROADBAND)
vs = H.particle_velocity(env_run, receiver=sensors)
print(f"  stencil h = {h * 100:.0f} cm: {stencil.depths.size} depths x "
      f"{stencil.ranges.size} ranges run for {sensors.depths.size} sensors, "
      f"Kraken n_mesh = {kraken.n_mesh} at {band[0]:.0f} Hz")

# The waveform is the source pressure in Pa at 1 m, so the channels come out
# in Pa and m/s; the Hann shading keeps the sweep inside the 100-300 Hz band
RATE = 4000.0
_, chirp = lfm_chirp(150.0, 250.0, 0.1, sample_rate=RATE)
chirp = chirp * np.hanning(chirp.size)
traces = vs.synthesize_time_series(source_waveform=chirp, sample_rate=RATE)
# bearing_deg: the direction the sound travels, from the sensors' x axis
xyz = traces.to_sensor_axes(bearing_deg=30.0)
# The velocity recorded ρ and c at each sensor: ρc·v is in Pa, like p
pa = xyz.in_pressure_units()
for depth in sensors.depths:
    peak = {name: np.max(np.abs(part.data))
            for name, part in pa.at(depth=depth).parts.items()}
    print(f"  sensor at {depth:2.0f} m: peak p {peak['pressure'] * 1e3:.3f} "
          f"mPa, ρc·v x/y/z {peak['x'] * 1e3:.3f} / "
          f"{peak['y'] * 1e3:.3f} / {peak['z'] * 1e3:.3f} mPa")
# The time-averaged intensity points the way the energy goes
flow = xyz.intensity(average='time')
heading = flow.azimuth().at(depth=40.0).data.item()   # degrees, x toward y
print(f"  energy propagates along {heading:.2f}° from the sensors' x axis; "
      f"the source lies at {(heading + 180.0) % 360.0:.2f}°")

# The 30° traces turned to north, east and down: the run recorded the
# transect, whose compass bearing at 3 km is 89.58°
ned = xyz.to_north_east_down()
compass = ned.intensity(average='time').azimuth().at(depth=40.0).data.item()
print(f"  along the transect the energy goes toward {compass:.2f}° from "
      f"north (orientation {ned.orientation!r})")
# The 40 m sensor heading along the flow, pitched 10° nose up: the flow
# reads 10° more downward than for the level sensor
level = ned.at(depth=40.0)
tilted = level.rotate_axes(yaw_deg=compass, pitch_deg=10.0)
level_flow = level.intensity(average='time').declination().data.item()
tilted_flow = tilted.intensity(average='time').declination().data.item()
print(f"  flow declination: level {level_flow:.2f}°, "
      f"pitched 10° nose up {tilted_flow:.2f}°")

t_direct = SENSOR_RANGE / C_WATER                     # 2 s: the first arrival
# ρc·v in Pa: the channels on the pressure's scale
fig, axes = plot_vector_traces(
    pa.window(time=(t_direct - 0.05, t_direct + 0.35)), figsize=(12, 8),
    title='Four vector sensors at 3 km: a shaded LFM 150-250 Hz travelling '
          'along 30°')
fig.savefig(OUT / 'example_51a_vector_sensor_traces.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51a_vector_sensor_traces.png'}")

# One sensor's particle motion over 20 ms about the peak of the first
# arrival; the top view draws y downward (z is down), so the 30° line
# descends to the right
one = xyz.at(depth=40.0)
first = one.pressure.window(time=(t_direct, t_direct + 0.1))
t_peak = first.coords['time'][np.argmax(np.abs(first.data))]
fig, axes = plot_vector_traces(
    one.window(time=(t_peak - 0.01, t_peak + 0.01)), show_hodograph=True,
    figsize=(13, 7),
    title='The sensor at 40 m, 20 ms of the first arrival')
fig.savefig(OUT / 'example_51b_particle_motion.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51b_particle_motion.png'}")

# The same motion in north, east and down: the top view is north across and
# east down, so the motion lies along east
fig, axes = plot_vector_traces(
    ned.at(depth=40.0).window(time=(t_peak - 0.01, t_peak + 0.01)),
    show_hodograph=True, figsize=(13, 7),
    title='The sensor at 40 m in north, east and down')
fig.savefig(OUT / 'example_51h_north_east_down_motion.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51h_north_east_down_motion.png'}")

# ── 2. Band-averaged active intensity on a display grid ─────────────────────
# Every 1 Hz bin weighs the same (a flat source spectrum); for the mean to
# wash out the modes' interference the bins must resolve the arrivals (1/Δf
# longer than their spread)
display = uacpy.Receiver(depths=np.arange(2.5, 100.0, 2.5),
                         ranges=np.arange(500.0, 10001.0, 250.0))
grid = display.with_gradient_stencil(depth_spacing=h, range_spacing=h)
H_map = kraken.run(env, source, grid, uacpy.RunMode.BROADBAND)
env_map = kraken.projected_environment(env, source, grid,
                                       uacpy.RunMode.BROADBAND)
vs_map = H_map.particle_velocity(env_map, receiver=display)
iv = vs_map.intensity(average='band')
I_r, I_z = iv.radial.data, iv.vertical.data
print(f"  band-averaged intensity on {I_r.size} cells: I_r > 0 (away from "
      f"the source) on {np.mean(I_r > 0):.0%} of them, median |I_z|/I_r "
      f"{np.median(np.abs(I_z) / I_r):.3f}")
# The arrows point along the flow as drawn (km across, m down), so the
# section's vertical exaggeration steepens them, as it would a ray
fig, ax = plot_intensity(iv, env=env_map, figsize=(11, 5),
                         title='Active intensity, band average 100-300 Hz')
fig.savefig(OUT / 'example_51c_band_averaged_intensity.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51c_band_averaged_intensity.png'}")

# ── 3. One tone: v_r and v_z maps, active and reactive intensity ───────────
# Three trapped modes at 50 Hz: the interference of one frequency, which the
# band average of part 2 washes out. On a plain grid at λ/20 the derivation
# needs no stencil: it differentiates on the grid and every cell gets a
# velocity.
TONE = 50.0
tone_source = uacpy.Source(depths=SOURCE_DEPTH, frequencies=TONE)
section = uacpy.Receiver(depths=np.arange(1.5, DEPTH, 1.5),
                         ranges=np.arange(500.0, 5001.0, 1.5))
p_tone = kraken.run(env, tone_source, section)
env_tone = kraken.projected_environment(env, tone_source, section)
vs_tone = p_tone.particle_velocity(env_tone)
fig, axes = plot_vector_field(
    vs_tone, style='levels', env=env_tone, figsize=(16, 4.5),
    title=f'{TONE:.0f} Hz: the pressure and the two velocity components')
fig.savefig(OUT / 'example_51d_velocity_maps.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51d_velocity_maps.png'}")

# A velocity holds its pressure, so plot_intensity draws its active
# intensity over its transmission loss
fig, ax = plot_intensity(
    vs_tone, background='tl', env=env_tone, figsize=(11, 5),
    title=f'Active intensity at {TONE:.0f} Hz over the transmission loss')
fig.savefig(OUT / 'example_51e_intensity_over_tl.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51e_intensity_over_tl.png'}")

# The reactive intensity carries no power on average: it points down the
# gradient of the mean-square pressure, into the nulls
fig, ax = plot_intensity(
    vs_tone.reactive_intensity(), env=env_tone, figsize=(11, 5),
    title=f'Reactive intensity at {TONE:.0f} Hz')
fig.savefig(OUT / 'example_51f_reactive_intensity.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51f_reactive_intensity.png'}")

# ── 4. Scooter on a sloping seafloor: the environment it ran on ─────────────
# Scooter solves a range-independent guide: given a seafloor rising from
# 100 m to 60 m it runs on a flat one and says so (one FallbackWarning from
# run, the same from projected_environment). Its field belongs over the
# seafloor projected_environment returns, the environment to derive its
# velocity with too.
sloping = uacpy.Environment(
    name='Sloping seafloor', bathymetry=[(0.0, DEPTH), (6000.0, 60.0)],
    ssp=C_WATER, bottom=env.bottom)
scooter = uacpy.Scooter()
tl_grid = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 99),
                         ranges=np.linspace(100.0, 6000.0, 300))
tl_source = uacpy.Source(depths=SOURCE_DEPTH, frequencies=200.0)
tl = scooter.run(sloping, tl_source, tl_grid)
seen = scooter.projected_environment(sloping, tl_source, tl_grid)
print(f"  Scooter ran on a flat seafloor at {seen.depth:.0f} m, given one "
      f"from {DEPTH:.0f} m to 60 m")
fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
tl.plot(env=sloping, ax=axes[0], vmin=40.0, vmax=80.0,
        title='Scooter over the slope it was given')
tl.plot(env=seen, ax=axes[1], vmin=40.0, vmax=80.0,
        title='Scooter over projected_environment: the seafloor it ran on')
fig.tight_layout()
fig.savefig(OUT / 'example_51g_projected_environment.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_51g_projected_environment.png'}")

# ── 5. |p| against ρc|v_r|: the modes' grazing angles ───────────────────────
# A mode is a pair of plane waves at its grazing angle θ_n (Brekhovskikh &
# Lysanov, Fundamentals of Ocean Acoustics, §6.7.1), so |p|/(ρc|v_r|) is
# 1/cos θ_n, and a trapped mode lies below the critical angle, cos θ_c =
# c_w/c_b (Jensen et al., Computational Ocean Acoustics, eq. 2.187). Cell by
# cell the modes interfere and the ratio swings far either side of 1; summed
# over depth, band and range the cross terms average out (Jensen et al.
# eq. 5.18), leaving a ratio between 1 and c_b/c_w that the bottom loss,
# stripping the steep modes first, brings toward 1 with range.
print(f"  1 <= sqrt(Σ|p|² / Σ(ρc|v_r|)²) <= c_b/c_w = "
      f"{C_SEABED / C_WATER:.4f} = 1/cos θ_c, θ_c = "
      f"{critical_angle_deg(C_SEABED, C_WATER):.1f}°")
for near, far in ((500.0, 2000.0), (2500.0, 5000.0), (5500.0, 10000.0)):
    cut = vs_map.window(range=(near, far))
    p, rho_c_v = cut.pressure.p, cut.in_pressure_units().radial.data
    ratio = np.sqrt(np.sum(np.abs(p) ** 2) / np.sum(np.abs(rho_c_v) ** 2))
    # p/v_r of every cell over ρc of its medium (depth, range, frequency)
    cells = (np.abs(cut.specific_impedance()['radial'].data)
             / cut.characteristic_impedance().data[..., None])
    print(f"  {near / 1e3:4.1f}-{far / 1e3:4.1f} km: {ratio:.4f} (cell by "
          f"cell {cells.min():.2f} to {cells.max():.2f})")
