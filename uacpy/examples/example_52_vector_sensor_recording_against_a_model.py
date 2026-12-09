"""A vector sensor's recording against the model, in north, east and down.

A vector sensor records the pressure and three velocity channels in its own
body axes, and an IMU records its heading, pitch and roll. This example shows
how to hold such a recording against a model: bring it to north, east and
down, where the model is, and compare. The recording here is a STAND-IN: the
model's own traces as a tilted sensor would record them, plus noise, reduced
to plain arrays, which is all a recorder file holds.

1. The model: a Pekeris waveguide (100 m of 1500 m/s water over a 1700 m/s
   seabed) along a transect due east, one vector sensor at 40 m and 3 km from
   a source at 25 m, a shaded LFM pulse, in north, east and down.
2. The stand-in recording: those traces seen by a sensor at heading 120°,
   pitched 4° and rolled -3°, with a little noise, kept as arrays.
3. From the arrays: a VectorField with its attitude and its medium, turned to
   north, east and down; the direction and slope of the time-averaged
   intensity and the rms difference of the traces against the model; the
   recording's traces and particle motion.
4. The plane-wave check |p| / |ρc·v| on the recording, and the model's
   specific impedance p/v over depth and range, which is not ρc.

Uses: Receiver.with_gradient_stencil · Field.particle_velocity ·
VectorField.synthesize_time_series · VectorField.rotate_axes ·
VectorField(orientation=, density=, sound_speed=) ·
VectorField.to_north_east_down · VectorField.intensity(average='time') ·
VectorField.azimuth · VectorField.declination · VectorField.in_pressure_units ·
VectorField.norm · VectorField.specific_impedance · plot_vector_traces ·
Field.plot
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import uacpy
from uacpy.acoustic_signal import lfm_chirp
from uacpy.plot import plot_vector_traces

OUT = Path(os.environ.get('UACPY_EXAMPLE_OUTPUT')
           or Path(__file__).parent / 'output')
OUT.mkdir(parents=True, exist_ok=True)

# ── 1. The model, in north, east and down ───────────────────────────────────
C_WATER, DEPTH = 1500.0, 100.0                        # m/s, m
env = uacpy.Environment(
    name='Pekeris waveguide', bathymetry=DEPTH, ssp=C_WATER,
    bottom=uacpy.BoundaryProperties(sound_speed=1700.0, density=1.5,
                                    attenuation=0.5),
    transect=((45.0, -5.0), (45.0, -3.73)))           # 99.9 km due east
band = np.arange(100.0, 301.0, 1.0)                   # Hz
h = C_WATER / band.max() / 50                         # λ/50 at 300 Hz
source = uacpy.Source(depths=25.0, frequencies=band)
sensor = uacpy.Receiver(depths=[40.0], ranges=[3000.0])
stencil = sensor.with_gradient_stencil(depth_spacing=h, range_spacing=h)
kraken = uacpy.Kraken(n_mesh=int(np.ceil(57 * DEPTH * band[0] / C_WATER)))
H = kraken.run(env, source, stencil, uacpy.RunMode.BROADBAND)
env_run = kraken.projected_environment(env, source, stencil,
                                       uacpy.RunMode.BROADBAND)
velocity = H.particle_velocity(env_run, receiver=sensor)

RATE = 4000.0                                         # Hz
_, chirp = lfm_chirp(150.0, 250.0, 0.1, sample_rate=RATE)
chirp = chirp * np.hanning(chirp.size)                # shaded, 1 Pa at 1 m
model = velocity.synthesize_time_series(
    source_waveform=chirp, sample_rate=RATE).to_north_east_down()

# ── 2. A stand-in recording: the model seen by a tilted sensor, plus noise ──
# yaw (heading from north), pitch, roll: the IMU attitude of the sensor
YAW, PITCH, ROLL = 120.0, 4.0, -3.0                   # degrees
body = model.rotate_axes(yaw_deg=YAW, pitch_deg=PITCH, roll_deg=ROLL)
DENSITY = env_run.water_density                       # g/cm³
rho_c = 1000.0 * DENSITY * C_WATER                    # Pa·s/m, to scale v
noise = 0.02 * np.max(np.abs(model.pressure.data))    # 2 % of the peak, Pa
rng = np.random.default_rng(0)
n = body.pressure.data.size
p = body.pressure.data.ravel() + noise * rng.standard_normal(n)
vx, vy, vz = (body.parts[name].data.ravel()
              + noise / rho_c * rng.standard_normal(n) for name in 'xyz')
# From here on only plain arrays: p (Pa), vx, vy, vz (m/s), the sample rate
# and the IMU attitude; the recorder's clock starts at 0

# ── 3. The workflow on the recording ────────────────────────────────────────
time = np.arange(p.size) / RATE
parts = {name: uacpy.Field(data=data, coords={'time': time}, kind=kind,
                           unit=unit)
         for name, data, kind, unit in (
             ('pressure', p, 'pressure', 'Pa'),
             ('x', vx, 'velocity_x', 'm/s'), ('y', vy, 'velocity_y', 'm/s'),
             ('z', vz, 'velocity_z', 'm/s'))}
recorded = uacpy.VectorField(
    parts, frame='sensor', orientation=('north_east_down', YAW, PITCH, ROLL),
    density=DENSITY, sound_speed=C_WATER)             # g/cm³, m/s there
recording = recorded.to_north_east_down()

for label, vf in (('model', model), ('recording', recording)):
    flow = vf.intensity(average='time')
    print(f"  {label:9s}: energy toward {flow.azimuth().data.item():7.2f}° "
          f"from north, declination {flow.declination().data.item():5.2f}°")
print(f"  noise added to each velocity trace: {noise / rho_c:.2e} m/s rms")
for name, word in zip('xyz', ('north', 'east', 'down')):
    miss = recording.parts[name].data.ravel() - model.parts[name].data.ravel()
    ref = model.parts[name].data.ravel()
    print(f"  {word:5s} trace: rms difference {np.std(miss):.2e} m/s of "
          f"{np.sqrt(np.mean(ref ** 2)):.2e} m/s rms in the model")

# 100 ms about the peak of the pressure: the traces and the particle motion
t_peak = time[np.argmax(np.abs(p))]
fig, axes = plot_vector_traces(
    recording.window(time=(t_peak - 0.05, t_peak + 0.05)),
    show_hodograph=True, figsize=(13, 7),
    title='The recording in north, east and down, 100 ms about its peak')
fig.savefig(OUT / 'example_52a_recording_north_east_down.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_52a_recording_north_east_down.png'}")

# ── 4. The plane-wave check and the specific impedance ──────────────────────
# One plane wave has |p| = |ρc·v| in any direction, so the check holds on any
# axes and reads 1. The modes' interference moves the ratio to either side of
# 1, and the noise widens the spread a little
rho_c_v = recording.in_pressure_units().norm().data
ratio = np.abs(recording.pressure.data) / rho_c_v
strong = np.abs(recording.pressure.data) > 0.2 * np.abs(p).max()
q05, q50, q95 = np.percentile(ratio[strong], (5, 50, 95))
print(f"  |p| / |ρc·v| over the {strong.sum()} samples above 20 % of the "
      f"peak: median {q50:.2f}, 5-95 % {q05:.2f} to {q95:.2f}")

# A 50 Hz tone on a plain grid: p / v_radial and p / v_vertical over depth and
# range: |p/v| in Pa·s/m on a log scale beside its phase, 0 where energy is
# carried and ±π/2 where the field is reactive (a plane wave reads ρc)
tone = uacpy.Source(depths=25.0, frequencies=50.0)
section = uacpy.Receiver(depths=np.arange(1.5, DEPTH, 1.5),
                         ranges=np.arange(500.0, 3000.0, 1.5))
p_tone = kraken.run(env, tone, section)
env_tone = kraken.projected_environment(env, tone, section)
impedance = p_tone.particle_velocity(env_tone).specific_impedance()
print(f"  ρc at the sensor: {rho_c:.2e} Pa·s/m")
for name, part in (('p/v_r', impedance['radial']),
                   ('p/v_z', impedance['vertical'])):
    middle = np.median(np.abs(part.data)) / rho_c
    print(f"  median |{name}| / ρc = {middle:.2f}")
fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
for row, name in zip(axes, ('radial', 'vertical')):
    impedance[name].plot(ax=row[0], env=env_tone)
    impedance[name].plot(ax=row[1], env=env_tone, value='phase')
fig.savefig(OUT / 'example_52b_specific_impedance.png', dpi=150,
            bbox_inches='tight')
plt.close(fig)
print(f"wrote {OUT / 'example_52b_specific_impedance.png'}")
# It differs from ρc because a mode is a pair of plane waves at a grazing angle
# θ: p/v_r is ρc/cos θ, and p/v_z swings from 0 to infinity with depth, where
# the mode has a pressure null and a vertical-velocity null
