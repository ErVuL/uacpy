# Working with results

Every model run returns a result object, and every result type is sliced,
plotted, saved and traced back to its run the same way. This page shows how to
read a {py:class}`uacpy.Field`, cut it, turn a band into a received signal or an
exposure map, derive particle velocity, and work with rays, arrivals and modes.
The classes, their methods and their refusals are in the
[results reference](../reference/results/index.md).

## Read a field

A tone run returns a `Field`: one array, `data`, and named axes in `coords`.
What it holds (`kind`, `unit`) follows from the data type and the axes, so a
pressure map, a loss map, a spectrum and a time series are all the same class.

```python
import numpy as np
import uacpy
from uacpy.models import Bellhop, Bounce, Kraken, RunMode

env = uacpy.Environment(
    name='Shallow-water channel',
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (30.0, 1495.0), (100.0, 1490.0)],
    bottom=uacpy.BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1650.0, density=1.8, attenuation=0.6,
    ),
)
source = uacpy.Source(depths=25.0, frequencies=200.0)
receiver = uacpy.Receiver(
    depths=np.linspace(1.0, 99.0, 100),
    ranges=np.linspace(50.0, 5000.0, 250),
)

field = Bellhop(n_beams=3000).run(env, source, receiver)
print(field.axes, field.kind, field.unit)   # ['depth', 'range'] pressure Pa
print(field.p.shape)                        # complex pressure, (100, 250)
tl = field.to_dB()                          # transmission loss, a real Field in dB
print(tl.unit, round(float(tl.data[60, 120]), 1))
```

`field.tl` and `field.dB` give the same loss as a NumPy array; `field.p`,
`field.magnitude` and `field.phase` read the complex pressure.

## Pick the result with the run mode

The `run_mode=` of {py:meth}`uacpy.PropagationModel.run` picks the result
type. Which engine offers which mode is in the
[models reference](../reference/models/index.md).

| Run mode | Result |
|---|---|
| `COHERENT_TL` | `Field` of pressure (OAST: TL in dB) |
| `INCOHERENT_TL`, `SEMICOHERENT_TL` | `Field` of transmission loss in dB |
| `BROADBAND` | `Field` of the transfer function H(f), with a `frequency` axis |
| `TIME_SERIES` | `Field` of the received pressure p(t), with a `time` axis |
| `RAYS`, `EIGENRAYS` | {py:class}`uacpy.Rays` |
| `ARRIVALS` | {py:class}`uacpy.Arrivals` |
| `MODES` | {py:class}`uacpy.Modes` |
| `REFLECTION` | {py:class}`uacpy.ReflectionCoefficient` |
| `COVARIANCE`, `REPLICA` | {py:class}`uacpy.Covariance`, {py:class}`uacpy.Replicas` |
| `REVERBERATION` | `Field` of reverberation loss in dB |

```python
smooth = Bellhop(n_beams=3000).run(env, source, receiver,
                                   run_mode=RunMode.INCOHERENT_TL)
print(smooth.coherent, smooth.unit)         # False dB: no phase to keep
```

<!-- figure-script: results.py -->
## Slice a field

{py:meth}`~uacpy.Field.at` picks the nearest sample on an axis and moves it to
`pinned`; {py:meth}`~uacpy.Field.eval` interpolates instead,
{py:meth}`~uacpy.Field.isel` indexes, {py:meth}`~uacpy.Field.window` narrows an
axis and keeps it, and {py:meth}`~uacpy.Field.max` finds the loudest sample. The
axes left decide the plot: two give a map, one a line. A field with three axes
is sliced before it is plotted.

```python
row = tl.at(depth=60.0)                     # a range cut
print(row.axes, row.pinned)                 # ['range'] {'depth': 60.39...}
column = tl.at(range=3000.0)                # a depth cut
cell = tl.eval(depth=60.0, range=3000.0)    # interpolated between samples
near = tl.window(range=(1000.0, 2000.0))    # the range axis, narrowed
loudest = tl.max()
print(loudest.pinned)                       # where the loss is smallest

tl.plot(env=env, source=source)             # two axes: a map
row.plot()                                  # one axis: a line
```

![The range cut at 60 m: loss against range, the line the last call draws](figures/results_slicing.png)

## Derive a map from a field

A loss map becomes a received-level map at a source level; a map can be masked
below the seafloor, moved to another grid, or reduced to its loudest value along
one axis.

```python
level = tl.at_source_level(180.0)           # SL - TL, dB re 1 µPa
masked = tl.mask_below_seafloor(env.bathymetry)
coarse = tl.resample_to(depths=np.arange(5.0, 100.0, 10.0),
                        ranges=np.arange(500.0, 5001.0, 500.0))
best_depth = tl.loudest_along('depth')      # the least loss at each range
print(level.kind, coarse.data.shape, best_depth.axes)
```

<!-- figure-script: results.py -->
## Run several source depths at once

A `Source` with several depths gives one `Field` with a `source_depth` axis.
Pick one source with `at`, or drive them together with
{py:meth}`~uacpy.Field.superpose`; the plot draws one panel per source depth.
Rays from several depths cannot share axes, so a ray run returns a
{py:class}`uacpy.ResultStack`, indexed the same way.

```python
three = uacpy.Source(depths=[15.0, 50.0, 85.0], frequencies=200.0)
stack = Bellhop(n_beams=3000).run(env, three, receiver)
print(stack.axes)                           # ['source_depth', 'depth', 'range']
one = stack.at(source_depth=50.0)
together = stack.superpose()                # the three in phase, summed
stack.plot(env=env)

rays = Bellhop(n_beams=50).run(env, three, receiver, run_mode=RunMode.RAYS)
print(type(rays).__name__, rays.n_slabs)    # ResultStack 3
rays.at(source_depth=15.0).plot(env=env)
```

```{image} figures/results_stack.png
:alt: One loss map per source depth, 15 m, 50 m and 85 m, on one colour scale
:width: 100%
```

<!-- figure-script: results.py -->
## Turn a band into a received signal

A `BROADBAND` run on a `Source` listing a band returns the transfer function
H(f) at every receiver. {py:meth}`~uacpy.Field.synthesize_time_series` convolves
it with a source waveform and returns p(t) on a `time` axis;
{py:meth}`~uacpy.Field.to_time_trace` does it for one cell, and
{py:meth}`~uacpy.Field.impulse_response` without a waveform. One `BROADBAND`
run serves every signal heard through that channel; a `TIME_SERIES` run
hears one, from a `Source` without frequencies and
`run(source_waveform=, sample_rate=)`.

The frequency step Δf sets the record length, 1/Δf (here 2 s); `t_start=` places
the record. A model's `TIME_SERIES` run with no `output_duration=` estimates the
record from the speeds of its inputs, but later arrivals can outlast that
estimate: steep bottom- and surface-bounce multiples, and the modal tail at the
Airy phase, whose group speed can fall below the water speed (Jensen et
al., *Computational Ocean Acoustics*, sect. 8.2.1.3, size the window by the
slowest group speed, eq. 8.16). Pass `output_duration=` when the fold warning
asks for it.

```python
import matplotlib.pyplot as plt
from uacpy.acoustic_signal import lfm_chirp

CUT_DEPTH = 60.0
source = uacpy.Source(depths=25.0,
                      frequencies=np.arange(80.0, 520.1, 0.5))
receiver = uacpy.Receiver(depths=CUT_DEPTH,
                          ranges=np.linspace(1000.0, 3000.0, 9))
H = Bellhop(n_beams=3000).run(env, source, receiver,
                              run_mode=RunMode.BROADBAND)

sample_rate = 4000.0
chirp = lfm_chirp(150.0, 450.0, 0.04, sample_rate=sample_rate)
waveform = chirp * np.hanning(chirp.size)
series = H.synthesize_time_series(source_waveform=waveform,
                                  sample_rate=sample_rate, t_start=0.5)

fig, (ax_src, ax_rx) = plt.subplots(
    1, 2, figsize=(11.0, 4.2), gridspec_kw={'width_ratios': [1.0, 2.0]})
uacpy.plot.plot_waveform(
    waveform, sample_rate, ax_src, time_unit='ms',
    lw=0.8, color='C1',
    title='source: 150→450 Hz LFM chirp,\n40 ms, Hann-shaded')
series.isel(depth=0).plot(ax=ax_rx, stacked=True)
```

```{image} figures/results_time_synthesis.png
:alt: A 40 ms chirp and the nine received traces it gives between 1 and 3 km
:width: 100%
```

## Measure the level a signal reaches

A transfer function gives three maps for a given transmission:
{py:meth}`~uacpy.Field.broadband_loss`, the loss over the signal's band;
{py:meth}`~uacpy.Field.sound_exposure_level`, the energy one transmission
delivers; and {py:meth}`~uacpy.Field.peak_sound_pressure_level`, its loudest
excursion. Exposure can be weighted for a hearing group.

```python
loss = H.broadband_loss(source_waveform=waveform, sample_rate=sample_rate)
sel = H.sound_exposure_level(source_waveform=waveform,
                             sample_rate=sample_rate)
sel_vhf = H.sound_exposure_level(source_waveform=waveform,
                                 sample_rate=sample_rate, weighting='VHF')
peak = H.peak_sound_pressure_level(source_waveform=waveform,
                                   sample_rate=sample_rate)
print(loss.unit, sel.kind, sel_vhf.weighting, peak.kind)
```

## Accumulate exposure along a track

{py:meth}`~uacpy.Field.track_exposure` sums a single-event exposure map over the
positions of a source moving on a straight line, for receivers at given
distances from the track.

```python
speed, interval = 5.0, 10.0                         # m/s, s between pulses
positions = np.arange(-2000.0, 2000.0, speed * interval)
passage = sel.track_exposure(positions, closest_approach=[1000.0, 2000.0])
print(passage.axes, passage.data.round(1))
```

For a track that turns, or a real seafloor and coast, run
{py:func}`uacpy.exposure_fans` along the track and sum its shots on a map with
{py:meth}`~uacpy.Field.accumulate_shots`, or integrate a ship's passage with
{py:meth}`~uacpy.Field.accumulate_passage`. The map's
`plot(track=, bathymetry=)` draws it with the track and the land
([reference](../reference/exposure.md), examples 53 and 54).

<!-- figure-script: results.py -->
## Derive particle velocity and intensity

{py:meth}`~uacpy.Field.particle_velocity` takes the pressure gradient on a
stencil of receivers about each display cell, built by
{py:meth}`~uacpy.Receiver.with_gradient_stencil`, at the environment the model
ran on. It returns a {py:class}`uacpy.VectorField`, whose
{py:meth}`~uacpy.VectorField.intensity` is the power the wave carries per
unit area.

```python
source = uacpy.Source(depths=25.0, frequencies=50.0)
wavelength = 1490.0 / 50.0
display = uacpy.Receiver(depths=np.arange(3.0, 98.0, 3.0),
                         ranges=np.arange(300.0, 1500.0, wavelength / 4))
grid = display.with_gradient_stencil(depth_spacing=wavelength / 50,
                                     range_spacing=wavelength / 50)
kraken = Kraken()
p = kraken.run(env, source, grid)
env_run = kraken.projected_environment(env, source, grid)
vf = p.particle_velocity(env_run, receiver=display)

fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), layout='constrained')
vf.plot(ax=axes[0], env=env_run)
vf.intensity().plot(ax=axes[1], env=env_run,
                    title='vf.intensity().plot() — the active intensity')
```

```{image} figures/results_velocity_intensity.png
:alt: The particle velocity of a 50 Hz tone at phase 0, and its active intensity
:width: 100%
```

## Read a vector field

The vector parts read as fields (`vf.radial`, `vf.vertical`), the intensity
reduces to a level and a direction, and the axes rotate to a sensor's:

```python
flow = vf.intensity()
print(flow.norm().unit, flow.declination().axes)
sensor = vf.at(depth=51.0, range=900.0).to_sensor_axes(bearing_deg=30.0)
print(sensor.parts)                         # pressure and the x, y, z velocities
```

<!-- figure-script: results.py -->
## Read rays and arrivals

`RAYS` and `EIGENRAYS` return the ray paths, `ARRIVALS` the amplitude, delay and
angles of every path to each receiver. Arrivals synthesize a transfer function
or a received signal directly, and give the delay spread of the channel.

```python
tone = uacpy.Source(depths=25.0, frequencies=200.0)
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
model = Bellhop(n_beams=4000, launch_angles_deg=(-45.0, 45.0))
eig = model.run(env, tone, point, run_mode=RunMode.EIGENRAYS)
arr = model.run(env, tone, point, run_mode=RunMode.ARRIVALS)

eig.top_n_by_miss(12).plot(env=env)         # the 12 closest eigenrays
arr.plot()                                  # amplitude against delay
print(arr.n_arrivals, round(arr.rms_delay_spread() * 1e3, 1), 'ms')
trace = arr.synthesize_time_series(source_waveform=waveform,
                                   sample_rate=sample_rate)
```

![The twelve eigenrays closest to the receiver at 3 km and 60 m](figures/results_eigenrays.png)

<!-- figure-script: results.py -->
## Read modes and reflection coefficients

Kraken's `MODES` run returns the modes: wavenumbers, shapes and speeds.
Bounce's `REFLECTION` run returns the seabed's reflection coefficient against
grazing angle.

```python
modes = Kraken().run(env, tone, point, run_mode=RunMode.MODES)
print(modes.n_modes, modes.phase_speeds[:3].round(1))
modes.plot(n_modes=6)

refl = Bounce().run(env, tone, point, run_mode=RunMode.REFLECTION)
refl.plot(show_phase=True)
```

![The magnitude and phase of the seabed's reflection coefficient against grazing angle](figures/results_reflection.png)

[Covariance and replicas](../reference/results/index.md), from OASN, feed the
matched-field processors of the [sonar guide](sonar.md); the
{py:class}`uacpy.GreensFunction` is the wavenumber kernel a wavenumber engine
transforms.

## Save, load and export

{py:meth}`~uacpy.Result.save` writes any result to one file and
{py:func}`uacpy.load` reads it back as the same class; a `.nc` name writes
NetCDF. `to_xarray` and `to_dataframe` hand a result to those libraries;
[Saving, exporting and copying](../reference/saving.md) documents the
methods many classes share.

```python
path = tl.save('tl_200Hz.npz')
again = uacpy.load(path)
print(type(again).__name__, again.axes)
ds = tl.to_xarray()
table = arr.to_dataframe()
print(list(ds.dims), len(table))
```

## Trace a result back to its run

Every result records the model, the knobs and the values the run derived in
`run_settings`. {py:meth}`~uacpy.PropagationModel.from_run_settings`
rebuilds the engine, so the run can be repeated or swept;
{py:meth}`~uacpy.Result.list_metadata` describes the files and extras the
engine left in `metadata`.

```python
from uacpy.models import PropagationModel

print(field.model, field.run_mode)
again = PropagationModel.from_run_settings(field.run_settings)
print(again)                                # Bellhop(..., n_beams=3000, ...)
```

The [reproducibility guide](reproducibility.md) covers seeds and saved records.
