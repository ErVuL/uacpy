# Making figures

Every result and every carrier (environment, profile, seabed, source pattern)
draws itself with `.plot()`; `uacpy.plot` holds the plotters those calls
dispatch to, and free plotters for plain arrays. Each plotter draws into a new
figure or into the Matplotlib axes passed as `ax=`, so the pieces compose into
your own layout. Every plotter and its keywords are in the
[plotting reference](../reference/plotting.md).

<!-- figure-script: plotting.py -->
## Plot any object

`.plot()` picks the drawing from what the object holds: an environment draws
its water column and seabed, a profile its speed against depth, a loss map a
heatmap, rays their paths.

```python
import matplotlib.pyplot as plt
import numpy as np
import uacpy
from uacpy.models import Bellhop, Kraken, RunMode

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

tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
rays = Bellhop(n_beams=25, launch_angles_deg=(-12.0, 12.0)).run(
    env, source, receiver, run_mode=RunMode.RAYS)

fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.4))
env.plot(ax=axes[0][0], title='env.plot()  —  Environment')
env.ssp.plot(ax=axes[0][1], title='env.ssp.plot()  —  SoundSpeedProfile')
tl.plot(env=env, ax=axes[1][0], title='tl.plot(env=env)  —  Field')
rays.plot(env=env, ax=axes[1][1], show_receivers=False, show_legend=False,
          title='rays.plot(env=env)  —  Rays')
```

![An environment, its sound-speed profile, a loss map and a ray fan, each from .plot()](figures/plot_dispatch.png)

## Choose what a field plot draws

A `Field` with two axes draws a map, with one axis a line; slice a field with
more axes first ([results guide](results.md#slice-a-field)). `value=` picks the
number drawn: `'dB'`, `'level'`, `'magnitude'`, `'phase'`, `'real'`, `'imag'`,
`'envelope'` or `'envelope_dB'`.

```python
pressure = Bellhop(n_beams=3000).run(env, source, receiver)
pressure.plot(env=env, value='magnitude')   # |p| rather than TL
pressure.at(depth=60.0).plot()              # one depth: TL against range
tl.at(range=3000.0).plot()                  # one range: TL against depth
```

![The pressure map drawn as the magnitude of the pressure, in pascals](figures/plot_field_values.png)

<!-- figure-script: plotting.py -->
## Draw the seafloor, source and receivers

A result does not carry its environment, so the overlays are passed:
`env=` draws the seafloor and extends the depth axis to it, `source=` marks the
source, and `receiver=` the receiver grid.

```python
receiver = uacpy.Receiver(depths=np.linspace(1.0, 60.0, 80),
                          ranges=np.linspace(50.0, 5000.0, 250))
tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()

fig, axes = plt.subplots(3, 1, figsize=(8.6, 9.0))
tl.plot(ax=axes[0], show_colorbar=False,
        title='tl.plot()  —  depth axis spans the receiver grid')
tl.plot(env=env, ax=axes[1], show_colorbar=False,
        title='tl.plot(env=env)  —  seafloor drawn, axis extended')
tl.plot(env=env, source=source, receiver=receiver, ax=axes[2],
        show_colorbar=False,
        title='+ source=, receiver=  —  the run geometry')
```

![The same loss map bare, with the seafloor, and with the source and receivers](figures/plot_overlays.png)

<!-- figure-script: plotting.py -->
## Fix the colour scale

The default colour window fits each map, so two maps side by side are not on
one scale. Pass `vmin=` and `vmax=` to compare them, and
{py:func}`uacpy.plot.shared_colorbar` to give a figure one colour bar.

```python
from uacpy.plot import shared_colorbar

kraken = Kraken().run(env, source, receiver).to_dB()
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
tl.plot(env=env, ax=axes[0], vmin=40.0, vmax=90.0, show_colorbar=False,
        title='Bellhop')
kraken.plot(env=env, ax=axes[1], vmin=40.0, vmax=90.0, show_colorbar=False,
            title='Kraken')
shared_colorbar(fig, axes, label='TL (dB)')
```

```{image} figures/plot_colour_scale.png
:alt: The Bellhop and Kraken loss maps on one colour window, with one colour bar
:width: 100%
```

<!-- figure-script: plotting.py -->
## Compare models

{py:func}`uacpy.plot.compare` draws several one-axis fields on one axes;
{py:func}`uacpy.plot.compare_models` draws a map per model on one scale; and
{py:func}`uacpy.plot.plot_field_difference` draws the difference
{py:func}`uacpy.metrics.tl_difference` returns.

```python
from uacpy.metrics import tl_difference

uacpy.plot.compare([tl.at(depth=40.0), kraken.at(depth=40.0)],
                   labels=['Bellhop', 'Kraken'])
uacpy.plot.compare_models([tl, kraken], labels=['Bellhop', 'Kraken'],
                          env=env)
uacpy.plot.plot_field_difference(tl_difference(tl, kraken), env=env)
```

![The Bellhop minus Kraken difference map, the last of the three figures](figures/plot_model_difference.png)

<!-- figure-script: plotting.py -->
## Compose a figure

Every plotter takes `ax=`, so carriers, results and free plotters share one
figure you lay out. The plotter writes the models and data it drew into the
figure's footnote.

```python
fig, (ax_ssp, ax_tl) = plt.subplots(1, 2, figsize=(11.0, 4.0),
                                    width_ratios=(1, 3))
env.ssp.plot(ax=ax_ssp)
tl.plot(env=env, source=source, ax=ax_tl)
ax_tl.axhline(40.0, color='white', lw=1.0, ls='--')
fig.savefig('tl_and_profile.png')
```

```{image} figures/plot_composition.png
:alt: The sound-speed profile beside the loss map, with a dashed line at 40 m
:width: 100%
```

<!-- figure-script: plotting.py -->
## Plot arrays

The signal-processing, communications and noise plotters take arrays, as the
functions that make them return them: a spectrogram, a spectrum, a waveform, a
constellation.

```python
from uacpy.acoustic_signal import lfm_chirp, spectrogram, welch

sample_rate = 4000.0
chirp = lfm_chirp(150.0, 450.0, 0.5, sample_rate=sample_rate)
f_s, t_s, S = spectrogram(chirp, sample_rate, nperseg=256)
f_p, P = welch(chirp, sample_rate, nperseg=1024)

fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.6))
uacpy.plot.plot_waveform(chirp, sample_rate, axes[0], time_unit='ms')
uacpy.plot.plot_spectrogram(f_s, t_s, S, ax=axes[1], freq_max=800.0)
uacpy.plot.plot_psd(f_p, P, ax=axes[2])
```

```{image} figures/plot_arrays.png
:alt: A chirp's waveform, spectrogram and power spectral density
:width: 100%
```

<!-- figure-script: plotting.py -->
## Plot a vector field

A {py:class}`uacpy.VectorField` draws its velocity as arrows over the level,
its intensity as vectors or streamlines, and a vector sensor's channels as
stacked traces. The [results guide](results.md#derive-particle-velocity-and-intensity)
derives one.

```python
wavelength = 1490.0 / 50.0
tone = uacpy.Source(depths=25.0, frequencies=50.0)
display = uacpy.Receiver(depths=np.arange(3.0, 98.0, 3.0),
                         ranges=np.arange(300.0, 1500.0, wavelength / 4))
grid = display.with_gradient_stencil(depth_spacing=wavelength / 50,
                                     range_spacing=wavelength / 50)
model = Kraken()
vf = model.run(env, tone, grid).particle_velocity(
    model.projected_environment(env, tone, grid), receiver=display)
vf.plot(env=env)                            # arrows at phase 0, over |v|
vf.intensity().plot(env=env)                # the power flow
```

![The particle velocity of a 50 Hz tone as arrows at phase 0, over its level](figures/plot_vector_field.png)

## Animate a field

{py:func}`uacpy.plot.animate_field` plays a time series over depth and range,
frame by frame; {py:func}`uacpy.plot.save_animation` writes it to a file.

```python
pulse = uacpy.Source(depths=25.0, frequencies=np.arange(100.0, 300.1, 2.0))
section = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 50),
                         ranges=np.linspace(100.0, 1500.0, 60))
H = Kraken().run(env, pulse, section, run_mode=RunMode.BROADBAND)
p_t = H.impulse_response(sample_rate=1000.0)
anim = uacpy.plot.animate_field(p_t, env=env, frame_stride=20)
```
