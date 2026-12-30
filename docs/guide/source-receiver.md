# Sources and receivers

A {py:class}`uacpy.Source` says where the sound starts and at which
frequencies; a {py:class}`uacpy.Receiver` is the grid of depths by ranges the
model fills. This page shows how to place them, run several sources or a band,
aim a directional source, and what comes back below the seabed. Every argument
is in the [source and receiver reference](../reference/source_receiver.md).

<!-- figure-script: srcrcv.py -->
## Place a source and a receiver grid

Depths are in metres, positive down; ranges are measured from the source, which
sits at range zero. The field comes back on the receiver grid, depth by range,
and an axis of one element is kept: a vertical array gives a `(n, 1)` field.
The engines' solutions are singular at range zero, so a receiver there is
`NaN`.

```python
import numpy as np
import uacpy
from uacpy.models import Bellhop, Kraken, RAM, RunMode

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
grid = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 50),
                      ranges=np.linspace(100.0, 5000.0, 100))
array = uacpy.Receiver(depths=np.linspace(10.0, 90.0, 9), ranges=3000.0)

model = Bellhop(n_beams=3000)
print(model.run(env, source, grid).data.shape)     # (50, 100)
print(model.run(env, source, array).data.shape)    # (9, 1)
env.plot(source=source, receiver=grid)
```

![The channel with the source at 25 m and the receiver grid drawn over it](figures/srcrcv_geometry.png)

A glider track or another set of points is a grid run indexed: run on the
grid of its distinct depths and ranges, and pick the cells.

## Run several sources at once

Several depths in one `Source` run in one call and give a field with a
`source_depth` axis. `weights` are the complex amplitudes
{py:meth}`~uacpy.Field.superpose` sums them with: `[1, -1]` drives two
elements in antiphase.

```python
pair = uacpy.Source(depths=[40.0, 60.0], frequencies=200.0, weights=[1, -1])
both = model.run(env, pair, grid)
print(both.axes)                                   # ['source_depth', 'depth', 'range']
dipole = both.superpose()
print(np.abs(pair.array_factor([0.0, 30.0])).round(3))
```

## Give the source a band

A `Source` listing several frequencies is the band, and a run on it returns the
transfer function over them. One frequency on the `BROADBAND` run mode expands
to the engine's default band around it.

```python
band = uacpy.Source(depths=25.0, frequencies=np.arange(150.0, 251.0, 5.0))
H = model.run(env, band, array)
print(H.run_mode, H.n_frequencies)                 # RunMode.BROADBAND 21
centre = model.run(env, source, array, run_mode=RunMode.BROADBAND)
print(centre.n_frequencies)                        # the default band about 200 Hz
```

<!-- figure-script: srcrcv.py -->
## Aim a directional source

`beam_pattern` is a table of `[angle_deg, level_dB]` rows, the angle from the
horizontal and positive downward. Bellhop, Kraken, MultimodalPE and STAR
read it.

```python
angles = np.linspace(-90.0, 90.0, 181)
levels = np.where(np.abs(angles - 10.0) < 15.0, 0.0, -30.0)   # a 30° beam, 10° down
beamed = uacpy.Source(depths=25.0, frequencies=200.0,
                      beam_pattern=np.column_stack([angles, levels]))
beamed.plot_beam_pattern()
model.run(env, beamed, grid).plot(env=env, source=beamed)
```

![The source's beam pattern: 0 dB inside the 30° beam aimed 10° down, -30 dB outside](figures/srcrcv_beam_pattern.png)

A `source_type` of `'line'` is an infinite coherent line source (cylindrical
spreading) for the engines that list it in `spec.source_types`.

<!-- figure-script: srcrcv.py -->
## Ask for the field below the seabed

A receiver deeper than the seabed is accepted, with a `ValidityWarning`, and
each engine answers with what its method computes there; a source below the
seabed is refused.

- OASES computes the transmitted or evanescent field in the sediment.
- Kraken does the same in a fluid sediment, returns `NaN` in or below an
  elastic layer, and below an elastic half-space continues the interface
  pressure with its compressional decay.
- Scooter and SPARC compute through the sediment layers and return `NaN` only
  below the deepest one.
- RAM and MultimodalPE return their field down to the top of their absorbing
  layer, and `NaN` inside it.
- STAR returns its field at every depth over a half-space, and `NaN` below a
  rigid or vacuum floor.
- Bellhop returns `NaN` below the seafloor.

{py:meth}`~uacpy.Field.mask_below_seafloor` puts every engine on the water
column alone.

```python
from uacpy.plot import compare

receiver = uacpy.Receiver(depths=np.linspace(1.0, 160.0, 160),
                          ranges=3000.0)
cuts = {}
for model in (Bellhop(n_beams=4000), Kraken(), RAM()):
    cuts[model.model_name] = model.run(env, source,
                                       receiver).isel(range=0)
fig, ax = compare(list(cuts.values()), list(cuts), figsize=(6.6, 5.6),
                  lw=1.3)
ax.axhline(env.depth, color='saddlebrown', lw=2.0)
```

![Loss against depth at 3 km from Bellhop, Kraken and RAM, through and below a 100 m seabed](figures/srcrcv_below_domain.png)
