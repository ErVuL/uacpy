# Utilities

Around the engines, uacpy has a seabed materials catalogue, metrics that score
one model against another, closed-form water and boundary physics in
`uacpy.acoustics`, a runner for batches of independent runs, and one way to
control what a run logs. This page shows one path through each; the
[materials](../reference/materials_units.md),
[metrics](../reference/metrics.md), [parallel](../reference/parallel.md) and
acoustics reference pages (from [sea water](../reference/acoustics/seawater.md)
on) hold the rest.

## Look up a seabed material

The catalogue holds nine sediments and rocks with their speeds, density and
attenuation; a name is a seabed wherever an `Environment` takes one.

```python
import matplotlib.pyplot as plt
import numpy as np
import uacpy

print(uacpy.list_materials())
sand = uacpy.get_material('sand')
print(sand['sound_speed'], sand['density'], sand['shear_speed'])
table = uacpy.materials_table()
seabed = uacpy.SeabedColumn.from_presets(layers=[('silt', 10.0)],
                                         halfspace='sand')
```

<!-- figure-script: utilities.py -->
## Compare two models

{py:func}`uacpy.metrics.tl_rmse`, {py:func}`~uacpy.metrics.tl_bias` and
{py:func}`~uacpy.metrics.tl_max_error` score two loss fields on the same grid,
over a range window if given; {py:func}`~uacpy.metrics.tl_difference` returns
the difference as a field, which plots.

```python
from uacpy.metrics import tl_bias, tl_max_error, tl_rmse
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
window = (1000.0, 5000.0)

bellhop = Bellhop(n_beams=3000).run(env, source, receiver,
                                    run_mode=RunMode.COHERENT_TL)
kraken = Kraken().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)

rmse = tl_rmse(bellhop, kraken, range_window=window)
bias = tl_bias(bellhop, kraken, range_window=window)
peak = tl_max_error(bellhop, kraken, range_window=window)

fig, axes = plt.subplots(3, 1, figsize=(9.0, 9.0), sharex=True, sharey=True)
bellhop.plot(env=env, ax=axes[0], show_colorbar=True)
kraken.plot(env=env, ax=axes[1], show_colorbar=True)
uacpy.metrics.tl_difference(bellhop, kraken).plot(
    ax=axes[2], env=env, vmax=20.0, title='Bellhop − Kraken (dB)')
```

![Bellhop and Kraken loss maps of one channel and their difference](figures/util_metrics.png)

<!-- figure-script: utilities.py -->
## Compute water and boundary physics

`uacpy.acoustics` evaluates the closed forms the engines rest on, on plain
numbers and arrays: sound speed and density of sea water, reflection off a
seabed, and level arithmetic.

```python
from uacpy import acoustics

print(acoustics.sound_speed_mackenzie(10.0, 35.0, depth=1000.0))
print(acoustics.density(10.0, 35.0))                   # g/cm³
print(acoustics.critical_angle_deg(1650.0))            # degrees, grazing
loss = acoustics.bottom_loss_curve('sand')
loss.plot()
print(acoustics.sum_levels_dB(60.0, 60.0))             # two equal levels: +3 dB
print(acoustics.spl(np.full(1000, 2.0)))               # 2 Pa rms, dB re 1 µPa
```

![The magnitude of the reflection coefficient of a sand seabed against grazing angle](figures/util_bottom_loss.png)

## Run many cases in parallel

A {py:class}`uacpy.Job` is one model run; {py:func}`uacpy.run_parallel` runs a
list of them on separate processes and joins the fields along a coordinate. In
a script, put the call under `if __name__ == '__main__':`.

```python
small = uacpy.Receiver(depths=np.linspace(5.0, 95.0, 10),
                       ranges=np.linspace(1000.0, 5000.0, 5))
jobs = [uacpy.Job(Kraken(), env,
                  uacpy.Source(depths=z, frequencies=200.0), small, label=z)
        for z in (25.0, 50.0, 75.0)]
batch = uacpy.run_parallel(jobs, n_workers=2, coordinate_name='source_depth')
print(batch.ok, batch.stack().axes)
```

## Control what a run logs

`verbose=` on an engine sets its log level (`True` for each step, `'debug'` for
everything). A warning names its cause by class, so filter by the class, not
the text: {py:class}`uacpy.FallbackWarning` for a feature an engine dropped,
{py:class}`uacpy.ValidityWarning` for an answer outside the method's range.

```python
import warnings

quiet = Kraken(verbose=False)
with warnings.catch_warnings():
    warnings.simplefilter('ignore', uacpy.FallbackWarning)
    quiet.run(env, source, small)
```

The [exceptions reference](../reference/exceptions.md) lists every warning and
error class.
