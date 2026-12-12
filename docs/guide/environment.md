# Building an environment

An {py:class}`uacpy.Environment` is the ocean a model runs in: the seafloor
depth, the sound-speed profile, the seabed, the sea surface and the volume
absorption. Every engine reads the same object and keeps what it can model.
This page shows how to build one from numbers or from the carrier classes,
query it, and see what an engine keeps. The classes are in the
[environment](../reference/environment.md), [seabed](../reference/seabed.md)
and [absorption](../reference/absorption.md) reference pages.

<!-- figure-script: environment.py -->
## Describe the ocean

A shelf-break transect with every carrier at once: a sloping seafloor, a
summer profile, a seabed that changes past the break, and a rough sea surface.

```python
import numpy as np
import uacpy

env = uacpy.Environment(
    name='Shelf break',
    bathymetry=[(0.0, 90.0), (6000.0, 110.0),
                (12000.0, 210.0), (20000.0, 380.0)],
    ssp=[(0.0, 1522.0), (20.0, 1521.0), (60.0, 1502.0),
         (150.0, 1492.0), (380.0, 1488.0)],
    bottom=uacpy.Bottom.from_columns(
        [uacpy.SeabedColumn.from_presets(
            layers=[('sand', 12.0)], halfspace='limestone'),
         uacpy.SeabedColumn.from_presets(
            layers=[('silt', 30.0)], halfspace='chalk')],
        ranges=[0.0, 20_000.0],
    ),
    altimetry=uacpy.generate_sea_surface(
        20_000.0, wind_speed_19_5m_kn=30.0, n_points=1200,
        rng=np.random.default_rng(0)),
)
source = uacpy.Source(depths=40.0, frequencies=150.0)
receiver = uacpy.Receiver(depths=np.linspace(40.0, 320.0, 8),
                          ranges=18_000.0)
fig, _ = env.plot(source=source, receiver=receiver, figsize=(9.5, 4.6),
                  title='Environment — shelf-break transect')
```

![The shelf-break environment: seafloor, sound speed, layered seabed and sea surface](figures/env_overview.png)

## Start from plain numbers

A number is a flat seafloor or a constant speed, a list of `(depth, speed)`
pairs a profile, and a material name a seabed. Anything left out takes a
default: a vacuum sea surface, a 1600 m/s seabed, no volume absorption.

```python
flat = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom='sand')
print(flat)
print(flat.depth, flat.is_range_dependent, flat.bottom.acoustic_type)
print(uacpy.list_materials())
```

## Query an environment

The carriers answer at a depth and a range: the sound speed, the seafloor
depth, the seabed column under a given range.

```python
print(env.depth, env.range_max, env.is_range_dependent)
print(env.ssp.sound_speed_at([10.0, 100.0], range=5000.0))
column = env.bottom.at(range=15_000.0)
print(column.total_thickness(), env.bottom.halfspace_at(range=15_000.0).name)
```

<!-- figure-script: environment.py -->
## Build a sound-speed profile

{py:class}`uacpy.SoundSpeedProfile` takes measured pairs, temperature and
salinity, the canonical Munk profile, or a set of casts at several ranges.

```python
summer = uacpy.SoundSpeedProfile.from_pairs(
    [(0.0, 1523.0), (30.0, 1512.0), (60.0, 1497.0), (200.0, 1493.0)])
munk = uacpy.SoundSpeedProfile.from_munk(5000.0)
ctd = uacpy.SoundSpeedProfile.from_temperature_salinity(
    np.array([0.0, 50.0, 200.0]), [18.0, 12.0, 8.0], 35.0)
section = uacpy.SoundSpeedProfile.from_casts(
    [0.0, 10_000.0], [[(0.0, 1520.0), (200.0, 1495.0)],
                      [(0.0, 1510.0), (200.0, 1492.0)]])
print(section.is_range_dependent, ctd.sound_speed_at([50.0]))
munk.plot()
```

![The Munk profile, sound speed against depth over 5000 m](figures/env_ssp_munk.png)

## Shape the seafloor and the sea surface

Bathymetry is a list of `(range, depth)` points; the rough sea surface is an
altimetry, drawn from a wind speed by
{py:func}`uacpy.generate_sea_surface` with a seeded generator.

```python
slope = uacpy.Environment(
    bathymetry=[(0.0, 50.0), (5000.0, 150.0)], ssp=1500.0, bottom='silt',
    altimetry=uacpy.generate_sea_surface(5000.0, wind_speed_19_5m_kn=20.0,
                                         rng=np.random.default_rng(1)))
print(slope.depth, slope.is_range_dependent, slope.altimetry is not None)
```

## Describe the seabed

A seabed is a half-space, a stack of sediment layers over one, or either of
them changing with range. Presets come from the materials catalogue; any
property can be given instead.

```python
gravel = uacpy.BoundaryProperties(sound_speed=1800.0, density=2.0,
                                  attenuation=0.4)
layered = uacpy.SeabedColumn.from_presets(
    layers=[('sand', 6.0), ('silt', 14.0)], halfspace='limestone')
mud = uacpy.SeabedColumn(
    layers=[uacpy.SedimentLayer(10.0, sound_speed=1520.0, density=1.4)],
    halfspace=gravel)
changing = uacpy.Bottom.from_halfspaces(
    [0.0, 4000.0, 8000.0], sound_speed=[1550.0, 1650.0, 1800.0],
    density=[1.6, 1.9, 2.0], attenuation=[0.3, 0.8, 0.6])
from_grain = uacpy.Bottom.from_grain_size(2.0)     # fine sand, φ = 2
print(layered.total_thickness(), changing.is_range_dependent)
uacpy.Environment(bathymetry=120.0, ssp=1500.0, bottom=layered).plot()
```

## Set the sea surface boundary

The sea surface is a pressure-release boundary unless a
{py:class}`uacpy.Surface` says otherwise, such as an ice cover over part of the
range.

```python
water = uacpy.BoundaryProperties(acoustic_type='vacuum')
ice = uacpy.BoundaryProperties(sound_speed=3500.0, density=0.9,
                               attenuation=0.2, shear_speed=1800.0)
edge = uacpy.Surface(nodes=[water, ice], ranges=[0.0, 5000.0])
iced = uacpy.Environment(bathymetry=200.0, ssp=1450.0, bottom='sand',
                         surface=edge)
print(iced.surface.is_range_dependent, iced.surface.is_elastic)
```

<!-- figure-script: environment.py -->
## Add volume absorption

Pass an absorption law as `absorption=`; its `table` gives the coefficient
against frequency, which plots.

```python
warm = uacpy.FrancoisGarrison(temperature=20.0, salinity=35.0, pH=8.0)
absorbing = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom='sand',
                              absorption=warm)
alpha = warm.table(np.logspace(2, 5, 100), depths=50.0)
alpha.plot()
```

![The Francois-Garrison absorption coefficient from 100 Hz to 100 kHz](figures/env_absorption.png)

## See what an engine keeps

An engine that cannot model a feature drops it and issues one
{py:class}`uacpy.FallbackWarning` per feature: Scooter, a range-independent
solver, flattens the shelf. `projected_environment` returns the environment the
engine would run, without running it.

```python
import warnings
from uacpy.models import Scooter

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    seen = Scooter().projected_environment(env, source, receiver)
for w in caught:
    print(type(w.message).__name__, str(w.message)[:70])
print(env.is_range_dependent, seen.is_range_dependent)
```

The [models reference](../reference/models/index.md) lists which features each
engine reads.

## Save an environment

```python
env.to_netcdf('shelf.nc')
again = uacpy.Environment.from_netcdf('shelf.nc')
print(again.name, again.depth)
```

Environments built from ocean databases at a position and a date are in the
[data guide](data.md).
