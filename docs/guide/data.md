# Getting ocean data

`uacpy.data` builds an {py:class}`uacpy.Environment` for a real place and
date out of public ocean databases: bathymetry, sound speed, seabed, sea
surface and ice, read live over the network or from an offline cache. Every
fetched value carries its provenance, and the sources' credit is one call
away. The functions are documented on the [ocean data](../reference/data/index.md)
reference pages.

The fetches below are shown as text: they need the network or the installed
datasets. The other blocks run offline.

## Build an environment at a position and a date

{py:func}`uacpy.data.fetch_environment` fills every axis it can for a point,
or along a transect when `transect_to=` gives its end; the result runs in any
engine.

```text
import uacpy

env = uacpy.data.fetch_environment((45.6, -6.2), date='2024-07-15',
                                   transect_to=(45.6, -5.2),
                                   with_absorption=True)
env.plot()
field = uacpy.Bellhop().run(env, uacpy.Source(depths=50.0, frequencies=200.0),
                            uacpy.Receiver(depths=[50.0], ranges=[10_000.0]))
print(uacpy.data.citations(env))
```

A transect is sampled along the great circle between its ends; its length and
sampling are known before any fetch.

```python
import uacpy

A, B = (45.0, -6.0), (45.0, -5.0)
print(round(uacpy.data.transect_length(A, B)))
plan = uacpy.data.bathy_transect_sampling(A, B, n_points='auto')
print(plan['n_points'])
```

## A fan of transects around a point

{py:func}`~uacpy.data.fetch_radials` gives the end of one transect per compass
bearing, cut where it meets the coast; each end makes an environment.

```text
site = (56.915, -6.27)
ends, lengths = uacpy.data.fetch_radials(site, bearings_deg=range(0, 360, 10),
                                         range_max=6000.0, depth_min=5.0)
fan = [uacpy.data.fetch_environment(site, transect_to=end, date='2024-06-15',
                                    bottom_sources='emodnet')
       for end, length in zip(ends, lengths) if length > 0]
```

## Fetch one axis

Each axis has its own fetchers; their results go into an `Environment`
directly, or into `fetch_environment` in place of the axis it would fetch.

```text
depth = uacpy.data.fetch_bathy(A)                         # m, positive down
profile = uacpy.data.fetch_bathy_transect(A, B)
ssp = uacpy.data.fetch_ssp(A, month=7)                     # WOA23 climatology
argo = uacpy.data.fetch_ssp_argo(A, date='2024-07-15')     # a measured cast
bottom = uacpy.data.fetch_bottom(A)
surface = uacpy.data.fetch_sea_surface(A, date='2024-07-15', rmax=20_000.0)
env = uacpy.data.fetch_environment(A, date='2024-07-15', ssp=argo)
```

A measured cast that stops short of the seafloor is extended before use.

```python
cast = uacpy.SoundSpeedProfile(depths=[0.0, 1000.0, 4000.0],
                               sound_speed=[1510.0, 1490.0, 1515.0])
deep = uacpy.data.extend_ssp_below_data(cast, 5000.0)
print(deep.depths[-1])
```

## Turn seabed samples into a seabed

A grain size (in φ) gives the geoacoustic properties of a sediment, and a set
of samples near a transect gives a range-dependent {py:class}`uacpy.Bottom`.

```python
geo = uacpy.data.grain_size_to_geoacoustics(2.0)          # fine sand, φ = 2
print({name: round(value, 3) for name, value in geo.items()})
bottom = uacpy.data.bottom_from_samples(
    lats=[45.00, 45.01, 45.00], lons=[-6.00, -5.60, -5.10],
    phis=[1.5, 3.0, 7.5], start=A, end=B, n_points=5, max_distance_km=25.0)
print([column.halfspace.grain_size_phi for column in bottom.columns])
```

## Describe sea ice and the sea state

An ice concentration gives an ice surface boundary, and a wave height the
equivalent wind speed of a rough surface.

```python
ice = uacpy.data.sea_ice_surface(0.8)
print(ice.sound_speed, ice.density)
wind_kn = uacpy.data.hs_to_pm_wind(2.0)                   # kn at 19.5 m
rough = uacpy.generate_sea_surface(5000.0, wind_speed_19_5m_kn=wind_kn)
```

## Credit the sources

Every source has an entry in {py:data}`uacpy.data.SOURCES` with its licence;
{py:func}`uacpy.data.citations` renders the credit of one source, or of every
source an environment used.

```python
print(sorted(uacpy.data.SOURCES)[:5])
print(uacpy.data.citations('woa23'))
```

## Use the offline cache

`./install.sh --data` downloads datasets into the cache, which the fetches
read before the network; `$UACPY_DATA_CACHE` moves it.

```bash
./install.sh --no-models --data woa23,sediment,globsed
```

```python
print(uacpy.data.cache_root())
print(uacpy.data.dataset_root('woa23'))
print(uacpy.data.is_installed('woa23'))
```

The [environment guide](environment.md) builds the same carriers by hand.
