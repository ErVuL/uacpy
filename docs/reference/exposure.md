# Exposure of a moving source

`exposure_fans` runs a source along a fan of transects at each waypoint of a
track. {py:meth}`~uacpy.Field.accumulate_shots` then sums the shots of a pulsed
source on a map, and {py:meth}`~uacpy.Field.accumulate_passage` the passage of a
continuous one, such as a ship.

## Theory

A shot $i$ at distance $r_i$ and bearing $\theta_i$ from a place adds its
energy there:

$$
L_{E,\text{cum}} = 10\log_{10}\sum_i 10^{L_E(r_i,\theta_i)/10},
$$

with $L_E$ taken from the fans of the two waypoints around the shot, energy
interpolated linearly between waypoints, bearings and ranges, and as a power
law between source depths. A continuous source has a received level
$L_p(t)$ in place of shots, integrated over its passage, $t$ in s:

$$
L_{E,\text{cum}} = 10\log_{10}\int 10^{L_p(t)/10}\,\mathrm{d}t.
$$

## API

```{api-page}
```

## Example

One environment on every bearing and a track that turns, as in a notebook (a
script puts the calls under `if __name__ == '__main__':`). A dict of
{py:func}`~uacpy.data.fetch_environment` keywords in place of `env` fetches
every transect and stops it at the coast.

```python
import numpy as np
import uacpy
from uacpy.acoustic_signal import scale_to_source_level, tone_burst

env = uacpy.Environment(
    bathymetry=50.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1650.0, density=1.8,
                                    attenuation=0.5))
burst = scale_to_source_level(tone_burst(500.0, 5, sample_rate=4000.0), 180.0,
                              kind='energy', sample_rate=4000.0)
path = [(56.900, -6.350), (56.900, -6.334), (56.909, -6.334)]
fans = uacpy.exposure_fans(
    uacpy.Bellhop(), env, uacpy.data.points_along(path, spacing=500.0),
    uacpy.Source(depths=5.0, frequencies=np.arange(300.0, 700.0, 5.0)),
    uacpy.Receiver(depths=[20.0], ranges=np.arange(20.0, 3000.0, 20.0)),
    source_waveform=burst, sample_rate=4000.0, n_workers=1)
shots = uacpy.data.points_along(path, spacing=10.0)     # speed x interval
plan = fans.accumulate_shots(shots, lats=np.linspace(56.89, 56.92, 60),
                             lons=np.linspace(-6.37, -6.31, 80))
print(plan.axes, plan.track_events)
fig, ax = plan.plot(track=path)
```

`plot` draws the map with {py:func}`~uacpy.plot.plot_exposure_map`:
`bathymetry=`, a grid of {py:func}`~uacpy.data.fetch_bathy_grid`, adds the land
and the coastline, and `contours=` the area over a threshold.

A ship gives its noise as a spectrum, and its track as places and times: here
it waits five minutes at the turn.

```python
from uacpy.noise import ship_source_level_wales_heitmeyer

ship = uacpy.exposure_fans(
    uacpy.Bellhop(), env, uacpy.data.points_along(path, spacing=500.0),
    uacpy.Source(depths=5.0, frequencies=np.arange(100.0, 1000.0, 10.0)),
    uacpy.Receiver(depths=[20.0], ranges=np.arange(20.0, 3000.0, 20.0)),
    source_psd_dB=ship_source_level_wales_heitmeyer, n_workers=1)
passage = ship.accumulate_passage(
    [path[0], path[1], path[1], path[2]], [0.0, 200.0, 500.0, 700.0],
    lats=np.linspace(56.89, 56.92, 60), lons=np.linspace(-6.37, -6.31, 80))
print(passage.kind, passage.axes)
```

## Pitfalls

- **The interval between shots is in the shots.** One `(lat, lon)` per shot,
  from a navigation log or {py:func}`~uacpy.data.points_along` at speed times
  interval; twice the interval is 3 dB less.
- **A continuous source has one spectrum.** For a level that changes on the
  way, sum one map per part, a place out of reach of a part (NaN) taken as
  silent there:
  `sum_levels_dB(*[np.nan_to_num(m.data, nan=-np.inf) for m in parts])`.
  Only the frequencies of the source count: cover the band that matters.
- **Its thresholds are the non-impulsive ones** of
  {py:data}`~uacpy.noise.EXPOSURE_THRESHOLDS`.
- **The first range sets the steps of a passage**, and the level holds nearer
  than it: a few tens of metres at most, above all for a narrow band. A first
  range of 1 m makes ten times the work of 10 m.
- **The fans must reach far enough.** A shot farther from a place than the last
  range, or in a direction its fan leaves out (a gap of 180° or more), adds
  nothing there; a place no fan reaches is NaN.
- **Fine ranges near a coast.** The last level before a coast holds over the
  range step the coast lies in, so it also covers up to one step of land.
  Between a clear bearing and a blocked one the energy falls off linearly.
- **One transect that fails stops the call**; its error notes the waypoint and
  the bearing.
- **A still receiver.** The sum has no recovery between shots and no animal
  that moves.
- **The coast is GEBCO's**, as in {py:func}`~uacpy.data.fetch_radials`,
  whatever `bathymetry_sources` reads the depths from.
- **Every transect is one broadband run**: waypoints times bearings. Install
  the datasets (`./install.sh --data all`) before a survey.
