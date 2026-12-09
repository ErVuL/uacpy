# Noise

`uacpy.noise` describes the noise a receiver sits in and the noise a ship
makes: the Wenz ambient spectrum from wind, shipping, rain, turbulence and
thermal agitation, the source level of a ship from a measurement, and the
auditory weighting of marine-mammal hearing groups. The ambient level is the
`NL` term of the [sonar equation](sonar.md). Everything is on the
[noise reference page](../reference/noise.md).

<!-- figure-script: noise.py -->
## Build an ambient spectrum

{py:class}`uacpy.noise.WenzNoise` sums the Wenz components over a frequency
axis, in dB re 1 µPa²/Hz.

```python
import numpy as np
import uacpy
from uacpy.noise import WenzNoise

f = np.logspace(0.0, 5.3, 1200)              # 1 Hz - 200 kHz
wenz = WenzNoise(f, wind_speed_kn=10.0, shipping_level='medium')
fig, ax = uacpy.plot.plot_wenz(
    wenz, figsize=(9.6, 5.6),
    title='Wenz ambient noise — 10 kn wind, medium shipping, no rain')
```

![The Wenz composite spectrum and its components](figures/noise_wenz_composite.png)

## Set the weather and the traffic

Wind, shipping, rain and water depth are the inputs; a Beaufort force or a
sea state converts to a wind speed first.

```python
from uacpy import units

storm = WenzNoise(f, wind_speed_kn=units.beaufort_to_wind_speed(7),
                  shipping_level='high', rain_rate='heavy',
                  water_depth='shallow')
print(round(units.sea_state_to_wind_speed(3), 1))
print(round(float(np.interp(1000.0, f, storm.total)), 1),
      round(float(np.interp(1000.0, f, wenz.total)), 1))
```

## Read a band level

A spectrum level is per hertz; the level a receiver of finite bandwidth sees
is the band level.

```python
print(round(wenz.band_level(500.0, 2000.0), 1))         # dB re 1 µPa²
bands = wenz.decidecade_levels(100.0, 10_000.0)          # BandLevels
bands.plot()
```

## Swap a component model

Each component has alternative models, named in tables such as
{py:data}`uacpy.noise.WIND_MODELS`; `register_noise_model` adds your own.

```python
print(list(uacpy.noise.WIND_MODELS))
coates = WenzNoise(f, wind_speed_kn=10.0, wind_model='coates')
print(round(float(np.interp(1000.0, f, coates.wind - wenz.wind)), 1))
```

## Estimate a ship's source level

A received level measured at a known distance gives the radiated noise level,
and with the source depth the monopole source level (ISO 17208); without a
measurement, the fleet-mean spectrum stands in.

```python
from uacpy.noise import (radiated_noise_level, monopole_source_level,
                         nominal_source_depth,
                         ship_source_level_wales_heitmeyer)

rnl = radiated_noise_level(120.0, 300.0)
sl = monopole_source_level(rnl, 1000.0, nominal_source_depth(8.0))
print(round(float(rnl), 1), round(float(sl), 1),
      round(float(ship_source_level_wales_heitmeyer(1000.0)), 1))
```

<!-- figure-script: noise.py -->
## Weight a level for marine-mammal hearing

{py:func}`uacpy.noise.weighted_level` weights a spectrum by the auditory
function of a hearing group and integrates it; the groups and their exposure
thresholds are in {py:data}`uacpy.noise.HEARING_GROUPS` and
{py:data}`uacpy.noise.EXPOSURE_THRESHOLDS`.

```python
from uacpy.noise import weighted_level

f = np.logspace(1.0, 5.0, 1200)              # 10 Hz - 100 kHz
wenz = WenzNoise(f, wind_speed_kn=10.0, shipping_level='medium')
in_water = ['LF', 'HF', 'VHF', 'SI', 'PCW', 'OCW']

unweighted = 10.0 * np.log10(np.trapezoid(10.0 ** (wenz.total / 10.0), f))
weighted = {g: weighted_level(wenz.total, frequency=f, weighting=g) for g in in_water}
```

![The ambient spectrum weighted for three hearing groups, and the broadband level per group](figures/noise_weighted_soundscape.png)

The weighted exposure of a modelled pulse is
{py:meth}`uacpy.Field.sound_exposure_level` with `weighting=`; see the
[results guide](results.md).
