# Sea surface, wind and ice

The top boundary from data: the wind and the sea state a rough surface is
drawn from, and the sea-ice cover that replaces the free surface.

## API

```{api-page}
```

## Example

The conversions need no data; the fetches read the network or the cached
climatologies (`./install.sh --data wind`, `--data seaice`).

```python
import uacpy

print(round(uacpy.data.hs_to_pm_wind(2.0), 1))      # kn at 19.5 m
ice = uacpy.data.sea_ice_surface(0.8, roughness=uacpy.data.SEA_ICE_TYPICAL_ROUGHNESS)
print(ice.sound_speed, ice.shear_speed, ice.density)
print(uacpy.data.sea_ice_surface(0.1))              # open water
```

```text
sea = uacpy.data.fetch_waves((45.6, -6.2), date='2024-07-15')
surface = uacpy.data.fetch_sea_surface((45.6, -6.2), date='2024-07-15', rmax=20000.0)
canopy = uacpy.data.fetch_sea_ice_surface((80.0, 0.0), month=3)
```

The surface realization follows the Pierson-Moskowitz spectrum of
[`generate_sea_surface`](../environment.md#theory).

## Pitfalls

- **The ice canopy is a half-space, not a plate.** The ice thickness is
  not in the model. Ice thinner than a shear wavelength ($h < c_s/f$, below
  about 450 Hz for 4 m) does not reflect as a half-space does.
- **Smooth ice under-predicts the loss** (Jensen et al., *Computational
  Ocean Acoustics*, §4.10.4). The default `roughness` is 0: pass
  `SEA_ICE_TYPICAL_ROUGHNESS`, or a site value, to scatter off the canopy.
