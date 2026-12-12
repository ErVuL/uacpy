# Water column

Sound speed, temperature, salinity and pH from WOA23, Copernicus Marine, Argo
and GLODAP, and the rules that continue a profile to the seafloor.

## API

```{api-page}
```

## Example

A measured cast extended along its own deep gradient, and the columns a
WOA23 transect would read; the fetches read the network or the installed
grids (`./install.sh --data woa23`).

```python
import uacpy

cast = uacpy.SoundSpeedProfile(depths=[0.0, 1000.0, 4000.0],
                               sound_speed=[1510.0, 1490.0, 1515.0])
deep = uacpy.data.extend_ssp_below_data(cast, 5000.0)
print(deep.depths[-1], round(float(deep.sound_speed[-1, 0]), 1))

plan = uacpy.data.ssp_transect_sampling((45.0, -6.0), (45.0, -5.0))
print(plan['n_points'], [round(r) for r in plan['ranges']])
```

```text
ssp = uacpy.data.fetch_ssp((45.6, -6.2), month=7)
argo = uacpy.data.fetch_ssp_argo((45.6, -6.2), date='2024-07-15')
deep = uacpy.data.deepen_with_climatology(argo, (45.6, -6.2), date='2024-07-15')
```

## Pitfalls

- **The seafloor often lies below the deepest analysed level.** GEBCO and
  WOA23 are independent products, so a fetched profile can stop above the
  seafloor and be held there ([environment](../environment.md#pitfalls)).
  Continue a short cast with `deepen_with_climatology`.
