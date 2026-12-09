# Water column

Sound speed, temperature, salinity and pH from the World Ocean Atlas 2023
climatology, the Copernicus Marine models, Argo floats and GLODAP, and the
rules that continue a profile to the seafloor.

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

## Gotchas

- **The seafloor routinely lies below the deepest analysed level.** GEBCO
  (15 arc-second) and WOA23 (1°) are independent products: the gap exceeds
  200 m at about 15 % of ocean points and reaches 3.3 km in a trench. Held
  constant, a profile loses the pressure term: at (29.78, 142.77) the
  annual WOA23 column ends at 5500 m and 1550.40 m/s, TEOS-10 at the 8801 m
  seafloor with that deepest T/S gives 1611.07 m/s, so a held profile is
  61 m/s (3.9 %) slow over the bottom 3.3 km; `extend_ssp_below_data`
  gives 1611.08 m/s there.
- **Extend only from the deep isothermal layer.** A cast cut in the
  thermocline has colder water below, so its extension runs fast: at
  (45.6, -6.2) in July the WOA23 column cut at 1000 m and extended to the
  4782 m seafloor reaches 1571.9 m/s, against 1541.9 m/s analysed and
  1507.4 m/s held. Continue such a cast with `deepen_with_climatology`.
  A WOA23 column that `fetch_environment` reads is first continued from the
  nearest cells holding deeper levels.
- **A WOA23 transect column is continued to the deepest seafloor it
  serves**, between its neighbouring columns, since the profile there is
  interpolated from it. A column whose cell ends more than 50 m above that
  takes the levels of cells within two of its own, blended over its deepest
  500 m (`CAST_BLEND`), each cited; below, the pressure term. Bathymetry is
  sampled far more finely (50-60 points) than the columns (7-35), and
  cutting a column at its own waypoint's seafloor costs 3.97 / 13.22 /
  29.08 m/s on Biscay / North Atlantic / Hawaii-ridge transects, against
  1.64 / 1.96 / 9.63 m/s without the cut.
- **UNESCO sits 0.6 m/s above TEOS-10 in deep water**: Chen-Millero 1977 as
  published (see `uacpy.acoustics.sound_speed_teos10`).
- **pH is on the total scale**, Francois-Garrison's fit on NBS: pass
  `ph_scale='total'` with a fetched value.
- **A Copernicus transect is one remote read per column**: a long transect
  on the 1/12° grid makes many.

```{api-page}
```
