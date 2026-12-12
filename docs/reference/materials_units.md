# Materials, constants and units

The seabed material presets, the reference sea-water constants every default
describes, and the unit and wind-scale conversions.

## API

```{api-page}
```

## Example

A sand seabed from its preset, and a Beaufort force as a wind speed.

```python
import uacpy

print(uacpy.list_materials())
sand = uacpy.BoundaryProperties.from_preset('sand')
env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=sand)
print(sand.sound_speed, sand.shear_speed)                   # 1650.0 110.0

wind_kn = uacpy.units.beaufort_to_wind_speed(4)              # 13.5 kn
print(wind_kn, round(float(uacpy.units.knots_to_mps(wind_kn)), 2))
```

## Constants

| Name | Value | Meaning |
|---|---|---|
| `MATERIALS` | nine presets | Read-only: an assignment raises `TypeError`; `get_material` gives an editable copy |
| `DEFAULT_SOUND_SPEED` | 1500.0 m/s | The nominal water speed of the benchmarks, not the reference water's own (1489.8 m/s by TEOS-10) |
| `DEFAULT_WATER_DENSITY` | 1.027 g/cm³ | The reference water's density (IES-80); every deck's water unless `Environment(water_density=...)` |
| `REFERENCE_TEMPERATURE`, `REFERENCE_SALINITY`, `REFERENCE_DEPTH`, `REFERENCE_PH` | 10.0 °C, 35.0 psu, 0.0 m, 8.0 | The reference sea water every seawater-formula default describes |
| `units.KNOTS_PER_M_PER_S` | 3600/1852 | Knots per m/s, from 1852 m in an hour |
| `units.BEAUFORT_SCALE` | dict | Beaufort force 0-8 → (sea state, wind range in knots) |

## Pitfalls

- **The Table 1.3 densities are ratios.** The rows clay to basalt are
  Jensen et al., *Computational Ocean Acoustics*, Table 1.3, whose density
  column is $\rho_b/\rho_w$. The presets multiply it by
  `DEFAULT_WATER_DENSITY`, so a run in default water sees the tabulated
  ratio. To reproduce the textbook with `water_density=1.0`, pass the ratio
  as `density`.
- **Sediment shear speeds hold at 1 m below the seafloor.** Table 1.3 gives
  silt, sand and gravel a shear speed growing with depth; the presets take
  it at 1 m (80, 110 and 180 m/s), and 10 m down it is about twice that.
  Pass `shear_speed` when the depth matters.
- **`granite` and `limestone` are not one source's rows.** `granite` is
  Ainslie (2010) Table 4.20, representative values around which "the
  variation ... can be large" (§4.4.2.2): pass measured values where they
  matter. `limestone` is Table 1.3's (3000 m/s), not a massive limestone
  basement: Ainslie's limestone is 5350 m/s.
