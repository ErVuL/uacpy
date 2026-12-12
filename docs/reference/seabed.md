# Seabed

The seabed an `Environment` reads: a half-space, sediment layers over it,
and how either changes with range.

## API

```{api-page}
```

## Example

A sand half-space under 100 m of water, then 5 m of silt over it.

```python
import uacpy

sand = uacpy.BoundaryProperties(sound_speed=1650.0, density=1.9,
                                attenuation=0.8)
env = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=sand)
print(env.bottom.acoustic_type, env.bottom.is_layered)

silt = uacpy.SedimentLayer(5.0, sound_speed=1575.0, density=1.7,
                           attenuation=1.0)
env = uacpy.Environment(bathymetry=100.0, ssp=1500.0,
                        bottom=uacpy.SeabedColumn(layers=[silt],
                                                  halfspace=sand))
print(env.bottom.is_layered, env.bottom.total_thickness_max())
```

`bottom='sand'` gives the preset's half-space, shear included, and
`bottom=1650.0` a half-space of that speed with the default density and
attenuation.

## Pitfalls

- **Presets keep their shear.** The engines that model a shear wave in the
  seabed read it; an engine that models none collapses it to a fluid and
  says so. `elastic=False` drops it, and `Environment.without_shear` gives
  the fluid copy of a whole environment.
