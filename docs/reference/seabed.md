# Seabed

The seabed an `Environment` reads: a half-space, sediment layers over it,
and how either changes with range.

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

## Gotchas

- **The default half-space** is 1600 m/s, 1.5 g/cm³ and 0.5 dB/λ, the
  seabed of Jensen's 1984 downslope wedge (Etter, *Underwater Acoustic
  Modeling and Simulation*, §5.3.3.2): a generic fluid that matches no
  preset. A `SedimentLayer`'s default attenuation is the same 0.5.
- **The type follows what is passed.** A speed, density or attenuation
  passed makes a half-space, even one equal to its default:
  `sound_speed=1600` is a 1600 m/s half-space, never a vacuum. `roughness`
  never does, since every type has an interface (a rough pressure-release
  surface is `BoundaryProperties(roughness=2.0)`), and `'rigid'` is never
  inferred. There is no grain-size type: `from_grain_size` converts a ϕ.
- **Presets keep their shear.** Jensen, Kuperman, Porter & Schmidt,
  *Computational Ocean Acoustics* §1.6: sediments "are often modeled as
  fluids … This is often a good approximation since the rigidity (and hence
  the shear speed) of the sediment is usually considerably less than that
  of a solid, such as rock. In the latter case, which applies to the ocean
  basement …, the medium must be modeled as elastic". The shear is read by
  the solvers that model a shear wave in the seabed (OASES, Scooter,
  Kraken's `krakenc`, Bounce, Bellhop through Bounce, RAM's `rams`); an
  engine that models none collapses it to a fluid and says so.
  `elastic=False` drops it, and `Environment.without_shear` gives the fluid
  copy of a whole environment.
- **On a vacuum, rigid or table boundary** the speeds, density and
  attenuation it stores are placeholders, never fed to a deck or an
  average. A table comes from a BOUNCE run (`result.metadata['brc_file']`
  and `['irc_file']`) or from `uacpy.io.write_reflection_coefficient`;
  OASR's `.trc` output is another layout and is not read. Its phase-speed
  bounds and range stride are the engine's knobs (`Kraken(c_low=…,
  c_high=…)`), not the boundary's.
- **`grain_size_phi` is read by no propagation engine**, which read the
  numbers; `uacpy.sonar.BottomParameters.from_bottom` takes its roughness
  and volume-scattering terms from it when it is set.
- **`'volume_average'` is a plain mean**, by thickness, of the numbers in
  their units, the half-space weighing as the deepest layer: 1 m of
  1500 m/s, 1.4 g/cm³ mud over a 5250 m/s, 2.7 g/cm³ basalt half-space
  gives 3375 m/s and 2.05 g/cm³. `supports_feature('layered_bottom')` names
  the engines that keep the layers.
- **A `Bottom` has no `.plot()`**: its sub-bottom axis needs the seafloor
  depth, which is on `env.bathymetry`. Use
  `uacpy.plot.plot_bottom_properties(env)`.

```{api-page}
```
