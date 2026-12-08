# Ocean data

`fetch_environment` builds an `Environment` from GPS coordinates and a date
out of public ocean databases, live or from the offline cache; this page
also holds the seabed chain, the cache and the provenance every fetched
value carries. The axes have their own pages: [water column](water.md),
[bathymetry](bathymetry.md), [seabed](seabed.md) and
[sea surface, wind and ice](surface.md).

## Example

The catalogue and its credit need no data; a fetch reads the cache
(`./install.sh --data …`) or the network.

```python
import uacpy

print(sorted(uacpy.data.SOURCES)[:4])
print(uacpy.data.citations('woa23').splitlines()[0])
prov = uacpy.data.DataProvenance(
    source=uacpy.data.SOURCES['woa23'], data_point=(42.5, 4.5),
    requested_point=(42.3, 4.4), point_kind='cell', cell_size_deg=1.0)
print(round(prov.offset_km, 1), prov.describe_point())
```

```text
env = uacpy.data.fetch_environment((45.6, -6.2), date='2024-07-15',
                                   transect_to=(45.6, -5.2),
                                   bottom_sources='auto', with_absorption=True)
print(uacpy.data.citations(env))
```

## Gotchas

- **A fetched seabed takes no roughness knob.** A `bottom=` literal is only
  the fallback of `bottom_sources`, so its roughness is dropped with it when
  a source answers. Fetch the seabed yourself and pass it as the literal:

  ```text
  bp = uacpy.data.fetch_bottom(pt, source='local', roughness=0.5)
  env = uacpy.data.fetch_environment(pt, bathymetry_sources='local',
                                     ssp_sources='local', bottom=bp)
  ```

  On a transect pass the `Bottom` of `fetch_bottom_transect(pt, transect_to)`,
  whose ranges run from `pt` as the transect's do.
- **Deeper than 200 m the seabed presets reorder** to Diesing, grain-size,
  MARS, EMODnet, pelagic: the deep-sea lithology map, read at the point,
  leads, and EMODnet comes ahead of pelagic only, since its Folk classes are
  shelf sediments (its "Mud to muddy Sand" converts to a silt of speed
  ratio 1.06 where the deep-sea sources give clay and ooze, 1.00 and below).
  On the shelf the installed Diesing raster is read before the live MARS
  service, which then covers the Australian shelf Diesing's deep-sea map
  misses. Named sources are tried as written.
- **A deep-ocean site wants an abyssal fit**: at 9 ϕ the terrace fit gives
  ρ = 1.45 against the 1.35 and 1.41 Hamilton & Bachman measured for abyssal
  clay, and the paper states no rule for choosing (see [seabed](seabed.md)).
- **`max_distance_km` counts from a cell's centre**, which stands up to half
  the cell's diagonal from the point: about 79 km on the 1° WOA23 grid at the
  equator, so a smaller value refuses ordinary cells. Without a limit, the
  nearest-sample sources search their own radius (Argo and grain-size
  250 km, MARS 100 km).
- **`max_days` and monthly products.** A monthly Copernicus product stamps
  its step once a month, so a value shorter than the date's distance to that
  stamp refuses the date's own month. WOA23, GLODAP and the wind climatology
  (keyed on month), WaveWatch III and the live wind (no tolerance), and the
  bathymetry and seabed sources ignore it.
- **`with_absorption` reads the column at the start point.** On a transect
  whose deepest seafloor lies below it, the column read there continues it
  (its T/S rows and the same dataset's pH levels), cited in
  `env.data_sources`; the water density stays the start's. A coastal point
  whose GLODAP cell holds no pH takes the column of the cell its T/S came
  from. When Argo answers the SSP, the absorption uses the cast's T/S: the
  SSP is continued below the cast by WOA23, the absorption holds its
  deepest row.
- **A literal profile is not deepened.** One stopping above the seafloor is
  held at its deepest speed by `Environment` (with a `FallbackWarning` once
  the hold matters), while a fetched one is continued below its data: extend
  a cast first (see [water column](water.md)).
- **The ice canopy is one boundary**: the solvers carry a single top
  boundary, so a range-dependent ice surface is for inspection and plotting
  (see [sea surface, wind and ice](surface.md)).

```{api-page}
```
