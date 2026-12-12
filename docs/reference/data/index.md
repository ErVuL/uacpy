# Ocean data

`fetch_environment` builds an `Environment` from GPS coordinates and a date,
out of public ocean databases or the offline cache. Each axis has its page:
[water](water.md), [bathymetry](bathymetry.md), [seabed](seabed.md),
[surface](surface.md).

## API

```{api-page}
```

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

## Pitfalls

- **A fetched seabed takes no roughness.** Pass
  `bottom=fetch_bottom(..., roughness=...)` with no `bottom_sources`.
- **`max_distance_km` counts from a cell's centre**, which stands up to half
  the cell's diagonal from the point: about 79 km on the 1° WOA23 grid at the
  equator, so a smaller value refuses ordinary cells.
- **`max_days` and monthly products.** A monthly Copernicus product stamps
  its step once a month, so a value shorter than the date's distance to that
  stamp refuses the date's own month.
