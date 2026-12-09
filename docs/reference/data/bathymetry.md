# Bathymetry

The water depth at a point, along a great-circle transect or on a map grid,
from GEBCO, GMRT or the EMODnet DTM, and the geodesic every transect fetcher
samples.

## Example

The transect geometry needs no data; the fetches read the installed GEBCO
grid (`./install.sh --data gebco`) or the network.

```python
import uacpy

A, B = (45.0, -6.0), (45.0, -5.0)
print(round(uacpy.data.transect_length(A, B)))
plan = uacpy.data.bathy_transect_sampling(A, B, n_points='auto')
print(plan['n_points'], plan['native_points'])
```

```text
depth = uacpy.data.fetch_bathy(A)                       # m, positive down
profile = uacpy.data.fetch_bathy_transect(A, B)         # (n, 2): range, depth
grid = uacpy.data.fetch_bathy_grid((45.0, 46.0), (-7.0, -6.0))
grid.plot()
```

## Gotchas

- **The public OpenTopoData host is rate-limited**: at most 100 points per
  request, 1 request/s and 1000 requests a day, so a default 50 × 50 grid is
  25 requests. A large grid wants `source='local'` (no cap) or a self-hosted
  `base_url=`.
- **Land raises on a point or transect, and is NaN on a grid**, so a
  coastline maps cleanly.
- **`download_emodnet_db` pages to the server's own count** (`numberMatched`,
  or GeoServer's `totalFeatures`; without one, until an empty page), so a
  server capping its page size still yields every polygon. Pages staged for
  another endpoint, layer, page size or server count are discarded, not
  reused; a second download into the same directory is refused where the
  platform has `flock`.

```{api-page}
```
