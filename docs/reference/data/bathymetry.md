# Bathymetry

The water depth at a point, along a great-circle transect or on a map grid,
from GEBCO, GMRT or the EMODnet DTM. The points of a transect or a track are
in [Tracks and transects](tracks.md).

## API

```{api-page}
```

## Example

The sampling plan needs no data; the fetches read the installed GEBCO
grid (`./install.sh --data gebco`) or the network.

```python
import uacpy

A, B = (45.0, -6.0), (45.0, -5.0)
plan = uacpy.data.bathy_transect_sampling(A, B, n_points='auto')
print(plan['n_points'], plan['native_points'])
```

```text
depth = uacpy.data.fetch_bathy(A)                       # m, positive down
profile = uacpy.data.fetch_bathy_transect(A, B)         # (n, 2): range, depth
grid = uacpy.data.fetch_bathy_grid((45.0, 46.0), (-7.0, -6.0))
grid.plot()
ends, lengths = uacpy.data.fetch_radials(A, bearings_deg=range(0, 360, 10),
                                         range_max=20_000.0)
```

## Pitfalls

- **`fetch_radials` stops at the coast of GEBCO**, whose cells are 15
  arc-seconds, about 460 m from south to north: a smaller island can be
  missed.
- **The public OpenTopoData host is rate-limited**: at most 100 points per
  request, 1 request/s and 1000 requests a day. A large grid wants
  `source='local'` (no cap) or a self-hosted `base_url=`.
