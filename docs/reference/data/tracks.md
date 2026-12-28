# Tracks and transects

Distances, bearings and evenly spaced points on the great circles every
transect fetcher samples. Nothing here reads a dataset.

## API

```{api-page}
```

## Example

```python
import uacpy

A, B = (45.0, -6.0), (45.0, -5.0)
print(round(uacpy.data.transect_length(A, B)))
print(uacpy.data.destination(A, bearing_deg=90.0, distance=10_000.0))
path = [(56.920, -6.340), (56.925, -6.275), (56.908, -6.248)]
shots = uacpy.data.points_along(path, spacing=2.0 * 1.0)    # speed x interval
print(shots.shape)
```
