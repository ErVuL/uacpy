# Saving, exporting and copying

The methods many classes inherit, each documented once under the private base
that defines it; a class's summary links the ones it has.

## API

```{api-page}
```

## Example

A bathymetry read as an array, saved and read back both ways, then as a
table and as a copy.

```python
import numpy as np
import uacpy

bathy = uacpy.Bathymetry(ranges=[0.0, 2000.0, 5000.0],
                         depths=[100.0, 150.0, 200.0])
print(bathy.values())                       # [100. 150. 200.], read-only

np.savez('bathy.npz', **bathy.to_dict())
again = uacpy.Bathymetry.from_dict(dict(np.load('bathy.npz',
                                                allow_pickle=True)))
bathy.to_netcdf('bathy.nc')
again = uacpy.Bathymetry.from_netcdf('bathy.nc')
print(again.to_dataframe())                 # one row per range node
twin = again.copy()
```
