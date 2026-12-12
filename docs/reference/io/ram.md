# RAM files

The decks and output files of the RAM backends, Collins's `ram.in` family
(rams0.5, ramsurf1.5, ramgeo1.5) and mpiramS's `in.pe` set, for use outside
a model run.

## API

```{api-page}
```

## Example

A ramgeo deck for a 100 m fluid waveguide, and the axes of the `tl.grid` it
would produce.

```python
from uacpy.io import write_ram_in

segment = {'water_ssp': [(0.0, 1500.0), (100.0, 1490.0)],
           'bottom_c': [(100.0, 1700.0)], 'bottom_rho': [(100.0, 1.5)],
           'bottom_attn': [(100.0, 0.5), (300.0, 10.0)]}
write_ram_in('ramgeo.in', kind='ramgeo', frequency=100.0, zs=50.0,
             zr_line=50.0, rmax_march=5000.0, dr=10.0, range_decimation=5,
             zmax=300.0, dz=1.0, depth_decimation=2, zmplt=150.0, c0=1500.0,
             n_pade=8, bathymetry=[(0.0, 100.0), (5000.0, 120.0)],
             range_segments=[segment])
print(open('ramgeo.in').read().splitlines()[:5])
# read_tl_grid('tl.grid', dr=10.0, range_decimation=5, dz=1.0,
#              depth_decimation=2) reads the run's grid: ranges 50, 100, ... m,
# depths 1, 3, ... m (ramgeo stores from grid index ndz, depth (ndz-1)*dz).
```

## Pitfalls

- **The complex outputs are not pressures.** `pcomplex.bin` holds the PE
  envelope before the $e^{-i\pi/4}$ Hankel phase, and only rams0.5 has the
  carrier already in it; mpiramS's `psif.dat` holds $\psi$. `uacpy.RAM`
  turns both into pressure.
