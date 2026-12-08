# RAM files

The decks the RAM backends read and the output files they write: Collins's
`ram.in` family (rams0.5, ramsurf1.5, ramgeo1.5) and mpiramS's `in.pe` set.
`uacpy.RAM` writes and reads them itself; these functions are for a deck or
an output file outside a model run.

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

## Gotchas

- **`tl.line` and `tl.grid` do not share a range axis.** A `tl.line` row is
  written every march step `dr`, a `tl.grid` record every `ndr`-th step
  (`ramgeo1.5.f:420-425`): they share the starting range only.
- **The first stored depth differs per binary.** ramsurf1.5 and ramgeo1.5
  store from grid index `ndz`, depth `(ndz - 1)·dz` (the surface only when
  `ndz = 1`); rams0.5 from `1 + ndz`, never `z = 0`. Pass
  `depth_index_offset=1` for a rams `tl.grid` or `pcomplex.bin`.
- **The complex outputs are not pressures.** `pcomplex.bin` holds the PE
  envelope before the carrier and the $e^{-i\pi/4}$ Hankel phase, and the
  fluid codes and rams0.5 differ in whether the carrier is already in it;
  mpiramS's `psif.dat` holds $\psi$. `uacpy.RAM` turns both into pressure.
- **mpiramS reads a negative first column as a profile header.** Its
  `.ssp` and sediment files start each profile with `-1 range_km`, so a
  negative depth or sediment value would start a new profile; the writers
  refuse one. The writers take metres everywhere and write the km those
  headers hold; the bathymetry and output-range files stay in metres.
- **The water-attenuation table must hold the marched bins.** The binary
  stops unless one of its frequencies matches the bin within a relative
  `1e-7`.

```{api-page}
```
