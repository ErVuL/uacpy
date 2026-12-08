# Results

Every run returns a `Result`: this page holds the base class and its files,
the containers that join results, and the results that are neither a field,
rays nor modes.

## Example

Two sources run separately, joined into one multi-depth field, saved and
read back.

```python
import numpy as np
import uacpy
from uacpy.analytic import free_field

receiver = uacpy.Receiver(depths=[25.0, 75.0], ranges=[500.0, 1000.0])
shallow = free_field(uacpy.Source(depths=20.0, frequencies=100.0), receiver)
deep = free_field(uacpy.Source(depths=60.0, frequencies=100.0), receiver)
pair = uacpy.stack_fields([shallow, deep], [20.0, 60.0])
print(pair.axes, pair.model, pair.backend)

pair.save('pair.npz')                  # no pickle, no optional package
back = uacpy.load('pair.npz')
print(type(back).__name__, np.array_equal(back.data, pair.data))
```

## Gotchas

- **`backend` is the engine that ran**, not the `backend=` asked for:
  `RAM(backend=…)` and `Kraken(backend=…)` round-trip (Kraken's is the
  modes binary, whichever route sums the modes); Bellhop stamps the family
  it resolved (`'fortran'`, `'cxx'`, `'cuda'`, `'custom'`), which
  `backend=None` picks among the installed binaries.
- **`run_mode` says what the numbers are, whatever the storage**: an OAST
  `COHERENT_TL` field stores real dB and is still coherent. `RunMode`
  members are `str`, so a mode read back as `'coherent_tl'` compares equal.
- **Site, date and data sources travel with the run.** `run` stamps
  `location`, `transect`, `date` and `data_sources` from its environment on
  every result it returns, each slab and component included; a result
  derived from one keeps them, and one built from several (`stack_fields`,
  `tl_difference`, a `ResultStack`) holds each that they all share, else
  `None` (the location else the midpoint of a shared transect), and every
  data record once. `replace(transect=…)` moves a location derived from the
  transect with it. A result built by hand or by an engine-file reader
  holds none unless given them; a longitude is stored as given and wrapped
  by a lookup. No data source reads a time finer than the date.
- **A component is a result in its own right**: `'arrivals'`, the
  `Arrivals` a broadband or time-series field was synthesised from;
  `'bounce'`, the `ReflectionCoefficient` a routed seabed used;
  `'depth_average'`, OAST's depth-averaged TL under option `'A'`;
  `'mean_field'`, the OASES mean field a reverberation run scattered;
  `'native'`, the field on the engine's own grid when it was resampled onto
  the receiver's (OAST's FFT range grid). A derived result does not inherit
  them, except through `Field.replace` on the same quantity.
- **An `.npz` file gives back what it holds** with its type, dtype and
  value (a numpy scalar, a tuple, a date, a carrier kept in `metadata`),
  and refuses before writing what it could not; the engine's catalogue
  record travels as its id, as in NetCDF. The file is replaced only once
  wholly written, keeping its permissions and following a symbolic link; a
  directory that takes no new file gets a writable file written in place.
  `np.savez` of `to_dict` pickles: load such a file only if you wrote it.
  uacpy reads the files this version writes, and no other format.
- **NetCDF holds less than an archive.** Each part names its class
  (`uacpy_class`) and components (`uacpy_components`); complex values are
  real and imaginary parts on a trailing `_pfnc_complex` dimension,
  booleans `int8`, coordinate variables without `_FillValue`. The root
  states the site and date as ACDD 1.3 discovery attributes (external:
  Attribute Convention for Data Discovery 1.3): `geospatial_lat_min` /
  `_max` and `geospatial_lon_min` / `_max` with their units, from the
  location and the transect's ends (a stack's: every slab's), and
  `time_coverage_start`, each only when set, with `Conventions='ACDD-1.3'`
  (a `Conventions` in `global_attrs` is the file's list, `'ACDD-1.3'`
  appended);
  `from_netcdf` reads the result's own attributes, not these, and keeps a
  root attribute a catalogue added to a Field's file.
- **A `ResultStack` is a `Result`**: `stack[i]`, `for c, slab in stack`,
  `stack.at(source_depth=…)`, `stack.isel(…)`, `len(stack)`; it saves as
  every result, NetCDF holding each slab in its own group, and
  `to_dataframe` gives the slabs' tables with the coordinate as a column.
- **`stack_fields` merges the rest**: a metadata entry the fields disagree
  on holds one value per field; components are kept when every field holds
  the same object, stacked otherwise; the run record is the shared one, the
  multi-depth record for one-depth runs differing only in source depth,
  else `None`. On `source_depth` and `frequency`, two labels within 1e-6 of
  the largest of the axis span, the label and 1 (a deck's rounding) are
  one.
- **A reflection table's phase is travelling-wave**, the sign Bounce writes
  and the Acoustics Toolbox engines read from a `.brc` / `.trc`: a table
  derived under $e^{-i\omega t}$ must be conjugated first. It must also be
  unwrapped: `eval` interpolates it as a plain column, exactly as
  `misc/RefCoef.f90:167` does, under the precondition AT states, "Assumes
  phi has been unwrapped so that it varies smoothly" (`misc/RefCoef.f90:119`).
  On `angles_deg = [10, 20, 30]` with `phase = [2.5, 3.0, -3.0]` rad,
  `eval(angle_deg=25)` returns 0.0 where the unwrapped table returns
  3.1416; nothing unwraps for you, so that `eval` agrees with every AT
  solver reading the same file (`np.unwrap` it). Past the table, `at` and
  `eval` hold the end value, where AT sets $R = 0$ and kills the ray.
- **A transmission table is not bounded by 1.** It is an amplitude ratio
  across an interface, so into a higher impedance it exceeds 1: Medwin &
  Clay give $T_{12} = 2\rho_2 c_2\cos\theta_1 / (\rho_2 c_2\cos\theta_1 +
  \rho_1 c_1\cos\theta_2)$ and note that air to water gives $T_{12}
  \approx 2$, "the pressure is doubled at the surface" (*Fundamentals of
  Acoustical Oceanography*); 1.15 was measured on a 1700/400 m/s elastic
  half-space. Nothing clamps it, so its `dB` is negative there.
- **`Covariance.mvdr` keeps the power across frequencies**, in the
  covariance's unit, as `bartlett` does; `uacpy.sonar.mvdr` of one
  frequency's covariance and replicas is its slice scaled to its own peak.
  The default loading, 1e-2 of $\mathrm{tr}(C)/N$ (`MVDR_DIAGONAL_LOADING`,
  shared by every MVDR processor of the package), is uacpy guidance: small
  loading sharpens a rank-deficient covariance's peaks, around 0.1 flattens
  the surface toward Bartlett for mismatch. Adding $\gamma I$ is the
  white-noise-constraint processor of Jensen et al., *Computational Ocean
  Acoustics*, §10.3.4.1, which sets $\gamma$ from the white-noise gain it
  allows ("A typical constraint might be 3-dB down, with trial and error
  being an excellent starting guide"); Stergiopoulos (*Advanced Signal
  Processing Handbook*, §4.2.3) says only to "add some small quantity to
  the diagonal". Neither gives a fixed value.
- **A broadband `.grn` records the first frequency's contour offset.**
  SCOOTER evaluates the kernel on $k + i\,$`Atten` (`scooter.f90:581`) and
  sets `Atten = Deltak` anew at every frequency (`scooter.f90:123-130`),
  recomputing $k$ from one phase-speed grid (`scooter.f90:127`), but writes
  the header at the first frequency only (`scooter.f90:133-137`):
  `stabilizing_attenuation` is that one, and 0 when `TopOpt(7:7) = '0'`
  zeroes it (`scooter.f90:130`). A hand transform at frequency $f_i$ takes
  `contour_attenuation(f_i)`; the methods do. A SPARC snapshot has none
  (`sparc.f90:313`).
- **A SPARC snapshot is the propagated pulse**, $S(\omega)\,g$, not the bare
  $g$ Kraken and Scooter report [Jensen et al., eq. 8.1]: `sparc.f90:580-591`
  writes the wavenumber-domain field per output time, and
  `WriteHeaderSparc` (`sparc.f90:317-327`) stores the times in the
  frequency slot and the phase speeds in the range slot. `doc/sparc.htm`
  prescribes running FIELDS "to convert the '.GRN' file to a '.SHD' file
  containing the pressure field"; `snapshot_to_time_field` is that step.
  SPARC's `BROADBAND` `H(f)` is the transform of such a trace: for a time
  series read its `TIME_SERIES` field rather than inverse-transform it.
  For a canned pulse, `snapshot_to_field` takes
  `sparc_pulse(gf.times, f, 'P')[0]` from `uacpy.acoustic_signal.generate`,
  with the pulse letter of the run (`SPARC(pulse_type=...)[0]`). A residual
  remains from the source high cut `fHiCut` (`sparc.f90:397-401`), which
  `sparc_pulse` does not replicate: `rkT·cHigh/2π` for `Pulse(4:4)` in
  `'HB'`, `10·fMax` otherwise. `fMin` / `fMax` are no band-pass: they set
  the integration limits `kMin = 2π·fMin/cHigh`, `kMax = 2π·fMax/cLow`
  (`sparc.f90:111-112`).
- **`SoundSpeeds.water_min` is not the waveguide's minimum.** mpiramS reads
  it from its own water profile and anchors its time window on it
  (`peramx.f90:295`, `cmin=minval(cw)`; the psif.dat header record at
  `peramx.f90:469`). Bellhop's `water_max` leaves the seabed out: rays have no head
  wave there, and the waveguide's fastest speed would open the window early
  for nothing. A Field built from arrivals carries no profile; its
  `water_max`, the fastest $r/\tau$ of a cell's first arrival, is a lower
  bound of the water's fastest speed, so a window opened at $r$ over it
  opens at or before every first arrival. `waveguide_min` / `_max` copy
  `RunSettings.waveguide`, so they survive a file that cannot hold the
  record.

```{api-page}
```
