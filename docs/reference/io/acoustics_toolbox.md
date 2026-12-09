# Acoustics Toolbox files

The decks and output files of the Acoustics-Toolbox programs (Bellhop,
Kraken and `field.exe`, Scooter, SPARC, BOUNCE): writers for the `.env`,
`.flp`, `.ssp` and SPARC source files, readers for every file they produce.
The models write and read them themselves; these functions are for a deck
or an output file outside a model run.

## Example

A Kraken deck written from carriers, read back, and written again from what
`read_env` returns.

```python
import uacpy
from uacpy.io import read_env, write_kraken_env_file

env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
source = uacpy.Source(depths=50.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=[10.0, 50.0, 90.0], ranges=[1000.0])
write_kraken_env_file('pekeris.env', env, source, receiver,
                      c_low=1400.0, c_high=2000.0)

env2, source2, receiver2, options = read_env('pekeris.env')
settings = {k: v for k, v in options.items()
            if k not in ('model', 'title', 'mode_depths')}
write_kraken_env_file('copy.env', env2, source2, receiver2, **settings)
print(open('pekeris.env').read() == open('copy.env').read())
```

## Gotchas

- **A `.shd` holds the engine's normalisation, not the package's.** The
  models bring it to a unit point source at 1 m and $e^{+i\omega t}$ after
  reading: Kraken multiplies `field.exe`'s file by −1 (and a line source by
  $e^{-i\pi/4}\sqrt{k_0}$) and divides by the density at the source; Bellhop
  applies its own sign and line-source factor. So `read_shd_file` of a
  run's file can differ from the model's result in sign, phase and level.
- **An exact zero in a `.shd` is usually the writer's answer**: no Bellhop
  beam reaches the cell, an empty modal sum, a receiver on a
  pressure-release boundary. At $r = 0$ Bellhop and KRAKEN's adiabatic
  evaluation write 0 where there is no field value; the models return NaN
  there.
- **An `.arr` amplitude carries the spreading**, $1/\sqrt{r}$ for a point
  source, and Bellhop writes a fixed `1e5` at $r = 0$: an arrival there has
  an arbitrary magnitude. Phases are degrees on disk, radians once read.
- **Merge an `.arr` once.** Sequential Bellhop, and bellhopcxx or bellhopcuda
  on one thread, merge arrivals as they write; the rule is not idempotent,
  so read their files with `merge=False`. A multithreaded bellhopcxx or GPU
  file is unmerged: `merge=True` reproduces the sequential file record for
  record, without the `MaxNArr` weakest-arrival replacement.
- **The file does not say what grid it holds.** An `.arr` of an irregular
  receiver grid reads only with `grid_type='I'`, and a `.flp` comes in
  `field.exe`'s layout (`read_flp`) or Scooter's `fields.exe` layout, which
  only `read_env` reads.
- **Ranges are metres in Python and km in the decks**; depths are metres in
  both. The readers and writers convert at the file.
- **A BOUNCE deck has no water column.** Its top is a half-space at the
  seafloor's water speed and its densities are relative to the water's, so
  the reflection coefficient is the seabed's as seen from the water.
- **A SPARC source series should lead with zeros.** SPARC band-passes it
  with an FFT over the whole record, so a pulse at row 0 wraps around the
  window edge and loses about a fifth of its peak.
- **`read_ssp_3d`, `read_flp3d` and `write_field3dflp` are kept for planned
  3-D support.** No uacpy model runs `bellhop3d` or `field3d`.

```{api-page}
```
