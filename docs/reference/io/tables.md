# Boundary, reflection and audio files

The table files the Acoustics-Toolbox engines read beside a deck (bathymetry
`.bty`, altimetry `.ati`, reflection coefficients `.brc`/`.trc`, source beam
pattern `.sbp`) and `.wav` audio, each with its reader and writer.

## Example

A bathymetry track and a reflection table written, read back and turned into
the objects a model takes.

```python
import numpy as np
import uacpy
from uacpy.io import (read_bathymetry, read_reflection_coefficient,
                      write_bty_file, write_reflection_coefficient)

write_bty_file('track.bty', [[0.0, 100.0], [5000.0, 140.0]])
bathymetry = read_bathymetry('track.bty').to_bathymetry()
print(bathymetry.ranges.tolist(), bathymetry.depths.tolist())

angles = np.linspace(0.0, 90.0, 10)
write_reflection_coefficient('bottom.brc', angles, 0.5 * np.ones(10))
table = read_reflection_coefficient('bottom.brc')
print(table.angles_deg.size, float(table.magnitude[0]))
```

## Gotchas

- **Altimetry is positive down on disk.** An `.ati` holds Bellhop's z axis:
  +2 is a surface 2 m below mean sea level, a trough. `read_altimetry`
  returns the file's values; `BoundaryTable.to_altimetry` and
  `uacpy.Altimetry` hold heights positive up. `write_ati_file` negates an
  `Altimetry` and writes a plain array as given, so pass the package's own
  positive-up arrays (`generate_sea_surface`) as an `Altimetry`.
- **The 3-D letters are not the 2-D ones.** A 2-D `.bty`/`.ati` takes `'L'`
  (linear) or `'C'` (curvilinear) in TYPE position 1; a BELLHOP3D grid takes
  `'R'` (regular) or `'C'`. The 3-D reader and writer are kept for planned
  3-D support: no uacpy model runs `bellhop3d`.
- **Ranges are metres in Python, km on disk**, written to 1 mm: two
  distinct ranges (or 3-D axis values) closer than that would collide on
  disk, and the writers refuse them. Reflection and beam-pattern angles are
  written to 1e-6°, with the same refusal.
- **Reflection phases are radians in Python, degrees on disk.** The phase
  taken from a complex coefficient is unwrapped along angle before it is
  written: the engines interpolate the phase column linearly.
- **A long-format `.bty` carries a range-dependent bottom half-space**, one
  row of `cp cs rho alpha_p alpha_s` per point; Bellhop applies a row to the
  whole segment to its right. It cannot be curvilinear.
- **Integer `.wav` samples come back in ±1.** `read_wav` divides a PCM
  encoding by `2**(bits-1) - 1`; `read_wav_info(path).bits` is what
  `uacpy.acoustics.pressure_from_recording(..., x_scale='read_wav')` needs to
  undo it. A float encoding keeps a calibrated signal's values: write one
  with `encoding='float32'` (a `pcm*` encoding clips past ±1 unless
  `normalize=True`).

```{api-page}
```
