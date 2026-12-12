# Boundary, reflection and audio files

The table files the Acoustics-Toolbox engines read beside a deck (bathymetry
`.bty`, altimetry `.ati`, reflection coefficients `.brc`/`.trc`, source beam
pattern `.sbp`) and `.wav` audio, each with its reader and writer.

## API

```{api-page}
```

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
