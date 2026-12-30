# STAR files

The deck of uacpy's STAR solver and the pressure file it writes, for use
outside a model run. The header of `uacpy/native/star/star.cpp` specifies both.

## API

```{api-page}
```

## Example

A deck for 60 m of water over a rigid floor, in slabs 30 m long.

```python
import numpy as np
from uacpy.io import write_star_input

faces = np.arange(0.0, 1201.0, 30.0)
depths = np.tile([0.0, 30.0, 60.0], (faces.size, 1))
rows = np.full((faces.size - 1, 2), 2)          # 2: fluid
write_star_input(
    'star.in', frequency=50.0, order=8, ranges=faces, depths=depths,
    kinds=rows, materials=0 * rows,
    media=[dict(density=1.0, sound_speed=1500.0)], n_absorber=0,
    floor='rigid', near_slabs=16, source_depths=[20.0],
    receiver_depths=[40.0], receiver_ranges=[500.0, 1000.0])
# uacpy/bin/star/star, run in that directory, writes star.out;
# read_star_output('star.out') reads it.
```

## Pitfalls

- **Both files are binary, in the machine's own byte order.** Neither moves to
  a machine of the other order.
- **The near zone ends two slabs early.** The solver refuses a deck whose
  `near_slabs` reaches the last two slabs.
