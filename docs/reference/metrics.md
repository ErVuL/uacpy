# Field comparison metrics

The numbers that say how far two TL fields, or a field and a measured
curve, are apart; every signed difference is `field - reference`.

## Example

An image solution against the free field it adds a surface to.

```python
import numpy as np
import uacpy
from uacpy import metrics
from uacpy.analytic import free_field, lloyd_mirror

source = uacpy.Source(depths=50.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=np.linspace(10.0, 90.0, 9),
                          ranges=np.linspace(500.0, 5000.0, 46))
image = lloyd_mirror(source, receiver)
free = free_field(source, receiver)

print(round(metrics.tl_rmse(image, free), 2), 'dB rms,',
      round(metrics.tl_bias(image, free), 2), 'dB bias')
print(metrics.tl_difference(image, free).shape)
print(round(metrics.tl_rmse_on_shared_ranges(image, free, depth=50.0), 2))
```

## Gotchas

- **A no-energy cell is left out, not compared**: a loss of `+inf` holds no
  level, so the scalar metrics drop it as they drop a NaN and count it in a
  warning. A receiver row at the pressure-release surface still compares
  genuine nulls, a model's 76 dB against another's 325 dB of round-off:
  window it out with `depth_window` unless the null depths are the
  question.
- **Two functions, not a flag.** `tl_rmse` refuses two grids because a
  silent interpolation would hide a grid mismatch that matters when the
  question is whether two runs agree; `tl_rmse_on_shared_ranges` resamples
  because models run on their own range axes, which is the point of the
  pairwise table. It takes the coarser axis, the larger median spacing,
  clipped to the shared span: `np.interp` reproduces a node exactly, NaN
  included, so an aligned pair is untouched, and the clip keeps its flat
  extrapolation out of the number.
- **Compare at one depth.** A field on a depth axis is read at its sample
  nearest `depth`, a range cut as it is; two different depths warn, because
  near a null TL changes tens of dB over metres and the residual would be
  a depth offset, not a model disagreement. A `depth` over half a step
  outside a depth axis is refused: the axis end is a depth nobody asked
  for.

```{api-page}
```
