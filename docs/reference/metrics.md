# Field comparison metrics

The numbers that say how far two TL fields, or a field and a measured
curve, are apart; every signed difference is `field - reference`.

## API

```{api-page}
```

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

## Pitfalls

- **A row at a pressure-release surface compares nulls.** The pressure
  vanishes there, and the levels each model returns are round-off: leave
  the row out with `depth_window` unless the null depths are the question.
