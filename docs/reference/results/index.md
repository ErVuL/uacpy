# Results

Every run returns a `Result`: this page holds the base class and its files,
the containers that join results, and the results that are neither a field,
rays nor modes.

## API

```{api-page}
```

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

## Pitfalls

- **uacpy reads the files this version writes**, and no other format.
