# OASES files

Writers for the decks of the six OASES programs (OAST, OASN, OASP, OASR, OASS,
OASSP) and readers for the files they write, for use outside a model run.

## API

```{api-page}
```

## Example

The OAST deck of a 100 m isovelocity waveguide: title, option line, then the
frequency and layer blocks.

```python
import numpy as np
import uacpy
from uacpy.io import write_oast_input

env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
source = uacpy.Source(depths=50.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=np.linspace(10.0, 90.0, 9),
                          ranges=np.linspace(100.0, 10000.0, 100))
write_oast_input('tl.dat', env, source, receiver)
print(open('tl.dat').read().splitlines()[:4])
```
