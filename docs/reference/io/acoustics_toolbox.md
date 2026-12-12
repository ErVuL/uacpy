# Acoustics Toolbox files

Writers for the decks of the Acoustics-Toolbox programs (Bellhop, Kraken,
Scooter, SPARC, BOUNCE) and readers for their files, for use outside a model
run.

## API

```{api-page}
```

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
