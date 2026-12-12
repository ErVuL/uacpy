# Parallel runs

`run_parallel` runs a batch of independent model runs across a process
pool: a parameter sweep and a cross-model comparison are the same call.

## API

```{api-page}
```

## Example

Kraken at three source depths, joined into one field along the source
depth, as in a notebook (a script puts the call under
`if __name__ == '__main__':`).

```python
import numpy as np
import uacpy

env = uacpy.Environment(
    bathymetry=100.0, ssp=1500.0,
    bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                    attenuation=0.5))
receiver = uacpy.Receiver(depths=np.linspace(5, 95, 10),
                          ranges=np.linspace(1000, 5000, 5))
jobs = [uacpy.Job(uacpy.Kraken(), env,
                  uacpy.Source(depths=z, frequencies=100.0), receiver,
                  label=z)
        for z in (25.0, 50.0, 75.0)]

batch = uacpy.run_parallel(jobs, coordinate_name='source_depth')
field = batch.stack()
print(batch.ok, field.dB.shape)
```
