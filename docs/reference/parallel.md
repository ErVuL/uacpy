# Parallel runs

`run_parallel` runs a batch of independent model runs across a process
pool: a parameter sweep and a cross-model comparison are the same call.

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

## Gotchas

- **Spawned workers re-run a script's `__main__`.** `'spawn'` is the
  default because forking a process that NumPy and BLAS made
  multi-threaded can deadlock the child on a copied lock. Without the
  `if __name__ == '__main__':` guard each worker re-enters `run_parallel`
  and the pool dies on bootstrap. A REPL, Jupyter and `python -c` work as
  they are; code piped on stdin cannot run a pool, and a model class
  defined in an interactive `__main__` cannot reach a worker.
- **A hard crash takes the whole pool down.** A binary that segfaults or
  is OOM-killed breaks the `ProcessPoolExecutor`, so every job still
  running or queued is lost; with `raise_on_error=False` the finished jobs
  keep their results.
- **Results survive the trip, files do not.** Results carry their arrays
  (ray paths and mode shapes included), but a worker that owns its scratch
  directory deletes it and the `result.metadata` paths into it. Pin a
  `work_dir` with `cleanup=False` to keep the files, one per job. Each
  engine launch in a worker runs single-threaded: the pool is the
  parallelism.
- **`stack()` is for one-model sweeps.** A sweep that leaves the jobs' run
  records equal keeps the record: an attenuation sweep on Kraken, Scooter,
  Bellhop or OAST, whose records hold no environment. RAM's record holds
  the grid it resolves from the environment, so a sweep that changes that
  grid (attenuation sets the absorbing layer) drops it. For a cross-model
  batch, iterate `results`.

```{api-page}
```
