# Reproducibility

uacpy's Python analysis is deterministic; its random draws repeat once seeded;
the solvers repeat bit for bit once you choose which binary runs; and the
linear algebra underneath moves in its last bits with the thread count. This
page says what to pin for the same number twice, on one machine and one build.

## Pin what a result depends on

| You want | Pin | You get |
|---|---|---|
| The same number twice from an analysis call | nothing | byte-identical |
| The same noise, fading or BER twice | `rng=np.random.default_rng(seed)` | byte-identical |
| The same field from a model twice | `backend='fortran'` for Bellhop | byte-identical |
| The same bits out of a beamformer or matched-field surface | `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` | byte-identical |
| The same decision out of a detector | nothing | unchanged either way |

## Seed every random draw

Every function that draws takes a seeding argument. Those marked unseeded draw
afresh on each call unless given one:

| Module | Functions | Seeded by | Default |
|---|---|---|---|
| `uacpy.acoustic_signal` | `make_bandlimited_noise`, `synthesize_noise_from_psd` | `rng=` | unseeded |
| `uacpy.comms` | `awgn`, `fading_taps`, `simulate_link`, `ber_sweep`, `ofdm_ber_sweep` | `rng=` | unseeded |
| `uacpy` | `generate_sea_surface` | `rng=` | unseeded |
| `uacpy.data` | `fetch_sea_surface` | `rng=` | unseeded |
| `uacpy.comms` | `schmidl_cox_preamble` | `rng=` | **fixed sequence** |
| `uacpy.comms` | `Transmitter`, `CommsReceiver` (default preamble); `OFDMTransmitter`, `OFDMReceiver` (pilot) | no argument | **fixed sequence** |

```python
import numpy as np
import uacpy
from uacpy.comms import awgn

a = uacpy.generate_sea_surface(1000.0, n_points=64, rng=np.random.default_rng(7))
b = uacpy.generate_sea_surface(1000.0, n_points=64, rng=np.random.default_rng(7))
print(np.array_equal(a, b))                          # True

noisy = awgn(np.ones(100, complex), 10.0, rng=np.random.default_rng(3))
```

## Repeat a model run

Every engine returns the same numbers twice except the default Bellhop, which
picks a multithreaded backend that sums beams in completion order (about one
unit in the last place); `backend='fortran'` repeats exactly. OASSP's
`realization=` is its seed. Four binaries stamp a CPU time into their `.prt`
listing, so hash the output file you depend on, not the whole work directory.

```python
env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
source = uacpy.Source(depths=50.0, frequencies=200.0)
receiver = uacpy.Receiver(depths=np.linspace(5.0, 95.0, 19),
                          ranges=np.linspace(100.0, 5000.0, 50))
model = uacpy.Bellhop(backend='fortran', n_beams=500)
first = model.run(env, source, receiver)
second = model.run(env, source, receiver)
print(np.array_equal(first.data, second.data))       # True
```

## Fix the thread count

Beamforming, MVDR and matched-field processing end in a large matrix product
whose summation order follows the BLAS thread count; set it before Python
starts for the same bits on every machine:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python my_study.py
```

## Record what was run

A result records the engine, its knobs and the values the run derived;
`python -m uacpy` prints the version and the binaries this machine built.

```python
record = first.run_settings
again = uacpy.PropagationModel.from_run_settings(record)
print(uacpy.__version__, again.backend)
```
