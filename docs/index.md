# uacpy

uacpy runs the classical underwater-acoustic propagation models (Bellhop,
Kraken, Scooter, SPARC, RAM, OASES and Bounce) and two solvers of its own, a
multimodal parabolic equation and a two-way wave equation, through one Python API, and adds toolkits for signal processing, sonar, communications, ambient noise and ocean
data. You describe the ocean once, as an `Environment`, a `Source` and a
`Receiver`; every engine takes the same three and returns the same result
types, so changing the model is a one-word change.

## Installation

uacpy is a Python package plus native solver binaries compiled once. From the
repository root:

```bash
pip install -e .        # the package; ".[dev]" adds the test and lint tools
./install.sh -y         # build the engine binaries into uacpy/bin/
python -m uacpy         # one row per engine binary; exit status 1 if one is missing
```

`install.sh` takes `--bellhop fortran|cxx|cuda` (the Bellhop build),
`--oases yes|no` (OASES is academically licensed, downloaded at install and
never redistributed), `--force` (rebuild), `--no-models` (pure Python) and
`--data LIST` (the offline ocean-data cache); `./install.sh --help` lists
them all.

<!-- figure-script: index.py -->
## Quick start

A Pekeris waveguide, a source at 50 m and 100 Hz, and a grid of receivers:

```python
import numpy as np
import uacpy

env = uacpy.Environment(
    bathymetry=100.0,                     # flat seabed at 100 m
    ssp=1500.0,                           # isovelocity water, m/s
    bottom=uacpy.BoundaryProperties(sound_speed=1600.0, density=1.5,
                                    attenuation=0.5),
)
source = uacpy.Source(depths=50.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=np.linspace(0, 100, 101),
                          ranges=np.linspace(100, 10_000, 200))

field = uacpy.Bellhop().run(env, source, receiver)
field.plot(env=env, source=source)
print(field.dB.shape)                     # (101, 200): TL on depth x range
```

![The transmission loss of the Pekeris waveguide, 100 Hz, source at 50 m](guide/figures/quickstart_tl.png)

`field` holds complex pressure for a unit source at 1 m; `field.dB` is the
transmission loss. `uacpy.Kraken()` or `uacpy.Scooter()` run on the same line.
A coherent field dips at every interference null, so a detection budget takes
`run_mode=RunMode.INCOHERENT_TL`.

## Which call for which task

| Task | Call |
|---|---|
| A TL map | `model.run(env, source, receiver)`, then `field.dB` |
| A transfer function | a `Source` with several frequencies: `run` returns `H(f)` |
| A pulse at the receivers | `H.synthesize_time_series(source_waveform=w, sample_rate=fs)` |
| An impulse response | `H.impulse_response(sample_rate=fs)` |
| Sound exposure level | `H.sound_exposure_level(source_waveform=w, sample_rate=fs)` |
| Detection range | `sonar.detection_ranges_field(se)` on a signal-excess field |
| Save and reload | `result.save('run.npz')`, then `uacpy.load('run.npz')` |
| Use the numbers elsewhere | `field.to_xarray()`, `field.to_netcdf(path)` |

## Where to go next

- The [API reference](reference/index.md): every class and function, with its
  parameters, defaults, units, refusals and warnings.
- [Propagation models](reference/models/index.md): choosing an engine, and
  what each one reads.
- The [guides](guide/index.md), from [conventions](guide/conventions.md)
  (units, signs, coordinates, troubleshooting) to
  [results](guide/results.md) and [sonar](guide/sonar.md).
- The [examples](examples.md): the numbered scripts in `uacpy/examples/`.

```{toctree}
:maxdepth: 2

reference/index
```

```{toctree}
:hidden:

guide/index
```

```{toctree}
:maxdepth: 2

examples
```

