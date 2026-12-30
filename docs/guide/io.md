# Files and I/O

Each engine run writes an input deck, launches a binary and reads its output
files; `uacpy.io` holds those readers and writers. Use it to keep a run's files,
read the output of a model run outside uacpy, write a deck or a boundary table
by hand, or move audio in and out. Quantities are SI in Python (metres, Hz)
whatever the file holds on disk. Every reader and writer is in the I/O
reference: [Acoustics Toolbox](../reference/io/acoustics_toolbox.md),
[OASES](../reference/io/oases.md), [RAM](../reference/io/ram.md),
[MultimodalPE](../reference/io/multimodal_pe.md),
[STAR](../reference/io/star.md) and
[tables and audio](../reference/io/tables.md).

## Keep a run's files

A run works in a temporary directory it deletes when it returns. Pass
`work_dir=` to keep the deck and the outputs; the result's `metadata` names
the files, and `cleanup=True` removes a directory you gave once the run is read.

```python
from pathlib import Path

import numpy as np
import uacpy
from uacpy.models import Kraken

env = uacpy.Environment(bathymetry=100.0, ssp=1500.0)
source = uacpy.Source(depths=50.0, frequencies=100.0)
receiver = uacpy.Receiver(depths=np.linspace(5.0, 95.0, 19),
                          ranges=np.linspace(100.0, 5000.0, 50))
field = Kraken(work_dir='kraken_run').run(env, source, receiver)
print(sorted(p.name for p in Path('kraken_run').iterdir()))
print(field.metadata)                       # the files, by kind
```

## Read a model's output files

The readers return uacpy objects: a `.shd` file a pressure field, an `.arr`
file the arrivals, a `.mod` file the modes.

```python
from uacpy.io import read_modes, read_prt, read_shd_file

shd = read_shd_file(field.metadata['shd_file'])
print(type(shd).__name__, shd.data.shape)
modes = read_modes(field.metadata['mod_file'])
print(modes.n_modes)
print(read_prt(field.metadata['prt_file'], tail_bytes=200)[-80:])
```

The `.prt` print file is where an Acoustics Toolbox binary writes the detail of
a failure; a {py:class}`uacpy.ModelExecutionError` quotes its fatal lines.

## Write a deck by hand

The deck writers take the same carriers a model does, so a deck can be
inspected, edited and run outside uacpy, and `read_env` reads one back.

```python
from uacpy.io import read_env, write_kraken_env_file

write_kraken_env_file('pekeris.env', env, source, receiver,
                      c_low=1400.0, c_high=2000.0)
env2, source2, receiver2, options = read_env('pekeris.env')
print(env2.depth, source2.depths, receiver2.n_depths)
```

## Write a boundary or a beam-pattern table

Bathymetry and altimetry tracks, reflection coefficients and source beam
patterns are small tables an engine reads beside its deck.

```python
from uacpy.io import (read_bathymetry, read_source_beam_pattern,
                      write_bty_file, write_source_beam_pattern)

write_bty_file('track.bty', [[0.0, 100.0], [5000.0, 140.0]])
print(read_bathymetry('track.bty').to_bathymetry().depths.tolist())

angles = np.linspace(-90.0, 90.0, 37)
write_source_beam_pattern('beam.sbp', angles, -0.01 * angles**2)
print(read_source_beam_pattern('beam.sbp').angles_deg.size)
```

## Read and write audio

`write_wav` and `read_wav` move a signal to and from a WAV file, with its
sample rate; integer samples read back scaled to ±1.

```python
from uacpy.io import read_wav, write_wav

fs = 8000.0
tone = 0.5 * np.sin(2 * np.pi * 440.0 * np.arange(8000) / fs)
write_wav('tone.wav', tone, fs)
signal, rate = read_wav('tone.wav')
print(rate, signal.shape, round(float(np.max(signal)), 2))
```

## Handle a failed run

A binary that fails raises {py:class}`uacpy.ModelExecutionError` with the tail
of its output; a file that cannot be read raises a
{py:class}`uacpy.FileFormatError`, a missing one a
{py:class}`uacpy.MissingFileError`. An error with a known remedy prints a
"How to fix" block, and its `code` names the refusal. The [exceptions reference](../reference/exceptions.md)
lists them.

```python
from uacpy import MissingFileError

try:
    read_shd_file('no_such_file.shd')
except MissingFileError as err:
    print(err.code)
```
