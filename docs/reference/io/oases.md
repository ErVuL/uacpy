# OASES files

The input decks of the six OASES programs (OAST, OASN, OASP, OASR, OASS,
OASSP) and readers for the files they write. The OASES models write and read
these themselves; the functions here are for a deck or a file outside a model
run.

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

## Gotchas

- **The files hold the binary's own fields, not the models' results.** An
  `.xsm` is in the square of the deck's level reference (µPa²/Hz from OASN);
  an `.rpo` holds the normal stress $\sigma_{zz} = -p$ of a hydrophone, so it
  is the opposite sign of `uacpy.OASN`'s replicas; a `.trf`'s `'N'` record is
  negated to pressure on reading. Inside an elastic layer the bulk pressure
  `'K'` is that of the compressional potential alone.
- **OAST frequencies share no range axis.** OAST rebuilds its range grid
  inside the frequency loop (`DX` scales as `1/f`, `unoast31.f:481`), so
  `read_oast_tl` returns one Field per frequency.
- **`integration_offset=0` is not "no offset".** Under option `J` OASES takes
  any value below 1e-10 as a request for its own default offset.
- **OASS has no field-parameter option letter.** The receiver type column
  selects the output, and the `'N'` the other programs take makes OASS
  print `UNKNOWN OPTION`. In OASS `'R'` is the reverberant field, in
  OAST/OASP/OASSP the radial stress.
- **OASS `c_low` moves the answer.** Raising it above the mean field's
  truncates the scattering integral (30 dB measured on one `.rhs`); lowering
  it is inert. Pass the producer run's own `c_low`.
- **OASSP takes its band from the `.rhs`.** It overwrites `NT`, `FR1`, `FR2`
  and `DT` from the mean field and warns only when `NT` or `DT` differ: pass
  the values `read_oases_rhs_header` returns. In an `.rhs` written by OAST
  or OASR the first record's slots hold `nfreq, freq1, freq2,
  1/(nfreq*dlfreq)` instead of OASP's FFT grid.
- **OASSP's `realization` is the random seed** (`ISEED = -123 - msft_0`,
  `unoassp30.f:535`); in cylindrical geometry it also widens the Bessel
  table, so successive realizations are not a pure statistical ensemble.
- **OASN's white-noise level has no off switch.** It is added to every
  covariance diagonal; 0 dB is a literal unit power, and an unset level
  writes -200 dB. A negative surface or discrete-source level would name a
  spectrum-file unit, so it is refused; a negative deep level disables the
  sheet.

```{api-page}
```
