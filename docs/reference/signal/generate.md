# Signal generation

Transmit waveforms and test signals: analytic pulses, sweeps, tone bursts,
BPSK m-sequence probes and noise of a given spectrum.

## Theory

The LFM phase is $\phi(t) = f_0 t + (f_1 - f_0)t^2/(2T)$, in cycles. The
HFM instantaneous frequency is the hyperbola $f(t) = f_0/(1 - b f_0 t)$
with $b = (f_1 - f_0)/(f_0 f_1 T_p)$, so its phase, in radians, is
$\phi(t) = -(2\pi/b)\log(1 - b f_0 t)$ [1, §8.3.6]. uacpy writes it with
the period slope $b' = -b$, $\phi = (2\pi/b')\log(1 + b' t f_0)$,
$\mathrm{Period}(t) = 1/f_0 + b' t$: the two sign flips cancel, so it is
the same pulse; do not change either sign alone.

An m-sequence of $N = 2^n - 1$ chips has the periodic autocorrelation $N$
at lag 0 and $-1$ at every other lag, and $2^{n-1}$ chips of $-1$ against
$2^{n-1} - 1$ of $+1$.

[1] D. A. Abraham, *Underwater Acoustic Signal Processing: Modeling,
Detection, and Estimation*, Springer, 2019.

## API

```{api-page}
```

## Example

A 1 s chirp received at 150 dB re 1 µPa in noise of 60 dB re 1 µPa²/Hz,
both in Pa.

```python
import numpy as np
from uacpy.acoustic_signal import lfm_chirp, make_bandlimited_noise, welch

fs = 48000.0
chirp = lfm_chirp(8000.0, 12000.0, 1.0, sample_rate=fs)
noise = make_bandlimited_noise(10000.0, 4000.0, 1.0, sample_rate=fs,
                               psd_level_dB=60.0,
                               rng=np.random.default_rng(0))
received = chirp * 1e-6 * 10 ** (150.0 / 20) + noise
print(received.shape)
```

## Pitfalls

- **A source level is a separate step.** The generators return unit
  amplitudes; {py:func}`~uacpy.acoustic_signal.scale_to_source_level` gives
  the pressure at 1 m for an rms, peak or energy source level. A record
  computed for a 0 dB source becomes Pa at SL (dB re 1 µPa² m²) as
  `x * REFERENCE_PRESSURE_WATER * 10**(SL/20)`.
