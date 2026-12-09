# Signal generation

Transmit waveforms and test signals: analytic pulses, sweeps, tone bursts,
BPSK m-sequence probes and noise of a given spectrum.

## Example

A 1 s chirp received at 150 dB re 1 µPa in noise of 60 dB re 1 µPa²/Hz,
both in Pa.

```python
import numpy as np
from uacpy.acoustic_signal import lfm_chirp, make_bandlimited_noise, welch

fs = 48000.0
_, chirp = lfm_chirp(8000.0, 12000.0, 1.0, sample_rate=fs)
_, noise = make_bandlimited_noise(10000.0, 4000.0, 1.0, sample_rate=fs,
                                  psd_level_dB=60.0,
                                  rng=np.random.default_rng(0))
received = chirp * 1e-6 * 10 ** (150.0 / 20) + noise
print(received.shape)
```

## Theory

The LFM phase is $\phi(t) = f_0 t + (f_1 - f_0)t^2/(2T)$, in cycles. The
HFM instantaneous frequency is the hyperbola $f(t) = f_0/(1 - b f_0 t)$
with $b = (f_1 - f_0)/(f_0 f_1 T_p)$, so its phase is
$\phi(t) = -(2\pi/b)\log(1 - b f_0 t)$ [1, §8.3.6]. uacpy writes it with
the period slope $b' = -b$, $\phi = (2\pi/b')\log(1 + b' t f_0)$,
$\mathrm{Period}(t) = 1/f_0 + b' t$: the two sign flips cancel, so it is
the same pulse; do not change either sign alone.

An m-sequence of $N = 2^n - 1$ chips has the periodic autocorrelation $N$
at lag 0 and $-1$ at every other lag, and $2^{n-1}$ chips of $-1$ against
$2^{n-1} - 1$ of $+1$.

[1] D. A. Abraham, *Underwater Acoustic Signal Processing: Modeling,
Detection, and Estimation*, Springer, 2019.

## Gotchas

- **The Acoustics Toolbox labels are spectral.** "Peak at F, band
  [0, 2F]" (`Ricker.m`), "support [0, 4F]" (`Nwave.m`) describe the
  spectrum: `Acoustics-Toolbox/tslib/cans.f90:47` labels the one-period
  single sine "support [0, infinity], nulls at nF" while gating it to
  $t \le 1/F$. The SPARC coefficients, the `omega*T - 5` Ricker centring
  and the `0.48829 / 0.14128 / 0.01168` approximate-Ricker window are
  `Acoustics-Toolbox/Matlab/waveforms/cans.m`'s; the Fortran
  `Acoustics-Toolbox/tslib/cans.f90:24-93` has no `'E'` case. Both gate
  every pulse to $t > 0$; uacpy's sinc is two-sided. For a Hilbert
  transform, evaluate the pulses at negative times too.
- **Two Rickers, offset in time.** `ricker_wavelet` (AT `Ricker.m`,
  $u = 2\pi F t - 8$) is the standard peak-frequency Ricker times
  $0.25\sqrt\pi$ and negated, centred at $4/(\pi F)$ where $s(0)$ is 3e-6
  of the lobe; SPARC's `'R'` centres at $\omega T - 5$, $s(0)$ 2e-2.
  `delay=4/(pi*frequency)` reproduces the AT centring to round-off; a
  smaller delay truncates the leading flank.
- **BPSK restarts the carrier each chip** (as `bpsk.m`): phase-continuous
  only when `fc` is a whole multiple of `chip_rate`; otherwise each chip
  boundary widens the spectrum.
- **uacpy's m-sequence is the negative of `mseq.m`'s**: bit 0 maps to +1
  here, to −1 there; the autocorrelation is the same. The probe's chip rate
  is half the band, so the sinc nulls at $\pm 1/T_{chip}$ land on the band
  edges (`third_party/Acoustics-Toolbox/Matlab/waveforms/makemseq.m`).
- **The noise band edges are −6 dB points.** The forward-backward filter
  squares the response: the noise-equivalent bandwidth is about
  0.90 × `bandwidth` (0.898 at 10 kHz, 2 kHz, 48 kHz), and
  `psd_level_dB` scales by it, not by `bandwidth`, which would be 0.5 dB
  off. The Butterworth type and order are uacpy's choice.
- **A source level is a separate multiply.** A record for a 0 dB source
  becomes Pa at SL (dB re 1 µPa² m²) as
  `x * REFERENCE_PRESSURE_WATER * 10**(SL/20)`.

The HFM phase law follows `third_party/Acoustics-Toolbox/Matlab/waveforms/hfm.m`;
the N-wave is `third_party/Acoustics-Toolbox/Matlab/waveforms/Nwave.m`.

```{api-page}
```
