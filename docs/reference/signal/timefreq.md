# Time-frequency analysis

Where a record's energy sits in time and frequency: spectrogram and STFT,
wavelets, the Wigner-Ville distribution, the analytic signal and cepstra.

## Theory

`inverse_stft` overlap-adds each segment's windowed record and divides by
the summed squared window,

$$
x[j] = \frac{\sum_m w[j - mH]\,y_m[j - mH]}{\sum_m w[j - mH]^2},
$$

$H$ the hop: the discrete reconstruction of the windowed Fourier transform
(Mallat, *A Wavelet Tour of Signal Processing*, §4.2.3, Theorem 4.2,
eq. 4.28), whose divisor is 1 at a hop of one sample with a unit-norm
window.

The CWT filters the record by the wavelet at each scale (Mallat, Ch. 4),
with Torrence & Compo's scale-frequency factors (*Bull. Amer. Meteor.
Soc.* 79, 1998); Morlet's default $\omega_0 = 6$ is theirs, taken "to
satisfy the admissibility condition (Farge 1992)" (§3b, eq. 1). The
inverse is their eq. 11,
$x_n = \frac{\delta j}{C_\delta\,\psi_0(0)} \sum_j \mathrm{Re}\,W_n(s_j)/\sqrt{s_j}$,
$\delta j$ the log2 scale step.

The Wigner-Ville distribution is Mallat §4.5.1, eq. 4.108. Mallat's
discrete form (§4.5.4) interpolates at half-integer samples; uacpy's
integer-lag kernel $z(t+\tau)z^*(t-\tau)$ keeps the samples and halves the
alias-free band instead, hence $f = k f_s/(2N_F)$.

## API

```{api-page}
```

<!-- figure-script: reference.py -->
## Example

```python
import numpy as np
from uacpy.acoustic_signal import lfm_chirp, spectrogram, stft, inverse_stft, cwt

fs = 8000.0
x = lfm_chirp(500.0, 3000.0, 0.5, sample_rate=fs)

S = spectrogram(x, fs, nperseg=256, detrend=False)
ridge = S.frequencies[np.argmax(S.power, axis=0)]
print(ridge[1] < ridge[-2])                         # the sweep rises

Z = stft(x, fs, nperseg=256, detrend=False)
back = inverse_stft(Z)
print(np.allclose(back[1:], x[1:back.size]))        # exact round trip

W = cwt(x, fs)
W.plot()
```

![The wavelet scalogram of the 500 to 3000 Hz chirp](../figures/timefreq_scalogram.png)

## Pitfalls

- **`detrend='constant'` hurts pulses.** A segment holding part of a pulse
  has a mean the pulse lacks; removing it puts a step into the lowest bins.
  Pass `detrend=False` for pulses, model series, and any STFT to invert.
- **Read tone levels from `welch(scaling='spectrum')`.** The spectrogram
  keeps Hann under both scalings, so a tone half a bin off centre reads
  about 1.4 dB low.
