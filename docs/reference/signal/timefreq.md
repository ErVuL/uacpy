# Time-frequency analysis

Where a record's energy sits in time and frequency: spectrogram and STFT,
wavelets, the Wigner-Ville distribution, the analytic signal and cepstra.

## Example

```python
import numpy as np
from uacpy.acoustic_signal import lfm_chirp, spectrogram, stft, inverse_stft, cwt

fs = 8000.0
_, x = lfm_chirp(500.0, 3000.0, 0.5, sample_rate=fs)

S = spectrogram(x, fs, nperseg=256, detrend=False)
ridge = S.frequencies[np.argmax(S.power, axis=0)]
print(ridge[1] < ridge[-2])                         # the sweep rises

Z = stft(x, fs, nperseg=256, detrend=False)
back = inverse_stft(Z)
print(np.allclose(back[1:], x[1:back.size]))        # exact round trip

W = cwt(x, fs)
print(W.coefficients.shape)
```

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

## Gotchas

- **`detrend='constant'` hurts pulses.** A segment holding part of a pulse
  has a mean the pulse lacks; removing it puts a step into the lowest bins.
  Pass `detrend=False` for pulses, model series, and any STFT to invert.
- **Read tone levels from `welch(scaling='spectrum')`.** The spectrogram
  keeps Hann under both scalings (noise bandwidth 1.50 bins against
  flat-top's 3.77): a tone half a bin off centre reads 1.42 dB low.
- **Times count from the first sample.** Add a record's own start (a time
  Field's `times[0]`) to read a spectrogram or CWT on its time axis.
- **The CWT is periodic.** Mallat's convention: "we treat f[n] and the
  wavelets as periodic signals of period N" (§4.3). An impulse five
  samples before the end of a 2048-sample record at 8 kHz reads 0.999,
  0.992 and 0.812 of its peak at $t = 0$ at 50, 200 and 1000 Hz. Treat
  about one wavelet width at each end as border, or zero-pad.
- **`inverse_cwt` returns only the band the scales span**, and its sum
  assumes scales uniform in log2 (the default axis is).
- **Wigner-Ville aliases.** Content at $-f$ lands at $f_s/2 - f$: a raw
  real 100 Hz cosine at 1 kHz with `analytic=False` shows ridges at 0, 100
  and 400 Hz. Shift complex baseband in $(-f_s/4, f_s/4)$ up by $f_s/4$
  (`z * exp(2j*pi*(fs/4)*t)`) and subtract it from the frequencies.
- **A complex cepstrum's `delay` is not an onset.** Every transform zero
  outside the unit circle adds to it (a burst at sample 500 can report
  601), and where the spectrum reaches the numerical floor before the
  half-length bin it is arbitrary (MATLAB's `cceps` caveat). Without the
  removal a $1/q$ tail swamps the echo structure.

```{api-page}
```
