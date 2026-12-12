# Spectra and bands

Power spectra of a pressure record (Welch, constant-Q), their distribution
over time, band exposure, and the standard band ladders.

## Theory

Decidecade centres are $1000 \cdot 10^{n/10}$ Hz with edges at
$10^{\pm 1/20}$ times the centre, and base-10 octaves every third of them
(IEC 61260-1:2014); exact octaves are $1000 \cdot 2^k$ with edges at
$2^{\pm 1/2}$ (Pierce, *Acoustics*, §2.2). The two ladders part by 0.24 %
a step: 15.85 kHz against 16 kHz four octaves up.

A band level from an FFT spectrum sums the bins, each a constant density
over its width and taken by the part inside the band (Randall, ch. 3 in
Havelock, Kuwano and Vorländer, *Handbook of Signal Processing in
Acoustics*, 2008); `sound_exposure`, `band_levels`,
`uacpy.acoustics.integrate_psd` and `uacpy.acoustics.band_level` share
that code. Fahy asks for "at least ten spectral lines in each band" to
synthesise a band level from FFT lines (*Sound Intensity*, §6.6.2).

A segment's Welch estimate averages $L$ exponentially distributed looks,
so it is gamma distributed with shape $L$ (Abraham, *Underwater Acoustic
Signal Processing*, 2019, §7.3.6, §9.3.2), and the mean of its dB level
sits $(10/\ln 10)(\ln L - \psi(L))$ below the dB of its mean: the full
$10\gamma/\ln 10 = 2.51$ dB for one look.

## API

```{api-page}
```

## Example

```python
import numpy as np
from uacpy.acoustic_signal import welch, probabilistic_welch, sound_exposure

fs = 8000.0
rng = np.random.default_rng(0)
t = np.arange(int(20 * fs)) / fs
x = 1e-3 * rng.standard_normal(t.size) + 0.01 * np.sin(2 * np.pi * 1000.0 * t)

noise = welch(x, fs)                                # Pa²/Hz, Hann
tone = welch(x, fs, scaling='spectrum')             # Pa² per bin, flat-top
print(round(float(tone.power.max()), 6))            # A²/2 = 5e-05

bands = noise.band_levels(freq_min=100.0)           # decidecade levels
ppsd = probabilistic_welch(x, fs, nperseg=1024)
sel = sound_exposure(x, fs)
print(bands.levels_dB.shape, ppsd.pdf.shape, sel.power.shape)
```

## Pitfalls

- **`'density'` and `'spectrum'` differ by the window's noise bandwidth.**
  Density is for noise, spectrum for tones; the result's `scaling` says
  which.
- **Low decidecades hold few lines.** At 1 Hz bins the bands of 10-40 Hz
  hold a few lines each: their totals stay exact, their variance grows.
  `nperseg` near `10 * sample_rate / 2.3` resolves them.
