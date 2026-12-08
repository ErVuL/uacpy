# Spectra and bands

Power spectra of a pressure record (Welch, constant-Q), their distribution
over time, band exposure, and the standard band ladders.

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

## Theory

Decidecade centres are $1000 \cdot 10^{n/10}$ Hz with edges at
$10^{\pm 1/20}$ times the centre, and base-10 octaves every third of them
(IEC 61260-1:2014); exact octaves are $1000 \cdot 2^k$ with edges at
$2^{\pm 1/2}$ (Pierce, *Acoustics*, §2.2). The two ladders part by 0.24 %
a step: 15.85 kHz against 16 kHz four octaves up.

A band level from an FFT spectrum sums the bins, each a constant density
over its width and taken by the part inside the band (Randall, ch. 4 in
Havelock, Kuwano and Vorländer, *Handbook of Signal Processing in
Acoustics*, 2008); `sound_exposure`, `band_levels`,
`uacpy.acoustics.integrate_psd` and `uacpy.acoustics.band_level` share
that code. Fahy asks for "at least ten spectral lines in each band" for
an FFT band level to match a filter bank's random error (*Sound
Intensity*, §6.6.2, p.145).

A segment's Welch estimate averages $L$ exponentially distributed looks,
so it is gamma distributed with shape $L$ (Abraham, *Underwater Acoustic
Signal Processing*, 2019, §7.3.6, §9.3.2), and the mean of its dB level
sits $(10/\ln 10)(\ln L - \psi(L))$ below the dB of its mean: the full
$10\gamma/\ln 10 = 2.51$ dB for one look.

## Gotchas

- **`'density'` and `'spectrum'` differ by the window's noise bandwidth**
  (18.5 dB for a 1024-point Hann at 48 kHz). Density is for noise,
  spectrum for tones; the result's `scaling` says which.
- **The default window follows the scaling.** Flat-top reads a tone half a
  bin off centre about 0.01 dB low, Hann 1.42 dB; flat-top pays with a
  noise bandwidth of 3.77 bins against 1.50 and a main lobe of 10 bins
  against 4, merging close tones. The default overlap is 78.3 % for
  flat-top (Abraham §9.2.10.1) and half a segment otherwise; Blackman
  needs 58.5 %, so pass `noverlap` for it.
- **`average='median'` resists transients**: a passing ship moves the mean
  of the periodograms, not the median. Pass `detrend=False` for pulses.
- **The constant-Q ladder stops short of Nyquist.** Unset, `freq_max` ends
  before a bin's negative-frequency image leaks 0.01 dB into a tone:
  0.4525, 0.4795 and 0.4935 of `sample_rate` at 12, 24 and 48 bins per
  octave (measured at 8 kHz). A given higher `freq_max` warns.
- **A level histogram's mean sits below the power mean.** On white noise
  the Welch histogram's `mean_dB` read 2.49 dB under at 8 kHz (one look at
  the defaults) and 0.23 dB at 48 kHz (ten looks); a constant-Q frame is
  one look, 2.48 dB on noise, 0.00 dB on a steady tone. Exposure
  histograms move by 3.01 dB per doubling of `segment_duration`, their
  `mean_dB` by 3.07-3.11 dB.
- **Low decidecades hold few lines.** At 1 Hz bins the seven bands of
  10-40 Hz hold 2 to 7 lines: their totals stay exact, their variance
  grows; `nperseg` near `10 * sample_rate / 2.3` resolves them.
- **Octave spans are snapped, not centre-selected**: centre selection
  would drop up to half an octave at each end (15 % of a 100-400 Hz
  request). The decidecade default `freq_max=22387` keeps the 20 kHz band,
  whose exact upper edge is 22387.21 Hz.
- **`band_levels` NaN bands are the diagnostic.** A band past the bins is
  NaN, unwarned; mask with `~np.isnan(levels_dB)` or pass a span inside
  the grid. On a spectrum ending at Nyquist the last bin reaches half a
  bin above it, where `sound_exposure`, which knows the rate, stops.

```{api-page}
```
