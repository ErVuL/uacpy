# Levels and weighting

From a recording to pascals, and from pascals to the levels the package
reports: SPL, peak, exposure, band levels, transmission loss, the
cumulative exposure of a moving source, and the marine-mammal frequency
weightings.

## Theory

The recorder relation: a hydrophone of receiving sensitivity $S_H$ (dB re
1 V/µPa) behind a gain $G$ (dB) reads
$x = 10^{6}\,p\,10^{S_H/20}\,10^{G/20}$ volts for a pressure $p$ in Pa (the
$10^6$ takes Pa to µPa); with `volt_params` the volts become counts,
$x\,2^{n_\text{bits}-1}/v_\text{ref}$.

The sound pressure level is $10\log_{10}(\overline{p^2}/p_\text{ref}^2)$ [1,
§3.2.2.1, eq. (3.4)], the peak level $20\log_{10}(\max|p|/p_\text{ref})$,
and the sound exposure level the level of the time-integrated squared
pressure, $\rho c$ times a plane wave's energy flux density [2, §3.2.1.5]:

$$
L_E = 10\log_{10}\frac{\int p^2(t)\,dt}{p_\text{ref}^2\cdot 1\,\text{s}},
$$

summed as $\sum p_n^2/f_s$. Levels add as powers,
$10\log_{10}\sum_i 10^{L_i/10}$. A transmission loss is
$-20\log_{10}|p|$ of the pressure re 1 m, and the received level
$SL - TL$.

`track_exposure` puts events at along-track positions $x_i$; a receiver at
along-track $a$ and distance $d$ from the line is
$r_i = \sqrt{d^2 + (x_i - a)^2}$ from event $i$, and

$$
L_{E,\text{cum}}(a, d) = 10\log_{10}\sum_i 10^{L_E(r_i)/10},
$$

with $L_E(r)$ interpolated linearly in range. A continuous source held at
received level $L$ over each interval $\Delta t$ gives
$L_E = L + 10\log_{10}(\Delta t / 1\,\text{s})$, the energy of a
constant-power interval [1, §3.3, eq. (3.155)].

The hearing-group weighting is Southall et al. (2019), eq. (2), with
$a$, $b$, $f_1$, $f_2$ and $C$ from their Table 5:

$$
W(f) = C + 10\log_{10}\frac{(f/f_1)^{2a}}
{\left[1 + (f/f_1)^2\right]^{a}\left[1 + (f/f_2)^2\right]^{b}} .
$$

[1] M. A. Ainslie, *Principles of Sonar Performance Modelling*, §3.2.2.1.
[2] D. A. Abraham, *Underwater Acoustic Signal Processing*, §3.2.1.5.

## API

```{api-page}
```

## Example

A 1 Pa rms tone recorded at −180 dB re 1 V/µPa on a 16-bit converter, back
to pascals, its levels, then its exposure accumulated and weighted.

```python
import numpy as np
from uacpy.acoustics import (cumulative_sound_exposure_level, peak_level,
                             pressure_from_recording, recording_from_pressure,
                             sound_exposure_level, spl, sum_levels_dB)

fs = 8000.0
p = np.sqrt(2) * np.sin(2 * np.pi * 1000.0 * np.arange(16000) / fs)
counts = recording_from_pressure(p, sensitivity_dB=-180.0, gain_dB=40.0,
                                 volt_params=(16, 1.0))
back = pressure_from_recording(counts, sensitivity_dB=-180.0, gain_dB=40.0,
                               volt_params=(16, 1.0))
print(round(float(spl(back)), 2), 'dB re 1 µPa;',
      round(float(peak_level(back)), 2), 'dB peak')
print(round(float(sound_exposure_level(back, fs)), 2), 'dB re 1 µPa²·s;',
      round(float(sound_exposure_level(back, fs, weighting='HF')), 2),
      'HF-weighted')
times, sel = cumulative_sound_exposure_level(back, fs, step=0.5)
print(times.tolist(), np.round(sel, 2).tolist())
print(round(sum_levels_dB(*[float(sel[-1])] * 10), 2), 'dB for ten such events')
```

## Pitfalls

- **Pascals throughout.** Every level function and plotter defaults to
  `ref=1e-06`, one µPa written in Pa. A record in µPa handed to those
  defaults reads 120 dB high, and nothing in the numbers says so.
