# Ambient and radiated noise

The noise terms of a sonar or exposure budget: the Wenz ambient spectrum
from five swappable submodels, a ship's radiated and monopole source levels
after ISO 17208, a mean merchant-ship spectrum, and marine-mammal
frequency weighting.

## Theory

The components are independent, so their powers add:
$\text{NL} = 10\log_{10}\sum_i 10^{\text{NL}_i/10}$, each a spectral level
in dB re 1 µPa²/Hz. A band level integrates the density,
$L = 10\log_{10}\int_{f_1}^{f_2} 10^{\text{NL}(f)/10}\,df$, and a weighted
level adds the weighting first, $10\log_{10}\int 10^{(L(f)+W(f))/10}\,df$.
Thermal noise follows Mellen, $\text{NL}^{\text{th}}_f = -74.7 +
20\log_{10} f$ [1, §3.3.5, eq. 3.194]; the default composite takes the
DRDC report's $-75$. The defaults are those of Tollefsen & Pecknold,
DRDC-RDDC-2022-D051 (2022), translated from Dan Hutt's IDL code as Vic Young
rewrote it: Wenz shipping (§2.2), Merklinger wind with Piggott's
shallow-water adjustment (§2.3), Torres & Costa rain (§2.4), Mellen thermal
(§2.5) and turbulence $107 - 33.2\log_{10} f$ (§2.1); the `'coates'` wind
and shipping are the Coates (1989) forms Stojanović (2007) uses.

The mean merchant ship of Wales and Heitmeyer (2002), 272 ships between
30 Hz and 1200 Hz, is [2, §8.3.1.3, eq. 8.195]

$$
\text{SL}^{\text{mp}}_f = 230.0 - 35.94\log_{10} f
+ 9.17\log_{10}\!\left[1 + (f/340)^2\right]
\ \text{dB re µPa² m²/Hz},
$$

continued above 1200 Hz by $-23\log_{10} f$, the gradient Ainslie chose to
match one cargo ship at low speed [2, §8.3.1.4, Fig. 8.16]. ISO 17208-1
gives the radiated noise level $L_{RN} = L_p + 20\log_{10} r$; ISO 17208-2
the monopole level $L_s = L_{RN} + \Delta L$ at the nominal depth
$d_s = 0.7\,\text{draught}$ (Formulas 1-2), with the surface-image
correction (Formula 3)

$$
\Delta L = -10\log_{10}\frac{2(kd_s)^4 + 14(kd_s)^2}
{14 + 2(kd_s)^2 + (kd_s)^4}, \qquad k = 2\pi f/c .
$$

[1] D. A. Abraham, *Underwater Acoustic Signal Processing*, 2019.
[2] M. A. Ainslie, *Principles of Sonar Performance Modelling*, 2010.

## API

```{api-page}
```

<!-- figure-script: reference.py -->
## Example

The ambient spectrum at 15 kn of wind in shallow water with heavy shipping,
its band level over 500-2000 Hz, and the source level of one ship measured
at 300 m.

```python
import numpy as np
from uacpy.noise import (WenzNoise, monopole_source_level,
                         nominal_source_depth, radiated_noise_level,
                         ship_source_level_wales_heitmeyer)

noise = WenzNoise(np.geomspace(10.0, 100e3, 200), wind_speed_kn=15.0,
                  shipping_level='high', water_depth='shallow')
print('band 500-2000 Hz', round(noise.band_level(500.0, 2000.0), 1),
      'dB re 1 uPa^2')
noise.plot()

# A 120 dB decidecade reading at 1 kHz, 300 m away, 8 m draught.
rnl = radiated_noise_level(120.0, 300.0)
sl = monopole_source_level(rnl, 1000.0, nominal_source_depth(8.0))
print('RNL', round(float(rnl), 1), 'SL', round(float(sl), 1),
      'dB re 1 uPa^2 m^2')
print('fleet mean', round(float(ship_source_level_wales_heitmeyer(1000.0)), 1),
      'dB re 1 uPa^2 m^2/Hz')
```

![The Wenz ambient-noise spectrum at 15 kn of wind, with heavy shipping, in shallow water](figures/noise_wenz.png)

## Pitfalls

- **Spectral, not band, levels.** Every `WenzNoise` spectrum and the
  fleet-mean ship level are per hertz. Against a band level they are off by
  $10\log_{10} w$ for a band of $w$ Hz, 20 dB for 100 Hz: integrate them
  first, with `band_level` or `uacpy.acoustics.band_level`.
