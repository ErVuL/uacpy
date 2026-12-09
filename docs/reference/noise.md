# Ambient and radiated noise

The noise terms of a sonar or exposure budget: the Wenz ambient spectrum
from five swappable submodels, a ship's radiated and monopole source levels
after ISO 17208, a mean merchant-ship spectrum, and marine-mammal
frequency weighting.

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

## Gotchas

- **Spectral, not band, levels.** Every `WenzNoise` spectrum is per hertz;
  differencing it against a band source level is a $10\log_{10} w$ error,
  20 dB over a 100 Hz band (`uacpy.sonar.noise_background` states the
  rule). `band_level` re-evaluates the submodels at 100 points per decade
  inside the band, so it does not depend on the spectrum's grid and keeps
  the slope the flat $\text{NL} + 10\log_{10} w$ shortcut drops.
- **A calm sea is silent.** `wind_speed_kn=0` gives $-\infty$ dB of wind
  noise. The DRDC report returns 0 dB at $u = 0$, a 1 µPa²/Hz floor in an
  incoherent sum, so expect that one mismatch when diffing against it. The
  Coates wind has no term that vanishes with the wind and would give about
  44 dB at 1 kHz; it is silenced the same way.
- **Knots, matched names.** The wind is in knots at 10 m, the unit of the
  fit (DRDC eq. 8) and of `chapman_harris_surface`; a m/s reading converts
  with `uacpy.units.mps_to_knots`. `water_depth` is matched exactly:
  `'Shallow'` is refused rather than read as `'deep'`, which at 50 Hz
  stands 3.0 dB from the shallow spectrum asked for.
- **A knob no submodel reads warns.** Neither Coates form has a depth term,
  so `water_depth='shallow'` with both Coates submodels changes nothing and
  raises a `FallbackWarning`; with the Coates wind alone the default Wenz
  shipping still reads the depth, and nothing warns. A callable is
  credited with reading every knob, as its signature cannot show it.
- **Where the report and its code differ, the equations win.** DRDC's
  Annex A listing computes turbulence as $108.5 - 32.5\log_{10} f$,
  1.5-2.9 dB above §2.1 over 1-100 Hz; uacpy follows §2.1, the $-10$
  dB/octave within the $-8$ to $-10$ dB/octave Wenz, Urick and Nichols &
  Bradley cite. The rain cubic of eq. 21 takes kHz, as its coefficients and
  the listing do, and holds to about 7 kHz, melded above.
- **Registrations are process-wide.** `register_noise_model` changes every
  `WenzNoise` of the process and refuses a shipped name, which would change
  the defaults; a `WenzNoise` with a callable submodel cannot be saved by
  `to_dict`, which records names.
- **The fleet mean is not a ship.** It has no speed or length term; one
  ship's spectrum moves with its speed (the *Overseas Harriette* of Fig.
  8.16), and the mean of Scrimger and Heitmeyer (1991), 50 ships off Genoa
  at 7.2 m/s, lies 6-12 dB above it, a difference Ainslie attributes in
  part to the propagation loss each subtracted [2, §8.3.1.3]. A decidecade
  band level is about the level at the centre plus
  $10\log_{10}(\text{bandwidth})$; `uacpy.acoustics.band_level`
  integrates it. Below 30 Hz eq. 8.195 is unmeasured, above 15 kHz the
  extrapolation has nothing to agree with: both are evaluated, with a
  `ValidityWarning`.
- **Lloyd's mirror.** $\Delta L \to -3.01$ dB at high frequency, source and
  image adding incoherently, and grows large and positive at low frequency,
  where the surface dipole suppresses radiation.
- **Weighting a spectrum.** `weighted_level` takes a level density and
  sums bins reaching to the midpoints of their neighbours, an end bin as far
  outward as inward: the sum `band_levels` and SEL make, which does not
  scale with the number of bins. The frequencies may come in any order but
  not repeat; a DC bin, `welch`'s first, carries no weight. A level per
  frequency, not per hertz, takes `apply_weighting`.

```{api-page}
```
