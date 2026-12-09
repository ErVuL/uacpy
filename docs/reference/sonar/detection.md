# Detection theory

The detection threshold, detection probability and false-alarm rate of a
detector: the `DT` term of the sonar equation and what a signal excess
means in probability.

## Example

A scan-level false-alarm probability set per beam, an energy detector's
threshold, and the per-sample SNR a steady and a fading echo need.

```python
from uacpy.sonar import (detection_threshold_energy, per_look_false_alarm,
                         square_law_snr)

# A false-alarm probability of 1e-3 for a 100-beam scan, per beam.
pf = per_look_false_alarm(1e-3, 100)
print(f'per-look P_F {pf:.2e}')

# An energy detector integrating w*t = 100 cells, at P_D = 0.5.
dt = detection_threshold_energy(0.5, pf, bandwidth=100.0, integration_time=1.0)
print(f'DT {dt:.2f} dB')

# One echo, steady or fading: the SNR each needs for P_D = 0.9.
for model in ('deterministic', 'gaussian'):
    snr = square_law_snr(0.9, pf, fluctuation=model)
    print(f'{model}: {snr:.2f} dB')
```

## Theory

The noise-normalised energy detector sums $M = wt$ cells. For a
Gaussian-fluctuating signal its exact threshold and its large-$M$ form are
[1, §2.3.5.1, eqs. (2.81), (2.77)]

$$
\mathrm{DT} = 10\log_{10}\!\left[\frac{\tilde\gamma^{-1}(1-P_f; M)}
{\tilde\gamma^{-1}(1-P_d; M)} - 1\right]
\approx -5\log_{10}M + 10\log_{10}(\phi_f - \phi_d) ,
$$

$\tilde\gamma^{-1}$ the inverse of the normalised incomplete gamma function
and $\phi = \Phi^{-1}(1 - P)$; the second form is $5\log_{10}(d/M)$, $d =
(\phi_f - \phi_d)^2$ the detection index. `exact=False` returns it. The
square-law detector's fluctuation models follow [1, §7.5]: deterministic
(eqs. 7.206-7.210), Gaussian (eqs. 7.215-7.216), Rician (eq. 7.221) and
gamma-fluctuating intensity (eq. 7.231). Albersheim's equation fits the
envelope detector [1, §2.3.5.2]:

$$
\mathrm{SNR} = -5\log_{10}M + \left(6.2 + \frac{4.54}{\sqrt{M + 0.44}}\right)
\log_{10}(A + 0.12AB + 1.7B), \quad A = \ln\frac{0.62}{P_f},\
B = \ln\frac{P_d}{1 - P_d} .
$$

Abraham gives it 0.2 dB "for at least" $P_d \in [0.3, 0.95]$,
$P_f \in [10^{-8}, 10^{-4}]$, $M \in [1, 16]$ (after Tufts & Cann 1983);
Richards (2014, eq. 1) gives about 0.2 dB over the wider box the warning
uses. K-distributed clutter of unit mean intensity and shape $\alpha$
exceeds a threshold $h$ with [1, §7.4.3.3, eq. (7.144)]

$$
P_f(h) = \frac{2}{\Gamma(\alpha)}(\alpha h)^{\alpha/2}
K_\alpha\!\left(2\sqrt{\alpha h}\right) ,
$$

its scintillation index $1 + 2/\alpha$ (eq. 7.151); log-normal clutter
follows [1, p. 447] and the Rayleigh mixture eq. (7.179). A scan of $N$
independent looks false-alarms when any one does [1, §8.2.11, eq. (8.111)]:
$1 - (1 - P_f)^N \approx N P_f$.

[1] D. A. Abraham, *Underwater Acoustic Signal Processing*, Springer, 2019.

## Gotchas

- **Pair `DT` with one band reference.** `detection_threshold_energy` is
  the ratio $S_0/N_0$ of two spectral densities, so a unitless power ratio
  [1, §2.3.5.5]: right when source and noise levels are both spectral or
  both band levels. Urick's $\mathrm{DT} = 5\log_{10}(dw/t)$ (Abraham's
  $\mathrm{DT_{Hz}}$, dB re Hz) pairs a band source level with a spectral
  noise level; the two differ by $10\log_{10}w$, 20 dB at 100 Hz.
- **The large-$M$ form is optimistic.** It is eq. (2.76) without its
  $1/\sqrt M$ term, accurate to about 1 dB only for $M$ of order 100 and
  above (from $M \approx$ 20-50 at $P_d = 0.5$). At $P_f = 10^{-6}$ and
  $M = 1$ it is short by 6.0, 13.3 and 22.9 dB at $P_d$ = 0.5, 0.9 and
  0.99; at $M = 10$ by 2.0, 3.5 and 4.9 dB.
- **`n_looks` counts independent looks.** "searching over N independent
  sonar resolution cells for a signal results in an N-fold increase in the
  single-resolution-cell probability of false alarm ... the
  single-resolution-cell probability of false alarm must be set N times
  smaller than that desired" [1, §8.2.11]. A line array of length $L$
  holds sin-span$/(\lambda/L)$ cells in a sector however finely it is
  steered; overlapping beams are correlated, so the orthogonal-beam count
  is the conservative choice. Looks are cells of any kind: Ainslie counts
  "100 beams and 1000 frequencies ... 10^5 detection opportunities (and
  therefore also 10^5 false alarm opportunities) every second"
  (*Principles of Sonar Performance Modelling*, §7).
- **`probability_of_detection` takes $d'$, not $d$**, and it is the
  Gaussian (Neyman-Pearson) detector, parameterised by a false-alarm rate:
  not Urick's transition curve `transition_probability`, which takes a
  signal excess and a fluctuation spread.
- **Pulse-to-pulse fluctuation only.** `'gaussian'` (Swerling 2) and the
  fluctuating part of `'rician'` are independent from pulse to pulse [1,
  pp. 465, 467]; slowly fluctuating pulses differ by several dB at $M > 1$
  and are not modelled. `'gamma'` is one pulse only: Abraham prints no
  $M > 1$ formula (p. 470). The detection probability of a target in K
  clutter is not computed [1, §7.5.5].
- **Albersheim is close to exact.** `square_law_snr(pd, pf,
  fluctuation='deterministic', n_pulses=n)` is its exact square-law
  counterpart, 0.002 dB away at (0.5, 1e-4); Hmam's equation [1, eqs.
  2.87-2.90] approximates the same value. The exact `'gaussian'` threshold
  equals `detection_threshold_energy(pd, pf, M, 1.0)`.
- **Root-finding windows.** `square_law_snr` searches -150 to 200 dB (gamma
  with scintillation index 10 at $P_d = 0.999$ needs about 300 dB) and
  `k_distribution_threshold_dB` -1000 to 1000 dB (about -895 dB at shape
  0.1, $P_f = 1 - 10^{-9}$); outside, NaN with a warning.
- **Numerical limits.** The square-law $P_D$ is set to 1.0 where
  $\sqrt{nc} - \sqrt{x} > 8.5$ for the non-central chi-squared (the miss
  probability is below $2^{-53}$; SciPy returns NaN far beyond) or where
  `snr_dB` passes about 3082. Near $P_f = 1$ the K-distribution resolves
  $1 - P_f$ to about 2e-14 at shape 10 and, where its uniform large-order
  expansion (NIST DLMF 10.41.4 through $u_2$) stands in from about shape
  50, to 2.7e-9 at shape 100, 1e-10 at 300, 3e-12 at 1000.
- **The ROC grid is logarithmic in $P_F$**, $10^{-6}$ to about 1: "much
  smaller values of Pf are of interest relative to Pd so the abscissa is
  usually plotted logarithmically" [1, §6.2.2.1].

```{api-page}
```
