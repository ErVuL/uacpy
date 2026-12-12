# Detection theory

The detection threshold, detection probability and false-alarm rate of a
detector: the `DT` term of the sonar equation and what a signal excess
means in probability.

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
follows [1, §7.4.3.5] and the Rayleigh mixture eq. (7.179). A scan of $N$
independent looks false-alarms when any one does [1, §8.2.11, eq. (8.111)]:
$1 - (1 - P_f)^N \approx N P_f$.

[1] D. A. Abraham, *Underwater Acoustic Signal Processing*, Springer, 2019.

## API

```{api-page}
```

## Example

A scan-level false-alarm probability set per beam, an energy detector's
threshold, and the per-sample SNR a steady and a fading echo need.

```python
from uacpy.sonar import (detection_threshold_energy, per_look_false_alarm,
                         square_law_snr)

# A false-alarm probability of 1e-3 for a 100-beam scan, per beam.
pfa = per_look_false_alarm(1e-3, 100)
print(f'per-look P_F {pfa:.2e}')

# An energy detector integrating w*t = 100 cells, at P_D = 0.5.
dt = detection_threshold_energy(0.5, pfa, bandwidth=100.0, integration_time=1.0)
print(f'DT {dt:.2f} dB')

# One echo, steady or fading: the SNR each needs for P_D = 0.9.
for model in ('deterministic', 'gaussian'):
    snr = square_law_snr(0.9, pfa, fluctuation=model)
    print(f'{model}: {snr:.2f} dB')
```
