# Sonar equation

The passive and active sonar equations in decibels, on arrays or over a
model's transmission-loss Field, and the detection range and probability
they imply.

## Theory

The terms are Urick's sonar parameters and their combinations Etter's
Table 11.2 (*Underwater Acoustic Modeling and Simulation*, §11.2.1), with
the implementation loss $L_{sp}$ added:

$$
\begin{aligned}
\text{EL} &= \text{SL} - 2\,\text{TL} + \text{TS}, \\
\text{SE}_\text{passive} &= \text{SL} - \text{TL} - (\text{NL} - \text{DI}) - \text{DT} - L_{sp}, \\
\text{SE}_\text{active} &= \text{SL} - 2\,\text{TL} + \text{TS} - B - \text{DT} - L_{sp}, \\
\text{FOM} &= \text{SL} - (\text{NL} - \text{DI}) - \text{DT} - L_{sp},
\end{aligned}
$$

$B$ the noise background $\text{NL} - \text{DI}$, the reverberation level
RL, or their power sum; $L_{sp}$ an implementation loss (windowing,
scalloping, beam pattern, integration mismatch). "Detection just occurs,
under the probability conditions implied in $\text{RD}_N$, when the signal
excess is zero"; the FOM "equals the maximum allowable one-way TL in
passive sonars, or the maximum allowable two-way TL in active sonars when
TS = 0", and for a reverberation-limited sonar "is not constant but varies
with range" (Etter, §11.2.1, Table 11.2). The array gain AG replaces DI for
non-isotropic noise: they are equal only for a plane-wave signal in
isotropic noise. Anisotropic noise moves AG above or below DI, and a loss
of signal coherence across the array lowers it (Ainslie, *Principles of
Sonar Performance Modelling*, §11.2.6).

Urick's transition curve takes the detector statistic log-normal under
signal plus noise, so in dB Gaussian of mean $\text{DT} + \text{SE}$ and
standard deviation $\sigma_\text{dB}$ (Abraham, *Underwater Acoustic Signal
Processing*, §2.3.7.1, after Urick Fig. 12.10):

$$
P_D = \Phi\!\left(\frac{\text{SE}}{\sigma_\text{dB}}\right) .
$$

Dyer's saturated multipath gives $\sigma_\text{dB} = 5.6$, which
approximates the Gaussian-fluctuating signal; the fit is good near
$\text{SE} = 0$ and optimistic in the tails, and as $\sigma_\text{dB} \to
0$ it becomes a step at $\text{SE} = 0$, not the deterministic-signal ROC
(ibid.).

## API

```{api-page}
```

## Example

A passive budget against spherical spreading with absorption: its figure
of merit, its detection range, and the detection probability at 5 km.

```python
import numpy as np
from uacpy.sonar import SonarBudget, detection_ranges, transition_probability

# A 140 dB target against 60 dB of noise, DI 15 dB, DT 5 dB.
budget = SonarBudget('passive', source_level_dB=140.0, noise_level_dB=60.0,
                     directivity_index_dB=15.0, detection_threshold_dB=5.0)
print(budget.summary())
print('FOM', float(budget.figure_of_merit()), 'dB')

ranges = np.linspace(100.0, 50_000.0, 500)
tl = 20 * np.log10(ranges) + 0.5e-3 * ranges
se = budget.signal_excess(tl)
print(f'detection range {detection_ranges(ranges, signal_excess_dB=se) / 1000:.1f} km')

se_5km = float(np.interp(5000.0, ranges, se))
print(f'SE {se_5km:.1f} dB, P_D {float(transition_probability(se_5km, sigma_dB=5.6)):.2f}')
```

A model run gives the same budget over depth and range:
`passive_signal_excess_field(field, noise_level_dB=..., detection_threshold_dB=...)`
reads SL off the Field (`Source(source_level_dB=...)`).

## Pitfalls

- **One band reference.** SL, NL and RL are all spectral levels or all
  band levels over the processing band; the two differ by $10\log_{10}w$.
  `WenzNoise` levels are spectral ([noise](../noise.md#pitfalls)) and
  `radiated_noise_level` a decidecade band level: convert one first.
- **The transition curve is relative unless DT was designed at
  $P_D = 0.5$.** Its $\text{SE} = 0$ contour reads 0.5 whatever $P_D$ DT
  was designed at. Shifting it by $\Phi^{-1}(P_D)$ does not repair it:
  $\sigma_\text{dB}$ is the channel's fluctuation, not the width of the
  detector's own transition.
- **A coherent TL field carries fringes.** A detection range read off one
  can land on a constructive fringe past the last reliable crossing: run
  `RunMode.INCOHERENT_TL` or pass `Field.broadband_loss()`.
- **Detection is a set of annuli.** In deep water the excess changes sign
  through convergence zones and shadows, so the outermost range says
  nothing about the shadow before it. `detection_annuli` gives every
  interval, `crossing='first'` the first loss.
