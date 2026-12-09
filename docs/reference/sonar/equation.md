# Sonar equation

The passive and active sonar equations in decibels, on arrays or over a
model's transmission-loss Field, and the detection range and probability
they imply.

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

## Theory

The terms are Urick's sonar parameters and their combinations Etter's
Table 11.2 (*Underwater Acoustic Modeling and Simulation*, §11.2.1):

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
non-isotropic noise: they are equal only in isotropic noise, and
anisotropic noise or a loss of signal coherence across the array makes AG
smaller.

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

## Gotchas

- **One band reference.** SL, NL and RL are all spectral levels (dB re
  1 µPa²/Hz, SL re 1 µPa² m²/Hz) or all band levels over the processing
  band; the two differ by $10\log_{10}w$, 20 dB at 100 Hz, and
  `detection_threshold_energy` is a unitless ratio valid only for a matched
  pair. `WenzNoise.total` is spectral and `radiated_noise_level` a
  decidecade band level: convert one before combining them.
- **DI and AG never act against reverberation** (Urick, Ch. 8): a
  beamformed receiver gains nothing against in-beam reverberation, whose
  level is already beam-limited through the cell size
  (`boundary_reverberation(horizontal_beamwidth=...)`).
- **`detection_threshold_dB` is required.** Without the detector's own DT
  the budget reports $\text{SNR} = 0$ dB, not a $(P_D, P_F)$; pass `0.0`
  when that bare boundary is meant.
- **The transition curve is relative unless DT was designed at
  $P_D = 0.5$.** Its $\text{SE} = 0$ contour reads 0.5 whatever $P_D$ DT
  was designed at, and shifting it by $\Phi^{-1}(P_D)$ does not repair it:
  $\sigma_\text{dB}$ is the channel's fluctuation, not the width of the
  detector's own transition. Measured for an energy detector ($M = 100$,
  $P_F = 10^{-4}$, DT designed at $P_D = 0.9$, $\sigma_\text{dB} = 5.6$):
  the detector's $P_D$ averaged over the channel is 0.624 at
  $\text{SE} = 0$, where the curve gives 0.500 and the shifted curve
  0.900. It is not the Field form of `probability_of_detection` either,
  which is the Gaussian detector of a deflection and a $P_F$; for one
  fluctuating pulse use `square_law_detection_probability(...,
  fluctuation='gamma', scintillation_index=...)`.
- **A coherent TL field carries fringes.** A detection range read off one
  can land on a constructive fringe past the last reliable crossing: run
  `RunMode.INCOHERENT_TL` or pass `Field.broadband_loss()`. A realised
  array gain is a grid, not one number, because a waveguide delivers each
  mode at its own grazing angle; `array_gain_dB` takes the grid.
- **Detection is a set of annuli.** In deep water the excess runs +, -, +,
  - through convergence zones and shadows (Etter, §3.9; §6.8.1, Fig. 6.3),
  so the outermost range says nothing about the shadow before it:
  `detection_annuli` gives every interval, `crossing='first'` the first
  loss. `inf` means SE ≥ 0 at the last sample, so the crossing lies beyond
  the grid (`np.isfinite` separates the two); any finite number there would
  be the grid's own edge. Beside a no-data (NaN) hole the positive
  sample's own range is returned; `-inf` (no energy) is data,
  undetectable.
- **Exposure ranges use the same call**: pass the level minus the
  criterion, `signal_excess_dB=sel - EXPOSURE_THRESHOLDS['VHF']['impulsive']['TTS']['SEL']`.

```{api-page}
```
