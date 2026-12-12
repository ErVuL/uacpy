# Sonar

`uacpy.sonar` turns a propagation result into a detection answer: it closes
the passive and active sonar equations, maps signal excess and detection
probability over a modelled field, sets detection thresholds from detection
theory, and adds target strength, boundary scattering, reverberation and
matched-field localisation. The functions are documented on the
[sonar equation](../reference/sonar/equation.md),
[detection theory](../reference/sonar/detection.md),
[scattering](../reference/sonar/scattering.md) and
[matched-field](../reference/sonar/matched_field.md) reference pages.

## Close a sonar equation

A {py:class}`uacpy.sonar.SonarBudget` holds the levels of one sonar; against a
transmission-loss curve it gives the signal excess, and the range where that
excess crosses zero is the detection range.

```python
import numpy as np
from uacpy import sonar

budget = sonar.SonarBudget('passive', source_level_dB=140.0,
                           noise_level_dB=60.0, directivity_index_dB=15.0,
                           detection_threshold_dB=5.0)
print(budget.summary())
ranges = np.linspace(100.0, 50_000.0, 500)
tl = 20 * np.log10(ranges) + 0.5e-3 * ranges
se = budget.signal_excess(tl)
print(sonar.detection_ranges(ranges, signal_excess_dB=se))
```

<!-- figure-script: sonar.py -->
## Map signal excess over a modelled field

A run whose {py:class}`uacpy.Source` carries a source level gives the
signal excess at every cell, its detection range at a depth, and the
probability of detection.

```python
import uacpy
from uacpy.models import Kraken, RunMode
from uacpy.plot import plot_signal_excess

sand = uacpy.BoundaryProperties.from_preset('sand', elastic=False)
shelf = uacpy.Environment(bathymetry=100.0, ssp=1500.0, bottom=sand)
target = uacpy.Source(depths=25.0, frequencies=200.0, source_level_dB=125.0)
grid = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 50),
                      ranges=np.linspace(250.0, 10_000.0, 200))
tl_field = Kraken().run(shelf, target, grid, run_mode=RunMode.INCOHERENT_TL)
se_field = sonar.passive_signal_excess_field(
    tl_field, noise_level_dB=75.0, directivity_index_dB=15.0,
    detection_threshold_dB=5.0)
print(sonar.detection_ranges_field(se_field.at(depth=60.0)))
pd = sonar.transition_probability_field(se_field, sigma_dB=5.6)
plot_signal_excess(se_field, env=shelf)
```

![The passive signal excess over the shelf, with its 0 dB contour](figures/sonar_signal_excess.png)

<!-- figure-script: sonar.py -->
## Set a detection threshold

The detection threshold follows from the false-alarm and detection
probabilities a sonar is designed for, and from what its detector integrates.

```python
pfa = sonar.per_look_false_alarm(1e-3, 100)         # 100 beams per scan
dt = sonar.detection_threshold_energy(0.5, pfa, bandwidth=100.0,
                                      integration_time=1.0)
snr = sonar.square_law_snr(0.9, pfa, fluctuation='gaussian')
roc = sonar.roc_curve(3.0)
print(round(dt, 2), round(snr, 2))
roc.plot()
```

![The receiver operating characteristic of a Gaussian detector of deflection 3](figures/sonar_roc.png)

## Estimate a target strength

```python
print(sonar.ts_sphere(1.0), sonar.ts_cylinder(2.0, 8.0, frequency=200.0))
```

## Model boundary scattering and reverberation

A scattering strength per grazing angle, from a law (Lambert) or a model
(APL-UW), gives the reverberation level a pulse meets at each range.

```python
x = np.array([200.0, 500.0, 1000.0])
grazing = np.degrees(np.arctan2(50.0, x))
seabed = sonar.BottomParameters.from_sediment('sandy silt')
s_b = sonar.apl_uw_bottom_backscatter(grazing, 30e3, seabed)
rl = sonar.boundary_reverberation(np.hypot(x, 50.0), 210.0, s_b,
                                  pulse_length=0.01, horizontal_beamwidth=0.1)
print(s_b.round(1), sonar.lambert_bottom(grazing).round(1), rl.round(1))
```

<!-- figure-script: sonar.py -->
## Run an active budget end to end

A 170 dB, 200 Hz active sonar over a shelf channel: the echo of a cylinder
against the ambient noise and the bottom reverberation, then the signal excess
over the whole Kraken field with and without the reverberation.

```python
ACTIVE_SL = 170.0
ACTIVE_NL = 60.0
DIRECTIVITY = 15.0
PULSE_LENGTH = 0.5      # s
BEAMWIDTH = 0.3         # rad
SONAR_HEIGHT = 75.0     # m above the seabed
CUT_DEPTH = 60.0
DT_ACTIVE = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=100.0, integration_time=0.5)

env = uacpy.Environment(
    name='Shallow-water channel',
    bathymetry=100.0,
    ssp=[(0.0, 1500.0), (30.0, 1495.0), (100.0, 1490.0)],
    bottom=uacpy.BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1650.0, density=1.8, attenuation=0.6,
    ),
)
source = uacpy.Source(depths=25.0, frequencies=200.0)
source.source_level_dB = ACTIVE_SL
receiver = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 60),
                          ranges=np.linspace(400.0, 30_000.0, 300))
tl_field = Kraken().run(env, source, receiver,
                        run_mode=RunMode.INCOHERENT_TL)
ranges = receiver.ranges
tl = tl_field.at(depth=CUT_DEPTH).data
tl_bottom = tl_field.at(depth=99.0).data

ts = sonar.ts_cylinder(2.0, 8.0, frequency=200.0)
el = sonar.echo_level(ACTIVE_SL, tl, ts)
nl_di = sonar.noise_background(ACTIVE_NL, DIRECTIVITY)
grazing = np.rad2deg(np.arctan2(SONAR_HEIGHT, ranges))
rl = sonar.boundary_reverberation(
    np.hypot(ranges, SONAR_HEIGHT), ACTIVE_SL, sonar.lambert_bottom(grazing),
    pulse_length=PULSE_LENGTH, horizontal_beamwidth=BEAMWIDTH,
    tl_dB=tl_bottom)

budget = dict(target_strength_dB=ts, noise_level_dB=ACTIVE_NL,
              directivity_index_dB=DIRECTIVITY,
              detection_threshold_dB=DT_ACTIVE)
se_noise = sonar.active_signal_excess_field(tl_field, **budget)
se_both = sonar.active_signal_excess_field(
    tl_field, reverberation_level_dB=rl, **budget)
crossover = float(ranges[np.argmax(rl < nl_di)])
cuts = [se.at(depth=CUT_DEPTH) for se in (se_noise, se_both)]
```

![The echo against noise and reverberation, and the signal excess at 60 m with and without reverberation](figures/sonar_active_budget.png)

{py:func}`uacpy.plot.plot_sonar_budget` draws the levels and
{py:func}`uacpy.plot.compare` the two signal-excess cuts.

<!-- figure-script: sonar.py -->
## Locate a source by matched-field processing

Replicas of the field an array would see from every candidate position are
correlated with the measured cross-spectral density matrix; the peak of the
ambiguity surface is the source estimate.

```python
from uacpy.plot import plot_matched_field

modes = Kraken().compute_modes(env, source)
array = np.linspace(5.0, 95.0, 16)
bank = sonar.replica_bank(modes, array_depths=array,
                          candidate_depths=np.linspace(5.0, 95.0, 91),
                          candidate_ranges=np.linspace(500.0, 5000.0, 91))
signal = sonar.synthesize_replica(modes, source_depth=62.0, ranges=3200.0,
                                  array_depths=array)
rng = np.random.default_rng(0)
noise = 0.1 * np.abs(signal).mean() * (rng.standard_normal((16, 50))
                                       + 1j * rng.standard_normal((16, 50)))
K = sonar.csdm(signal[:, None] + noise)
surface = sonar.mfp_bartlett(K, bank)
print(surface.max().pinned, sonar.mfp_mvdr(K, bank).max().pinned)
plot_matched_field(surface, true_position=(3200.0, 62.0))
```

![The Bartlett ambiguity surface, its peak on the true source at 3.2 km and 62 m](figures/sonar_matched_field.png)

The noise level of a budget comes from the [noise guide](noise.md); array
gain and beamforming from the [arrays guide](arrays.md).
