# Sonar — the sonar equation and what hangs off it

> `uacpy.sonar` · signal excess over a modelled TL field · detection theory ·
> reverberation · target strength · matched-field processing

Every other page in this guide is about the ocean or about a solver. This one
is about the **question you were asking in the first place**: can this sonar
detect that target, at what range, and how sure is the answer.

The whole page hangs off one equation. Section 1 states it; everything after is
a term in it, a way of getting a term, or a way of reading the result over a
grid.

The thing that makes it more than arithmetic is that `TL` comes from a
propagation model. A budget written with `20·log10(r)` gives you a circle on a
chart. A budget written over a Bellhop or Kraken field gives you the shape the
ocean actually has — convergence zones, shadow zones, a best depth — and that
is [§2](#2-signal-excess-over-a-modelled-tl-field).

---

## 1. The sonar equation

All terms are in decibels, and the sign of each is fixed by whether it helps or
hurts the detector.

### Passive

```
SE = SL − TL − (NL − DI) − DT − L_sp
   = SL − TL − NL + DI − DT − L_sp
```

You listen to a target that radiates `SL`. It arrives `TL` weaker. It competes
with ambient noise `NL`, which your array suppresses by `DI`. The detector needs
`DT` dB of margin to hit its design operating point, and `L_sp` accounts for
implementation loss.

**`SE ≥ 0` means the detector achieves its design `(P_D, P_F)`.** That is the
whole meaning of signal excess: not "the target is audible", but "the detector
you specified meets the specification you gave it".

### Active

The echo makes the round trip, so `TL` is paid **twice**, and the target's
ability to reflect enters as `TS`:

```
EL = SL − 2·TL + TS                            echo level

SE = SL − 2·TL + TS − (NL − DI) − DT − L_sp    noise-limited
SE = SL − 2·TL + TS − RL      − DT − L_sp      reverberation-limited
```

Two sign details worth pinning down:

- **`DI` is applied against `NL`, never against `RL`.** A beamformed receiver
  gets no gain against reverberation that arrives from inside its own beam —
  the beam width is already baked into `RL` through the scattering-cell size
  ([§7](#7-reverberation)). This follows Urick Ch. 8, and `active_signal_excess`
  enforces it.
- Give it **both** `noise_level_dB` and `reverberation_level_dB` and the two
  backgrounds are **power-summed**, `10·log10(10^((NL−DI)/10) + 10^(RL/10))`,
  per range. In practice that tracks whichever is louder, with a ~3 dB shoulder
  where they cross.

### Figure of merit

```
FOM = SL − (NL − DI) − DT − L_sp
```

Everything in the passive budget except `TL`. Rearranged, `SE = FOM − TL`, so
**the FOM is the maximum allowable one-way transmission loss**, and the `SE = 0`
detection boundary is nothing more than the `TL = FOM` contour of your
propagation field. That identity is the hinge between this page and every model
page.

It is a passive identity. For an active sonar it becomes the maximum allowable
*two-way* TL, and only when `TS = 0`; and it **fails outright when the sonar is
reverberation-limited**, because `RL` carries `SL` with it, so the FOM stops
being a constant and varies with range. [§8](#8-the-active-budget-end-to-end)
is that failure, plotted.

### The terms

| Term | Is | Sign | Where it comes from |
|---|---|---|---|
| `SL` | source level | `+` | the target (passive) or your projector (active) |
| `TL` | transmission loss | `−` once passive, `−2` active | **a propagation model** — [§2](#2-signal-excess-over-a-modelled-tl-field) |
| `NL` | ambient noise level | `−` | [noise](noise.md) — `WenzNoise.total` |
| `DI` | receiving directivity index | `+` | `10·log10(N)` for a λ/2 line array — [array processing](arrays.md#that-gain-against-isotropic-noise-is-the-sonar-equations-di) derives it |
| `AG` | array gain | `+` | replaces `DI` in anisotropic noise |
| `DT` | detection threshold | `−` | [§5](#5-detection-theory--where-dt-comes-from) |
| `TS` | target strength | `+` (active) | [§6](#6-target-strength) |
| `RL` | reverberation level | `−` (active) | [§7](#7-reverberation) |
| `L_sp` | implementation loss | `−` | your processing chain |

### The band-reference rule

**This is the one unit error that silently costs 20 dB**, and this page owns the
rule that [`noise.md`](noise.md#6-spectral-level-vs-band-level) defers to:

> `SL`, `NL` and `RL` must all share one band reference. Either *all* spectral
> levels (`NL` dB re 1 µPa²/Hz, `SL` dB re 1 µPa² m²/Hz), or *all* band levels
> over the processing band (`NL` dB re 1 µPa², `SL` dB re 1 µPa² m²).

The two differ by `10·log10(w)` — 20 dB at a 100 Hz band. The `DT` from
`detection_threshold_energy` is a **unitless power ratio**, correct for either
choice but only for a *matched* pair.

The two `uacpy.noise` products sit on opposite sides of this line:
`WenzNoise.total` is spectral, `radiated_noise_level` is a decidecade band
level. Convert one before differencing them.

### The API

```python
from uacpy import sonar
```

| Call | Returns |
|---|---|
| `echo_level(source_level_dB, tl_dB, target_strength_dB)` | `EL` |
| `noise_background(noise_level_dB, directivity_index_dB=None, *, array_gain_dB=None)` | `NL − DI` |
| `passive_signal_excess(source_level_dB, tl_dB, noise_level_dB, directivity_index_dB=None, *, detection_threshold_dB, array_gain_dB=None, processing_loss_dB=0.0)` | `SE` |
| `active_signal_excess(source_level_dB, tl_dB, target_strength_dB, *, detection_threshold_dB, noise_level_dB=None, directivity_index_dB=None, reverberation_level_dB=None, array_gain_dB=None, processing_loss_dB=0.0)` | `SE` |
| `figure_of_merit(source_level_dB, noise_level_dB, directivity_index_dB=None, *, detection_threshold_dB, array_gain_dB=None, processing_loss_dB=0.0)` | `FOM` |
| `SonarBudget(mode, source_level_dB, detection_threshold_dB, noise_level_dB=None, target_strength_dB=None, reverberation_level_dB=None, directivity_index_dB=None, array_gain_dB=None, processing_loss_dB=0.0)` | one budget: every term but `TL` |

`directivity_index_dB` defaults to `None`, treated as 0 dB. `None` rather than
`0.0` so that "not supplied" stays distinguishable from a legitimate per-angle
`DI` array that happens to contain a zero. `array_gain_dB` **replaces** it — passing
both raises `ConfigurationError`, because they are two parametrisations of the
same term. `AG = DI` for isotropic noise and a plane-wave signal (Ainslie,
*Principles of Sonar Performance Modelling*, §6.1.3.2.1); otherwise they
differ: signal or noise coherence can lower the array gain, and directional
noise away from the steered beam can raise it (Butler & Sherman,
*Transducers and Arrays for Underwater Sound*, §8.4.1: "the array gain can be
reduced from 10 log N by noise coherence, and … when the noise is
directional, the array gain can be increased above 10 log N for certain
signal reception directions").

`active_signal_excess` with neither `noise_level_dB` nor `reverberation_level_dB`
raises: a signal excess against no background is not a number.

`detection_threshold_dB` has **no default** on any budget. It is a statement
about the detector — §5 derives it — and a budget run without it would report
the `SNR = 0 dB` boundary as if it were an operating point. Pass `0.0`
explicitly when that bare boundary is what you want.

A `SonarBudget` holds the terms of one budget, `mode='passive'` or
`mode='active'`, and checks them once: a passive budget needs `NL` and takes no
`TS` or `RL`, an active one needs `TS` and a background. It evaluates itself
through the functions above: `.signal_excess(tl_dB)` is `passive_signal_excess`
or `active_signal_excess` with its terms (a per-range `RL` runs along
`range_axis`, the last axis by default), `.figure_of_merit()` is the loss at
which `SE = 0` (one-way `TL` for a passive budget, two-way `2·TL` for an active
one), and `.signal_excess_field(tl_field)` is the §2 map at the budget's own
`source_level_dB`, whatever level the TL field carries. It has every
record's exports: `.to_dict()` / `SonarBudget.from_dict()`, `.to_xarray()` /
`from_xarray()` and `.to_netcdf(path)` / `from_netcdf(path)` round-trip it;
`.summary()` is one line.

```python
>>> budget = sonar.SonarBudget('passive', source_level_dB=160.0,
...                            noise_level_dB=60.0, detection_threshold_dB=10.0)
>>> float(budget.signal_excess(70.0)), float(budget.figure_of_merit())
(20.0, 90.0)
```

---

## 2. Signal excess over a modelled TL field

Every figure on this page is generated by
[`docs/figure_scripts/sonar.py`](../figure_scripts/sonar.py); the snippets
below are condensed from it, so the script is the authoritative figure code.

The `*_field` helpers take the `Field` a propagation model returned and
evaluate the sonar equation at every `(depth, range)` sample of it:

| Call | Takes | Gives |
|---|---|---|
| `passive_signal_excess_field(tl_field, *, noise_level_dB, detection_threshold_dB, directivity_index_dB=None, array_gain_dB=None, processing_loss_dB=0.0)` | a TL `Field` | `SE` `Field` |
| `active_signal_excess_field(tl_field, *, target_strength_dB, detection_threshold_dB, noise_level_dB=None, reverberation_level_dB=None, directivity_index_dB=None, array_gain_dB=None, processing_loss_dB=0.0)` | a TL `Field` | `SE` `Field` |
| `transition_probability_field(se_field, *, sigma_dB)` | an `SE` `Field` | `P_D` `Field` |
| `detection_ranges_field(se_field, *, crossing='outermost')` | an `SE` `Field` with a range axis: a cut `se.at(depth=z)` or the `(depth, range)` map | detection range (m): a float for a cut, one per depth (on `se.coords['depth']`) for a map |

The two map functions take no source level: `SL` is the `source_level_dB` the
TL field carries, set by `Source(source_level_dB=...)` on the run, and a field
that carries none is refused (`field.no_source_level`). They build a
`SonarBudget` from that level and their keywords and evaluate it. For a level
other than the run's, restamp the field (`tl_field.replace(source_level_dB=...)`)
or state the level on a budget: `SonarBudget(mode, source_level_dB=...,
...).signal_excess_field(tl_field)` uses its own. The map's `source_level_dB`
is the level the budget used, and the `P_D` map inherits it.
`transition_probability_field` and `detection_ranges_field` are the Field
forms of two array functions: `transition_probability(signal_excess_dB, *,
sigma_dB)` and `detection_ranges(ranges, *, signal_excess_dB, axis=-1,
crossing='outermost')`, the detection range of every signal-excess curve along
one axis of any array (a float for one curve).

### `array_gain_dB` may be a grid

On the field forms, `array_gain_dB` takes either one number or an array
broadcasting to the TL grid. The scalar is the textbook case and assumes what
the textbook assumes: that the signal reaches the array as a single plane wave,
so every element sees it in phase and the beamformer collects all of it. A
waveguide does not deliver that. Each trapped mode arrives at its own grazing
angle, one beam holds only the modes inside its main lobe, and the gain the
beamformer *realises* therefore changes from one point of the map to the next.

Ainslie (*Principles of Sonar Performance Modelling*, eq. 6.70) prescribes the measurement:
compute the signal-to-noise ratio "not just once, but twice, with and without
the effects of the beamformer", which on a modelled field is the best beam's
output against the per-element mean. Passing that grid as `array_gain_dB` puts the
result into the sonar equation sample by sample:

```python
best = (np.abs(weights.conj() @ p) ** 2).max(axis=0)   # p: (n_elements, ...)
ag = 10.0 * np.log10(best / np.mean(np.abs(p) ** 2, axis=0))
se = sonar.passive_signal_excess_field(tl, noise_level_dB=75.0,
                                       array_gain_dB=ag,
                                       detection_threshold_dB=dt)
```

The budget records a grid in full: `se.sonar_budget['array_gain_dB']`
holds it as an array, so `SonarBudget.from_dict` rebuilds the budget that
made the map, and `SonarBudget.summary()` describes the grid by its span and
median, where a single number would misdescribe it. A scalar is stored as a
scalar. `example_42` measures
both on one channel: 11.9 dB assumed against 8.7 dB realised on the target's
own row (9.0 dB over the whole water column). The assumed gain puts the
detection range at 60 m at 4.0 km against 2.5 km realised, so 38 % of the
predicted range is range the realised gain does not reach, and it calls 2.5
times the area detectable (20 % of the water from 0.6 km out, against 8 %).
With a grid, the `SE = 0` boundary is no longer one TL contour, so
`example_42` contours the signal excess itself.

The shortfall is a property of the *replica*, not of the channel. A
conventional beamformer is the matched filter for a plane wave, which is the
right solution of the wave equation only in the array's far field (Abraham,
§8.4.2); in a waveguide the right replica is the Green's function, which is
matched-field processing (Etter §11.5.7.1, after Baggeroer et al. 1993). With
uncorrelated noise across the elements the ceiling is `10*log10(N)` whatever
shape the field has (Butler & Sherman §8.4.1) — and feeding a modelled field
back as its own replica reaches it exactly, 13.80 dB for 24 elements in
`example_42`. Since a propagation model is what produces that replica, this
term is one worth computing rather than tabulating.

```python
import numpy as np
import uacpy
from uacpy import sonar
from uacpy.models import Bellhop, Kraken, RunMode
from uacpy.plot import plot_detection_probability, plot_signal_excess

from figure_scripts._common import deep_water, shallow_water

env, source, receiver = deep_water()     # 5000 m Munk channel, source at 1000 m, 50 Hz
source.source_level_dB = 125.0           # the target's radiated level; the TL field carries it

DT_PASSIVE = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=50.0, integration_time=10.0)     # −7.55 dB

PASSIVE_DEEP = dict(noise_level_dB=65.0, directivity_index_dB=15.0,
                    detection_threshold_dB=DT_PASSIVE)

tl = Bellhop(beam_type='G', n_beams=0, backend='fortran').run(
    env, source, receiver, run_mode=RunMode.INCOHERENT_TL)
se = sonar.passive_signal_excess_field(tl, **PASSIVE_DEEP)

plot_signal_excess(
    se, env=env,
    title='Passive signal excess over a Bellhop TL field — deep water, 50 Hz')
```

![Passive signal excess over a modelled TL field](figures/sonar_signal_excess.png)

A Munk profile 5000 m deep, source at 1000 m, 50 Hz, receivers out to 100 km.
Warm is detectable, cool is not, and the black contour labelled `SE = 0 dB` is
the detection boundary (`contours=(0.0,)`, the default; `contours=(0.0, 10.0)`
adds the SE = +10 dB line). With `FOM = 82.6 dB` for this budget, that contour is
**exactly the 82.6 dB TL contour** of the Bellhop field — the sonar equation has
done nothing but relabel the colour axis.

What that buys you is the shape. The detectable region fills the whole water
column only out to about 7 km. From there the surface drops out first — the
upper boundary dives from the surface to ~1700 m by 25 km — while below it
detection still reaches the seabed out to about 26 km, where the lower boundary
meets it.
Past that, detectability is not a disc at all — it survives only in slivers that
track the deep-sound-channel ray arcs, with warm bands reappearing near the
surface around 50 km and near 1000–1500 m out past 70 km. A range-independent
budget would have drawn a circle at 20 km and been wrong in both directions.

The speckled clusters of tiny closed contours around 1000–2000 m at 40–60 km are
worth recognising: that is beam-level graininess in the underlying incoherent TL,
and the `SE = 0` contour resolves it into confetti because it happens to pass
right through there. It is a property of the ray fan, not of the sonar — raise
`n_beams` and it settles down (see the [Bellhop gotchas](../models/bellhop.md#7-gotchas)).

**Nothing in `uacpy.sonar` cares which model produced the TL.** `Field` in,
`Field` out. The result keeps the run's identity and provenance, with the budget
recorded for you:

```python
>>> se.sonar_budget
{'__class__': 'uacpy.sonar.SonarBudget', 'mode': 'passive',
 'source_level_dB': 125.0, 'detection_threshold_dB': -7.55...,
 'noise_level_dB': 65.0, 'target_strength_dB': None, 'reverberation_level_dB': None,
 'directivity_index_dB': 15.0, 'array_gain_dB': None, 'processing_loss_dB': 0.0}
>>> sonar.SonarBudget.from_dict(se.sonar_budget).summary()
'passive: SL 125 dB, NL 65 dB, DI 15 dB, DT -7.55... dB, L_sp 0 dB'
```

That dict is `SonarBudget.to_dict()`: the class and every term, `None` for one
not supplied, an array term as an array; the map's NetCDF keeps it.

---

## 3. Figure of merit and detection range

```python
PASSIVE_SHELF = dict(noise_level_dB=75.0, directivity_index_dB=15.0,
                     detection_threshold_dB=DT_PASSIVE)

env, source, receiver = shallow_water()  # 100 m over sand, source at 25 m, 200 Hz
source.source_level_dB = 110.0
tl = Kraken().run(env, source, receiver, run_mode=RunMode.INCOHERENT_TL)
se = sonar.passive_signal_excess_field(tl, **PASSIVE_SHELF)

fom = sonar.figure_of_merit(110.0, **PASSIVE_SHELF)       # 57.55 dB
cut = se.at(depth=60.0)
r_det = sonar.detection_ranges_field(cut)                          # 3013.3 m
ranges = sonar.detection_ranges_field(se)          # one per se.coords['depth']

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
cut.plot(ax=axes[0])                                     # SE = 0 and the detected ranges
plot_signal_excess(se, ax=axes[1], env=env)              # its SE = 0 contour: every depth
```

![Figure of merit and detection range](figures/sonar_detection_range.png)

100 m of water at 200 Hz is `D/λ ≈ 13` — usable for either solver — and this
one runs on [Kraken](../models/kraken.md) rather than Bellhop because a
detection-range profile wants a TL field that is smooth in depth, which the
modal sum gives for free where a ray fan has to be converged into it. **The
sonar equation does not notice the change**: swap the model and the same
`passive_signal_excess_field` call takes its output.

**Left:** the cut's own view, `cut.plot()`: the signal excess `SE = FOM − TL`
at 60 m, with the SE = 0 dB line and the detected ranges shaded. SE falls from
20.5 dB at the first sampled range (TL 37 dB under the 57.6 dB FOM) through
0 dB at 3.01 km. Everything shaded is detectable; everything beyond is not.
That crossing is the entire passive budget, and it is why `figure_of_merit` is
worth having as its own call — one number, comparable across sonars, that you
can cross with any model's TL.

**Right:** the same crossing repeated at every receiver depth: the signal-excess
map of the whole field, whose SE = 0 contour is the detection range at each
depth. `detection_ranges_field` on the 2-D field returns the crossing of each
depth row as numbers. The profile is not flat and not monotonic:

| Receiver depth | Detection range |
|---|--:|
| 1 m (shallowest) | 0.45 km |
| 24.8 m | **4.08 km** |
| 74.3 m | 1.79 km |
| 99 m (seabed) | 2.99 km |

The best depth is 24.8 m, which is where the source is — put your hydrophone at
the target's depth and the modal excitation matches. The worst is the shallowest
receiver, killed by the pressure-release surface, and there is a second bad band
near 74 m. A 9× swing in detection range across the water column, from one
environment and one budget: that is the argument for computing a field instead
of quoting a radius.

`cut.plot()` draws that curve: the signal excess against range, the SE = 0 dB
line, and the ranges where SE ≥ 0 shaded, one region per `detection_annuli`
interval, as Etter (*Underwater Acoustic Modeling and Simulation*, Fig. 11.10)
marks detection ranges.

`detection_ranges` reports the outermost crossing by default; in deep water,
where the convergence zones give + / − / + along range (TL well below
spherical spreading within the zones and well above it between them, Etter
§3.9; the detection zones of his §6.8.1, Fig. 6.3), `crossing='first'` gives
the range of first loss of detection instead, and `detection_annuli(ranges,
signal_excess_dB=se)` lists every `(start, end)` interval (m) where SE ≥ 0.
Both take `ranges` strictly increasing and refuse any other order.

The outermost crossing is a tail statistic: one fringe of `SE ≥ 0` past the
main boundary sets it. `example_44` runs one detection chain on a Kraken and a
Bellhop field of the same section: the two `P_D` maps differ by 0.05 on
average over the water, while their median detection ranges across depth are
2.3 km and 3.7 km. Compare two predictions by their maps or detectable areas,
and quote a detection range beside the map it came from.

`detection_ranges` returns `np.nan` when `SE` is negative everywhere, and
`np.inf` whenever the outermost crossing lies **beyond the grid** — that is,
whenever `SE ≥ 0` at the last sampled range with data. `np.isfinite` on the
result therefore answers "did the grid contain the crossing?", and a finite
number is a crossing the model located — with one exception: when the
outermost `SE ≥ 0` sample is followed by no-data (`NaN`) cells before the next
negative one, the crossing sits somewhere inside that hole and the function
returns the positive sample's range as it is, a lower bound bracketed by the
hole rather than an interpolated crossing.

The `inf` covers two different pictures, and the function tells them apart
for you. If `SE ≥ 0` at every sampled range, the target is detectable
everywhere the model looked. If `SE` went negative somewhere in the middle and
came back positive at the far edge — a convergence zone, a bottom-bounce lobe —
the outermost crossing is still beyond the grid, but there is a **shadow zone
inside it**, and a `NumericsWarning` names where it starts and ends and points at
`detection_annuli` and `crossing='first'` for that structure. On the deep-water
budget of [§2](#2-signal-excess-over-a-modelled-tl-field) (`FOM = 82.6 dB`),
at the 462 m receiver depth, `SE` goes negative at 10 km and resurfaces in the
convergence-zone lobes: a grid out to 60 km ends at `+0.8 dB` and returns
`inf` with that warning, and a grid out to 100 km locates the outermost
crossing at `99167.8 m`. Widen `receiver.ranges` until the answer is finite.

"The last range with data" is what the function tests, not `ranges[-1]`:
`detection_ranges` masks the no-data cells (`NaN`, the package's no-data
convention — a cell the engine never evaluated or a solver wrote no number for,
[results](results.md#9-gotchas)) before it looks at the far edge, so a far-edge
recovery on a 20 km grid with three trailing no-data cells returns `inf`, and
the warning quotes `17000 m` as the outermost range the model filled.

On a map the same rule runs row by row, so each depth's entry is `inf` exactly
when that row's crossing lies beyond its own last filled cell. One warning per
call names how many rows have such an in-grid shadow and quotes the first one's
edge: count `inf` rows, not warnings.

It also **interpolates** linearly between the two samples that straddle the
crossing: `3013.3 m` sits between grid points at 3012.0 and 3031.9 m, on a
range axis spaced 19.9 m. The reverberation orderings in
[§7](#7-reverberation) are interpolated the same way; the reverberation-limited
edge in [§8](#8-the-active-budget-end-to-end) is read off a plotted curve as the
first **grid sample** past the change of sign, and the two conventions can
differ by up to one cell.

### Where `noise_level_dB` comes from — `WenzNoise` into the budget

Every budget on this page passes `noise_level_dB=` as a bare literal, which is fine
for teaching and useless for a real site. [`uacpy.noise`](noise.md) is where the
number actually comes from, and joining the two takes one conversion — the
[band-reference rule](#the-band-reference-rule), applied:

```python
from uacpy.noise import WenzNoise

BW = 50.0                                            # the processing band, Hz
wenz = WenzNoise(frequencies=200.0, wind_speed_kn=10.0, shipping_level='medium')
nl_band = float(wenz.total[0]) + 10 * np.log10(BW)   # 64.53 -> 81.52 dB

fom = sonar.figure_of_merit(source_level_dB=110.0, noise_level_dB=nl_band,
                            directivity_index_dB=15.0,
                            detection_threshold_dB=DT_PASSIVE)   # 51.03 dB
```

`WenzNoise.total` is a **spectral** level — 64.53 dB re 1 µPa²/Hz at 200 Hz for
10 kn of wind and medium shipping. `figure_of_merit` neither knows nor can check
that; it just subtracts whatever you hand it. So `SL = 110.0` here has to be a
**band** level too, dB re 1 µPa² m² over the same 50 Hz — which is why the
`+ 10·log10(BW)` line exists, and why it must not be skipped.

Skip it, pass the raw 64.53, and `figure_of_merit` returns **68.02 dB** instead
of 51.03. Nothing raises, nothing warns, and the budget is 16.99 dB
(`= 10·log10(50)`) optimistic — the one error [§1](#the-band-reference-rule)
opens by naming, in the place where a newcomer is most likely to make it.

`wenz.band_level(175.0, 225.0)` does the conversion by integrating the spectrum
over the band instead of treating it as flat: **81.61 dB** here, 0.09 dB above
the flat estimate, because 50 Hz is a narrow band. Over a decade the slope
matters — `band_level(100, 1000)` is 92.39 dB against 91.73 dB from the level at
the geometric centre plus `10·log10(900)`. `decidecade_levels(freq_min, freq_max)`
gives the same integral per decidecade band, and both take `component=` for one
source of the five.

**A band budget wants a band TL too.** Once `SL` and `NL` are band levels, the
propagation term of the passive equation with incoherent broadband processing
is the broadband propagation loss, the propagation factor averaged over the
sonar band (Ainslie, *Principles of Sonar Performance Modelling*, §11.3.3,
Eq. 11.46), not the single-frequency TL at the band centre. A
`RunMode.BROADBAND` run over the band, reduced by
`field.broadband_loss(source_spectrum=…)`, is that quantity, and the `*_field`
budgets take it as their TL ([results](results.md); the method's reasoning is
in [broadband products](../theory/broadband_products.md)).

---

## 4. From signal excess to probability of detection

`SE = 0` is a threshold on a mean, and the ocean does not deliver means. The
received level fluctuates, so a target sitting exactly on the boundary is
detected about half the time — provided `DT` was set at the `P_D = 0.5`
operating point, the minimum detectable level, which is what `DT_PASSIVE` and
`DT_ACTIVE` on this page do. `Φ(0) = 0.5` whatever `DT` you passed, so a budget
built for `P_D = 0.9` still reports 0.5 on its own `SE = 0` contour and the two
statements stop agreeing. Recompute `DT` at 0.5, or read the surface as a
relative one.

Shifting the curve to `Φ(SE/σ + Φ⁻¹(P_D))` so that the contour reads the
design value is **not** the repair. It is tempting and wrong, because `σ` here
is the channel's fluctuation while the shift belongs to the width of the
detector's own transition. An exact energy detector (`M = 100`,
`P_F = 10⁻⁴`, Gaussian-fluctuating signal) with `DT` designed at `P_D = 0.9`,
averaged over a 5.6 dB log-normal channel, detects **0.624** of the time on
its `SE = 0` contour. The shifted curve claims 0.900, the unshifted one
0.500. The unshifted curve is the conservative one of the two.

`transition_probability_field` applies the **log-normal** transition curve:
the decision statistic is taken log-normal, so in dB it is Gaussian with
standard deviation `sigma_dB`, giving

```
P_D = Φ(SE / sigma_dB)
```

```python
# env and se: the deep-water signal-excess field of §2
for sigma in (5.6, 9.0):
    pd = sonar.transition_probability_field(se, sigma_dB=sigma)
    plot_detection_probability(pd, env=env,
                               title=f'Detection probability, σ = {sigma:g} dB')
```

![Detection probability for two fluctuation models](figures/sonar_detection_probability.png)

The same deep-water field as §2, now read as probability. Green is detected, red
is lost, and the contours are `P_D = 0.1`, `0.5`, `0.9` (`contours=`, the
default levels).

**The `P_D = 0.5` contour is identical in both panels** — it *is* the `SE = 0`
boundary, unchanged, because `Φ(0) = 0.5` for any `σ`. What `σ` changes is the
width of the band around it. At `σ = 5.6` dB the transition is tight: the field
goes from confident green to confident red across a narrow strip. At `σ = 9` dB
the same boundary smears into wide yellow and orange margins — the `0.9` contour
retreats toward the source and the `0.1` contour pushes far beyond it. The
detectable *area* barely moves; the certainty with which you can speak about its
edge collapses.

`sigma_dB` has **no default**, deliberately. It is a physical claim about the
channel, not a processing knob. Dyer's *saturated-multipath* result gives
`σ ≈ 5.6` dB (Abraham §2.3.7.1), the left panel; the right panel's 9 dB
illustrates a wider spread and quotes no measurement. Saturation is the precondition: many arrivals
of comparable amplitude and effectively random phase are the central-limit
condition for a circular complex-Gaussian field — a Rayleigh envelope and an
**exponentially** distributed intensity. The log-normal is a *fit* to that, and
5.6 dB is the number that makes the fit: the dB-domain spread of an exponential
is `(10/ln10)·π/√6 = 5.57` dB. A two-path or few-path channel is not saturated,
and the Gaussian-in-dB model has no claim on it.

The log-normal approximation is most accurate near `SE = 0` and optimistic in
the tails. For fluctuation statistics beyond Gaussian-in-dB the standard tool
is Abraham's **gamma fluctuating-intensity** model, parametrised by SNR and a
scintillation index — `SI = 0` deterministic, `SI = 1` Gaussian-fluctuating,
higher means more fluctuation, and `SI ≈ 2.5` reproduces the `σ_dB = 10` case.
`sonar.square_law_detection_probability(snr_dB, pf, fluctuation='gamma',
scintillation_index=...)` implements it for one pulse, with the other signal
models of [§5](#signal-fluctuation-and-the-square-law-detector); neither
`albersheim_snr` nor `detection_threshold_energy` models a gamma-fluctuating
signal (`albersheim_snr` assumes a steady one, `detection_threshold_energy` a
Gaussian one).

---

## 5. Detection theory — where DT comes from

`DT` is the only term in the sonar equation that is not about the ocean or the
target. It is about **what you promised**: a required probability of detection
at a tolerated false-alarm rate. Everything in this section is the machinery
that turns that promise into decibels.

| Call | Gives |
|---|---|
| `deflection_coefficient(pd, pf)` | `d' = Φ⁻¹(P_D) − Φ⁻¹(P_F)` — separation in noise σ |
| `detection_index(pd, pf)` | `d = (d')²` — Urick's detection index; the square of the deflection, so not an input to `probability_of_detection` (pass `np.sqrt(d)`) |
| `probability_of_detection(deflection, pf)` | `P_D = Q(Q⁻¹(P_F) − d')`, the inverse of `deflection_coefficient`; `pf` may be an array |
| `roc_curve(deflection, n_points=200)` | a `RocCurve` `(pfa, pd)` (it unpacks as two arrays), `P_F` log-spaced over `[1e-6, ~1]`; `.plot()` draws it |
| `albersheim_snr(pd, pf, n_pulses=1)` | required per-sample SNR (dB), envelope detector |
| `detection_threshold_energy(pd, pf, bandwidth, integration_time, *, exact=True)` | `DT` (dB), energy detector: the exact Gamma-statistic threshold; `exact=False` gives Abraham's large-`M` form `5·log10(d/(w·t))`, optimistic at small `w·t` and warned outside 1 dB |
| `square_law_detection_probability(snr_dB, pf, *, fluctuation, n_pulses=1, rice_ratio_dB=None, scintillation_index=None)` | `P_D` of a square-law detector for a deterministic, Gaussian, Rician or gamma-fluctuating signal — [below](#signal-fluctuation-and-the-square-law-detector) |
| `square_law_snr(pd, pf, *, fluctuation, n_pulses=1, rice_ratio_dB=None, scintillation_index=None)` | the per-sample SNR (dB) that reaches `pd`, the inverse of the above in `snr_dB` |
| `k_distribution_false_alarm(threshold_dB, *, shape)` | `P_F` of the squared envelope in K-distributed clutter, threshold in dB re the mean intensity — [below](#clutter-tails) |
| `k_distribution_threshold_dB(pf, *, shape)` | the threshold (dB re the mean) that holds `pf` in K clutter, the inverse of the above |
| `lognormal_false_alarm(threshold_dB, *, sigma_dB)` | `P_F` in log-normal clutter of `sigma_dB` standard deviation |
| `lognormal_threshold_dB(pf, *, sigma_dB)` | the threshold (dB re the mean) that holds `pf` in log-normal clutter |
| `rayleigh_mixture_false_alarm(threshold_dB, *, weights, powers_dB)` | `P_F` in a mixture of Rayleigh components, threshold re the mixture's mean |
| `rayleigh_mixture_threshold_dB(pf, *, weights, powers_dB)` | the threshold (dB re the mixture's mean) that holds `pf` in the mixture |
| `per_look_false_alarm(pf_scan, n_looks)` | per-look `P_F` holding a scan at `pf_scan` |
| `scan_false_alarm(pf_look, n_looks)` | rate a max-over-looks detector achieves |

### A scan is not one beam

A detector that forms many looks and reports the largest false-alarms if
*any* look does, so the `P_F` it achieves is the scan's, not one beam's.
Setting the threshold from a required scan-level rate means tightening each
look first:

```python
n_looks = span_in_sin_theta / (wavelength / aperture)      # resolution cells
dt = sonar.detection_threshold_energy(
    pd=0.5, pf=sonar.per_look_false_alarm(1e-4, n_looks),
    bandwidth=10.0, integration_time=10.0)
```

`n_looks` counts **independent** looks. One beam is `λ/L` wide in `sin θ`, so
a sector holds that many resolution cells however finely the steering grid is
sampled — a 361-point scan of ±45° on a 24-element λ/2 array is about 16
independent beams, worth +0.79 dB of `DT`. Shaded beams overlap and are
correlated, so the orthogonal-beam count is the conservative choice.

```python
ax = None
for deflection in [1.0, 2.0, 3.0, 4.0, 5.0]:
    fig, ax = sonar.roc_curve(deflection).plot(
        ax=ax, title='ROC — Gaussian detector')
```

![Detection theory](figures/sonar_detection_theory.png)

**The ROC.** One curve per deflection `d' = 1…5`; the legend also reports
`d = (d')²`. Read it at the dashed line, `P_F = 10⁻⁴`: a detector with `d' = 4`
reaches `P_D ≈ 0.61` there, and you need `d' = 5` to reach `P_D ≈ 0.9`. Buying a
decade of false-alarm rate costs real deflection, which is what makes `P_F` an
engineering decision rather than a preference. `sonar.roc_curve(d)` returns the
curve as a `RocCurve` (`pfa, pd = curve` unpacks it); its `.plot()` — or
`plot_roc(curve)`, which also takes two `pfa`/`pd` arrays — draws it, and
`ax=` overlays the next one.

**The price of a requirement.** `10·log10 d`, the detection index
`sonar.detection_index(pd, pf)` returns, for the two `P_D` this page uses and
three false-alarm rates:

| `10·log10 d` (dB) | `P_F = 10⁻²` | `P_F = 10⁻⁴` | `P_F = 10⁻⁶` |
|---|--:|--:|--:|
| `P_D = 0.5` | 7.3 | 11.4 | 13.5 |
| `P_D = 0.9` | 11.1 | 14.0 | 15.6 |

This is the detector's side of the contract: at `P_D = 0.5` and `P_F = 10⁻⁴`
you need `d = 13.8`, i.e. 11.4 dB. Tightening `P_F` from `10⁻²` to `10⁻⁶` costs
6.2 dB there — and only 4.5 dB at `P_D = 0.9`. False alarms are cheapest to
suppress on a sonar that is already asking for high detection probability.

**Where integration pays it back.** The detection threshold of an incoherent
energy detector at `P_F = 10⁻⁴`, against the time-bandwidth product `w·t`:
the exact threshold `detection_threshold_energy(pd, 1e-4, bandwidth=w·t,
integration_time=1.0)` beside Abraham's large-`M` form
`DT = 5·log10(d / (w·t))` (eq. 2.77), evaluated directly:

| `w·t` | `P_D = 0.5`, exact | large-`M` | `P_D = 0.9`, exact | large-`M` |
|--:|--:|--:|--:|--:|
| 1 | 10.89 dB | 5.70 dB | 19.37 dB | 6.99 dB |
| 10 | 2.33 dB | 0.70 dB | 5.07 dB | 1.99 dB |
| 100 | −3.77 dB | −4.30 dB | −2.08 dB | −3.01 dB |
| 1000 | −9.13 dB | −9.30 dB | −7.72 dB | −8.01 dB |

The large-`M` form falls **5 dB per decade**: every tenfold increase in `w·t`
relaxes the required SNR by 5 dB. That is the entire reason a passive sonar
integrates. The exact threshold approaches it from above: 0.5 dB higher at
`w·t = 100` and `P_D = 0.5`, but 5.2 dB at `w·t = 1` (12.4 dB at `P_D = 0.9`),
the single-look short pulse — which is why the large-`M` column is the formula
evaluated directly: `detection_threshold_energy(exact=False)` warns at every
`w·t` outside its 1 dB envelope. At `w·t = 1000` the two `P_D` columns are
separated by only 1.4 dB — cheap compared to what integration buys.

This is where the page's `DT` values come from:

```python
DT_PASSIVE = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=50.0, integration_time=10.0)     # −7.55 dB
DT_ACTIVE  = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=100.0, integration_time=0.5)     # −2.05 dB
```

Both aim at the same `(0.5, 10⁻⁴)` operating point, and both are the energy
detector (the coherent matched-filter route closes this section). The passive
sonar's `w·t = 500` earns a **negative** `DT` — it detects signals below the
noise, which is the normal state of affairs for a narrowband passive system. The active
sonar's half-second ping over 100 Hz gives `w·t = 50` and 5.5 dB less relief
(5 dB on the large-`M` line; the exact threshold bends up as `w·t` falls).

### Which `DT` you are holding

`detection_threshold_energy` returns the exact energy-detector threshold (its
large-`M` form is `DT = 5·log10(d / (w·t))`), the required ratio of signal to
noise **power spectral density**. It is a unitless power
ratio, valid whenever `SL` and `NL` share a reference — the rule from
[§1](#the-band-reference-rule).

Urick's form is the *other* one, `DT = 5·log10(d·w/t)`: signal band power
referenced to noise in a 1 Hz band (Abraham's `DT_Hz`, units dB re Hz). The two
differ by `10·log10(w)`. If you are transcribing a `DT` out of a textbook,
check which one it is before it costs you 20 dB.

Both closed forms are the large-`w·t` Gaussian (CLT) approximation to the
energy-detector statistic, which is why the function returns the exact
threshold `S = Ginv(1−Pf; M)/Ginv(1−Pd; M) − 1` by default (same
fluctuating-signal model, same unitless ratio): at `w·t` near 1 the
approximation is several dB optimistic (the dashed lines above). `exact=False`
returns the large-`M` form, and warns where it is off by more than 1 dB.

Two more transcription traps. Modern sonar-modelling literature calls this term
the **recognition differential** `RD` and measures the threshold SNR at the
display rather than at the receiver input terminals, which is where `DT` is
measured; the page's `L_sp` covers most of that gap. And Urick subscripts it
`RD_N` and `RD_R` — **the required margin is not the same number against noise
as against reverberation** — while `active_signal_excess` takes a single
`detection_threshold_dB` for both backgrounds. If the two differ for your system,
run the noise-limited and reverberation-limited budgets separately.

`albersheim_snr` answers a different question: the per-sample SNR required by a
linear or square-law **envelope** detector after non-coherent integration of
`n_pulses` samples, for a **non-fluctuating (deterministic) target** — the case
Abraham §2.3.5.2 covers, appropriate when conditions do not change much from
ping to ping. A fluctuating target needs more SNR than this returns.

It is a closed-form fit to Robertson's curves, and two accuracy envelopes are
published for it. Abraham §2.3.5.2, after Tufts & Cann (1983), gives 0.2 dB
"for at least" `0.3 ≤ P_D ≤ 0.95`, `10⁻⁸ ≤ P_F ≤ 10⁻⁴` and `1 ≤ n_pulses ≤ 16`;
Richards (2014) gives ~0.2 dB over
`0.1 ≤ P_D ≤ 0.9`, `10⁻⁷ ≤ P_F ≤ 10⁻³` and `1 ≤ n_pulses ≤ 8096`.
`albersheim_snr` warns (`ValidityWarning`) outside Richards' box and runs
silently inside it — so past 16 pulses, where Abraham's statement stops, it
does not warn. It is the right call for a pulsed active system where the
energy-detector model does not fit.

For an active budget, `albersheim_snr` is the threshold of the coherent
receiver. Active detection is a quadrature matched filter followed by the
squared envelope, and the matched filter gains the processing time-bandwidth
product `Tp·W` over its input SNR (Abraham §2.3.3, eq. 2.65; §8.2). Referred to
the sonar equation's input SNR, its `DT` is therefore
`albersheim_snr(pd, pf) − 10·log10(Tp·W)`, for a non-fluctuating target;
`detection_threshold_energy` is the incoherent energy detector of a
fluctuating signal. They are different receivers and give different numbers:
at `(0.5, 10⁻⁴)` for a 0.1 s, 100 Hz pulse, 9.40 − 10.00 = −0.60 dB against
the energy detector's 2.33 dB. The budget of §8 uses the energy detector; say
which one a budget assumes.

### Signal fluctuation and the square-law detector

`albersheim_snr` assumes a steady signal and `detection_threshold_energy` a
Gaussian-fluctuating one. `square_law_detection_probability` and
`square_law_snr` take the signal model as an argument.

Notation (Abraham §2.3.5 and §7.5). `snr_dB` is `10·log10(S)`, `S` the SNR **per
sample at the squared-envelope detector**: the quantity `albersheim_snr` and
`detection_threshold_energy` return. `M = n_pulses` samples are summed
incoherently, in unit noise power, so a noise-only threshold is
`h = Γ⁻¹(1 − P_F; M)` (Abraham p.463). `n_pulses` is the samples integrated into
one decision; `n_looks` of `per_look_false_alarm` is the number of independent
decisions in a scan. They are different quantities and are not interchangeable.

`fluctuation` has no default, as `sigma_dB` has none: it is a claim about the
signal.

| `fluctuation` | Signal | `P_D` | Source |
|---|---|---|---|
| `'deterministic'` | steady | non-central χ², `2M` degrees of freedom; Marcum `Q₁` at `M = 1` | Abraham Eqs. 7.206–7.210, p.462–463; Ainslie Eq. 7.92, p.360 |
| `'gaussian'` | Gaussian (Rayleigh envelope), fluctuating independently pulse to pulse | `Γ̄(M, h/(1 + S))` | Abraham Eqs. 7.215–7.216, §7.5.2.2, p.464; Ainslie Eq. 7.127, p.370 |
| `'rician'` | steady plus Gaussian, `rice_ratio_dB` the steady over the fluctuating power | non-central χ², rescaled | Abraham Eq. 7.221, p.466; §7.5.3.2, p.467 |
| `'gamma'` | gamma-distributed intensity of scintillation index `scintillation_index` | negative-binomial mixture of incomplete gammas | Abraham Eq. 7.231, p.468–469 |

The scintillation index is 0 for a deterministic signal, 1 for a Gaussian one and
`1/α` for a gamma intensity of shape `α`; the Rician model runs between the first
two as `rice_ratio_dB` falls. `'gamma'` is one pulse only: `n_pulses > 1` is
refused (`fluctuation.single_pulse_only`), because Abraham prints no
multi-pulse formula for it (p.470). The other three treat the `M` samples as
independent from pulse to pulse; slowly fluctuating, correlated pulses are not
modelled.

```python
import numpy as np
from uacpy import sonar

pf = np.logspace(-8, -1, 200)
pd = sonar.square_law_detection_probability(
    10.0, pf, fluctuation='gamma', scintillation_index=2.5)
sonar.RocCurve(pf, pd).plot()                       # the ROC at 10 dB SNR

dt = sonar.square_law_snr(0.9, 1e-6, fluctuation='rician',
                          rice_ratio_dB=3.0, n_pulses=4)    # 9.62 dB
```

The SNR each model asks for at `P_F = 10⁻⁶`, `n_pulses = 1`:

| `fluctuation` | `P_D = 0.5` | `P_D = 0.9` |
|---|--:|--:|
| `'deterministic'` | 11.24 dB | 13.18 dB |
| `'rician'`, 3 dB | 11.98 dB | 18.49 dB |
| `'gaussian'` | 12.77 dB | 21.14 dB |
| `'gamma'`, SI 2.5 | 15.56 dB | 33.52 dB |

The more the signal fluctuates, the further the 0.9 point moves out: its tail
of deep fades has to be paid for in SNR. Against Albersheim's fit,
`square_law_snr(0.5, 1e-4, fluctuation='deterministic')` is 9.398 dB where
`albersheim_snr(0.5, 1e-4)` is 9.396 dB, and
`detection_threshold_energy` equals the `'gaussian'` model at `n_pulses = w·t`
when `w·t` is whole.

### CFAR: normalising by the background

A fixed threshold holds `P_F` only while the noise power is known. A CFAR
(constant false-alarm rate) detector estimates it from the cells around the test
cell and thresholds `T = Y/λ̂`, the intensity over that estimate. The window
(Hodges §13.1.3.4) has `n_training` training cells in all, half on each side of
the test cell, outside `n_guard` guard cells **per side** that keep the target's
own energy out of the estimate; Hodges' "4-3-4" window is `n_training=8,
n_guard=1`. `'cell_averaging'` divides by the mean of the training cells and
`'order_statistic'` by the `k`-th smallest, with `k = ⌈0.75·L⌉` unless `rank=`
says otherwise. The first and last `n_training/2 + n_guard` cells have no full
window and are NaN.

```python
from uacpy.acoustic_signal import (analytic_signal, cfar_loss_dB,
                                   cfar_normalize, cfar_threshold,
                                   matched_filter)

y = np.abs(analytic_signal(matched_filter(rx, replica))) ** 2   # squared envelope
t = cfar_normalize(y, n_training=32, n_guard=2)
l_eq = 2 * (16 / fs) * bandwidth + 2     # independent cells of 16 a side at bandwidth
hits = t > cfar_threshold(1e-6, n_independent=l_eq)
dt += cfar_loss_dB(0.9, 1e-6, n_independent=l_eq)
```

The noise cells of the squared envelope are exponential, those of the square of
the real output are not. `cfar_normalize` averages its window of `n_training`
samples; the threshold and the loss take `n_independent`, the window's
independent cells, `L_eq` below, not its 32 samples. Example 28 does the same.

`cfar_threshold` is the exponential-background threshold on `T`, linear: cell
averaging is `h = L·(P_F^(−1/L) − 1)` (Abraham Eq. 8.336, p.596; Barkat §11.3,
Eqs. 11.17–11.19), tending to the known-noise `−ln P_F` as `L` grows; the order
statistic is Abraham Eq. 8.372, p.606. `cfar_loss_dB` is what the estimate costs in
SNR for a Gaussian-fluctuating signal, one pulse (Abraham Eq. 8.356 for cell
averaging, p.601; Eq. 8.376 for the order statistic, p.607); the deterministic
signal is not computed.

What is assumed and not checked: training cells that are independent, exponential
(a squared envelope of Gaussian noise) and share the test cell's mean. Data
sampled finer than the bandwidth hold fewer independent cells than the window:
pass the equivalent count `L_eq = 2·T_half·W + 2` (Abraham Eq. 8.339, p.597) as
`n_independent` to `cfar_threshold` and `cfar_loss_dB`, which take a non-integer
one for cell averaging; `cfar_normalize` takes the cell count of the data. Interferers in the
training cells mask a target, and a background that changes across the window
raises the false-alarm rate (Abraham §8.6.2, p.602–603).

As a rule of thumb the loss falls under 1 dB from 32 training cells at
`P_F = 10⁻⁶` and `P_D = 0.9` (Abraham p.601): cell averaging at `L = 32` costs
0.97 dB there, the order statistic of rank 24 costs 1.45 dB.

### Clutter tails

Reverberation and sea-floor returns have tails heavier than the exponential of
Gaussian noise, so a threshold set for Rayleigh clutter false-alarms far more
often than designed. Three models give `P_F` of the squared envelope, each with
a threshold inverse. All take the intensity at **unit mean**, and a threshold in
dB re that mean, `h = 10^(threshold_dB/10)` (Abraham Fig. 7.9, p.436), so the
three share one axis with the exponential `P_F = exp(−h)`.

- **K-distribution** (`shape` α): a Gamma-distributed local mean under
  exponential speckle (Abraham Eq. 7.146, p.440). The scintillation index is
  `1 + 2/α` (Eq. 7.151, p.441); `α → ∞` is the exponential and `α = 0.5` the
  Weibull `exp(−√(2h))` (p.446).
- **Log-normal** (`sigma_dB`): the intensity in dB is normal with that standard
  deviation, shifted so that the mean intensity is 1 (Abraham p.447).
- **Rayleigh mixture** (`weights`, `powers_dB`): `P_F = Σ wᵢ·exp(−h/λᵢ)`
  (Abraham Eq. 7.179, p.452–453). `powers_dB` matter only relative to one
  another, and the threshold is referenced to the mixture's mean, not to a
  component.

```python
import uacpy.sonar as sonar

t_k = sonar.k_distribution_threshold_dB(1e-6, shape=1.0)       # 17.75 dB
pf = sonar.lognormal_false_alarm(t_k, sigma_dB=5.57)           # P_F at that threshold
t_mix = sonar.rayleigh_mixture_threshold_dB(
    1e-6, weights=[0.9, 0.1], powers_dB=[0, 10])               # 17.82 dB
```

At `P_F = 10⁻⁶` the thresholds re the mean intensity are 11.40 dB for the
exponential; 13.09, 17.75 and 19.80 dB for K shapes 10, 1 and 0.5; 22.90 dB for
log-normal clutter of 5.57 dB; and 17.82 dB for the mixture `[0.9, 0.1]` of
powers `[0, 10]` dB. The K-distribution is computed from its Bessel form, and
from the uniform large-order expansion of the Bessel function (NIST DLMF
10.41.4) where the Bessel value is not finite (large shape at small
thresholds); `P_F` that underflows to 0 deep in the tail still has a threshold.
The clutter inverses return dB, `cfar_threshold` a linear threshold on `T`.

Not computed: the detection probability of a target in heavy-tailed clutter
(Abraham §7.5.5) and a CFAR threshold for these backgrounds (Abraham Eq. 8.377);
`cfar_threshold` is the exponential background's.

---

## 6. Target strength

`TS` is the target's contribution to the active budget: how much of what you
put on it comes back, in dB re 1 m².

| Call | Formula | Aspect | Regime |
|---|---|---|---|
| `ts_sphere(radius, *, frequency=None, sound_speed=1500.0)` | `10·log10(a²/4)` | flat | `ka > 10` |
| `ts_convex(radius1, radius2, *, frequency=None, sound_speed=1500.0)` | `10·log10(a₁a₂/4)` | one aspect | `ka > 10` on the smaller radius |
| `ts_ellipsoid(a, b, c, *, frequency=None, sound_speed=1500.0)` | `20·log10(bc/2a)` | viewed along `a` | `ka > 10` on `min(b²/a, c²/a)` — **not on any semi-axis** |
| `ts_cylinder(radius, length, *, frequency, angle_deg=0.0, sound_speed=1500.0)` | `10·log10[(aL²/2λ)·sinc²β·cos²θ]` | **from broadside** | `ka > 1` |
| `ts_plate(width, height, *, frequency, angle_deg=0.0, sound_speed=1500.0)` | `10·log10[(wh/λ)²·sinc²β·cos²θ]` | **from normal incidence** | `k·min(w,h) > 2π`, i.e. both dimensions at least a wavelength |

The split runs down the middle of that table. The first three are
**frequency-flat**: a rigid convex body in the geometric regime returns the same
strength whatever you ping it with, and `ts_ellipsoid` is literally
`ts_convex(b²/a, c²/a)`. Their `frequency` argument is optional and is used
for **nothing but the validity warning** — pass it and you get told when `ka`
has fallen below the geometric regime; omit it and you get the formula with no
check. The last two are finite apertures, so they carry a wavelength and a
radiation pattern.

**That delegation moves `ts_ellipsoid`'s `ka` test off the semi-axes**, and the
table cell says so because the arithmetic a reader does by hand will not match
the one the code does. `ka > 10` is checked on `min(b²/a, c²/a)` — the principal
**radii of curvature** at the tip of the `a` axis, which for anything but a
sphere are nothing like `a`, `b` or `c`. The gap is large and it runs both ways.
Take a needle, `a = 10 m`, `b = c = 1 m`, pinged end-on at 1 kHz in 1500 m/s
water (`k = 4.19 rad/m`): compute `ka` from the semi-axis and you get **41.9**,
comfortably geometric — but the radii of curvature are `b²/a = 0.1 m`, the code
checks **0.42**, and it warns, `ts_ellipsoid: k·a = 0.42 < 10`, the `a` of
that message being the radius of curvature. A factor of 100 between the
reader's number and the code's. Invert the
body — an oblate `a = 1 m`, `b = c = 10 m` — and it reverses: `ka` from the
semi-axis is **4.19** and looks invalid, while the radii of curvature are
`b²/a = 100 m`, the code checks **419**, and no warning fires. The page's own
`ts_ellipsoid(20.0, 4.0, 4.0)` at 5 kHz is a valid call, but not for the reason
`k·a = 419` suggests: its radii of curvature are `0.8 m` and the real check is
`k·0.8 = 16.8`.

This is not a quirk to route around — it is the formula being honest. High-
frequency backscatter from a smooth convex body is set by how sharply the
surface curves where the sound strikes it, not by how large the body is, so
curvature is the quantity that has to clear the geometric threshold. A long thin
target ensonified end-on really is a poor geometric scatterer at 1 kHz, however
long it is. When the warning quotes a `k·a` that matches none of your
semi-axes, the `a` it means is that radius of curvature.

```python
freq = 5000.0
angles = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0])

plate     = sonar.ts_plate(4.0, 2.0, frequency=freq, angle_deg=angles)
cylinder  = sonar.ts_cylinder(1.0, 8.0, frequency=freq, angle_deg=angles)
sphere    = sonar.ts_sphere(2.0, frequency=freq)                    #  0.0 dB
ellipsoid = sonar.ts_ellipsoid(20.0, 4.0, 4.0, frequency=freq)      # −8.0 dB
```

5 kHz, because the geometric forms need `ka ≫ 1` and the 200 Hz channels used
elsewhere on this page do not deliver it. Target strength (dB re 1 m²) against
aspect — the plate's angle from normal incidence, the cylinder's from
broadside:

| Aspect | 0° | 1° | 2° | 3° | 5° | 10° | 20° |
|---|--:|--:|--:|--:|--:|--:|--:|
| plate 4 × 2 m | 28.5 | 25.2 | 5.9 | 15.2 | 9.8 | 4.4 | −9.8 |
| cylinder a = 1 m, L = 8 m | 20.3 | −2.4 | −2.6 | −2.9 | −4.0 | −11.8 | −18.7 |
| sphere a = 2 m | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

A shape that ignores aspect and two beam patterns, and the contrast is the
point. The
**sphere**, radius 2 m, returns 0.0 dB from every direction — the classic
calibration anchor. The **ellipsoid**, 20 × 4 × 4 m viewed end-on, returns
−8.0 dB: five times longer than the sphere is wide, and *quieter*, because
elongation along the line of sight flattens the curvature at the tip and sprays
the energy elsewhere. Size is not target strength.

The **plate**, 4 × 2 m, peaks at 28.5 dB at normal incidence, and the **cylinder**,
a = 1 m and L = 8 m, at 20.3 dB broadside. Both then fall off a cliff. The
null-to-null main lobe is `≈ λ/L` radians for the cylinder — 2.1° at 5 kHz —
and `≈ λ/w` for the plate, 4.3°. Rotate the cylinder three degrees — well past
the first null at 1.07° — and **23 dB** of echo is gone: 20.3 dB broadside
becomes −2.9 dB out on the sidelobes. Land on a null instead and all of it is
gone. **A single `TS` number in a budget is a strong assumption**, and
the aspect-dependent forms exist to tell you how strong.

Both patterns null exactly at end-on, and real bodies do not: end-caps and
edges keep reflecting. Treat the aspect forms as valid near their main lobe
only.

---

## 7. Reverberation

Reverberation is your own transmission coming back off the sea itself — the
boundaries and the volume — and in an active sonar it is usually the background
that matters. Unlike noise, it is *your* signal, which changes the arithmetic
completely ([§8](#8-the-active-budget-end-to-end)).

Both forms use the short-pulse cell-scattering approximation. The cell has
range extent `cτ/2` — half the pulse travel — and the two differ in how it grows:

```
boundary:  RL(r) = SL − 2·TL(r) + S_b + 10·log10(Φ · r   · cτ/2)
volume:    RL(r) = SL − 2·TL(r) + S_v + 10·log10(Ψ · r²  · cτ/2)
```

`Φ` is the equivalent two-way horizontal beamwidth (rad), `Ψ` the equivalent
two-way solid-angle beamwidth (sr). A boundary cell is an annular patch that
grows as `r`; a volume cell is a shell segment that grows as `r²`.

`ranges` is the **slant** range from the sonar to the cell, and with it the
boundary cell is exact at any grazing angle: the annulus is `cτ/(2·cos θ_g)`
wide down-range, but its arc is `Φ·r·cos θ_g`, and the two cosines cancel to
`Φ·r·cτ/2`. A **horizontal** range `x` in its place under-states the cell by
`−10·log₁₀(cos θ_g)` — 1.5 dB at 45° grazing, 0.29 dB at 20.6°, nothing below
10° — and takes the default spherical spreading to the wrong distance, so a
sonar `h` above the boundary passes `np.hypot(x, h)`, as both examples on this
page do.

| Call | |
|---|---|
| `boundary_reverberation(ranges, source_level_dB, scattering_strength_dB, *, pulse_length, horizontal_beamwidth, sound_speed=1500.0, tl_dB=None)` | surface or bottom |
| `volume_reverberation(ranges, source_level_dB, scattering_strength_dB, *, pulse_length, solid_angle_beamwidth, sound_speed=1500.0, tl_dB=None)` | scattering layers |
| `uacpy.acoustics.sum_levels_dB(*levels_dB)` | the components' incoherent (power) sum |

`tl_dB=None` falls back to spherical spreading, `20·log10(r)`. Pass an array or
a callable to use a **modelled** TL instead — the same move as §2, and §8 does
exactly that.

**Which `τ` is `pulse_length`.** The transmit duration `T_p`. Abraham's cell
(§3.5.3, eqs. 3.237-3.238; §2.3.3, eqs. 2.62-2.63) gives the reverberation
level at the hydrophone, before matched filtering, with a down-range extent
`c·T_p/2`; the matched filter's processing gain `10·log10(T_p·W)` is credited
after it (eq. 2.65) — by the `DT` you pass ([§5](#5-detection-theory--where-dt-comes-from)).
Other texts size the cell with the compressed pulse instead (Stergiopoulos,
*Advanced Signal Processing Handbook*, §11.1.2.2: "τ is the effective pulse
length after matched filter processing", about `1/W` for an FM sweep, §8).
That form has already credited the matched filter's gain against the
reverberation, so a `DT` used with it must not credit it again.

### Scattering strength

| Call | |
|---|---|
| `lambert_bottom(grazing_deg, mu_dB=-27.0)` | `S_b = µ_dB + 20·log10(sin θ)`, the **monostatic** case of `S_b = 10·log10(µ sin θ_i sin θ_s)`; Mackenzie's −27 dB; holds below ~45° grazing |
| `chapman_harris_surface(*, frequency, grazing_deg, wind_speed_kn)` | wind-driven sea surface; fitted by Chapman & Harris over 0.4–6.4 kHz, validated by Chapman & Scott over 0.1–6.4 kHz for θ < 80°, though the underlying data are all below 40° grazing |
| `column_scattering_strength(sv_dB, thickness)` | `S_v + 10·log10(h)` — a scattering layer as an equivalent area strength |
| `apl_uw_bottom_backscatter(grazing_deg, frequency, params, *, water_sound_speed=1500.0)` | APL-UW TR 9407 seabed model, 10–100 kHz: interface roughness (Kirchhoff, composite, large) plus sediment volume scattering from the six `BottomParameters` |
| `apl_uw_bottom_loss(grazing_deg, params)` | TR 9407 forward reflection loss, a lossy Rayleigh coefficient; no frequency dependence |
| `apl_uw_surface_backscatter(*, frequency, grazing_deg, wind_speed_kn)` | TR 9407 sea-surface model, 10–100 kHz: bubble layer + Bragg ripples + specular facets, with bubble-layer extinction; wind in **knots** (converted to the report's m/s), warns above the 17 m/s (33 kn) of the strongest wind the report compared with data |
| `BottomParameters.from_sediment(name)` / `.from_grain_size(Mz)` / `.from_geoacoustics(...)` | the six seabed inputs (ρ, ν, δ, σ₂, γ, w₂) from TR 9407 Table 2, its grain-size relations, or measured cp / ρ / attenuation |
| `BottomParameters.from_environment(env, *, range=0.0, method='auto')` / `.from_bottom(seabed, *, water_sound_speed, ...)` | the same six inputs from a uacpy seabed — a fetched `Environment`, a `Bottom` at a range, a `SeabedColumn` or a `BoundaryProperties` — its own cp, ρ and attenuation against the water at the seafloor, its grain size supplying only σ₂ and w₂ (`method='grain-size'`: all six from the grain-size relations) |

`LAMBERT_MU_DB` is exported if you want the constant itself. Any substitute is
bounded above by **−4.97 dB** — `µ = 1/π`, the diffuse-scattering ceiling that
conservation of energy imposes — so Mackenzie's −27 dB sits 22 dB under the
limit, and a value above −5 dB is unphysical rather than merely loud. Both
scattering laws here are **backscatter**; a bistatic geometry needs both the
incident and the scattered grazing angle, and nothing in `uacpy.sonar` takes
two.

```python
ranges = np.linspace(50.0, 8000.0, 700)          # horizontal
slant = np.hypot(ranges, 50.0)   # sonar 50 m off each boundary
grazing = np.rad2deg(np.arctan2(50.0, ranges))

bottom = sonar.boundary_reverberation(
    slant, 210.0, sonar.lambert_bottom(grazing),
    pulse_length=0.02, horizontal_beamwidth=0.15, sound_speed=1500.0)
surface = sonar.boundary_reverberation(
    slant, 210.0,
    sonar.chapman_harris_surface(frequency=5000.0, grazing_deg=grazing,
                                 wind_speed_kn=25.0),
    pulse_length=0.02, horizontal_beamwidth=0.15, sound_speed=1500.0)
volume = sonar.volume_reverberation(
    slant, 210.0, -70.0,
    pulse_length=0.02, solid_angle_beamwidth=0.01, sound_speed=1500.0)

total = uacpy.acoustics.sum_levels_dB(bottom, surface, volume)
background = sonar.noise_background(55.0, 20.0)          # 35.0 dB

fig, ax = uacpy.plot.plot_sonar_budget(
    slant, reverberation_level_dB={'total (incoherent sum)': total,
                                   'surface — Chapman–Harris, 25 kn': surface,
                                   'bottom — Lambert, µ = −27 dB': bottom,
                                   'volume — $S_v$ = −70 dB re 1/m': volume},
    noise_background_dB=background)
```

![Reverberation decay after a ping](figures/sonar_reverberation.png)

A 20 ms ping at 5 kHz, plotted against slant range `r`; the two-way travel
time is `t = 2r/c`, 1.33 s per kilometre at 1500 m/s. The two boundary terms dominate at the start — 135 dB surface
and 128 dB bottom 50 m out (71 m slant), against 95 dB of volume — but they decay **at three
different rates**, and the rates are not empirical. They fall straight out of
the cell geometry:

| Component | at 1 km | at 8 km | decay | why |
|---|--:|--:|--:|---|
| surface — Chapman–Harris, 25 kn | 81.7 dB | 40.6 dB | −45.5 dB/decade | −30 geometry, −15.5 from `S_s(θ)` |
| bottom — Lambert, µ = −27 dB | 70.5 dB | 25.3 dB | −50.0 dB/decade | −30 geometry, −20 from `20·log10(sin θ)` |
| volume — `S_v` = −70 dB re 1/m | 71.8 dB | 53.7 dB | −20.0 dB/decade | −40 spreading, +20 from the `r²` cell |

With spherical spreading, `−2·TL` contributes `−40 dB/decade`. The volume cell
gives `+20` back, leaving `−20`. A boundary cell gives only `+10`, leaving
`−30`, and then the grazing angle falls as `1/r` and drags the scattering
strength down with it — steeply for Lambert, more gently for Chapman–Harris.

**Every rate in that table is conditioned on spherical spreading and on a
single grazing angle**, which is what `tl_dB=None` and the direct-path angle
give you: the cell form assumes that the waves incident on the boundary arrive
at a single angle (Abraham, *Underwater Acoustic Signal Processing*, §3.5.3,
Eq. 3.237). A waveguide changes them: in a shallow-water mode-stripping region
where `TL = 15·log₁₀ r`, boundary reverberation decays at 20 dB/decade rather
than 30 (§3.5.3, with `S_b` held constant). And Zhou and Harrison show that
under Lambert's rule the echo and the reverberation both decay at `30·log₁₀ r`
at ranges large compared with the water depth, so the signal-to-reverberation
ratio **stops changing with range altogether** (Abraham §3.5.4). Passing
`tl_dB=` a modelled TL, as [§8](#8-the-active-budget-end-to-end) does, replaces
the spreading but not the angle: `S_b` is read at the one angle you pass.
On §8's 100 m guide the direct-path Lambert term falls 20 dB/decade while the
modelled TL at the seabed stays within 3 dB of the TL to the target, so
`EL − RL` climbs from 13.1 dB at 3 km to 29.1 dB at 30 km — 16 dB/decade where
Zhou and Harrison find none. Past a few water depths, read the single-angle
curve as outside its assumption; [OASS](../models/oases.md#2-the-six-sub-models)
models reverberation in the waveguide itself (example 39).

So the ordering **inverts with range**. Volume overtakes bottom at 906 m and
surface at 2.46 km, and by 8 km the total is within 0.22 dB of the volume
term alone: the two boundary components have stopped mattering. Bottom
reverberation crosses below the `NL − DI` line at 5.13 km (6.84 s) — past that
it is quieter than the ambient noise and there is no point modelling it.

The practical reading: **boundary reverberation is a near-field problem, volume
reverberation is a far-field one.** Which one you must fight depends on how far
out your target is.

### The high-frequency boundary models

Lambert and Chapman–Harris are the low-frequency laws, and at the
frequencies a modem or an imaging sonar uses they are read far outside what
they were fitted on: Chapman–Harris stops at 6.4 kHz, and Lambert returns the
same number at 40 kHz as at 500 Hz for every seabed. The APL-UW *High-Frequency
Ocean Environmental Acoustic Models Handbook* (TR 9407) is the reference for
10–100 kHz, and both of its boundary models are here as
`apl_uw_bottom_backscatter` and `apl_uw_surface_backscatter`, with the seabed's
forward loss as `apl_uw_bottom_loss`.

```python
grazing = np.linspace(1.0, 90.0, 180)
params = sonar.BottomParameters.from_sediment(name)
uacpy.plot.plot_scattering_strength(
    grazing, sonar.apl_uw_bottom_backscatter(grazing, 30e3, params),
    ax=ax_b, label=f'APL-UW {name}', ls=style, color='C1')
uacpy.plot.plot_scattering_strength(
    grazing, sonar.apl_uw_surface_backscatter(frequency=25e3, grazing_deg=grazing,
                                              wind_speed_kn=wind_kn),
    ax=ax_s, label=f'APL-UW {wind_kn:g} kn', ls=style, color='C0')
```

![The APL-UW boundary models beside the low-frequency laws](figures/sonar_boundary_scattering.png)

The seabed model takes the six inputs of the handbook's Table 1 as a
`BottomParameters`: density ratio ρ, sound-speed ratio ν, loss parameter δ,
volume parameter σ₂, and the relief spectrum's exponent γ and strength w₂.
`from_sediment('medium sand')` reads them off Table 2, `from_grain_size(1.5)`
evaluates the handbook's grain-size relations (the two agree to the table's
printed digits; Table 2 itself is `sonar.APL_UW_SEDIMENTS`, a ready
`BottomParameters` for rock and cobble and the grain size `Mz` for every other
row), and `from_geoacoustics(...)` takes measured cp, ρ and
attenuation and infers the grain size from the sound-speed ratio for the two
the geoacoustics cannot give. A seabed you already hold goes in directly:
`from_environment(env)` reads `env.bottom` (at `range=`, nearest column, top
layer of a layered column) against the water sound speed the environment has
at that seafloor and its `water_density`, and `from_bottom(seabed,
water_sound_speed=...)` does the same for a bare `Bottom`, `SeabedColumn` or
`BoundaryProperties`. Both read ρ, ν and δ off the seabed's own cp, ρ and
attenuation — the numbers the propagation models read, a preset's table values
or the ones `fetch_environment` converted a grain size to — and take only σ₂
and w₂ from its `grain_size_phi` (from the grain size its sound-speed ratio
implies when it carries none). `method='grain-size'` takes all six from the
handbook's grain-size relations instead, and the two differ wherever the
seabed's geoacoustics are not those relations: the `'silt'` preset (ν = 1.050,
ρ = 1.70) loses 2.1 dB at 10° grazing, where the relations make its grain size
a slow seabed (ν = 0.989, ρ = 1.149) that loses 19.3 dB. The handbook's ρ(Mz)
and ν(Mz) are effective values tuned to reflection and backscattering data
rather than predictors of geoacoustic properties (Jackson & Richardson, 2007,
*High-Frequency Seafloor Acoustics*, §11.2.1), which is why
`method='grain-size'` stays available for work that follows the handbook model
as published. Fetching the
site under `bottom_model='apl-uw'` makes the propagation model's seabed and
the scattering model's the same handbook relations:

```python
env = uacpy.data.fetch_environment((43.2, 7.5), bottom_sources='auto',
                                   bottom_model='apl-uw')
params = sonar.BottomParameters.from_environment(env)
bs_dB = sonar.apl_uw_bottom_backscatter(grazing, 30e3, params)
```

What the model buys over Lambert is sediment and
frequency dependence: at 20° grazing and 30 kHz it puts rock at −15 dB, sandy
gravel at −22 dB, medium sand at −28 dB and silty clay at −32 dB, where
Lambert's one curve says −36 dB for all of them; and medium sand rises from
−31 dB at 10 kHz to −24 dB at 100 kHz. The implementation reproduces the
handbook's Table 3 to 0.6 dB worst case over twelve columns and fifteen
angles (0.35 dB on sand and silt) at the handbook's own 1528 m/s water
(`sonar.TABLE_WATER_SOUND_SPEED`, pass it as `water_sound_speed=`). Near
vertical it evaluates the Kirchhoff integral itself (Jackson, Winebrenner &
Ishimaru 1986), which the handbook says "must be integrated numerically or
otherwise approximated" (TR 9407 p. IV-27) and approximates by its Eq. 37: at
the `γ = 3.25` of every table row the integral sits 3.6 dB above Eq. 37 at
vertical, the level Table 3 prints, and at a measured `spectral_exponent` it
follows the integral (Eq. 37 is exact only at `γ = 3`).
The handbook's own uncertainty is about 3 dB for characterised sand and silt
and 10 dB for rock and gravel. `apl_uw_bottom_loss` is the package's fluid
reflection loss in the handbook's ratios: the same number as
`uacpy.acoustics.reflection_coeff` with sound speed ν·c_w, density ρ·ρ_w and
attenuation 40π·log₁₀(e)·δ dB/λ.

The surface model's inputs are wind speed in knots and frequency (the
handbook's fits are in m/s and take it converted). Bubble scattering dominates
below about 60° and saturates above about 8 m/s (16 kn), which is why the 16
and 30 kn curves sit within a few dB of each other while the 6 kn one is
20 dB down at 30°; the specular facets take over near vertical, where every
wind ends between +3 and +8 dB. Chapman–Harris at the same 16 kn, read at
25 kHz, far above its band, lands within 1 dB of the model at 30° and 5.5 dB below it at
10°, the region where the bubbles carry the model. The handbook quotes ±4 dB
above 8 m/s (16 kn) and ±5 dB below, and recommends running a ±1 m/s (2 kn)
spread about the measured wind.

Two handbook cautions carry over. Its forward-loss model treats the interface
as flat, so on gravel and rock it reports very little loss because the energy
leaves the specular direction by scattering rather than absorption; and for
soft bottoms the backscatter is set mostly by σ₂, which is an empirical fit
that varies an order of magnitude between sites of the same name — the
handbook's advice is to fit it to any backscatter data you have.

**Is the boundary rough at this frequency?** Three small functions answer it
before any scattering run: `sonar.rayleigh_parameter(frequency, rms_roughness,
grazing_deg)` is the RMS phase deviation `P = 2kσ sin θ` (JKPS §1.7, their Γ),
smooth for `P ≪ 1`; `sonar.coherent_reflection_factor(...)` is the
`exp(−P²/2)` the coherent reflection is multiplied by (JKPS Eq. 1.79), a
small-roughness result; and `sonar.perturbative_grazing_limit(frequency,
rms_roughness)` is the steepest grazing angle where `P = 1`, the part of a
full-field run's angle spectrum a small-roughness model (OASS, OASSP) covers.

---

## 8. The active budget, end to end

This is the section where everything meets: a modelled TL field from §2, a `TS`
from §6, a reverberation curve from §7, and a `DT` from §5.

```python
DT_ACTIVE = sonar.detection_threshold_energy(
    0.5, 1e-4, bandwidth=100.0, integration_time=0.5)      # −2.05 dB
ACTIVE_SL, ACTIVE_NL, DIRECTIVITY = 170.0, 60.0, 15.0
PULSE_LENGTH, BEAMWIDTH, SONAR_HEIGHT = 0.5, 0.3, 75.0

env, source, _ = shallow_water()
source.source_level_dB = ACTIVE_SL       # the projector's level, carried by tl_field
receiver = uacpy.Receiver(depths=np.linspace(1.0, 99.0, 60),
                          ranges=np.linspace(200.0, 30_000.0, 300))
tl_field = Kraken().run(env, source, receiver, run_mode=RunMode.INCOHERENT_TL)
ranges = receiver.ranges
tl = tl_field.at(depth=60.0).data
tl_bottom = tl_field.at(depth=99.0).data

ts = sonar.ts_cylinder(2.0, 8.0, frequency=200.0)            # 9.3 dB
el = sonar.echo_level(ACTIVE_SL, tl, ts)
nl_di = sonar.noise_background(ACTIVE_NL, DIRECTIVITY)          # 45.0 dB

grazing = np.rad2deg(np.arctan2(SONAR_HEIGHT, ranges))
rl = sonar.boundary_reverberation(
    np.hypot(ranges, SONAR_HEIGHT), ACTIVE_SL, sonar.lambert_bottom(grazing),
    pulse_length=PULSE_LENGTH, horizontal_beamwidth=BEAMWIDTH,
    tl_dB=tl_bottom)

budget = dict(target_strength_dB=ts, noise_level_dB=ACTIVE_NL,
              directivity_index_dB=DIRECTIVITY,
              detection_threshold_dB=DT_ACTIVE)
se_noise = sonar.active_signal_excess_field(tl_field, **budget)
se_both = sonar.active_signal_excess_field(tl_field, reverberation_level_dB=rl,
                                           **budget)

fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=True)
uacpy.plot.plot_sonar_budget(ranges, echo_level_dB=el, reverberation_level_dB=rl,
                             noise_background_dB=nl_di, ax=axes[0])
uacpy.plot.compare([se_noise.at(depth=60.0), se_both.at(depth=60.0)],
                   ['noise only', 'noise + reverberation'], ax=axes[1])
```

Note `tl_dB=tl_bottom` on the reverberation call: the scattering patch is on the
seabed, so its two-way loss is the modelled TL **at the seabed**, not spherical
spreading and not the TL to the target at 60 m. And the grazing angle falls as
the range grows, because the sonar sits 75 m above the bottom — which is also
why the cell is sized on the slant range `np.hypot(ranges, SONAR_HEIGHT)`: the
TL field's range axis is horizontal, and at 200 m that is 0.29 dB of cell
([§7](#7-reverberation)).

The `TS` is the weak number here. `ka = 1.7` at 200 Hz on a 2 m radius: above
`ts_cylinder`'s stated `ka > 1` floor, so it does not warn, but far from the
`ka ≫ 1` the geometric forms need ([§6](#6-target-strength)). Read 9.3 dB as an
order of magnitude, not a measurement: it shifts `EL` and both `SE` curves
bodily, and with them every range quoted below, while leaving their shape and
the reverberation crossover untouched.

![The active sonar equation, term by term](figures/sonar_active_budget.png)

**Top — the echo against its two backgrounds.** `EL` and `RL` are on top of each
other at 200 m — 92.8 and 93.5 dB — and separate as they go out, because `RL`
decays faster (§7). `NL − DI` is flat at 45 dB. The shaded band marks where
reverberation is the louder background: inside 4.19 km. `EL` crosses the noise
floor at 12.2 km, and detection survives 1.6 km past that, out to 13.8 km,
because `DT_ACTIVE` is −2.05 dB: the integration gain of §5 is a credit that
buys margin *below* the noise floor.

**Bottom — what that does to signal excess.** The range cuts at 60 m of the two
signal-excess fields, drawn on one axes by `compare`. Without reverberation
(blue), `SE` starts at 49.9 dB and falls monotonically. With it (orange), `SE`
at 200 m is
48.5 dB lower — **1.4 dB** of margin instead of 50 — and then it *rises* with
range to a peak of 14.5 dB at 3.5 km before rejoining the noise-limited curve.
Both curves reach `SE = 0` at **the same 13.8 km**, to within 10 m (13.840 km
without reverberation, 13.831 km with it).

The rise is the single-angle cell form of [§7](#7-reverberation) at work:
`S_b` is read at the direct-path grazing angle, which keeps falling with range.
Past a few water depths (100 m here) a waveguide's signal-to-reverberation
ratio stops changing with range (Zhou and Harrison, in Abraham §3.5.4), so the
reverberation figures of this section beyond the first kilometres carry that
approximation; [OASS](../models/oases.md#2-the-six-sub-models) (example 39)
models the reverberation of the waveguide itself.

That is the whole lesson of reverberation-limited operation, and it survives
inspection of the equations:

```
SE_reverb-limited = (SL − 2·TL + TS) − (SL − 2·TL_b + S_b + 10·log10(cell)) − DT
```

**`SL` cancels exactly.** Inside the shaded zone, turning the projector up raises
the echo and the reverberation by identical amounts, and buys precisely nothing
(Abraham §8.7.2.1, confirming the sonar-equation analysis of §2.3.3).
The knobs that do work there are the ones that shrink the scattering cell — a
narrower beam, and above all more **bandwidth** — or a receiver that resolves the
target's Doppler away from the reverberation. Bandwidth is the first lever:
pulse duration by itself does nothing, and for a CW pulse the only way to buy
bandwidth is to shorten it, `W = 1/T_p`, which is why the advice is usually
phrased as "shorten the pulse". An FM sweep breaks that link and gives separate
control of the two: an LFM pulse's reverberation support is set by its
bandwidth, about `1/W`, not by its duration, while its Doppler shift stays
small against `W` (Abraham §8.7.2.2, Fig. 8.31). Outside the zone the sonar is
noise-limited, `SL` works normally again, and that is where the detection range
is actually set.

The field-grid counterpart of the same call is `active_signal_excess_field`,
which takes the whole TL `Field` and accepts `reverberation_level_dB` as either a
scalar or a 1-D per-range array matching the field's `'range'` axis. A per-range
`RL` is applied to every depth row: each cell compares the echo of a target at
that depth with the reverberation the sonar receives at that range, so the
`RL` curve's own structure shows as vertical bands across the map.

---

## 9. Matched-field processing

The sonar equation asks *whether* you can detect. MFP asks **where the source
is**, and answers with range and depth at once by using the multipath structure
rather than fighting it.

A **replica** is the ocean's Green's function — the pressure a point source at a
hypothesised position would produce — sampled at the array elements. Scan the
replicas across a candidate grid, correlate each against the measured
cross-spectral density matrix, and the peak of the resulting **ambiguity
surface** is the localisation estimate.

| Call | Gives |
|---|---|
| `synthesize_replica(modes, *, source_depth, ranges, array_depths)` | one replica, `(N, R)` |
| `replica_bank(modes, *, array_depths, candidate_depths, candidate_ranges)` | a one-frequency `Replicas` from Kraken modes: `candidates={'depth', 'range'}`, `replicas` `(1, n_z, n_r, N)` |
| `replica_bank_from_field(field, *, array_depths=None)` | a one-frequency `Replicas` from any coherent `Field` |
| `csdm(snapshots, *, diagonal_loading=0.0)` | `(N, N)` from `(N, L)` complex snapshots, `K = (1/L) Σ d dᴴ` (JKPS §10.3.2.1), plus `diagonal_loading · tr(K)/N` on the diagonal when set |
| `bartlett(covariance, replicas)` | `P_B = eᴴKe / (eᴴe · tr K)` (`K` = `covariance`), in `[0, 1]`, as an ambiguity `Field` on the candidates: `kind='ambiguity'` in dB re its peak, `.max()` the estimate, its coordinates in `.pinned` (and its repr), `.reference` the peak `P_B` itself |
| `mvdr(covariance, replicas, *, diagonal_loading=1e-2)` | `P_MV = 1 / (eᴴK⁻¹e)`, max scaled to 1, as the same kind of Field |

A bank carries the `model`, `backend` and engine (`model_source`) of the modes
or field it was built from, and both processors hand them to their surface, so
`surface.plot()` credits the engine that computed the replicas.

`replica_bank` evaluates the Kraken far-field modal sum directly, so the
eigenpairs are computed once and every grid point is a cheap analytic re-sum. It
models a **vertical line array**: every element shares the candidate range. Both
processors unit-normalise each replica, so the omitted global source scalar
divides out.

The two processors are `uacpy.acoustic_signal.bartlett` /
`mvdr` over the replicas' rows, with `normalize='trace'` / `'max'`: call those
for the linear surface as an array, and
`uacpy.sonar.ambiguity_field(surface, candidates, *, reference_unit)` to
turn one into the same Field. The Field keeps the peak power it is relative
to as `reference` (in `reference_unit`), so
`field.reference * 10**(field.data / 10)` is the linear surface again.

### Bartlett vs MVDR, matched and mismatched

```python
ARRAY_DEPTHS = np.linspace(5.0, 95.0, 16)       # 16-element vertical array
TRUE_DEPTH, TRUE_RANGE = 62.0, 3200.0
CAND_DEPTHS = np.linspace(5.0, 95.0, 181)
CAND_RANGES = np.linspace(500.0, 5000.0, 226)

env, source, _ = shallow_water()      # §3's channel, where the data come from


def simulated_csdm(modes, snr_dB=10.0, n_snapshots=50, seed=0):
    # The source at the true position, random phase per snapshot, noise
    e = sonar.synthesize_replica(modes, source_depth=TRUE_DEPTH,
                                 ranges=TRUE_RANGE, array_depths=ARRAY_DEPTHS)
    rng = np.random.default_rng(seed)
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, n_snapshots))
    n_power = np.mean(np.abs(e) ** 2) / 10.0 ** (snr_dB / 10.0)
    noise = np.sqrt(n_power / 2.0) * (
        rng.standard_normal((ARRAY_DEPTHS.size, n_snapshots))
        + 1j * rng.standard_normal((ARRAY_DEPTHS.size, n_snapshots)))
    return sonar.csdm(e[:, None] * phases + noise)

modes = Kraken().compute_modes(env, source)                  # 14 modes
bank = sonar.replica_bank(modes, array_depths=ARRAY_DEPTHS,
                          candidate_depths=CAND_DEPTHS,
                          candidate_ranges=CAND_RANGES)

# The data come from a channel that is really 102 m deep; the bank is built
# for the 100 m on the chart.
true_env = uacpy.Environment(
    name='The ocean, 2 m deeper than charted',
    bathymetry=102.0,
    ssp=[(0.0, 1500.0), (30.0, 1495.0), (102.0, 1490.0)],
    bottom=uacpy.BoundaryProperties(sound_speed=1650.0, density=1.8,
                                    attenuation=0.6),
)
k_matched = simulated_csdm(modes)
k_mismatched = simulated_csdm(Kraken().compute_modes(true_env, source))

sonar.bartlett(k_matched, bank)
sonar.mvdr(k_matched, bank, diagonal_loading=1e-3)
sonar.bartlett(k_mismatched, bank)
sonar.mvdr(k_mismatched, bank, diagonal_loading=1e-3)
```

`simulated_csdm` is the data simulator the figure script uses, a handful of
lines of `uacpy.sonar` plus numpy: `synthesize_replica` at the true position, 50
snapshots given random phase, complex Gaussian noise added at 10 dB SNR, and
`csdm()` over the result. It takes a `Modes` set, so passing a *perturbed*
environment's modes is how the mismatch below is staged — the data come from one
ocean, the replicas from another.

![Matched-field ambiguity surfaces](figures/sonar_matched_field.png)

Four surfaces on one −20 dB colour scale — each is
`plot_matched_field(surface, …)`, which is in
dB **re its own peak**, so the bar reads the same on all four — with the true
source under uacpy's red star and each processor's own peak under a black
cross.

| | Bartlett | MVDR, `diagonal_loading=1e-3` |
|---|---|---|
| matched — estimate | (62 m, 3.20 km) — **exact** | (62 m, 3.20 km) — **exact** |
| matched — median level below peak | −10.5 dB | **−21.8 dB** |
| 2 m mismatch — estimate | (61 m, 3.08 km) | (60.5 m, 3.08 km) |
| 2 m mismatch — median level below peak | −10.4 dB | −13.6 dB |

Both processors find the source exactly when the replicas match the water. What
separates them is everything that is *not* the source. Matched Bartlett is a
mottled field of sidelobes sitting about 10 dB down — it is the matched filter,
robust and broad-lobed, and it never claimed to suppress anything. Matched MVDR
is almost black: its median cell is 21.8 dB below the peak, past the figure's
colour floor, which is why the panel reads as empty space around a single point.
That contrast is the entire reason to pay for the inverse.

Now chart the water 2 m too shallow. **Bartlett barely notices**: its estimate
slips to (61 m, 3.08 km) — one metre and 120 m of range — and its background
does not move at all, still 10.4 dB down. **MVDR loses the thing you bought it
for**: the surface lifts from −21.8 dB to −13.6 dB, over 8 dB of suppression
gone, and the panel turns from black to uniform mottled green with the peak
barely distinguishable from the clutter. It still points roughly the right way,
but it no longer speaks with authority.

That is the MFP trade in one figure, and it is why `diagonal_loading` exists: raising it
flattens MVDR toward Bartlett, trading resolution for robustness. Loading is
also **required** when `K` is rank-deficient — a single snapshot, for instance.

### Replicas from any model

`replica_bank` needs Kraken modes. `replica_bank_from_field` needs only a
coherent pressure `Field`, from whatever produced it — a replica is a Green's
function, and modes, a ray sum and a PE march are three ways of evaluating the
same one.

```python
# One Bellhop run fills the whole bank: candidate depths are the source depths,
# array elements are the receivers, candidate ranges are the range axis. The
# run returns one Field over source_depth.
swept = uacpy.Source(depths=CAND_DEPTHS, frequencies=200.0)
array = uacpy.Receiver(depths=ARRAY_DEPTHS, ranges=CAND_RANGES)
field = Bellhop(n_beams=4000).run(env, swept, array,
                                  run_mode=RunMode.COHERENT_TL)
ray_bank = sonar.replica_bank_from_field(field, array_depths=ARRAY_DEPTHS)
```

![Bartlett from two replica engines](figures/sonar_replica_banks.png)

The same measured CSDM — synthesised from Kraken modes — processed against two
independently built banks. **Both localise the source exactly**, (62 m, 3.20 km).

The peak heights differ, and both are informative (each is the surface's
`reference`, the peak Bartlett power its dB values are relative to). The Kraken
bank reaches **0.92**, which is the ceiling rather than a good score: Bartlett normalises by
`tr K`, so at 10 dB SNR on 16 elements a perfectly matched replica tops out
around `(10 + 1/16)/11 = 0.915`, and the observed 0.92 is that value within
finite-snapshot scatter. Read it as a sanity check on the wiring — a matched
bank against its own data has nowhere higher to go. The Bellhop bank reaches
**0.79** — a completely different numerical method, agreeing to a normalised
correlation of 0.79 with data it never saw, and putting its peak on the same
cell. Its surface carries finer-scale mottling, the ray fan's signature rather
than the modal sum's.

The trick is in how the carriers are used: the candidate depths become the
**source** depths and the array elements become the **receivers**, which is
carrier geometry standing on its head relative to a normal TL run — see
[source and receiver](source-receiver.md).

`replica_bank_from_field` accepts a `Field` whose axes are a subset of
`{source_depth, depth, range}` — a multi-depth [Bellhop](../models/bellhop.md)
run returns exactly that. `depth` is the array axis and becomes the element axis, last; the
remaining axes become the candidates, in order, with the field's
`source_depth` named `'depth'`. Pass `array_depths=` and the depth
axis is checked against it rather than trusted.

Two things it will not do for you. It requires `kind='pressure'` — **coherent**
complex pressure, not TL — so slice a broadband field to one frequency first
with `field.at(frequency=…)`; **uacpy's** MFP is single-frequency. Broadband
MFP is standard in the literature — coherent and incoherent multi-frequency
Bartlett both exist, and both are markedly more robust to mismatch — but
neither is implemented here: loop over frequencies and combine the surfaces
yourself. And every source depth shares identical depth and range axes —
one `Field` cannot hold any other — because two sources on different grids
would make a bank with an undefined candidate axis and mislocalise silently.

**A cheaper construction by reciprocity.** When the array has fewer elements
than the candidate-depth grid has points — 16 against 181 here — put the source
at each *element* depth and the receivers over the whole candidate grid. That is
one run per element instead of one per candidate depth, and
`p(z_a; z_s, r) = p(z_s; z_a, r)` makes the resulting bank the same one.

**A caveat that comes with the freedom.** Opening MFP to range-dependent ray and
PE replicas invites exactly the regime where MVDR's mismatch sensitivity is
worst. The 2 m error above is trivial compared to what a real range-dependent
environment gets wrong. Start with Bartlett; reach for MVDR when you have
earned confidence in the environment.

[OASES/OASN](../models/oases.md) is the other route to replicas, when you want
them computed by a full elastic model; it produces `Covariance` and `Replicas`
result types with their own `.bartlett()` / `.mvdr()` methods. See
[results](results.md#covariance-and-replicas).

---

## 10. Gotchas

**Band references must match.** `SL`, `NL` and `RL` all spectral, or all band
levels. A mixed pair is a `10·log10(w)` error — 20 dB at 100 Hz — and nothing in
the code can detect it, because decibels do not carry units.
[§1](#the-band-reference-rule) has the rule.

**`DI` never applies against `RL`.** It is applied to `NL` only. If you find
yourself subtracting array gain from a reverberation level, the beamwidth is
already accounting for it in the scattering cell.

**A signal-excess `Field` reports `kind='signal_excess'`, `unit='dB'`.** It
is tagged rather than derived, because signal excess is neither pressure nor a
loss — see [results](results.md#2-field--one-container-described-on-three-axes).
That tag is what keeps `.max()` reporting the *best* cell: transmission loss
is the one quantity where less is louder, and signal excess must not inherit
that inversion. `se.sonar_budget` carries the term-by-term budget
(`SonarBudget.to_dict()`).
`transition_probability_field` likewise returns
`kind='probability_of_detection'`, `unit='1'` — dimensionless, not dB.

**`detection_ranges` returns `inf` and `nan`, not exceptions.** `np.inf`
whenever `SE ≥ 0` at the last sampled range *with data* — the outermost
crossing lies beyond the grid, and any finite number there would be the grid's
own edge, moving with `receiver.ranges` — and `np.nan` when `SE` is negative
everywhere. Guard with `np.isfinite` before formatting. When `SE` went negative
inside the grid before recovering at the far edge, the `inf` comes with a
`NumericsWarning` naming that shadow zone. "The last range with data" is the
test, not `ranges[-1]`: no-data cells are masked first, so a far-edge recovery
on a 20 km grid with three trailing no-data cells returns `inf`, and the
warning quotes `17000 m` as the outermost range the model filled. [§3](#3-figure-of-merit-and-detection-range) measures one such case
at 60 km where the answer is 99 km, and covers a `(depth, range)` map,
where each depth row masks its own no-data cells.

**`detection_ranges` takes the *outermost* crossing.** That is deliberate: a
convergence zone giving `+, −, +` is genuinely detectable at the far lobe, and
reporting the first crossing would hide it. The consequence is that a **coherent**
TL cut, which crosses the FOM line at every interference null, will report a
range far beyond the last reliable one. Budgets want `INCOHERENT_TL`.

**An incoherent ray field has crossings of its own.** Bellhop's default hat
beams keep a caustic's ray-theoretic singularity
([Bellhop §1](../models/bellhop.md)); it is Gaussian beam tracing that removes
"the caustic spike which occurred with standard ray tracing" (Jensen et al.,
*Computational Ocean Acoustics*, §3.5.2). On a 100 m sandy shelf at 1 kHz,
source 7 m, receiver 90 m and a 74.2 dB FOM, a default `Bellhop()`
`INCOHERENT_TL` budget crosses the FOM line in seven annuli, the outer ones
0.1 km wide or less, and reports **35.0 km**; Kraken's incoherent TL gives
**15.4 km** in one annulus. Beyond 5 km Bellhop's TL sits +0.3 dB from
Kraken's on median (1.1 dB median |ΔTL|), but the 35.0 km crossing sits on a
spike 11.2 dB below Kraken's TL. Before quoting
the outermost range of a ray model, look at
`detection_annuli(ranges, signal_excess_dB=se)` (or `crossing='first'`), or
take the budget's TL from a mode or wavenumber model or band-averaged
(`broadband_loss`). `beam_type='B'` is not the cure: it reports 21.8 km
there, and its `πλ` floor biases a shallow duct (Bellhop §1).

**And `compute_field` is the coherent one.** `Model.compute_field(...)` — and the
default `Model.run(...)` — is `RunMode.COHERENT_TL`, so the warning above lands
squarely on the shortest path into the package. On the deep-water budget of
[§2](#2-signal-excess-over-a-modelled-tl-field) at 2731 m receiver depth, the
same 60 km field gives **45.9 km** coherent against **31.7 km** incoherent: 45 %
too far, from one keyword. Pass `run_mode=RunMode.INCOHERENT_TL` whenever the
answer you want is a detection range rather than an interference pattern.
`passive_signal_excess_field` and `active_signal_excess_field` warn when handed
a field whose `Field.coherent` is `True` — coherent pressure, its `to_dB()`, or
a `COHERENT_TL` run's real-dB TL; `Field.broadband_loss()` is not coherent and
passes without it. Filter the warning when the coherent field is what you
intend.

**The `*_field` budgets read `Field.kind`.** The TL argument must be a
propagation loss (a model run, or `Field.broadband_loss()`): a received
`'level'` field (already SL − TL), a `'signal_excess'` field (the budget's own
output), a `'reverberation'` loss or any other kind but `'pressure'` is refused
by name (`field.not_pressure`), since each is a dB grid that would otherwise
pass for TL. `transition_probability_field`, and the two
plotters `plot_signal_excess` / `plot_detection_probability`, likewise take only
the kind their builder tags.

**`sigma_dB` has no default.** `transition_probability_field` requires it,
because it is a claim about the channel. Dyer's saturated-multipath value is
5.6 dB (Abraham §2.3.7.1); another channel takes its own measured value.

**Frequency on the flat TS forms is a checker, not a parameter.**
`ts_sphere`, `ts_convex` and `ts_ellipsoid` return the same number whatever you
pass; `frequency` only enables the `ka > 10` warning. Omit it and you lose
the warning, not accuracy. The `a` in that `ka` is a **radius of curvature**,
which is the radius only for `ts_sphere`: `ts_convex` tests the smaller of the
two you passed, and `ts_ellipsoid` tests `min(b²/a, c²/a)`, which can sit a
factor of 100 either side of the semi-axis you would have used —
[§6](#6-target-strength) works both directions through.

**The TS aspect patterns null at end-on; real targets do not.** `ts_cylinder`
and `ts_plate` are valid near broadside / normal incidence. Real end-caps and
edges keep reflecting where these go to `−inf`.

**Reverberation ordering inverts with range.** Boundary components decay at
45–50 dB/decade, volume at 20. Whichever dominates at 1 km probably does not at
8 km.

**Raising `SL` does nothing when reverberation-limited.** It cancels out of the
signal excess exactly. Buy bandwidth or narrow the beam instead — and note that
the waveform reaches `boundary_reverberation` and `volume_reverberation` only as
`pulse_length`, with no bandwidth parameter, so they describe a CW ping; an FM
sweep's separation of bandwidth from duration is not represented.

**uacpy's MFP is single-frequency.** Slice a broadband field with
`.at(frequency=…)` before building a bank, and use complex pressure — a TL
field has no phase to correlate. Broadband MFP exists in the literature; it is
not implemented here.

**MVDR's `diagonal_loading` is a robustness knob, not a tuning nuisance.** Small values
give sharp Capon peaks and collapse under mismatch; larger values approach
Bartlett. The default is `1e-2` (uacpy guidance: Stergiopoulos §4.2.3 says only to "add some
small quantity to the diagonal", and JKPS §10.3.4.1 sets the loading from an allowed white-noise-gain
drop, "3-dB down … trial and error"), the same for `Covariance.mvdr`; this page's figures use `1e-3`
to make the mismatch behaviour visible.

---

## 11. References

- Urick, R. J., *Principles of Underwater Sound*, 3rd ed., 1983 — Ch. 2 for the
  sonar equations and the table of parameters this module's signs follow, Ch. 8
  for reverberation and scattering strength, Table 9.1 for target strength,
  Ch. 12 for detection and the `P_D` transition curve (Fig. 12.10).
- Abraham, D. A., *Underwater Acoustic Signal Processing*, Springer — §2.3.5 for
  the `DT` vs `DT_Hz` distinction, §3.4 for the geometric target-strength forms
  and their `ka` bounds, §3.5.3-§3.5.4 for the single-angle boundary
  reverberation form (Eq. 3.237) and the signal-to-reverberation ratio in a
  waveguide (after Zhou and Harrison), §9.2 for the incoherent energy detector.
- Abraham (continued) — §7.5 for the signal models of the square-law detector
  (Eqs. 7.206–7.231), Eqs. 7.144–7.151 and 7.179 (pp.438–453) for the clutter
  tails, §8.6 for CFAR normalisers (Eqs. 8.336–8.376), and §2.3.5.2
  for Hmam's closed-form inverse of the deterministic detection curve, as Abraham
  prints it, the oracle `square_law_snr` is checked against. Barkat, M., *Signal
  Detection and Estimation* — §11.3, the cell-averaging CFAR (Eqs. 11.17–11.19).
  Hodges, R. P., *Underwater Acoustics: Analysis, Design and Performance of
  Sonar* — §13.1.3.4, the split-window normaliser.
- Etter, P. C., *Underwater Acoustic Modeling and Simulation* — Tables 11.1 and
  11.2 for the sonar parameters and their combinations, Ch. 9 and §10.3 for scattering and
  reverberation, §11.5.7.1 for matched-field processing.
- Chapman, R. P. & Harris, J. H., "Surface backscattering strengths measured
  with explosive sound sources", *JASA* 34, 1592–1597, 1962 — the empirical fit,
  from octave-band measurements between 0.4 and 6.4 kHz.
- Chapman, R. P. & Scott, H. D., "Surface backscattering strengths measured over
  an extended range of frequencies and grazing angles", *JASA* 36, 1735–1737,
  1964 — validation of that fit down to 0.1 kHz, for grazing angles below 80°.
- Mackenzie, K. V., "Bottom reverberation for 530- and 1030-cps sound in deep
  water", *JASA* 33(11), 1498–1504, 1961 — the −27 dB Lambert coefficient.
- APL-UW, *High-Frequency Ocean Environmental Acoustic Models Handbook*,
  Technical Report APL-UW TR 9407, 1994 — Section II.B for the sea-surface
  backscattering model (bubbles, Bragg ripples, facets; Eqs. 1–16), Section IV
  for the seabed forward-loss (Eqs. 29–33) and backscattering (Eqs. 34–66)
  models, Tables 1–3 for their inputs and reference values. Mourad, P. D. &
  Jackson, D. R., "High frequency sonar equation models for bottom backscatter and
  forward loss", *Oceans '89*, 1168–1175, 1989, and Jackson, Winebrenner & Ishimaru, "Application of the composite
  roughness model to high-frequency bottom backscattering", *JASA* 79, 1410–1422,
  1986 — the basis of the seabed model; McDaniel, S. T., "Sea surface
  reverberation: a review", *JASA* 94, 1905–1922, 1993 — of the surface one.
- Albersheim, W. J., "A closed-form approximation to Robertson's detection
  characteristics", *Proc. IEEE* 69(7), 839, 1981; Tufts, D. W. & Cann, A. J.,
  "On Albersheim's detection equation", *IEEE Trans. AES* 19(4), 643–646, 1983 —
  the accuracy bounds as Abraham §2.3.5.2 quotes them; Richards, M. A.,
  "Alternative Forms of Albersheim's Equation" (2014), the form and envelope
  `albersheim_snr` implements.
- Baggeroer, A. B., Kuperman, W. A. & Mikhalevsky, P. N., "An overview of
  matched field methods in ocean acoustics", *IEEE J. Ocean. Eng.* 18(4), 1993.
- Jensen, Kuperman, Porter & Schmidt, *Computational Ocean Acoustics*, 2nd ed.,
  Springer, 2011 — §10.6 for matched-field mismatch.
- Pierce, A. D., *Acoustics* — §4.9.3, interchange of source and listener, the
  reciprocity result behind the cheap replica-bank construction.

Runnable examples:
[`example_27_sonar_equation.py`](../../uacpy/examples/example_27_sonar_equation.py)
(sonar equation, reverberation, detection-range maps) and
[`example_38_matched_field.py`](../../uacpy/examples/example_38_matched_field.py)
(matched-field localisation with Kraken replicas).

---

## 12. Where to go next

- **[Noise](noise.md)** — produces the `NL` this page consumes: Wenz curves,
  wind and shipping, ship radiated noise, and the spectral-vs-band distinction
  in full.
- **[Array processing](arrays.md)** — produces `DI`: steering vectors,
  conventional and MVDR beamforming, MUSIC. The plane-wave counterpart of §9.
- **[Results](results.md)** — the `Field` that goes into every `*_field` helper,
  and the `Covariance` / `Replicas` types OASN returns.
- **[Plotting](plotting.md)** — `plot_signal_excess`, `plot_detection_probability`
  and `plot_roc` alongside every other plotter.
- **Where TL comes from** — [Bellhop](../models/bellhop.md) for rays and high
  frequency, [Kraken](../models/kraken.md) for modes and low frequency,
  [OASES](../models/oases.md) for elastic seabeds and OASN replicas, or the
  [model index](../models/README.md) to choose.
- **[Signal processing](signal.md)** — matched filtering and time-frequency
  analysis, upstream of the detector `DT` describes.

---

**See also:** [documentation index](../README.md) · [noise](noise.md) ·
[array processing](arrays.md) · [results](results.md) ·
[environment](environment.md) · [model index](../models/README.md) ·
[reference](../../DOCUMENTATION.md)
