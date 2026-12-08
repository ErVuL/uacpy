# Results — what a model gives you back

> `uacpy.core.results` · re-exported on `uacpy.*`, except the
> `ambiguity_field` builder · `Field` · `Rays` · `Arrivals` · `Modes` ·
> `Covariance` · `Replicas` · `ReflectionCoefficient` · `GreensFunction` ·
> `ResultStack` · `VectorField` · the constructor inputs `SoundSpeeds`
> (`Field(speeds=)`) and `MediaTable` (`Modes(media=)`)

Every model in the package has the same shape: three carriers in
([environment](environment.md), [source and receiver](source-receiver.md)),
one **result** out. This page is about that result — what type you get for
which `RunMode`, how to slice it down to the number you actually wanted, and
what it knows about the run that produced it.

The organising idea is that a result is **data plus identity, and nothing
else**. It carries its values, its axes, and the provenance of the run. It does
not carry the environment, the source or the receiver — see
[§8](#8-identity-and-provenance) for why that is deliberate.

---

## 1. The ten result types

```python
from uacpy.models import Bellhop, RunMode
result = Bellhop().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
```

| Type | `RunMode` that produces it | Payload | Models |
|---|---|---|---|
| `Field` | `COHERENT_TL`, `INCOHERENT_TL`, `SEMICOHERENT_TL`, `BROADBAND`, `TIME_SERIES`, `REVERBERATION` | gridded values + named axes | [Bellhop](../models/bellhop.md), [Kraken](../models/kraken.md), [Scooter](../models/scooter.md), [RAM](../models/ram.md), [SPARC](../models/sparc.md), [OAST / OASP / OASS / OASSP](../models/oases.md) |
| `Rays` | `RAYS`, `EIGENRAYS` | list of ray polylines | [Bellhop](../models/bellhop.md) |
| `Arrivals` | `ARRIVALS` | flat list of arrival events | [Bellhop](../models/bellhop.md) |
| `Modes` | `MODES` | `k` (wavenumbers) + `phi` (mode shapes) | [Kraken](../models/kraken.md) |
| `ReflectionCoefficient` | `REFLECTION` | `R(θ)` magnitude + phase | [Bounce](../models/bounce.md), [OASR](../models/oases.md) |
| `Covariance` | `COVARIANCE` | `C(f, i, j)` across an array | [OASN / OASS](../models/oases.md) |
| `Replicas` | `REPLICA` | Green's functions per candidate position | [OASN](../models/oases.md) |
| `GreensFunction` | none: `uacpy.io.read_grn_file` reads it from a `.grn` | `G(k, z)` on a phase-speed grid, before the transform to range | [Scooter](../models/scooter.md), [SPARC](../models/sparc.md) snapshot |
| `ResultStack` | `RAYS`, `EIGENRAYS`, `ARRIVALS` with several source depths | a list of slabs + the coordinate they vary along | [Bellhop](../models/bellhop.md), [`run_parallel`](utilities.md) over non-field results |
| `VectorField` | none: `Field.particle_velocity(env)` derives it from a complex pressure `Field` ([§6c](#6c-particle-velocity-vector-sensor-output-and-intensity)) | a particle velocity beside its pressure, or an active or reactive intensity, one `Field` per component | every engine whose field keeps its phase: [Bellhop](../models/bellhop.md), [Kraken](../models/kraken.md), [Scooter](../models/scooter.md), [RAM](../models/ram.md), [OASP](../models/oases.md) |

Not every model supports every mode; ask the model rather than guessing:

```python
>>> [m.name for m in Bellhop().supported_modes]
['COHERENT_TL', 'INCOHERENT_TL', 'SEMICOHERENT_TL', 'RAYS', 'EIGENRAYS',
 'ARRIVALS', 'BROADBAND', 'TIME_SERIES']
>>> Bellhop().supports_mode(RunMode.MODES)
False
```

The class answers too, without building an instance — the way to ask a model
whose constructor needs arguments, such as OASS and OASSP (`correlation_length=`):

```python
>>> [m.name for m in OASS.spec.modes]
['REVERBERATION', 'COVARIANCE']
```

`Model.spec.modes` is the declaration every instance's `supported_modes`
copies.

Every one of these types prints a one-line summary of itself, which is the
fastest way to see what you are holding:

```
Field(Bellhop, pressure Pa, frequency 200 Hz, 100 depths 1–99 m × 250 ranges 50–5000 m)
Rays(Bellhop, frequency 200 Hz, 60 eigenrays, receiver depth 60 m, receiver range 3000 m)
Arrivals(Bellhop, frequency 200 Hz, 30 arrivals, receiver depth 60 m, receiver range 3000 m)
Modes(Kraken, frequency 200 Hz, 14 modes (11 trapped, 3 above the 1650 m/s seabed, solved there as rigid by kraken.exe), 101 depths 1–99 m)
ReflectionCoefficient(Bounce, frequency 200 Hz, 671 angles 0–90 deg)
ResultStack(3 Rays slabs, source depths [15, 50, 85] m)
VectorField(Kraken, pressure Pa + velocity radial/vertical m/s, frequency 200 Hz, depths [40, 50, 60] m × range 3000 m, ρc 1.53e+06 Pa·s/m)
```

---

## 2. `Field` — one container described on three axes

There is exactly one gridded result class. Transmission loss, complex
pressure, a broadband transfer function and a time series are **not** four
types: they are one class described on three independent axes, each derived
from the data rather than read off a flag someone set.

| axis | question it answers | ask it when you need |
|---|---|---|
| `.kind` | *what* is this? | to know whether comparing two fields means anything |
| `.unit` | what is it *measured in*? | to know whether it is linear or in dB |
| `.data.dtype` | how is it *stored*? | to know whether there is phase to work with |

There is no `Field.dtype` — the storage axis is read off `.data.dtype`, or as
the boolean `.is_complex`.

Bellhop's `COHERENT_TL` hands back complex pressure — `unit='Pa'`, as the
one-line summaries above show: the pressure re a unit source, 1 Pa at 1 m
([Units & Conventions](../../DOCUMENTATION.md#15-units--conventions)).
`.to_dB()` is the step that moves it onto the dB side of the `.unit` axis:

```python
>>> tl_dB = result.to_dB()
>>> tl_dB
Field(Bellhop, transmission loss dB, frequency 200 Hz, 100 depths 1–99 m × 250 ranges 50–5000 m)
```

The summary names what the numbers now are, transmission loss; `.kind` has
not moved. It is `'pressure'` unless a model tags something else — OASS
reverberation loss, for instance. Transmission loss is deliberately **not** its own kind:
`-20·log10|p|` is the same pressure field written in dB, and that difference
is the `.unit` axis's job. The **domain** is not an axis either; it is already
in `.coords`, as a `time` or `frequency` entry.

| `.data` dtype | `.coords` contains | `.kind` | `.unit` | Physical meaning |
|---|---|---|---|---|
| complex | a `frequency` axis | `'pressure'` | `'Pa'` | `H(f)` |
| real | a `time` axis, synthesised with a source | `'pressure'` | `'Pa'` | `p(t)` |
| real | a `time` axis, `impulse_response(sample_rate=fs)`, `to_time_trace(sample_rate=fs)` with no waveform | `'impulse_response'` | `'1/s'` | band-limited impulse response `h(t)` |
| complex | neither | `'pressure'` | `'Pa'` | complex pressure `p` |
| real | neither | `'pressure'` | `'dB'` | transmission loss, dB |
| complex | a `frequency` axis, or neither | `'velocity_radial'`, `'velocity_vertical'`, … | `'m/s'` | a particle-velocity component, `H_v(f)` or `v` (§6c) |
| real | a `time` axis | `'velocity_radial'`, … | `'m/s'` | a vector sensor's velocity channel `v(t)` |
| real | any | `'intensity_radial'`, `'reactive_intensity_radial'`, … | `'W/m²'` | an active or reactive intensity component (§6c) |

Real data alone does not mean dB — a time trace is linear, which is why
`.unit` consults the axes too. The one row that is tagged rather than derived
is the impulse response: `impulse_response(sample_rate=fs)` (and `to_time_trace` with no
waveform, one cell of it) returns `Σ H(f)·e^{2πift}·Δf`, a pressure ratio re
the unit source times hertz, so per second; with a source waveform the trace
is the received pressure `p(t)`.

Nothing about dimensionality enters into it. `tl.at(depth=20)` is a 1-D range
cut and still dB; `tl.max()` is a scalar and still dB.

A `Field` built by hand states its quantity at construction:
`Field(data=levels, coords={'depth': z, 'range': r}, kind='level', unit='dB')`.
Both must be registered names (`uacpy.core.results.quantities`); they are the
Field's own attributes `.kind` and `.unit`, and a `metadata` entry of either
name is refused.

![One Field, four states](figures/results_field_kinds.png)

All four panels above are the same class:

```python
env, source, receiver = shallow_water()
pressure = Bellhop(n_beams=3000).run(env, source, receiver)

source_bb = uacpy.Source(depths=25.0,
                         frequencies=np.linspace(150.0, 450.0, 192))
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
H = Bellhop(n_beams=3000).run(env, source_bb, point,
                              run_mode=RunMode.BROADBAND)

spectrum = H.isel(depth=0, range=0)
trace = H.to_time_trace(sample_rate=4000.0)

pressure.to_dB().plot(env=env)          # real    + {depth, range} → dB
pressure.plot(env=env, value='phase')   # complex + {depth, range} → Pa
spectrum.plot(value='level')           # complex + {frequency}    → H(f)
trace.plot()                            # real    + {time}         → h(t), 1/s
```

### Why the axes are kept apart

Each axis answers a question the others cannot:

- Whether a value is in dB is the unit's question; for dB data, which way is
  louder is the kind's (`is_loss`, below). A `Field.max` that inferred
  dB-ness from the quantity, or direction from the unit alone, would return
  the *quietest* cell of a reverberation dB grid instead of the loudest.
- Comparability is the quantity's question. A `compare_models` keyed on
  representation would refuse a RAM TL field against a Kraken complex one — the
  ordinary cross-model comparison, since those are one quantity written two
  ways.
- Phase is the dtype's question. Matched-field processing needs phase, so
  `replica_bank_from_field` checks the dtype: a real TL field answers
  `kind='pressure'` and would pass a kind-only guard.

So: compare on `.kind`, read dB-ness on `.unit` and the loud direction of dB
data on `is_loss(kind)`, and require phase on the dtype.

### Adding a quantity

Every quantity is registered once, in
[`core/results/quantities.py`](../../uacpy/core/results/quantities.py), with
the units it may carry and the label for each pairing:

```python
Quantity('reverberation', {'dB': 'Reverberation loss (dB re unit source)'},
         loss=True),
```

A model then builds its Field with `kind='reverberation'`, and the label,
the validation and the colour scale follow. A quantity whose dB view is a
**level** of its linear unit declares it with `level=(reference, factor)`, and
`.dB` and `to_dB()`, so the plotters' dB views too, read
`factor·log10(|x| / reference)` off it
(`quantities.level_dB`): `(1e-9, 20.0)`, dB re 1 nm/s, on each
particle-velocity component and `(1e-12, 10.0)`, dB re 1 pW/m², on each
intensity component, where a complex pressure's dB view stays the
transmission loss. Those fifteen kinds are built by one loop over three
families and five components (`radial`, `vertical`, `x`, `y`, `z`). The
received spectrum declares `(1e-6, 20.0)`, re 1 µPa·s, and `one_sided=True`:
its `.dB` is the one-sided level `10·log10(E_f / 1 µPa²·s/Hz)`, each bin
counted twice but at 0 Hz and at the Nyquist frequency, which only the
Field's frequency axis and `sample_rate` tell apart, so
`quantities.level_dB` refuses that kind (`field.no_level`) and points to
`Field.dB`.

An entry also says what the kind is a case of and how it is drawn, and every
consumer reads these fields instead of the spelling of the kind's name:

- `family` and `component`: the quantity and the axis (`'velocity'`, `'x'`
  for `velocity_x`; `'velocity'`, `None` for its length; the kind's own
  name, `None` for a kind that is its own family). A `VectorField` builds
  its parts' kinds from the pair, and the methods defined on pressure alone
  admit the `'pressure'` family and refuse every other kind
  (`field.not_pressure`), with the remediation of the kind's family, so a
  kind added to the registry is refused there with no edit to the method.
- `symbol`: the mathtext a label names a component by (`'$v_{}$'`, its
  axis in the braces).
- `loss`: whether the dB view runs backwards (below).
- `one_sided`: a spectral density over positive frequencies whose level is
  one-sided, each bin counted twice but at 0 Hz and at the Nyquist
  frequency (the received spectrum, which states its record's
  `sample_rate` to place them).
- `scale` and `limits`: the colour class of the linear view (`'cyclic'`,
  `'diverging'`, `'sequential'`, or `None` for a signed amplitude) and the
  window of its values (`(0.0, None)` for an unsigned length, the top from
  the data).
- `log_scale` and `carrier_phase`: a magnitude drawn on a logarithmic scale,
  and a phase with no carrier to alias (a specific impedance has both).

An **unregistered** kind is
refused when the `Field` is constructed rather than defaulting silently, since
a typo'd kind otherwise resurfaces much later as a wrong colour scale or a
wrong `.max()` direction with nothing pointing back at the model that set it.

The quantity is the Field's own: `kind`, `unit`, `coherent`, and on a surface
in dB re one of its own values `reference` / `reference_unit`, are set once
when the Field is built (as keywords, or read off its storage) and carried to
every Field derived from it. They are not `metadata`, and a `metadata=`
carrying one of them is refused. `to_dict()` writes them at the top level,
where `Field.from_dict` reads them.

Colormaps are deliberately *not* in that registry — they are a rendering
choice and live in `visualization/style.py`, which `core/` must not depend on;
the registry names a kind's scale class and `style.LINEAR_VIEW_COLORMAPS` maps
the class to a colormap.

It deliberately does not model unit conversion. Which way is louder has one
declaration, each entry's `loss`, read through `quantities.is_loss(kind)`:
linear data is louder where `|data|` is larger, and for dB data two quantities
are inverted — transmission loss, and OASS reverberation, which OASES writes as
`-10·log10 E[|p_scat|²]`. Every consumer asks `is_loss` of the kind, never the
unit alone. Both read as losses everywhere: `Field.max` returns the smallest
cell, and a 1-D cut of either draws its value axis downward.

The consequence worth internalising: **operations that change the dtype or the
axes change what the field is**. `pressure.to_dB()` moves `Pa` to `dB`.
`H.at(frequency=300)` drops the frequency axis. `H.impulse_response(sample_rate=fs)`
returns to the time domain. You never declare any of it.

### Canonical layouts

`data.shape` follows the insertion order of `coords`, and every uacpy producer
uses the same order: `source_depth → depth → range → frequency` (or `time`).

| `coords` | `.unit` | Produced by |
|---|---|---|
| `{depth, range}`, complex | `Pa` | `COHERENT_TL` from every field model |
| `{depth, range}`, real | `dB` | every engine's `INCOHERENT_TL`, Bellhop's `SEMICOHERENT_TL`, OAST `COHERENT_TL`, any `.to_dB()` |
| `{depth, range, frequency}` | `Pa` | `BROADBAND` |
| `{depth, range, time}` | `Pa` | `TIME_SERIES` (natively from [SPARC](../models/sparc.md)) |
| `{time}` | `Pa` | `to_time_trace(...)` on one cell, with a `source_waveform` |
| `{time}` | `1/s` | `to_time_trace(...)` on one cell with no waveform — the impulse response, `kind='impulse_response'` |
| `{depth, range, time}` | `1/s` | `Field.impulse_response(sample_rate=fs)`, `Arrivals.impulse_response(sample_rate=fs)` — every cell's `h(t)`, on the reduced time `t − r/c` (`.reduction_speed`) by default; `.apply(source_waveform=…, sample_rate=…)` turns it into `p(t)` in `Pa` |
| `{depth, range, frequency}`, complex | `Pa·s` | `.to_transfer_function()` of a pressure trace — the received spectrum, `kind='received_spectrum'` (source spectrum × channel transfer function), not `H` (an impulse response's transform is `H`, in `Pa`); `.broadband_loss()` refuses it, its band mean carrying the source spectrum |
| `{source_depth, depth, range}` | `Pa` | a run over a multi-depth `Source` (§5), summed by `.superpose()`; the replica bank of [matched-field processing](sonar.md) (`replica_bank` returns a `Replicas`) |
| `{depth, range}` or `{depth, range, frequency}`, complex | `m/s` | the `radial` and `vertical` parts of `Field.particle_velocity(env)`, kinds `velocity_radial` and `velocity_vertical`, on the field's axes or the `receiver=` sensors' (§6c); `x`, `y`, `z` after `to_sensor_axes` or `to_north_east_down` |
| `{depth, range, time}`, real | `m/s` | the velocity parts of `VectorField.synthesize_time_series(...)`, on the pressure part's record |
| `{depth, range}` or `{depth, range, frequency}`, real | `W/m²` | the parts of `vf.intensity()` and `vf.reactive_intensity()`, per bin; `average='band'` drops the `frequency` axis and pins it at the band's centre |
| `{depth, range, time}`, real | `W/m²` | `traces.intensity()`, the instantaneous `p(t)·v(t)`; `average='time'` drops the `time` axis |

Every row but the impulse response and the vector components is
`kind='pressure'`; a model producing another quantity (OASS reverberation)
tags its own `.kind`.

Depths and ranges are **metres** throughout; kilometres appear only on plot
axes. See [units and conventions](../README.md#conventions).

---

## 3. Slicing — `at`, `isel`, `eval`, `max`, and `.pinned`

A model hands you a grid; you almost always want a cut through it. All four
slicers share one rule:

> **A collapsed axis is dropped from `coords` and its value is recorded in
> `pinned`.**

That is the whole mechanism. `coords` is what remains — the axes the field is
still a function of. `pinned` is the running record of where you are standing.

| Call | Selection | Fabricates values? |
|---|---|---|
| `.at(depth=60.0)` | nearest **stored sample** to the label | no |
| `.isel(depth=0)` | positional index (negatives allowed) | no |
| `.eval(depth=60.0, method='linear')` | interpolated onto the label (plain arrays: `uacpy.acoustics.resample_along_axis`) | **yes** |
| `.max()` | the loudest cell, every axis at once | no |
| `.loudest_along('depth')` | per remaining point, the loudest sample along one axis (largest level, least loss, largest `|p|`); a Field over the other axes, no energy (`±inf` dB) where all are silent | no |

Past the end of an axis `at` returns the edge sample and `eval` holds the edge
value constant; both warn, naming the edge used. `resample_to` returns `NaN`
there instead. On a dB field, `eval` and `resample_to` interpolate in dB
except next to a cell no energy reached (`±inf` dB), which holds no level:
there they interpolate the energy, the cell counting as zero, so halfway
between an 80 dB loss and such a cell reads 83.01 dB; a cubic interpolation
over such a cell is refused.

![Slicing a Field](figures/results_slicing.png)

```python
tl = Bellhop(n_beams=3000).run(env, source, receiver).to_dB()
loudest = tl.max()

tl.plot(env=env, source=source)     # coords = {depth, range}  → heatmap
tl.at(depth=60.0).plot()            # coords = {range}         → range cut
tl.at(range=3000.0).plot()          # coords = {depth}         → depth cut
```

The two cut panels were given **no** title. The titles you see — `Depth =
60.4 m` and `Range = 2.99 km` — are the plotter rendering `field.pinned`,
and they are the honest answer to "what did I actually get?":

```python
>>> cut = tl.at(depth=60.0)
>>> cut
Field(Bellhop, transmission loss dB, frequency 200 Hz, 250 ranges 50–5000 m, at depth=60.3939 m)
>>> cut.coords.keys()
dict_keys(['range'])
>>> cut.pinned
{'depth': 60.3939393939394}           # nearest receiver depth, not 60.0
```

### Narrowing an axis instead of collapsing it — `window` and `shift`

The four slicers above all *collapse*: one sample survives and the axis is
gone. Two more methods leave the axis in place.

| Call | Effect | Axis survives? |
|---|---|---|
| `.window(time=(0.0, 0.18))` | drop samples outside an inclusive label range | **yes** |
| `.shift(time=-0.02)` | translate the coordinate, data untouched | **yes** |

`window` takes `None` for either end, so `window(time=(0.0, None))` trims a
pre-roll and nothing else, and it **raises when the window keeps no sample** —
an empty axis is not a smaller field but a field with nothing in it, and every
later slice of it would fail somewhere less obvious.

Together they put several models on one display axis, which is what comparing
them takes:

```python
# A time-marching solver integrates from a negative pre-roll; an IFFT one
# starts at zero and carries the source waveform's own peak offset. Move the
# emission to t=0, then cut both to the same window.
aligned = synthesised.shift(time=-waveform_peak).window(time=(0.0, t_max))
```

Both go through `Field.replace()`, so the result keeps the quantity (`kind`,
`unit`, `coherent`), the synthesis inputs (`speeds`, `synthesis_floor`) and the
whole identity surface of §8 — model, backend, frequencies, source depths,
phase reference, `model_source`, `source_level_dB`, `source_weights` and
`metadata`. Rebuilding a `Field` by hand to do this is how they get dropped:
the quantity then falls back to what the storage implies, so a tagged quantity
silently becomes an untagged one.

### The same move in the frequency domain — `remove_delay`

Shifting a time axis by `-τ` and removing a delay `τ` from `H(f)` are one
operation on two representations, so `remove_delay` is `shift`'s frequency-domain
twin:

```python
H.remove_delay(delay=tau)            # a delay you already know
H.remove_delay(sound_speed=1500.0)   # take r/c from the field's own range
```

**There is no default τ.** The delay worth removing is the geometric travel time
`r/c`, and a `Field` carries `r` but not `c` — the sound speed belongs to the
Environment that produced it, and guessing 1500 m/s would be the package
inventing a number you did not supply. Give it `sound_speed` and it does the
division itself; on a field that still has a range axis, **each range is
advanced by its own `r/c`** (the reduced-time convention).

Why you need it: the phase of a delay wraps at `1/τ` in frequency, so on a grid
of spacing `Δf` it is unambiguous only for `τ < 1/(2·Δf)`. A 3.3 s travel time
on a 1 Hz grid is aliased beyond reading — and two models sampled on *different*
grids alias differently and appear to disagree when they do not. Read the delay
back off the unwrapped phase slope of one such field and the coarse grid says
+340 ms while a finer one says −60 ms, for a true 3340 ms; compensated, both say
the 7 ms residual they can actually resolve. The magnitude is untouched
throughout — it is a unit-modulus factor — so `|H|` and any TL from it are
unchanged.

The advanced field records what it removed in `.removed_delay`
(`{'delay': τ0, 'sound_speed': c}`: `τ0 + r/c` per range, adding up over
successive calls), and every synthesis from it — `impulse_response`,
`to_time_trace`, `synthesize_time_series`, and the exposure levels built on
them — puts that delay back first, so its traces sit on the true time, the
same records the un-advanced `H` gives; `Field.particle_velocity` restores it
too, before it takes the gradient. A record a synthesis cannot put back is
refused by it: a per-range `r/c` on a field left with no range, on an axis or
pinned (`removed_delay.no_range`), and a removed delay on a field with no
frequency (`removed_delay.no_frequency`).

`at` asked for 60 m and got 60.394 m, because that is where a receiver
actually is. Nothing was interpolated and nothing was invented. Slicing
composes, and `pinned` accumulates:

```python
>>> cell = tl.at(depth=60.0).at(range=3000.0)
>>> cell
Field(Bellhop, transmission loss dB, frequency 200 Hz, scalar, at depth=60.3939 m, range=2992.17 m)
>>> cell.pinned
{'depth': 60.3939393939394, 'range': 2992.169}
>>> cell.data                    # 0-D array — a single number
array(65.82971266)
```

`.max()` does the same thing for every axis in one step (the white star on the
figure). For a complex or time-domain field it takes the global argmax of
`|data|`; for real dB it takes the **minimum** finite TL, because smaller dB is
louder. `NaN` no-data cells are skipped:

```python
>>> tl.max().pinned
{'depth': 21.78787878787879, 'range': 50.0}
```

Pinning an identity-bearing axis narrows the identity too, so a slice never
misreports itself: `H.at(frequency=300)` comes back with
`frequencies == [299.2]` and an `f0` to match.

### How slicing decides what a plot looks like

[`plotting.md`](plotting.md) owns rendering, but the branch it takes is chosen
by the `coords` **you** left behind, counting only the axes that hold more
than one sample:

| surviving axes | render branch |
|---|---|
| 2 | heatmap (or stacked traces with `stacked=True` when one axis is `time`) |
| 1 | line plot |
| 3 or more | `ConfigurationError` — slice it first |

```python
>>> grid = uacpy.Receiver(depths=[40.0, 60.0], ranges=[2000.0, 3000.0])
>>> Bellhop(n_beams=3000).run(env, source_bb, grid, run_mode=RunMode.BROADBAND).plot()
ConfigurationError: Field.plot: cannot plot a 3-axis field (coords
['depth', 'range', 'frequency']); slice it first with .at(...) / .isel(...)
so 1 or 2 axes remain.
```

The single-point `H` of §2 has one depth and one range, so it has one
surviving axis and `H.plot()` draws its TL against frequency.

So `.at` / `.isel` are not just data reduction — they are how you choose the
view. [`plotting.md`](plotting.md) covers what each branch then draws.

---

## 4. Derived views and grid operations

None of these mutate the field; each returns a fresh array or a fresh `Field`.

| Accessor | Returns | Notes |
|---|---|---|
| `.dB` | ndarray, dB | `-20·log10\|data\|` for complex pressure, a velocity's or an intensity's level; a **read-only view** when data is already dB. Raises where the field has no dB form: a time-domain field, a kind with no level (ρc·v, an impedance, an angle, a probability), real data in a linear unit. |
| `.tl` | ndarray, dB | transmission loss: exactly `.dB`, on **pressure-kind fields only** — any other kind raises and points at `.dB` |
| `.p` | ndarray, complex | read-only view, on **pressure-kind fields only** — any other kind raises and points at `.data`; raises when data is real (the phase is gone) |
| `.magnitude` | ndarray | `\|data\|`, complex only |
| `.phase` | ndarray, radians | `angle(data)`, complex only |
| `.to_dB()` | `Field` | the dB counterpart of this field (no `phase_reference`, same `coherent`); the field itself when already in dB; refuses (`field.no_level`) the fields `.dB` refuses |
| `.shape`, `.axes`, `.is_complex` | — | shape, axis names, dtype test |
| `.depths`, `.ranges`, `.times` | ndarray or `None` | the coord vectors by name |
| `.dt`, `.sample_rate` | float or `None` | time-axis spacing (from the axis span); the sample rate of the time record (Hz): read from the time axis on a trace, stored on the received spectrum transformed from one (so the spectrum of a 1000 Hz trace states 1000), `None` otherwise |

`.dB` and `.p` hand back read-only views on purpose: the array *is* the
result's payload, and `p = field.p; p *= 2` would otherwise silently corrupt
it. Copy first if you need to modify.

Grid-level operations, all requiring the canonical `['depth', 'range']` layout
(or `['depth', 'range', 'time']` where noted):

| Method | What it does |
|---|---|
| `.resample_to(depths=…, ranges=…)` | interpolate onto a new `(depth, range)` grid, any other axis carried; out-of-bounds is `NaN`; a dB field is interpolated in energy next to a no-energy cell. Keyword-only and depth-first. The result's `.resampled` records the method (carried by every cut and saved file), and `particle_velocity` refuses such a field (`velocity.resampled_field`). `uacpy.acoustics.resample_depth_range` (with `dB=True` on dB values) is the same on plain arrays. |
| `.mask_below_seafloor(env)` | `NaN` out samples under the bathymetry; needs `depth` and `range` axes, and every other axis (`source_depth`, frequency, time) takes the mask of its receiver cell. On plain arrays: `uacpy.acoustics.mask_below_seafloor(data, depths, ranges, bathymetry, *, paired=False)` |
| `.check_sampling(view='interpolate')` | warn when the grid is too coarse: `'interpolate'` against a quarter wavelength (what `eval` and `resample_to` check), `'phase'` against half a wavelength (what a phase, real or imaginary plot checks) |
| `.extract_tone(f)` | steady-state complex pressure at one frequency from any field with a `time` axis (the other axes are kept; a single `{time}` trace gives one phasor) |
| `.to_dict()` / `Field.from_dict(d)` | round-trip to plain arrays for caching or pickling; a `np.savez(f, **field.to_dict())` file reads back with `Field.from_dict(np.load(f, allow_pickle=True))` |
| `.to_xarray()` / `Field.from_xarray(da)` | a labelled `xarray.DataArray` — dims in axis order, pinned axes as scalar coordinates, the data unit and every axis's unit as the CF `units` attribute (a `depth` axis also `positive='down'`, `axis='Z'` and a `long_name`; `range` and `frequency` a `long_name`), `kind`/identity in `attrs`, named for what its numbers are (a `pressure` field is `pressure` in Pa and `transmission_loss` in dB, a received spectrum `received_spectrum` in Pa·s and `received_spectrum_level` in dB; every other kind is named by its `kind`), its unit and CF `long_name` (`'transmission loss'` for TL) in `attrs`; the `run_settings` record goes with it, and with every slice, so a small cut can carry far more record than data; `xarray.open_dataarray` reads a NetCDF file of it back. Two runs' arrays share that name, so `xr.merge` refuses them (xarray's `MergeError`); name each in one Dataset: `xr.Dataset({'bellhop': tl_b.to_xarray(), 'ram': tl_r.to_xarray()})`. Needs the optional extra `pip install "uacpy[xarray]"` |
| `.to_netcdf(path, *, global_attrs=None)` | `to_xarray()` written to NetCDF, with the ACDD 1.3 global attributes of the field's site and date and your own `global_attrs` at the root (§8), and no `_FillValue` on a coordinate variable (CF 1.11 §2.5.1 allows no missing data there); complex data as its real and imaginary parts on a trailing `_pfnc_complex` dimension, which every backend writes and plain netCDF4 opens; `from_netcdf` / `from_xarray` join them back exactly, and without uacpy `xr.open_dataset(path, engine='netcdf4', auto_complex=True)` or `netCDF4.Dataset(path, auto_complex=True)` (netCDF4 >= 1.7) reads them as complex |
| `.values()` | the data as a **read-only** view; `.view(value)` is any derived view by name — `'dB'`, `'level'` (the dB form counted up, so that more is louder: `20·log10\|p\|` for a pressure, `.dB` itself for a kind whose dB is a level, such as a velocity or an intensity; the `value='level'` a plotter draws; refused wherever `.dB` is), `'magnitude'`, `'phase'`, `'real'`, `'imag'` — so every plotted value is reachable without plotting |
| `.copy()` | deep copy, symmetric with the carriers |

`field.replace(data=…)` transforms a field's values and keeps it a field, its
quantity and identity unchanged — [SPARC's record section](../models/sparc.md)
uses exactly that to apply a `√r` gain before plotting.

---

## 5. Several source depths — one `Field`, and `ResultStack` for rays

A `Source` with several depths runs on every field model in a single call
and returns **one `Field`** whose leading `source_depth` axis holds the field
of each unit-amplitude source: `(source_depth, depth, range)` for TL,
`(source_depth, depth, range, frequency)` for `H(f)`, `(source_depth, depth,
range, time)` for traces. Bellhop and Kraken write every depth into one deck
in their TL modes, and so does Scooter in `COHERENT_TL`; the other modes and
engines run once per depth inside `run()` and join the fields. A `TIME_SERIES` run puts
every depth on one time axis: an engine that opens each depth's record just
before that depth's earliest arrival (Bellhop) sums every depth's own
arrivals again at the earliest of those starts, with no second launch, and
`run_settings.notes` says so — pass `t_start=` to choose the start yourself.

`field.superpose()` adds the sources' complex pressure — the elements of one
array, driven with a fixed relative phase — and `superpose(coherent=False)`
adds their intensity instead, for sources that are mutually incoherent. N
identical sources give `20·log10(N)` one way and `10·log10(N)` the other, so
the choice is a statement about the sources rather than about the arithmetic.
The intensity sum adds the power behind a loss or a level — a TL, a
reverberation loss, a received level, a sound exposure, or complex pressure;
a residual, a probability, a signal excess, a peak, an ambiguity surface, an
impulse response and a time trace or a snapshot of one are refused, and so is
real data in a linear unit (`'Pa'`), which has no dB form (`field.no_level`,
as `to_dB()` refuses it).

Either total keeps transmission loss's reference — one unit source at 1 m —
so the array's gain sits inside the number and the map is captioned *Total
propagation loss (dB re 1 source @ 1 m)*, not TL. Give the `Source` a `source_level_dB=` and
`total.at_source_level()` returns an absolute received level instead, in dB
re 1 µPa², which carries no such ambiguity. See example 40.

![One Field over source_depth, one panel per depth](figures/results_stack.png)

```python
three_sources = uacpy.Source(depths=[15.0, 50.0, 85.0], frequencies=200.0)
field = Bellhop(n_beams=3000).run(env, three_sources, receiver)
fig, _ = field.plot(
    env=env, figsize=(12.5, 3.8),
    title='One Field over source_depth — one panel per source depth')
```

| Access | Gives you |
|---|---|
| `field.coords['source_depth']`, `field.source_depths` | the source depths |
| `field.at(source_depth=50.0)` | one source's field, nearest a label |
| `field.isel(source_depth=1)` | one source's field, by position |
| `field.data[i]` | one source's raw plane |
| `field.dB`, `field.tl`, `field.p` | the per-source views, shape `(n_depths, …)`; they warn when the `Source` carried weights other than 1 |
| `field.plot()` | one panel per source depth: `depth` by `range`, or `range` by `frequency` at one receiver depth |
| `field.superpose()` | one `Field`: `Σ wᵢ·pᵢ` over the sources with the `Source`'s `weights` |
| `field.superpose([w1, w2, …])` | the same sum with weights given here |
| `field.superpose(coherent=False)` | the intensity sum, real dB |

`superpose` is how several sources are driven together: each plane is the
complex field of one unit-amplitude source, the engines are linear in the
source amplitude, so the weighted sum on the shared grid is the field of the
weighted array. The sum drops the `source_depth` axis, keeps the grid and
`phase_reference`, keeps `source_depths` as every depth it added and records
the depths, the weights and how they were added in the Field's
`superposed_sources` attribute, which `to_dict`, `to_xarray` and
`to_netcdf` write and read back, so a reloaded total is still captioned as a
sum of sources. A `TIME_SERIES`
field sums its real traces with real weights. A field of real dB values has
lost its phase and refuses the coherent sum — superpose the complex field the
run returned, before `to_dB()`, or add its sources in intensity with
`superpose(coherent=False)`, which the refusal names.

```python
pair = uacpy.Source(depths=[40.0, 60.0], frequencies=200.0, weights=[1, -1])
field = Kraken().run(env, pair, receiver)       # Field over source_depth, 2 planes
total = field.superpose()                       # p(40 m) − p(60 m)
same = field.superpose([1, -1])                 # weights given at the call
```

Fields of sources computed separately — two runs, or a
[`run_parallel`](utilities.md) sweep over source depths — join into that same
`Field` with **`uacpy.stack_fields(fields, coordinate)`**: one grid, one
quantity and one identity apart from the axis it adds (`source_depth` by
default, as the leading axis; `coordinate_name='frequency'` stacks the
fields of several frequencies onto a trailing axis, the `(depth, range,
frequency)` grid a `BROADBAND` run returns and the synthesis takes). Nothing
is resampled: fields on different grids are refused.

```python
upper = Kraken().run(env, uacpy.Source(depths=40.0, frequencies=200.0), receiver)
lower = Kraken().run(env, uacpy.Source(depths=60.0, frequencies=200.0), receiver)
pair = uacpy.stack_fields([upper, lower], [40.0, 60.0])  # Field over source_depth
total = pair.superpose([1, -1])                          # p(40 m) − p(60 m)
```

Bellhop's `RAYS` / `ARRIVALS` / `EIGENRAYS` cannot be one array — each
source's paths number differently — so they return a **`ResultStack`**: one
`Rays` or `Arrivals` slab per source depth, every slab the same type and
sharing `model`, `backend` and every identity axis except the stacking one.

| Access | Gives you |
|---|---|
| `stack[i]`, `stack.isel(source_depth=1)` | a slab by position |
| `stack.at(source_depth=50.0)` | the slab nearest a label |
| `for depth, slab in stack:` | `(coordinate, slab)` pairs |
| `len(stack)`, `stack.n_slabs`, `stack.slab_type` | slab count and type |
| `stack.model`, `.backend`, `.frequencies`, `.source_depths` | the identity every slab agrees on |
| `stack.to_dataframe()` | every slab's rows, the coordinate as the first column |
| `stack.to_netcdf(path)` / `Result.from_netcdf(path)` | one NetCDF group per slab, read back whole |

A `ResultStack` is a `Result` and saves as every result does; its slabs share
no grid, so `to_xarray()` refuses and names `stack[i].to_xarray()`. They share
the identity the stack states (`model`, `backend`, `run_mode`,
`phase_reference`, `source_level_dB`, `source_weights`; slabs that differ are
refused), and `stack.run_settings` is `None` when their run records differ, as
on a joined `Field`; `stack.location`, `.transect` and `.date` are `None` when
the slabs hold different ones (the location then the midpoint of a transect
they share), and `stack.data_sources` gathers every slab's
records. Kraken's
`MODES` returns one `Modes` for every depth (the mode set does not depend on
the source depth; `source_depths` lists them). Every other non-field mode
(`REFLECTION`, `COVARIANCE`, `REPLICA`, `REVERBERATION`) takes one source
depth per run and says so:

```python
>>> OASR().run(env, uacpy.Source(depths=[20.0, 60.0], frequencies=200.0),
...            receiver)
ConfigurationError: OASR takes a single source depth per REFLECTION run; got 2:
[20.0, 60.0]. A multi-depth Source stacks only in the
field modes (COHERENT_TL / INCOHERENT_TL / SEMICOHERENT_TL / BROADBAND /
TIME_SERIES); for REFLECTION loop over single-depth Sources externally.
```

A sweep over any other parameter goes through [`run_parallel`](utilities.md);
`.stack()` on the outcome joins `Field` results into one `Field` along the
coordinate you varied, and other results into a `ResultStack`.

---

## 6. From `H(f)` to `p(t)`

A `BROADBAND` run gives you a complex transfer function on a `frequency` axis.
These methods turn it into time:

| Method | Input | Output |
|---|---|---|
| `.to_time_trace(depth=…, range=…, sample_rate=…)` | one `(depth, range)` cell | `Field`, `coords={'time'}` (`{'source_depth', 'time'}` for a multi-depth field: each source's trace) — that cell's `impulse_response`, or with `source_waveform=` its `synthesize_time_series`, at exactly `sample_rate` on absolute time |
| `.synthesize_time_series(source_waveform=…, sample_rate=…, t_start=None)` | a source waveform | `Field`, `coords={'depth', 'range', 'time'}` — every cell convolved on the circular `1/Δf` record, at exactly `sample_rate`; `t_start='reduced'` gives each range its own record on the reduced time `t − r/c` |
| `.impulse_response(*, sample_rate, t_start='reduced')` | a rate | `Field` of `kind='impulse_response'` (1/s) on `(depth, range, time)` — every cell's `h(t)` at exactly that rate, each range on its own reduced-time record (`.reduction_speed` holds `c`); a number or `None` puts every range on one shared record, with a warning when the range span takes longer to cross than the record lasts |
| `.apply(source_waveform=…, sample_rate=…)` on that impulse response | a waveform of any length | `Field` of `kind='pressure'` — the linear convolution, `N + M − 1` samples; one range comes back on absolute time |
| `.truncate_response(duration, *, origin='peak', window='boxcar')` | a pulse length | `Field`, same coords — `H(f)` with its impulse response cut to what a pulse that long can overlap. `H(f)` as a model returns it is the **continuous-wave** answer, every path at once; two copies of a `T`-long pulse interfere only where they overlap, so arrivals more than `T` apart arrive separately and do not add. The window reaches `duration` **either side** of the origin. Works on any model's `H`, which is the point — a wave model has no paths to drop, so it has to be found in the response. Warns when the response is still live in the half of the `1/Δf` record furthest from the window, a sign of a fold (which cannot be told from an early arrival); a path just past the record's end folds near the origin and is not seen, so size the grid from the arrivals (`Arrivals.synthesis_band`) |

They take the canonical `['depth', 'range', 'frequency']` layout, or a cell
sliced out of it. `to_time_trace` names its receiver: on a grid holding several
depths or ranges, `depth=` and `range=` pick the cell (the nearest stored
sample, as `at` takes it), and a missing one is refused rather than guessed.

**Channel simulation — one signal, one receiver.** There are two routes.
The model-level one is `RunMode.TIME_SERIES` with `source_waveform=`
and `sample_rate=` runs the solver straight to `p(t)` on Bellhop, Kraken,
Scooter, RAM, SPARC, OASP and OASSP — see
[example 19](../../uacpy/examples/example_19_broadband_comparison.py), which
turns eight solvers into time traces at one receiver, Bellhop also through a
chirp.

Use `to_time_trace` when you already hold an `H(f)` — from a `BROADBAND` run
you made for the level maps above, say — and want a receiver's waveform out
of it without a second model run:

```python
trace = H.to_time_trace(depth=60, range=2000, source_waveform=tx, sample_rate=fs)
```

Use `synthesize_time_series` when you want every cell; this when you want a
receiver. A `depth` or `range` more than half a sample step past the grid
warns, as `at` does — the match is to the nearest stored coordinate, so a
receiver past the panel's edge would otherwise become the edge cell and
return a perfectly ordinary trace of the wrong place. Both return the
waveform's own rate: `sample_rate/Δf` samples a
record when that is whole, the next whole number above it when not, every
sample the band's sum at its own instant. A waveform longer than the record
is refused — the Fourier synthesis would return it folded onto itself.

**A signal longer than the record, or a range section.** The record a
frequency grid buys is `1/Δf`, and a longer signal needs a finer grid — more
model solves. The impulse response does not: it needs the record to hold the
*channel* only, and plays a signal of any length through it by linear
convolution:

```python
ir = H.impulse_response(sample_rate=fs)                       # every cell's h(t) at fs
rx = ir.at(depth=60.0, range=2000.0).apply(source_waveform=recording,
                                           sample_rate=fs)
```

On a range grid each range's record opens at `r/c` less a lead, `c` the
fastest speed the model stamped (Jensen et al., *Computational Ocean
Acoustics*, sect. 8.2.1.3, eq. 8.15, the "running" window), so it holds the
dispersion, not the travel time across the section; `ir.times` is then the
reduced time `t − r/c` and `ir.reduction_speed` is `c`. The depths move no
record, so a field and any slice of it share one axis; but the direct path is
the straight line from the source, longer than the range, and a receiver
4000 m below the source and 100 m away arrives 2.59 s after `r/c`. When a
cell's arrival cannot fall inside its record a warning says so, and
`t_start=None` places one shared record on the arrival instead. A single cell applied
lands on absolute time. `synthesize_time_series(..., t_start='reduced')` puts
a waveform's records on the same reduced axis. `to_transfer_function` and
`extract_tone` read a reduced axis on the absolute clock (`time + |r|/c` per
range), so they return what an absolute axis gives. For a signal that does
not fit in memory, stream it through one cell, block by block, in a few
megabytes:

```python
cell = ir.at(depth=60.0, range=2000.0)
for out in cell.apply_blocks(read_blocks(), sample_rate=fs):   # Pa
    ...                          # first sample at cell.stream_start
```

The yielded blocks, joined, are what `cell.apply` returns for the whole
signal; they carry no time axis, and `cell.stream_start` states where the
first sample lies — the cell's first time plus `|r|/c` on a reduced cell.
On plain taps this is
[`acoustic_signal.apply_impulse_response_blocks`](signal.md#6-from-arrivals-to-a-received-signal).

**Size the frequency grid from the arrivals, not by eye.** The record is
`1/Δf` long and circular, so a channel whose multipath outlasts it folds onto
its own early part and reads as extra arrivals. `Arrivals.synthesis_band`
picks Δf for you:

```python
f = arrivals.synthesis_band(bandwidth=1600.0, fc=3000.0, energy_fraction=0.999)
H = model.run(env, Source(depths=30.0, frequencies=f), rcv,
              run_mode=RunMode.BROADBAND)
```

On the page's `shallow_water()` channel at 2 km (source 30 m, receiver 60 m,
Bellhop arrivals at 3 kHz), with 33 ms of rms delay spread, it chose
Δf = 5.08 Hz — a 197 ms record for 164 ms of arrival energy. A hand-picked
10 Hz would have given 100 ms and folded 18 of the 34 arrivals back onto the
early trace.

**On a range grid, budget the record you will synthesise.** By default the
grid holds one record every cell shares (`t_start=None`, as
`Field.synthesize_time_series` places it), so it spans the travel time across
the section. `Field.impulse_response` gives each range its own record on the
reduced time `t − |r|/c` instead — the "running" time window of Jensen et al.
(*Computational Ocean Acoustics*, sect. 8.2.1.3, eq. 8.15) — and needs only
each range's dispersion. Ask for that budget with the speed the field will be
reduced by (its `reduction_speed`: for Bellhop the environment's fastest water
sound speed):

```python
f = arrivals.synthesis_band(bandwidth=200.0, fc=1000.0,
                            t_start='reduced', reduction_speed=1500.0)
```

Ten ranges 1-10 km with three paths 0, 10 and 30 ms after `r/1500` take 1449
frequencies shared, 13 reduced: the window holds every path's `τ − |r|/c` from
the reduced origin on, plus the lead the record opens before `|r|/c`. On plain
arrays it is `acoustic_signal.synthesis_band(delays, powers, …,
t_start='reduced', reduction_speed=c, ranges=r)`, `r` each arrival's receiver
range.

**Add the pulse yourself.** That default budgets the *arrivals* only, so a
20 ms pulse through a 2.7 ms channel can be handed a 5 ms record —
`synthesis_band` stays silent because the arrivals do fit, and the synthesis
then refuses the pulse that outlasts the record. A pulse that fits but leaves
the channel too little room folds the late arrivals back with no warning. State
the whole budget with `output_duration=`, which bypasses the helper's own
`margin`, so supply headroom too:

```python
span = arrivals.energy_support(0.999) + len(waveform) / fs
f = arrivals.synthesis_band(bandwidth=B, fc=f0, output_duration=6.0 * span)
```

Several times over, not a token factor: the pulse has to fit *and* the band
edge's precursor needs somewhere to sit; example 45 budgets 6×.

**Two routes to a received signal, and they are not identical.** The wave
route above keeps `H(f)` across the band. The tap route —
`Arrivals.channel_taps` — freezes the arrival amplitudes at one carrier, which
is the tap model's narrowband assumption, so the two differ wherever the
arrival amplitudes change across the signal's band. (The arrival family,
`Arrivals.synthesize_time_series` and `acoustic_signal.simulate_arrival_reception`,
does not: it applies each arrival's absorption at every frequency.) For modem work `Arrivals.channel_regime(symbol_rate)` says
which regime you are in (the channel above: frequency-selective, 33 ms of
spread = 65 symbols at 2 kBd).

![Time-series synthesis](figures/results_time_synthesis.png)

**And back again.** `Field.to_transfer_function()` is the way from a
time-domain `Field` to `H(f)`, as a carrier rather than as raw arrays:

```python
trace = H.to_time_trace(depth=50.0, range=5e3, sample_rate=fs)
back  = trace.to_transfer_function()     # same band, same numbers
```

The band is **restricted, not extended**. An `rfft` of an `N`-sample record
returns every bin up to Nyquist, but a trace synthesised from a 100–995 Hz
field supports nothing outside that — the rest are the synthesis's own edges,
and returning them would invent data. The band comes from the Field's
identity, or from `band=`. A trace synthesised from a grid — every
`impulse_response`, `to_time_trace` and `synthesize_time_series` result, the
trace carrying the band it was synthesised on — comes back at exactly that
grid's frequencies when `sample_rate` is a whole multiple of the grid's
spacing `Δf`, also when the grid does not start on a multiple of `Δf` (every
default BROADBAND grid) and its lines fall between the record's `rfft` bins.
At any other `sample_rate` the record holds the next whole number of samples
above `sample_rate/Δf`, its `rfft` bins are not the grid's lines, and the
transform returns those bins inside the band — leaked values, not `H` — with
a warning.

The result is a complex `['…', 'frequency']` Field, so
`plot_transfer_function`, `broadband_loss` and `truncate_response` all take
it. Note that `window='hann'` is a real modification of the signal: the
round trip closes to 7e-16 with the default `window='boxcar'` and differs
visibly with the window on, which is the window working, not the transform
failing.

From a pressure trace (unit `'Pa'`) the transform is the received spectrum,
kind `'received_spectrum'`: source spectrum × channel transfer function, a
density in `'Pa·s'` — not `H` — that states the sample rate of the record,
`x.sample_rate`, carried through its selections and copies and saved with
it (a `'sample_rate'` metadata entry of the trace, a recording's read from a
file, is dropped: the time axis decides). Its dB view (`x.dB`, `x.to_dB()`) is a
level, the one-sided sound-exposure spectral density level
`10·log10(E_f / 1 µPa²·s/Hz)`, with `E_f = 2|x|²` at every bin but 0 Hz and
the Nyquist frequency (`|x|²` there), so that `Σ E_f·Δf` over all the
record's bins (no `band=`) is the trace's `∫p²dt` (Pierce, *Acoustics*,
§2.8.2, p.129); `x.plot()` draws
it upward captioned "Received spectrum level (dB re 1 µPa²·s/Hz)". The
weight goes by the frequency the value stands at: `x.at(frequency=…)` keeps
a stored bin and its weight, but `x.eval(frequency=…)` between the last
interior bin and the Nyquist bin (or between 0 Hz and the first bin)
interpolates there and is weighed as an interior bin, 2, so just below the
Nyquist frequency (or just above 0 Hz) it reads up to 3 dB above the edge
bin's own level. It
carries the source, so it is no loss: `.tl` refuses it
(`field.no_transmission_loss`), `.at_source_level()` would count the source
twice (`field.not_a_loss`), `.superpose(coherent=False)` has no power sum
to form (`field.no_intensity_sum`), and `.broadband_loss()`, whose band mean
would carry the source spectrum, takes a pressure only (`field.not_pressure`)
and names the routes to `H`: transform an impulse response
(`impulse_response(...).to_transfer_function()` is `H`), or give the source
to the model's `H` with `source_spectrum=` or `source_waveform=`.

The method is a wrapper: the transform, the `t_start` rotation and the band cut are
[`transfer_function_from_impulse_response`](signal.md#61-going-back-h--h),
which you can call on your own arrays. What the Field adds is the axis
bookkeeping, the band read off its identity, the metadata, and the `dt` that
carries the result into the density convention — see that section for why
there are two conventions and what mixing them costs.

For the narrower tool: `extract_tone` is the careful
single-frequency answer, evaluated AT the frequency rather than at the
nearest bin.

---

## 6a. The level a signal with bandwidth or duration reaches

A model's TL is the **continuous-wave** answer. Two quantities say what a real
signal reaches, and they answer different questions:

**Both start from a `RunMode.BROADBAND` run.** They need a complex `H(f)` with
a `frequency` axis, and that is the only run mode that produces one —
`COHERENT_TL` refuses more than one source frequency by construction. Bellhop,
Kraken, Scooter and RAM all offer it:

```python
f = np.arange(800.0, 1201.0, 20.0)
H = model.run(env, Source(depths=20.0, frequencies=f), rcv,
              run_mode=RunMode.BROADBAND)
```

`Δf` sets the record length `1/Δf` that the exposure integral and any time
trace live in, so size it from the channel — `Arrivals.synthesis_band` does
that (see §6), at `margin=2` or more for the energy products below: they need
the record to beat twice the delay spread (`dtau·df < 0.5`), and the default
1.2 left a two-path band loss up to 2.6 dB off
([theory](../theory/broadband_products.md)).

| Method | Returns | Question |
|---|---|---|
| `.broadband_loss(source_spectrum=None, *, source_waveform=None, sample_rate=None, weighting=None)` | `Field`, frequency axis gone, `kind='pressure'` `unit='dB'` — so `.tl` and `.plot()` treat it as the TL map it is | how much of the continuous-wave interference does my **bandwidth** survive? |
| `.sound_exposure_level(*, source_waveform=None, sample_rate=None, weighting=None)` | `Field`, `kind='sound_exposure'` — a **level**, so it reads upward and never shares a colorbar with TL; weighted per [§6b](#6b-weighted-accumulated-and-moving-source-exposure); a cell no path reached is `-inf` (no energy) | how much **energy** does one transmission deliver? |
| `.peak_sound_pressure_level(*, source_waveform=None, sample_rate=None)` | `Field`, `kind='peak_pressure'` — a level of its own kind, distinct from `'level'`; a cell no path reached is `-inf` as on the exposure map | how loud is its **single loudest excursion**? |

`broadband_loss` is the frequency average of the **coherent** `|H|²`, weighted
by `|source_spectrum|²`:

```python
# the simplest form: hand it the signal, get that signal's TL map
loss = H.broadband_loss(source_waveform=my_chirp, sample_rate=fs)
loss.plot(env=env)

# or a plain band, when you want the band rather than a specific waveform
band = H.window(frequency=(40e3 - 25, 40e3 + 25))    # a 20 ms burst's 1/T
band.broadband_loss().plot(env=env)
```

`source_waveform=` evaluates the spectrum on the field's axis with the same DTFT
`synthesize_time_series` uses, so `SEL = ESL − TPL` closes exactly. Do **not**
`np.interp` an `rfft` onto the axis and pass it as `source_spectrum=` — the two grids
rarely coincide and interpolation is a triangular-kernel convolution, not a
resampling; measured at 0.13 dB of error on a plain tone burst.

This **is** the transmission loss of a transient signal, in the ordinary
sense of the word: Ainslie's broadband propagation loss (§11.3.3, Eq. 11.46),
which is Abraham's pulse propagation loss `L_p = ∫|U|²df / ∫|H|²|U|²df`
(§3.2.4.2) once a source spectrum weights it, and Ainslie's total path loss
(§3.3.2.1) in energy form. Received level is `SL − TPL` for mean square and
`SEL = ESL − TPL` for energy, exactly as a CW TL is used.

Two properties make it a generalisation of TL rather than a lookalike:

* **It converges to the CW loss as the band narrows.** On a two-path channel
  at a near-cancellation frequency: 12.19 dB of error at B = 200 Hz, 4.12 at
  50, 0.295 at 10, 0.0166 at 2, and exactly 0 at one bin.
* **It is a functional of `|S(f)|` on the field's own axis.** Phase does not
  enter at that point, so a `source_spectrum=` and the same magnitudes with any
  other phase give the same map. It does **not** follow that two waveforms sharing a
  nominal band share a loss: `source_waveform=` evaluates the continuous DTFT on the
  field's axis, and off a waveform's own DFT grid that is not fixed by its
  `|rfft|`. Whether phase matters at all is decided by **grid alignment**:
  `|DTFT|` equals `|rfft|` only on the waveform's own DFT bins, spaced
  `1/T`. When `T·Δf` is an integer the field's axis is a subset of those
  bins, phase cannot reach the answer, and two same-`|rfft|` waveforms give
  **exactly** the same loss. Off that alignment it can. On a two-path
  channel over a 25 Hz axis, 500 Hz bursts of 20 and 40 cycles (`T·Δf` = 1
  and 2) spread 0.0000 dB, while 19, 21 and 41 cycles (0.95, 1.05, 2.05)
  spread 0.066, 0.055 and 0.043 — and 21 cycles is *narrower* than 20, so
  this is not a bandwidth effect. Either way different signals get
  different losses, which is the point of passing the waveform.

It is **not** `RunMode.INCOHERENT_TL`, which sums intensities over paths
(Bellhop and Kraken only). Bellhop's sums its ray arrivals — Ainslie's
Eq. 11.47, incoherent "in the ray sense", which he marks invalid when the sonar
or target is within a few wavelengths of the sea surface, every Lloyd mirror;
Kraken's sums its modes (Jensen et al. Eq. 5.18), the "mode sense" Eq. 11.47
is not. Jensen's
semicoherent loss (§3.3.5.4) is a third thing again, and he calls that family
"somewhat informal and partially empirically based".

`sound_exposure_level` integrates `p(t)²` from `synthesize_time_series` —
Abraham's energy flux density integral (§3.2.1.5), ISO 18405's sound exposure:

```python
sel = H.sound_exposure_level(source_waveform=tone_burst(40e3, 800, sample_rate=fs)[1],
                             sample_rate=fs)   # dB re 1 µPa²s
```

There is **no source-level argument** — the level rides on the waveform's
amplitude, because `synthesize_time_series` reproduces the source waveform
where `H` is unity. For a source level `SL` in dB re 1 µPa² m²:

```python
unit = waveform / np.sqrt(np.mean(waveform ** 2))
sel  = H.sound_exposure_level(source_waveform=unit * 1e-6 * 10 ** (SL / 20),
                              sample_rate=fs)
```

For the propagation term alone, pass a waveform of unit **energy** in the
reference units, `∫u² dt = (1 µPa)²·1 s`, and add the source level
afterwards as an **energy** source level, `ESL = SL + 10log10(T)` (Ainslie
Eq. 3.155). Not the rms-normalised `unit` above: its result already holds
the pulse's own `10log10(T)` and the 120 dB between Pa and µPa, so adding
ESL to it counts both twice (230 dB instead of 130 below). The two routes
agree exactly: `SL` = 190 dB at 1 m, a 10 ms burst, 100 m of spherical
spreading gives 190 − 40 + 10log10(0.01) = **130 dB re 1 µPa²s** either way:

```python
fs, SL, r = 48000.0, 190.0, 100.0
f = np.arange(1.0, 23999.0, 1.0)
H = Field(data=(np.exp(-2j * np.pi * f * r / 1500.0) / r)[None, None, :],
          coords={'depth': np.array([10.0]), 'range': np.array([r]),
                  'frequency': f})
waveform = tone_burst(1000.0, 10, sample_rate=fs)[1]          # 10 ms
T = waveform.size / fs

unit = waveform / np.sqrt(np.mean(waveform ** 2))
H.sound_exposure_level(source_waveform=unit * 1e-6 * 10 ** (SL / 20),
                       sample_rate=fs, t_start=0.0)   # 130.0

u = waveform / np.sqrt(np.sum(waveform ** 2) / fs) * 1e-6     # unit energy
loss = H.sound_exposure_level(source_waveform=u, sample_rate=fs, t_start=0.0).dB           # -40.0, i.e. -TL_E
(SL + 10 * np.log10(T)) + loss                                 # 130.0
```

The last two are the **dual metric** impulsive-exposure criteria are written
in — "frequency-weighted SEL and unweighted peak sound pressure level", either
one exceeding its threshold being sufficient (Southall et al. 2019). Neither
substitutes for the other, and a peak is a property of the waveform in *time*,
so no reduction of `|H(f)|` yields it. One asymmetry worth knowing: SEL is
exactly invariant to the output sample rate (Parseval), while the peak is not
— a maximum is a sample. Synthesising at 8 kHz to 1.6 MHz moved the peak
**0.0615 dB** and the SEL **0.0000 dB**. Both are read off the trace at the
waveform's own rate, the trace a recorder at that rate holds.

Its band window defaults to `'boxcar'` (no taper), as `synthesize_time_series`'s
does, because a window removes energy the integral is defined to count: a
5-cycle 500 Hz burst over a 25 Hz–4 kHz band reads 52.675 dB flat and
35.572 dB with a Hann, 17 dB light, purely because 500 Hz sits low in the
band. A band narrower than the waveform costs the SEL the energy outside it,
and the warning `sound_exposure_level` gives then states the band's share of
the waveform's energy ("the band holds 91.5 % ..., -0.39 dB"); widen the band
to keep the rest.

**Neither one gates.** Both keep a late path's energy; only its *interference*
goes. Discarding the path itself is `.truncate_response`, which answers a
receiver-side question about one cell.

```python
from uacpy.acoustic_signal import lfm_chirp

source_band = uacpy.Source(depths=25.0, frequencies=np.arange(150.0, 450.1, 0.5))
receiver_line = uacpy.Receiver(depths=60.0, ranges=np.linspace(1000.0, 3000.0, 9))
H = Bellhop(n_beams=3000).run(env, source_band, receiver_line,
                             run_mode=RunMode.BROADBAND)

sample_rate = 4000.0
t_src, waveform = lfm_chirp(150.0, 450.0, 0.04, sample_rate=sample_rate)
series = H.synthesize_time_series(source_waveform=waveform,
                                  sample_rate=sample_rate)

series.isel(depth=0).plot(stacked=True)
```

The moveout across the nine traces is the travel time to each range — the
figure is a record section, and it comes out of the same `Field` container as
everything else.

**The frequency grid sets the record length.** A transfer function sampled
every `Δf` represents a trace exactly `1/Δf` long. That is why the run above
uses `Δf = 0.5 Hz` (a 2 s window, enough to hold the spread of arrivals out to
3 km) rather than a coarser grid: a longer record needs **more model
frequencies**, not a faster sample rate. uacpy warns rather than aliasing
silently when the receiver span outruns one shared window, and
`t_start='reduced'` gives each range its own window instead, which needs to
hold only the dispersion.

The window opens on what the Field states about its medium. `Field.speeds` is a
`SoundSpeeds` record of named speeds: `surface` and `water_max` (Bellhop;
on a Field from `Arrivals.transfer_function`, `water_max` is the first
arrival's `r/τ`, a lower bound of the fastest water speed), `water_min` (mpiramS), and `waveguide_min` / `waveguide_max` from the run
settings. The record opens before the estimated first arrival `r / c` on the
fastest of `water_max` (else `waveguide_max`) and `surface` — `r` the distance
from the source to the nearest cell, the straight line where the Field states
its source and receiver depths, and the horizontal range where it does not or
where its `water_max` is a first arrival's `r/τ` (a field built from
arrivals, which states no `surface` speed) — by a tenth of its
length or by four inverse bandwidths (`4/B`, room for the band-limited onset of
the first path), whichever is longer and at most half; the rest of the record
holds the paths behind it. It warns
when it ends before `r / c` at the slowest stated water speed (`water_min`,
else `surface`, else `waveguide_min`), since every later path then folds onto
its start. That is a weaker test than Jensen et al.'s eq. 8.16, which sizes the
record by the minimum modal group velocity over the band (*Computational Ocean
Acoustics*, sect. 8.2.1.3) — below the water speed at the Airy phase (sect.
2.4.5.2), and not known to the Field — so a quiet record can still cut a slower
modal tail or a steep bottom-bounce multiple. `t_start=` replaces that placement, on `impulse_response` /
`to_time_trace` / `synthesize_time_series` and on a model's `TIME_SERIES` run
alike. On a model's `TIME_SERIES` run with `output_duration` unset, the IFFT
engines (Kraken, Scooter, RAM, OASP, OASSP) run once on a record estimated from
the inputs. Its base is the record that holds the arrivals the inputs bound: it
opens just before the nearest receiver range at the fastest speed of the
waveguide (Jensen et al., sect. 8.2.1.3, eq. 8.15, `t_min ≤ r/c_max`) and
reaches the farthest range at the slowest speed, plus the pulse. That bound is
the slowest straight path. The modes' group velocity falls below the water
speed at the Airy phase, "the so-called Airy phase forming the tail of a
transient modal arrival" (sect. 2.4.5.2), and Jensen et al. size the window by
that minimum (eq. 8.16), which is known only after the mode computation. At
short range, "the steep bottom and surface-bounce signals and their multiples
will constitute the 'tail' of the signal", and "the time window is best
determined by trial and error, i.e. by increasing T until a stable result is
obtained" (sect. 8.2.1.3). The record is three times that bound (uacpy
guidance), a factor chosen by
measurement: one run on it held the response, with no fold warning, in 58 of
63 cases (Kraken, Scooter, RAM and OASP; 100 m of water over sand, fluid and
elastic, clay, silt, gravel, limestone and granite, a 200 m shelf and 1000 m of
water over sand; 1 to 20 km; Ricker pulses at 50, 200 and 1000 Hz), for three
times the solves of the bound alone. The five it did not hold are on Scooter,
RAM and OASP: 1 km and 5 km in 1000 m of water at 50 Hz, and 1 km on the
shelf at 200 Hz. Kraken runs a band past field.exe's 1000 frequencies as
several field.exe decks, joined into one result
([Kraken](../models/kraken.md)). `run_settings.time.output_duration` holds the
record the result used and `output_duration_origin` says it was estimated; a
`run_settings()` preview reports it with its solves. Where a record is short,
the fold warning measured on the trace says so and names the
`output_duration=` to pass: the estimate when the record in use is shorter,
otherwise twice the record, the trial and error of sect. 8.2.1.3 being the
caller's; a record an engine knob fixes (OASP's or OASSP's `n_time_samples`)
gets that knob named instead, and a record the call's
band fixes (a multi-frequency Source) a finer frequency step,
the record being 1/Δf. A record the caller set (`output_duration=`) is the record, passed
as given; the trace is 1/Δf of the grid it is synthesised from, and a `FallbackWarning` states
it when the two differ (OASP's and OASSP's own power-of-two ladder, or a pulse band of fewer
than 9 bins on the record subdivided so it resolves an arrival). Beside a band the call names
(a multi-frequency `Source`), which fixes the record
at its 1/Δf, `output_duration=` is refused, naming both. The span check times the receiver ranges with `surface` (else
`waveguide_min`). `Field.synthesis_floor` is the FFT length the producer's own
transform used (mpiramS's `Nsam`, OASP's `NX`, OASSP's `NT`), a record of the
run; the synthesis sizes its own record from `sample_rate` and `Δf`. Both are
the Field's attributes, written by `to_dict()` and `to_xarray()`, and a
`metadata=` naming one of them, or `c0` / `c_max` / `n_time_samples`, is
refused.

Other knobs: `window=` applies a spectral window across the whole band
before the IFFT. It defaults to `'boxcar'`, no window, on every route
(`None` takes that documented default too) — the received spectrum is the
source spectrum times the channel transfer function, with no extra filter
(Jensen et al., *Computational Ocean Acoustics*, sect. 8.2.1.1), whereas a Hann there costs 0.8–7.7 dB on
ordinary pulses. A bare impulse response's hard band edges then ring
(highest sidelobe 13 dB below the peak untapered, 32 dB with a Hann:
Abraham, *Underwater Acoustic Signal Processing*, sect. 4.10 and 4.10.6), so
pass `window='hann'` to display `h(t)` without that ringing. A band that
cuts the waveform's spectrum warns: a synthesis, a trace or a peak map when
the cut moves the pulse's peak by more than 0.1 dB, naming the waveform's
support (its spectrum within 40 dB of its peak) and what `window='hann'`
would weight the spectrum's peak by; an SEL map when the band holds more than
0.1 dB less than the waveform's whole energy, stating the share it holds — for
a weighted map, its whole weighted energy, which a weighting that lifts the
spectrum's tail (VHF, HF) carries far past the unweighted support.
`t_start=` moves the time window. Every trace is at exactly its
`sample_rate`. The methods tag their output
`phase_reference='time_domain_native'`, because from there on the payload is
`p(t)` whatever convention `H(f)` carried.

---

## 6b. Weighted, accumulated and moving-source exposure

Southall et al. (2019) write their exposure criteria in the frequency-weighted
SEL, "the time integral of the square of the instantaneous frequency-weighted
sound pressure", and call it "a measure of sound energy of exposure
accumulated over time and over multiple exposures". Three things follow, and
each is one argument or one call.

**A weighting is one argument, `weighting=`, on every exposure entry point.**
It takes a hearing group of `uacpy.noise.HEARING_GROUPS` (`'LF'`, `'VHF'`, …),
**your own function** `W(frequency) -> dB`, or **your own table**
`(frequencies, W_dB)`, interpolated in log-frequency with no weight outside
it. DC never counts.

| Entry point | What is weighted |
|---|---|
| `uacpy.acoustics.sound_exposure_level(p, fs, weighting=)` | a pressure record (any shape, time on `axis`) |
| `uacpy.acoustics.weighted_pressure(p, fs, weighting)` | returns `p_w(t)` itself, time-aligned |
| `Field.sound_exposure_level(source_waveform=, sample_rate=, weighting=)` | `H(f)·10^(W/20)` before synthesis |
| `Field.sound_exposure_level(weighting=)` on a **time-domain** Field | the traces it holds (TIME_SERIES runs, SPARC, synthesised output), whole and at their own rate; no waveform, `sample_rate=`, `window=` or `t_start=` (cut the record first with `.window(time=…)`) |
| `uacpy.acoustic_signal.sound_exposure(x, fs, weighting=)` | each FFT bin, so the decidecade bands hold the weighted exposure |
| `Field.broadband_loss(source_spectrum=, weighting=)` | the band weights `|S(f)|²·10^(W/10)` of the band route (a received-level map from `.at_source_level`); the map records the weighting |
| `uacpy.acoustics.frequency_weighting(f, weighting)` | evaluates any of the three forms on your grid |

```python
from uacpy.acoustics import sound_exposure_level, frequency_weighting

sel_vhf = H.sound_exposure_level(source_waveform=waveform, sample_rate=fs,
                                 weighting='VHF')    # a map
sel_vhf.weighting                                                  # 'VHF'

my_table = ([100.0, 1000.0, 10000.0], [-30.0, 0.0, -10.0])         # yours
sound_exposure_level(recording, fs, weighting=my_table)            # a number
```

The weighting multiplies the spectrum by `10^(W/20)` itself — no truncated
filter, whose leakage would sit above the 70–110 dB the hearing groups reach
at 10–50 Hz. A tone at `f` loses exactly `W(f)` (to 0.002 dB, 20 Hz–20 kHz,
every group), and an event's weighted SEL does not depend on how much silence
its record holds: the FFT grid is 1 Hz or finer whatever the record length,
and the little the weighting spreads past the record's ends is counted. A
record too long for one FFT is filtered in overlapping blocks, exactly above a
few hertz; a `np.memmap` is read one block at a time. The peak SPL stays
unweighted, as Southall's dual metric defines it.

**Several events add their energies.** `sum_levels_dB(sel_a, sel_b, …)` (or
one stacked array with `axis=`) is the cumulative SEL of distinct events; `N`
identical ones add `10·log10(N)`.

**Over a record, `cumulative_sound_exposure_level`** gives the SEL accumulated
at the end of every `step`, so you see *when* a criterion is crossed, not only
whether. `reset=` restarts the sum every period — the 24 h accumulation
Southall et al. (2007) proposed and the 2019 criteria keep as a precautionary
choice. The last value is `sound_exposure_level` of the record exactly.

```python
from uacpy.acoustics import cumulative_sound_exposure_level

running = cumulative_sound_exposure_level(record, fs, step=1.0,
                                          weighting='VHF', reset=86400.0)
t, sel = running                                 # it unpacks as two arrays
crossed = t[np.argmax(sel >= 140.0)] if sel[-1] >= 140.0 else None
running.plot(criterion_dB=140.0)                 # plot_cumulative_exposure
```

**Along a source track, `track_exposure`.** A source firing along a straight
line delivers to a receiver `d` from it the energy sum of one shot's SEL at
each shot's distance, `r_i = √(d² + (x_i − a)²)`. The single-shot map comes
from any model; the environment is taken to be the same along the line. A
shot between two ranges of the map takes its SEL interpolated in dB, or in
energy next to a no-energy cell (`-inf`), which holds no level.

```python
positions = np.arange(-2000.0, 2000.1, speed * interval)   # one per shot
sel_cum = sel_vhf.track_exposure(positions,
                                 closest_approach=np.geomspace(20, 3000, 80))
plan = sel_vhf.at(depth=25.0).track_exposure(
    positions, closest_approach=np.linspace(20, 2500, 60),
    along=np.linspace(-3000, 3000, 121))                    # plan view
plan.plot(positions=positions, contours=[140.0])            # plot_track_exposure
each = sel_vhf.track_exposure(positions, closest_approach=[200.0],
                              per_event=True)               # one SEL per shot
passage = each.at(depth=25.0, range=200.0)                  # over 'position'
```

`per_event=True` returns the summands instead of their sum: each event's SEL
at the receiver on a `position` axis (the events' along-track positions),
interpolated as the total interpolates it, so a receiver's exposure along the
passage is one slice and its energy sum is the cumulative SEL.

On the result, `range` is the **closest-approach distance**, not a range from
one source, and `.track_events` (the number of events summed) says so; its
plot labels the axis "Distance from track" and the colorbar "cumulative SEL,
N events". Every exposure or peak map is captioned and printed by the band it
spans and its weighting ("Frequency band 0.025-20 kHz, VHF-weighted"); the
one frequency it pins is the waveform's spectral centroid on the band, and
the repr marks it so. A shot nearer than the
map's first range or farther than its last is refused rather than dropped:
its share of the sum is unknown. The distance inside which a criterion is
reached is the outermost crossing of the curve, the computation of a
detection range:

```python
from uacpy.sonar import detection_ranges
reach = detection_ranges(sel_cum.ranges,
                         signal_excess_dB=sel_cum.at(depth=25.0).data - 140.0)
```

**A continuous source is one event per interval.** A vessel, a vibrator or a
DP thruster has no shots: sample its passage every `Δt`, positions `v·Δt`
apart, and each event's SEL is the level it holds at the receiver over that
interval plus `10·log10(Δt / 1 s)` — the energy of a constant-power interval
(Ainslie, *Principles of Sonar Performance Modelling*, Eq. 3.155). `Δt` short
against the passage keeps each event's range nearly constant. Both exposure
routes reach the track sum. The waveform route synthesises `Δt` seconds of
the source's noise through `H.sound_exposure_level(...)`. The band route
averages the loss over the band, weighted by the source spectrum, sets the
level with `at_source_level`, and hands `track_exposure` the received-level
map with `event_duration=`:

```python
from uacpy.acoustics import frequency_weighting
from uacpy.units import knots_to_mps

f = np.asarray(H.coords['frequency'])                       # the BROADBAND grid
density = 10 ** (150.0 / 10) * np.minimum(1.0, (100.0 / f) ** 2)  # µPa²/Hz at 1 m
weighted = density * 10 ** (frequency_weighting(f, 'LF') / 10)
loss = H.broadband_loss(source_spectrum=np.sqrt(density), weighting='LF')
level = loss.at_source_level(10 * np.log10(np.sum(weighted) * (f[1] - f[0])))
dt, speed = 1.0, knots_to_mps(10.0)
passage = level.track_exposure(np.arange(-5000.0, 5000.0, speed * dt),
                               closest_approach=np.linspace(20.0, 2000.0, 40),
                               event_duration=dt)
```

`broadband_loss` weights the band by `|source_spectrum|²`, so the spectral
density goes in as its square root, and `weighting=` multiplies it by
`10^(W/10)` — the weighted spectrum, integrated across the band as Southall et
al. (2019) weight an exposure — and records the weighting on the map (`'LF'`),
as the waveform route's `sound_exposure_level(weighting=)` does; the level is
the weighted spectrum's total. `event_duration=` is refused on an SEL map,
which is already one event's energy, and required on a level map.

[Example 47](../../uacpy/examples/example_47_moving_source_exposure.py) runs
the whole chain for a sparker survey: single-shot maps unweighted and weighted,
the sum against distance with the Southall Table 7 thresholds, the plan view,
and one receiver's record, whose accumulated SEL equals the energy sum of its
shots' single-shot SELs to 0.01 dB.

## 6c. Particle velocity, vector-sensor output and intensity

A hydrophone records the pressure. A vector sensor records the pressure and
the particle velocity, the motion of the water, and the two together say which
way the sound is going: their product is the acoustic intensity, the flow of
acoustic power. No engine computes the velocity; uacpy derives it from the
modelled pressure by Euler's equation, `v = (i/(ωρ))·∇p`, on any complex
pressure `Field` from any engine that keeps the phase, so one code path serves
Bellhop, Kraken, Scooter, RAM and OASP alike. The result is a `VectorField`:
the pressure and the velocity components, each an ordinary `Field` that
slices, synthesises, saves and plots as a pressure field does.

The conventions are the package's own and there is one of each: `exp(+iωt)`,
so `v = (i/(ωρ))·∇p`; `v_r` positive away from the source and `v_z` positive
down, like depth; a sensor frame with z down and `bearing_deg` from its x axis
toward its y axis; complex intensity `½·p·v*` on peak amplitudes; levels in dB
re 1 nm/s and re 1 pW/m²; and every derivation warning held to a worst-case
error of 0.5 dB against the local velocity scale, the magnitude of the
velocity vector, about `|p|/(ρc)`. A component much weaker than the vector
(`v_z` in near-horizontal propagation) has a larger error relative to its
own size, which the checks do not report.
[Units & Conventions](../../DOCUMENTATION.md#particle-velocity-and-intensity-conventions)
states them, the [theory page](../theory/particle_velocity_and_intensity.md)
derives them with their sources, and
[DOCUMENTATION §8](../../DOCUMENTATION.md#particle-velocity-vector-sensors-and-intensity)
lists every refusal code. The figure of *Drawing a vector* below is drawn by
the page's figure script; the other snippets of this section are condensed
illustrations of the API.

### A vector sensor, from the source waveform to its channels

```python
import numpy as np
import uacpy
from uacpy import Receiver, RunMode
from uacpy.models import Scooter

f = np.linspace(150.0, 250.0, 101)                  # the band, Hz
source = uacpy.Source(depths=25.0, frequencies=f)   # the run's band
h = 1500.0 / f.max() / 50                           # λ/50 at its top: 0.12 m
sensors = Receiver(depths=[40.0, 50.0, 60.0], ranges=[3000.0])
grid = sensors.with_gradient_stencil(depth_spacing=h, range_spacing=h)

model = Scooter(n_mesh=563)                       # see step 2
H = model.run(env, source, grid, RunMode.BROADBAND)
env_run = model.projected_environment(env, source, grid, RunMode.BROADBAND)
vs = H.particle_velocity(env_run, receiver=sensors)
traces = vs.synthesize_time_series(source_waveform=w, sample_rate=fs)
xyz = traces.to_sensor_axes(bearing_deg=35.0)       # p, v_x, v_y, v_z
xyz.plot(show_hodograph=True)
```

Each step is one decision:

1. **The stencil.** A gradient needs samples a short distance either side of
   each sensor, not a fine grid everywhere. `with_gradient_stencil` lays five
   points per axis around each position (`x − 2h … x + 2h`), 25 cells per
   sensor, which also gives the two samples a second-order one-sided
   difference needs where a sensor sits at the sea surface, on the seafloor or
   on a layer interface. Take `h` about λ/50 at the highest frequency and the
   slowest sound speed of the run: the centred difference's own error is then
   about 0.02 dB and the one-sided one's 0.05 dB, which leaves most of the
   0.5 dB target to the engine.
2. **The run** is an ordinary `BROADBAND` run on that receiver, so `H(f)` is
   known on the stencil. A narrowband `COHERENT_TL` run works the same way and
   gives the velocity phasors at one frequency. Scooter interpolates its field
   in depth between the nodes of its mesh, and a stencil sized at 250 Hz is
   finer than λ/50 at the lower bins, where the default mesh misses the target
   (0.74 dB at 150 Hz in 100 m of water, with the band's lowest frequency,
   150 Hz, as the deck's frequency line, from which the binary re-sizes the
   mesh at every bin, `scooter.f90:106`): `n_mesh=563` is the count the
   derivation's warning names for that band, and with it the derivation is
   silent.
3. **The environment the engine ran on.** `particle_velocity` needs the
   densities and the boundaries between the media, which a result does not
   carry. Scooter is range-independent: handed a sloping seafloor, it runs on
   a flat one after a `FallbackWarning`, and the field it returns is water
   down to that flat seafloor. `projected_environment` returns the
   environment of that call, as the engine received it.
4. **The derivation.** `receiver=sensors` returns the velocity on the
   sensors alone, the derivative taken on the stencil around them.
5. **The channels.** The source waveform is the source pressure in Pa at
   1 m, the one a pressure synthesis takes; through the velocity's transfer
   function `H_v(f) = (i/(ωρ))·∇H(f)` it gives the velocity in m/s. One
   record is placed for every channel, by the pressure, so `p(t)` and `v(t)`
   stay aligned sample for sample, and each synthesis notice is said once.
6. **The sensor's axes.** `to_sensor_axes(bearing_deg)` projects the radial
   component on the sensor's horizontal axes: `bearing_deg` is the direction
   from source to sensor, measured from the sensor's x axis toward its y
   axis, so with x north and y east it is the compass bearing. The result's
   `orientation` records it, in [0, 360) (`30.0` for `bearing_deg=30.0`,
   `270.0` for `bearing_deg=-90.0`).
7. **The plot.** A record at a few cells draws as stacked traces, the
   pressure first; `show_hodograph=True` adds the particle motion in the
   top, side and front planes, where an interference field's elliptical
   motion shows (Fahy, *Sound Intensity*, §3.7.3).

### North, east, down

A whole 2-D field, not one sensor, goes to north, east and down with the
transect the run recorded (the environment's, stamped on every result):

```python
env = uacpy.data.fetch_environment(A, transect_to=B, date=DATE)   # sets env.transect
vf = model.run(env, source, receiver).particle_velocity(env)
ned = vf.to_north_east_down()       # v_north, v_east, v_down at every depth and range
ned.intensity().azimuth()           # compass direction of the energy flow, cell by cell
```

Each range is rotated by the bearing of the great circle at that range,
`x = v_r·cos B(r)`, `y = v_r·sin B(r)`, `z = v_z`, equal to
`to_sensor_axes(B(r))` cell by cell. `ned.orientation` is `'north_east_down'`
where `to_sensor_axes(30.0).orientation` is `30.0` and a cylindrical vector's
is `None`: `orientation` says which axes a vector is on, is kept through
`save` / `load` / `to_xarray` and by every vector derived from it
(`at`, `window`, `intensity()`, a synthesised record), and is shown in the
repr (`velocity x/y/z m/s (north, east, down)`). The plots use it: the level
panels are titled North, East and Down, and the traces `v_N`, `v_E`, `v_D`
(`I_N`, ... for an intensity) with the hodograph views north–east,
north–down and east–down. The bearing changes along range because
the meridians converge: for A = (45.0, −5.0) and B = (45.0, −3.73), 99.9 km
due east on average, it is 89.551° at the source, 90.000° at the middle and
90.449° at B. `azimuth()` of the result is that compass bearing, in
[0°, 360°) as every bearing uacpy stores is (kind `bearing`). The source is at
the transect's start. Only the horizontal
rotation of a 2-D field is applied. A vector measured in a sensor's body
frame reaches north, east and down only through the sensor's heading, pitch
and roll, given as `orientation=('north_east_down', heading, pitch, roll)` or
applied with `rotate_axes` (see *A tilted sensor: yaw, pitch and roll* below).
The top view of the hodograph of
NED traces is north–east. The arrow plots (`plot_vector_field(style='arrows')`,
`plot_intensity`) draw the radial and vertical parts, so draw the vector
before converting it.

The rotations take no environment and compose: a vector already on sensor
axes, its `orientation` known, is turned to the new axes (about the vertical
when it has no pitch and no roll; a tilted one is first taken back to its
reference axes with its attitude matrix), so
`vf.to_north_east_down().to_sensor_axes(30.0)` equals
`vf.to_sensor_axes(30.0)` and
`vf.to_sensor_axes(30.0).to_north_east_down()` equals
`vf.to_north_east_down()`.
What `x` is on each orientation:

| `orientation` | x axis | how the vector got there |
|---|---|---|
| `None` (cylindrical) | radial, away from the source | a derivation, `particle_velocity` |
| a float `β` | at the compass heading `B(r) − β` (north when `β = B(r)`), the propagation at `β` from it | `to_sensor_axes(β)`, or a `rotate_axes` yaw alone from the propagation (a yaw `ψ` is `β = −ψ`) |
| `'north_east_down'` | north (y east, z down) | `to_north_east_down()`, or turns from north, east, down that cancel |
| a tuple `(reference, yaw, pitch, roll)` | the reference's x axis tilted by the angles | `rotate_axes(...)` with a pitch or a roll, or a yaw alone from north, east, down |

A sensor-frame vector with `orientation=None` (a hand-built one) is refused
(`vector.orientation_not_known`): nothing ties its axes to the propagation.
A vector without a recorded `transect` (`vector.no_transect`) can be turned
between bearings and between attitudes of one reference, but not from the
propagation to north, east and down or back.

### A tilted sensor: yaw, pitch and roll

A sensor has a heading and, hanging in the water, a tilt. Pick the heading
reference first, then tilt:

```python
ned  = vf.to_north_east_down()                                     # x north, from B(r)
body = ned.rotate_axes(yaw_deg=45.0, pitch_deg=-5.0, roll_deg=2.0)  # compass sensor: heading 45°, tilted
xyz  = vf.to_sensor_axes(bearing_deg=30.0)                         # heading relative to the propagation
body = xyz.rotate_axes(pitch_deg=10.0, roll_deg=-3.0)              # the same sensor, tilted

body.orientation          # ('north_east_down', 45.0, -5.0, 2.0)  or  ('propagation', 330.0, 10.0, -3.0)
body.to_north_east_down() # back, from the recorded attitude

meas = VectorField({'x': vx, 'y': vy, 'z': vz}, frame='sensor',
                   orientation=('north_east_down', heading, pitch, roll))
meas.to_north_east_down() # measured data with its IMU attitude: no transect needed
```

Example 52 (`example_52_vector_sensor_recording_against_a_model.py`) runs this on a
stand-in recording and compares it with the model.

The two references fit two sensors. A compass-fixed sensor (a heading from an
IMU, `'north_east_down'`) has its yaw from north, and `to_north_east_down()`
gives back the field in north, east, down. A sensor aligned with the local
propagation (`'propagation'`, the radial direction at each range) has its
yaw from the radial axis, a bearing `β` being a yaw of `-β`; reaching north
from it needs the transect. An attitude with no pitch and no roll is stored as
its shorthand where it has one: a heading alone from the propagation as the
float `−yaw`, no heading from north, east, down as `'north_east_down'`; a
heading alone from north, east, down stays a tuple.

The angles are the IMU convention: x forward, y starboard, z down; yaw turns x
toward y, pitch is positive nose up, roll is positive with the starboard side
down, applied in that order, each about the axis the one before has moved (the
matrices are in the theory page). Pitch and `declination()`, which is positive
down, have opposite positive senses: the x axis of a sensor pitched +10° has a
declination of −10°, and a horizontal vector along the old x axis has +10° in
the new axes at zero roll (`(cos θ, sin θ·sin φ, sin θ·cos φ)` for pitch θ and
roll φ). Data from a naval-architecture frame (x forward, y port, z up, pitch
positive bow down) needs its pitch and yaw negated. The angles of
`rotate_axes` are relative to the axes the vector is already on, so tilts
compose (`rotate_axes(yaw_deg=a).rotate_axes(yaw_deg=b)` is a yaw of `a + b`).

There is one attitude per vector, not one per cell. To tilt each sensor of
an array on its own, take it out and rotate it:
`vf.at(depth=50.0, range=900.0).rotate_axes(...)`.

### Beamforming one vector sensor

The four channels of a sensor, `d = [p, ρc·v_x, ρc·v_y, ρc·v_z]` (`in_pressure_units()`
scales the velocity by the `ρc` the vector records), are all a beamformer
needs, and uacpy gives them;
the weights are a few lines to write. With `u` the look direction toward the
source, `u = (cos δ cos β, cos δ sin β, sin δ)` (azimuth `β` from x toward y,
declination `δ` positive down), the beam is `b = a·p − (1 − a)·ρc·(u·v)`, which
for a plane wave from the direction `u_s` is `p·(a + (1 − a)·cos ψ)`, `ψ` the
angle between `u` and `u_s`. There is no delay, and the weights do not depend
on frequency. The pattern is `(1 + A·cos ψ)/(1 + A)` with `a = 1/(1 + A)`:

| pattern | `a` | `A` | directivity `3(1 + A)²/(3 + A²)` | DI in isotropic noise | `ψ = 90°` | `ψ = 180°` |
|---|---|---|---|---|---|---|
| dipole | 0 | ∞ | 3 | 4.8 dB | null | 0 dB |
| cardioid | 1/2 | 1 | 3 | 4.8 dB | −6.0 dB | null |
| supercardioid | 1/2.7 | 1.7 | 3.71 | 5.7 dB | −8.6 dB | −11.7 dB |
| hypercardioid | 1/4 | 3 | 4 | 6.0 dB, the most an omni and a dipole give | −12 dB | −6 dB |

A 2-D model's `VectorField` is cylindrical; `to_sensor_axes(bearing_deg)` puts
the radial direction at the azimuth `bearing_deg`, so the source is at
`(bearing_deg + 180°) mod 360°`, and at the declination `atan((z_source −
z_sensor)/range)`, positive for a source below the sensor.

```python
xyz = vs.to_sensor_axes(bearing_deg=35.0).in_pressure_units()   # ρc·v, one sensor, one frequency
d = np.array([xyz.pressure.data.item(),
              *(part.data.item() for part in (xyz.x, xyz.y, xyz.z))])
beta = np.radians(np.arange(0.0, 360.0))[:, None]         # azimuth, x toward y
delta = np.radians(np.arange(-90.0, 91.0))[None, :]       # declination, down
u = np.stack([np.cos(delta) * np.cos(beta), np.cos(delta) * np.sin(beta),
              np.sin(delta) + 0 * beta], axis=-1)         # toward the source
a = 0.5                                                   # the cardioid
power = np.abs(a * d[0] - (1 - a) * (u @ d[1:])) ** 2     # (azimuth, declination)
az, dec = np.unravel_index(np.argmax(power), power.shape)
print(f"peak at azimuth {az}°, declination {dec - 90}°")
```

For a source at 100 m seen from a sensor at 50 m and 300 m in range (a free
field at 1 kHz, `bearing_deg=35`; a broadband `vs` is cut to one bin with
`vs.at(frequency=…)` first), the scan peaks at azimuth 215° and declination 9°,
the source's 35° + 180° and `atan(50/300) = 9.5°`. The sensor is a point and
the DI is that of isotropic noise; self-noise on the velocity channels lowers
it (Jensen et al., *Computational Ocean Acoustics*, §10.8, p.771). The
derivation is in [the theory
page](../theory/particle_velocity_and_intensity.md#beamforming-one-vector-sensor-the-recipe-of-the-results-guide).

An array of vector sensors is the same call with more sensor positions;
[arrays §3](arrays.md#3-conventional-bartlett-beamforming) takes it from there.
On plain arrays, outside any `Field`, the same gradient is
`uacpy.acoustics.particle_velocity` and the products are
`uacpy.acoustics.complex_intensity` and
`uacpy.acoustics.instantaneous_intensity`.

### The environment to pass

The derivation reads the density of each cell (`env.water_density` down to
the seafloor at that range, then the seabed's layer or half-space) and where
the media meet, because a difference must not span two of them: `∂p/∂z` jumps
across a fluid–fluid interface while the pressure and the normal velocity do
not. A cell on an interface belongs to the upper medium, so the water's `v_z`
is the one at the seafloor. Given the environment you described rather than
the one the engine ran on, a collapsed run's seafloor and seabed density land
where the engine's field is still water, and the velocity below the described
seafloor is wrong by about the density ratio. So whenever a run warned that it
collapsed something, derive on `model.projected_environment(...)`, called with
the arguments of that run; it gives the same `FallbackWarning`s and launches
nothing. Two engines discretise range dependence inside the run, Kraken's
range segments and RAM's profile updates: near a step their seafloor can
differ from the projected one by up to a segment.

The same environment draws the map the engine actually computed,
`tl.plot(env=env_run)`: under Scooter, the flat seafloor its field fills, not
the slope it was handed ([environment §7](environment.md#7-collapse-policy)).

### What limits the derivative, engine by engine

The stencil's own error is one limit. The other is the engine: several
interpolate their complex field linearly between samples they computed, and
inside one such cell every stencil reads the chord slope, a first-order error
of up to `k·H/2` of the velocity scale for a cell of size `H` (`k·H` where the
difference is one-sided), whatever the spacing; one resamples its field in a
way no bound covers. The derivation reads these limits from the field's run
record (`field.run_settings.engine`) and warns, with the knob value that
meets the target, where one exceeds it:

| Engine | ∂/∂r | ∂/∂z | What the derivation checks, and the knob it names |
|---|---|---|---|
| Bellhop | the output grid | the output grid | `BROADBAND` is synthesised from arrival delays stored in single precision (`Bellhop/ArrMod.f90:54,64`), a phase error of `ε·k·R` at range `R`: a **minimum** centred spacing, about 1.6 cm at 15 km and 5 cm at 50 km; it names that spacing, or `RunMode.COHERENT_TL` per frequency |
| Kraken | the output grid: the modal sum at any range | the mode mesh: the eigenvectors come from the first, coarsest mesh (`Kraken/kraken.f90:269`) and are interpolated linearly to the receiver depths (`misc/calculateweights.f90:49`) | the chord slope in a mesh cell, per bin at that bin's mesh; names `n_mesh` |
| Scooter | the output grid: the Hankel transform at any range | the same linear interpolation (`Scooter/scooter.f90:667`) | as Kraken; names `n_mesh` |
| RAM, `mpirams` (the backend for a velocity) | the march stops at each requested range, refusing ranges closer than 0.1 m, so the range spacing is at least 0.1 m | `dz` × `depth_decimation`, the complex field interpolated between the depths kept | where the march stopped, short of the range a field is labelled with (never past it), and the depth cell; names the range spacing, and `dz` with `depth_decimation` |
| RAM, Collins (`ramgeo`, `rams`, `ramsurf`) | the field written every `dr × ndr` and resampled onto the receivers with modulus and phase apart: exact on the written ranges, unbounded off them | as mpiramS | the depth cell; off the written ranges, one warning with no figure (the pressure and `v_z` of a cell off them, the `v_r` of a cell whose stencil reads off them), naming `backend='mpirams'` (no elastic seabed, no rough sea surface) and, within `max_output_ranges` (20 000) stencil spacings, `RAM(dr=h)` with every receiver range on multiples of `h` (past it, the `max_output_ranges` that holds them) |
| OASP | the deck takes only a uniform range axis, so give one at the spacing wanted, `range_spacing=None` on the helper | exact at any depth; receiver depths reach the deck at 1 µm and OASES holds them in single precision (a step of 3.8 µm at 50 m), and two depths it would hold as one are refused before the run | nothing |
| OAST, SPARC | — | — | refused: OAST's TL holds no phase (`velocity.no_phase`; run OASP), SPARC returns traces (`velocity.time_domain`; run an engine with `BROADBAND`) |

The bound inside an engine's cell depends on where the stencil's samples fall
in it and on the formula, not on the cell size alone: `(k/2)(H − 2h)` for the
centred difference, `k(H − h)` for the one-sided one. With the recommended
λ/50 stencil, the default 20-points-per-wavelength mode mesh of Kraken and
Scooter is within the target, and the derivation silent, for a sensor clear
of the boundaries, where the stencil is λ/50 at the bin's own frequency. In
a band the stencil is sized at the top bin, so it is finer than λ/50 at the
lower ones, and there the default mesh warns (bins below about 0.8·f_max);
the warning names the `n_mesh` to pass, already scaled to the deck's
frequency line. A sensor within two stencil steps of the sea surface, the
seafloor or a layer interface takes the one-sided difference there and needs
about twice the mesh, some 112 points per wavelength rather than 56: a seabed
vector sensor is the common case, and the warning names the `n_mesh` that
meets the target for the formula that warned. A stencil much finer than the
mesh reads the mesh's chord slope wherever it sits. Each model page has its
own paragraph on this.

These are the margins measured against the analytic Pekeris velocity (a
1700 m/s, 1.5 g/cm³ lossless seabed, the source at 25 m, three sensors at 5 km
clear of every component's nulls, a λ/50 stencil), as RMS over the sensors
of the complex error in dB: the pressure against `|p_ref|`, each velocity
component against the reference vector's magnitude `|v_ref|`, the
derivation's own measure. Where the derivation is silent, the test holds each
component to its engine's pressure error plus 0.5 dB. The last column is
`v_z` against its own size, which the target does not measure:

| Engine, run | f (Hz) | `p` | `v_r` | `v_z` | `v_z`, own size | Derivation |
|---|---|---|---|---|---|---|
| Kraken, default mesh | 100 / 400 | 0.08 / 0.15 | 0.07 / 0.13 | 0.01 / 0.07 | 0.04 / 0.17 | silent |
| Scooter, default mesh | 100 / 400 | 0.11 / 0.16 | 0.10 / 0.14 | 0.03 / 0.07 | 0.10 / 0.17 | silent |
| OASP, uniform range axis | 100 / 400 | 0.05 / 0.14 | 0.05 / 0.14 | 0.01 / 0.06 | 0.02 / 0.15 | silent |
| RAM `mpirams`, default grid | 100 / 400 | 1.22 / 1.13 | 1.14 / 1.01 | 0.57 / 0.57 | 2.22 / 1.46 | 100 Hz: the depth cell, naming `dz` and `depth_decimation`; 400 Hz silent |
| RAM `ramgeo`, `dz` 0.26 / 0.066 m | 100 / 400 | 1.09 / 1.25 | 1.00 / 1.15 | 0.63 / 0.45 | 2.52 / 1.25 | the range resampling, naming `backend='mpirams'` |
| Bellhop, Gaussian beams (`'B'`), `COHERENT_TL` | 100 | 6.16 | 5.65 | 3.07 | unbounded | silent |
| Bellhop, hat or Gaussian beams, `COHERENT_TL` or `BROADBAND` | 400 | 4.04–4.44 | 3.54–3.87 | 2.49–2.62 | 9.56–10.26 | silent |

What they say:

- **Kraken, Scooter and OASP** give both components within the target, and
  their `v_z` within 0.2 dB of its own size too. Take the vertical velocity
  from one of them.
- **RAM is within the target on both components**, past a pressure error of
  1.1–1.2 dB, but its `v_z` is 1.3–2.5 dB off its own size. Its stencil
  meets the target on the default depth grid at 400 Hz, and at 100 Hz the
  warning names the `dz` that does. A Collins backend's range stencil off the
  ranges it wrote is flagged with no figure; on them (100 Hz,
  `RAM(dr=0.3, dz=0.26)`, sensors at 1500 m on a 0.3 m stencil) ramgeo is
  silent and within the target of Kraken's velocity. That alignment needs the
  farthest receiver within `max_output_ranges` stencil spacings (20 000 by
  default, about 400 wavelengths at λ/50; raise it at a cost of one column of
  output per spacing), so for a velocity at range `backend='mpirams'` is the
  route.
- **Bellhop's components meet the target only against a pressure that is
  itself 4–6 dB off**, its complex error at 5 km. Its `v_r` level is within
  0.5 dB of the pressure's level error (the margins +0.43 to +0.77 dB), and
  its `v_z` is 2.5 to 4.5 dB off against the local velocity scale, and
  against its own size 4.7 to 9 dB in level (9.6 to 10.3 dB in complex terms
  at 400 Hz), with hat and Gaussian beams alike, whatever the spacing from
  λ/10 to λ/200 and with 5000 beams; with hat beams at 100 Hz the complex
  pressure error is unbounded and the measure says nothing. The field is
  smooth and the derivative converged; the error is in the beam sum's
  vertical structure: the beams interpolate the field across the ray fan
  (Jensen et al., *Computational Ocean Acoustics*, §3.3.5.5), so its depth
  derivative reads an interpolant, where `v_z`, the small part of the
  velocity in a waveguide, weighs it most. It is a model limit no knob
  removes, and the derivation warns once on every Bellhop field that `v_z`
  is unreliable, naming Kraken, Scooter or OASP for it. Its `BROADBAND`
  spacing also has the floor above: at 5 km and 400 Hz, a 1 mm by 2 mm
  stencil leaves `v_r` a margin of 0.19 dB and `v_z` erratic, where
  `COHERENT_TL` on the same grid is unchanged, and the derivation warns
  there.

A stencil much finer than the mode mesh is what the mesh check exists for: a
3 cm (λ/500) depth stencil at 100 Hz warns 1.36 dB on Kraken's or Scooter's
default mesh and names `n_mesh=375`, a 1 cm (λ/375) one at 400 Hz warns
1.31 dB and names `n_mesh=1498`, and the runs at those counts are silent.

### Intensity, and `average=`

```python
vs.intensity()                       # Re(½·p·v*) per bin, W/m²
vs.intensity(average='band')         # the mean over the band's bins
vs.reactive_intensity()              # Im(½·p·v*): no power carried on average
traces.intensity()                   # p(t)·v(t), each instant
traces.intensity(average='time')     # its mean over the record
```

On a spectrum, `intensity()` is `Re(½·p·v*)` per bin: the phasors are peak
amplitudes, so this is the mean power flow over a cycle, `|p|²/(2ρc)` along a
plane wave's propagation. `reactive_intensity()` is the part in quadrature,
`Im(½·p·v*)`, which points down the gradient of the mean-square pressure and
carries no power on average (Fahy, *Sound Intensity*, §4.4 and §4.6.1). On
traces `intensity()` is the instantaneous `p(t)·v(t)`, whose mean over whole
periods of a unit tone is the `Re(½·p·v*)` of its phasors; the reactive
intensity of traces is refused, since in `p(t)·v(t)` it is an oscillation at
twice the frequency with no value of its own per instant. Both need the
pressure part, which the vector `particle_velocity` returns always holds; the
intensity holds none.

`average=` averages over the axis it names, and refuses a vector without it:

- `'band'` takes the mean over the `frequency` axis, every bin weighing the
  same: the mean intensity of a source with equal amplitude in every bin, a
  band-limited white noise. In a duct such a map is far more legible than one
  frequency's (Fahy, Fig. 4.16). The axis is pinned at the band's centre and the
  band recorded, as `broadband_loss` records it; narrow it first with
  `window(frequency=(f0, f1))`.
- `'time'` takes the mean over a record of traces: narrow it first with
  `window(time=(t0, t1))` to the arrival you mean.

Intensity does not add between sources: the intensity of two sources driven
together holds their cross terms. `superpose` therefore refuses an intensity
and sums a velocity coherently; take the intensity of the sum,
`vs.superpose(weights).intensity()`.

An intensity map costs the stencil on a coarse display grid, about 25 times
its cells, instead of a λ/20 grid over the whole section:

```python
display = Receiver(depths=np.arange(5.0, 100.0, 5.0),
                   ranges=np.arange(500.0, 5001.0, 250.0))
grid = display.with_gradient_stencil(depth_spacing=h, range_spacing=h)
H = model.run(env, source, grid, RunMode.BROADBAND)
env_run = model.projected_environment(env, source, grid, RunMode.BROADBAND)
iv = H.particle_velocity(env_run, receiver=display).intensity(average='band')
iv.plot(env=env_run)                                  # arrows over its level
uacpy.plot.plot_intensity(iv, style='streamlines', env=env_run)
```

### Length, direction and energy density

```python
I = vs.intensity(average='band')
I.norm()                                     # |I| (W/m²): the band's mean flow
I.norm().plot(env=env_run, value='dB')       # its level, dB re 1 pW/m²
vs.reactive_intensity(average='band').norm() # |J|, taken on its own
I.declination()                              # degrees below the horizontal
flow = traces.to_sensor_axes(bearing_deg=30.0).intensity(average='time')
flow.azimuth()                               # 30°: the source lies at 210°
vs.energy_density(average='band')            # J/m³, potential + kinetic
```

Each returns a `Field` on the vector's axes. The rules, short:

- **Average first, then the length.** `I.norm()` is the length of the band's
  mean flow, which is not the mean of the lengths. The active and the reactive
  intensity are two vectors with a length each: `|I|` and `|J|` are taken
  apart, never as the length of their sum. A complex velocity's length is `√2`
  times the RMS particle speed, not, in general, its largest speed (equal only
  when the motion is linear). The length is the same in the cylindrical and the
  sensor frame, and `value='dB'` draws its level. Parts already in dB have no
  length: take `norm()` before `to_dB()`.
- **Two angles.** `declination()` is the angle from the horizontal in degrees,
  positive down, in [−90, 90]; the same in both frames, and a return flow (`I_r
  < 0`) still has one, from `|I_r|`. `azimuth()` is the horizontal direction
  from the sensor's x axis toward its y axis, in (−180, 180] (a vector along −x
  is +180°, never −180°); on north, east, down axes it is the compass bearing
  from north toward east, in [0, 360). It needs a sensor frame, and a
  cylindrical vector is refused (`vector.not_sensor_frame`): rotate it with
  `to_sensor_axes(bearing_deg)` or `to_north_east_down()` first. The kinds
  are `declination`, `azimuth` and `bearing`, whatever the vector. A vector
  with no horizontal part has no azimuth, and a zero vector no direction at all: both give NaN. The source of
  an active flow lies at `(azimuth + 180°) mod 360°`, a bearing in [0, 360),
  and at `−declination`. A complex vector traces an ellipse and has no one
  direction: take that of its intensity.
- **Energy density.** `energy_density(*, part='total', average=None)`
  adds the potential `|p|²/(4ρc²)` and the kinetic `ρΣ|vₖ|²/4` of a spectrum
  (a cycle's mean), or the instantaneous `p²/(2ρc²)` and `ρΣvₖ²/2` of traces;
  `part='potential'` or `'kinetic'` returns one share, and `average=` is that
  of `intensity()`. `ρ` and `c` are those the vector recorded at each cell
  (next section), so it takes no environment and cannot be given the wrong
  one; a vector that recorded none is refused (`vector.no_medium`). A cell in
  no medium is NaN, and the formulas are a fluid's (an elastic cell leaves
  its shear energy out and is not refused). Its level is `value='dB'`, re
  1 pJ/m³.
- **Speed of energy transport.** `I.norm().data / vs.energy_density(
  average='band').data` is the mean speed of energy transport, at most `c`.

The formulas and their sources are in [Length, direction and energy
density](../theory/particle_velocity_and_intensity.md#length-direction-and-energy-density).

### The medium at the sensor

A particle velocity is only half of what a vector sensor measures: turning it
into pressure units, or into an energy, needs the density and the sound speed
of the water or the seabed the sensor sits in. `Field.particle_velocity(env)`
records them, cell by cell, as `vs.density` (g/cm³) and `vs.sound_speed`
(m/s) read them back (read-only arrays over the position axes, `None` for a
vector that records none) and `vs.characteristic_impedance()` combines them
(`ρc`, Pa·s/m), and a measured vector is given them with `density=` (g/cm³)
and `sound_speed=` (m/s) on the constructor.

```python
vs = field.particle_velocity(env_run)
vs.density, vs.sound_speed               # ρ (g/cm³) and c (m/s) of every cell
vs.characteristic_impedance()            # ρc of every cell, Pa·s/m
q = vs.in_pressure_units()               # ρc·v, Pa: the channels beside p
abs(vs.pressure.data) / q.norm().data    # 1 for a plane wave, below 1 near a source
z = vs.specific_impedance()              # {'radial': Field, 'vertical': Field}
z['radial']                              # the field's own p/v_r, not ρc
z['radial'].plot()                       # |p/v_r| on a log scale
z['radial'].plot(value='phase')          # arg(p/v_r)
vs.at(depth=120.0, range=3000.0).characteristic_impedance()   # that cell's own
```

- **One medium per cell.** A fixed `ρc` is wrong the moment a sensor leaves
  the water: below the seafloor the density and the speed are the seabed's,
  and `v_radial` jumps across the interface: Euler's equation with `p`
  continuous along it makes `ρ·v` along the interface (`ρ·v_radial` on a
  horizontal seafloor) continuous, and the normal component `v·n` is
  continuous (Rossing (ed.), *Springer Handbook of Acoustics*, §3.3.7,
  Eq. 3.110, p.59-60). Every selection
  (`at`, `isel`, `window`, `reindex`, `eval`) takes the medium of the cells
  it keeps, `eval` that of the nearest cell and never a blend; every rotation
  and every operation along time or frequency leaves it as it was, as does
  `shift`, which relabels an axis and keeps its samples. A single sensor
  taken with `at` keeps its own.
- **`in_pressure_units()`** is `ρc·v` of every component, the weighting by
  which Jensen et al. give the velocity the units of pressure (*Computational
  Ocean Acoustics*, §10.8, Eq. 10.65, p.770). It is a distinct quantity: its
  intensity and its energy are refused (take them of the velocity), its
  direction is the velocity's (ρc is a positive scalar, so `declination()`
  and `azimuth()` give the velocity's angles), and the plots label it `ρc·v`
  in Pa. `|p| / |ρc·v|` is `√(e_p/e_k)`: one
  for a plane wave on any axes (Fahy, *Sound Intensity*, §4.4, p.55,
  `e_k = e_p`), `kR/√(1+(kR)²)` in a spherical near field (Garrett,
  *Understanding Acoustics*, §12.2.1, Eq. 12.13, p.581). It is a necessary
  check, not a sufficient one.
- **`specific_impedance()`** is `p/v` per component of a cylindrical
  spectrum. A spherical wave gives `ρc·jkR/(1+jkR)` radially (Garrett,
  *Understanding Acoustics*, §12.2.1, Eq. 12.13, p.581), a plane wave at θ to
  the axis `ρc/cos θ`, not `ρc` (Fahy, §3.7.3, p.39 and p.41). One ratio per
  component is not a vector, so it is one `Field` per component, a dict
  `{'radial': Field, 'vertical': Field}` on the velocity's axes. It equals `ρc` only for a plane progressive wave along that component
  (Cochran, *Introduction to Sonar Transducer Design*, §1.3.4, Eq. 1.3-12,
  p.28); in a waveguide one mode gives `ρω/k_rn`, which differs from `ρc`
  (Fahy, §3.7.3, p.41; derived from the mode functions of Jensen et al.,
  Eqs. 5.13-5.14, p.359, with Euler's equation). Where a component of `v`
  is 0 the ratio is inf or NaN, with no NumPy warning. The `plot()` of each
  Field is `|p/v|` in Pa·s/m on a log colour scale between the 2nd and 98th
  percentiles of its finite cells, which the cells with `v ≈ 0` do not set;
  `plot(value='phase')` is `arg(p/v)` in rad. The phase tells resistive
  from reactive: 0 is `p` and `v` in phase, energy carried; ±π/2 is a near
  field or standing waves. In uacpy's `exp(+iωt)` convention an outgoing
  spherical wave has `arg(p/v_R) = π/2 − atan(kr)`, positive and tending to
  0 in the far field (Jacobsen & Juhl, *Fundamentals of General Linear
  Acoustics*, §3.3, Eq. 3.40; Garrett, §12.2.1, Eq. 12.13).

The **`specific_impedance()` of traces** is the impedance of one arrival. An
impedance is defined per frequency, so it is taken of the spectra: the
`rfft` of the pressure and of each component over the record, their ratio
at each bin (the 0 Hz bin dropped, the other axes kept). The source
waveform, `dt` and the record's start cancel in it, so gating one arrival
gives that arrival's own impedance, whatever pulse was sent:

```python
traces = vf.to_time_trace(sample_rate=fs, source_waveform=pulse,
                          depth=40.0, range=3000.0)
# one gated arrival: p/v_radial, p/v_vertical per frequency
z = traces.window(time=(t0, t1)).specific_impedance()
z['radial'].window(frequency=(150.0, 250.0))   # keep the band the pulse carries
```

Only radial and vertical axes give an impedance of the field: radial is the
propagating direction, nearly resistive; vertical is the standing
direction, reactive. A ratio on arbitrary sensor axes mixes the two through
the mounting angles and describes the mounting, so a recording on sensor
axes is refused (`vector.not_cylindrical`). Turn its x to the source's
compass bearing first: from north, east and down that is
`rotate_axes(yaw_deg=bearing)`, the bearing known or read from the
time-averaged intensity's `azimuth()` in a range-independent waveguide.
Then `p/v_x` and `p/v_z` are the radial and vertical ratios, in two lines
of NumPy on the gated traces:

```python
import numpy as np

level = recording.window(time=(t0, t1)).rotate_axes(yaw_deg=bearing)
z_radial = (np.fft.rfft(level.pressure.data) / np.fft.rfft(level.x.data))[1:]
```

For a transient, `p(t)/v(t)` sample by sample means nothing, except in the
far field of a plane wave, where `u = p/ρc` holds for the whole pulse
(Medwin & Clay, *Fundamentals of Acoustical Oceanography*, §3.1.2,
Eq. 3.1.5, p.95).

- **A measured sensor** states its medium once, `VectorField(parts,
  frame='sensor', density=1.027, sound_speed=1500.0)`, or per cell. The pair
  is saved with the vector (`density` and `sound_speed` in the NetCDF file,
  with their units), and `in_pressure_units()` forms `ρc·v` with it, which
  `plot_vector_traces` draws in Pa on the pressure's scale.

### Drawing a vector

![A tone's particle velocity and its intensity](figures/results_velocity_intensity.png)

```python
display = uacpy.Receiver(depths=np.arange(3.0, 98.0, 3.0),
                         ranges=np.arange(300.0, 1500.0, wavelength / 4))
grid = display.with_gradient_stencil(depth_spacing=wavelength / 50,
                                     range_spacing=wavelength / 50)
kraken = Kraken()
p = kraken.run(env, source, grid)
env_run = kraken.projected_environment(env, source, grid)
vf = p.particle_velocity(env_run, receiver=display)

fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), layout='constrained')
vf.plot(ax=axes[0], env=env_run)            # the arrows at phase 0
vf.intensity().plot(ax=axes[1], env=env_run,
                    title='vf.intensity().plot() — the active intensity')
```

A 50 Hz tone in the 100 m channel, a quarter wavelength between display
cells in range and 3 m in depth, each on a λ/50 stencil. Left, the velocity
at one instant, the interference of a few modes. Each arrow points along the
vector in the panel's own coordinates, and the panel stretches depth about 8×
against range, so the arrows read steeper than the water moves: over the
section the vertical velocity is a median 0.29 of the radial, and a vector
16° off the horizontal is drawn near 67°. Right, the mean power flow that
velocity and its pressure carry, outward and turning around the pressure
nulls.

`.plot()` picks the view by what the vector holds
([plotting §7](plotting.md#7-reference--every-public-plotter) has every
keyword):

| The vector holds | `.plot()` draws | Plotter |
|---|---|---|
| an active or reactive intensity on a (depth, range) section | its vectors over its level; `style='streamlines'` draws the power-flux streamlines, `background='tl'` the TL of a velocity's pressure | `plot_intensity` |
| a velocity on a (depth, range) section at one frequency or one time sample | the instantaneous vectors `Re(V·exp(iφ))` at `phase_deg=0` over the velocity level; a sequence of phases gives one panel each | `plot_vector_field` |
| a record over `time` at four cells or fewer | every part stacked on one time axis, the pressure first, each in its own unit; `show_hodograph=True` | `plot_vector_traces` |
| anything else | one level map per part, the coordinate axes shared and the value axis never | `plot_vector_field` (`style='levels'`) |

Arrow length grows as the fourth root of the magnitude by default
(`arrow_scale='fourth_root'`), so a field spanning several decades stays
readable; `'sqrt'`, `'linear'` and `'dB'` (linear in level over
`dynamic_range_dB`) are the alternatives. The depth axis is drawn down, so a
`v_z` positive down is drawn down. The arrows are thinned by the receiver
markers' rule; `arrow_depth_decimation=n` / `arrow_range_decimation=m` draw
one on every n-th computed depth / m-th computed range instead. A component taken out of the vector plots
through `plot_field` like any Field, labelled `Radial particle velocity
(m/s)`, or its level in dB re 1 nm/s.

---

## 7. The other result types

### Rays and Arrivals — the sparse pair

![Eigenrays and arrivals](figures/results_rays_arrivals.png)

```python
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
model = Bellhop(n_beams=4000, launch_angles_deg=(-45.0, 45.0))
eig = model.run(env, source, point, run_mode=RunMode.EIGENRAYS)
arr = model.run(env, source, point, run_mode=RunMode.ARRIVALS)

eig.top_n_by_miss(12).plot(env=env)
arr.plot()
```

Both are pure data containers whose filters return new objects and never call
back into a solver, so they chain freely:

| `Rays` | |
|---|---|
| `.rays` | list of dicts: `r`, `z` (metres), `launch_angle_deg`, `n_top_bounces`, `n_bot_bounces` |
| `.is_eigen` | `True` for an eigenray solve, set from the run type |
| `.filter_by_bounces(kind=…, top=…, bot=…)` | `'direct'` / `'surface'` / `'bottom'` / `'both'`, or exact counts / `(lo, hi)` ranges |
| `.window(launch_angle_deg=(lo, hi))`, `.first_n(n)`, `.filter(predicate)` | subsets |
| `.sorted_by_miss()`, `.top_n_by_miss(n)`, `.filter_by_miss_distance(max_miss)` | closest approach to the receiver; each kept ray gains `miss_distance`. Measured to the polyline's **segments**, not its vertices, so the number is the ray's geometry and not the ray step — a ray passing through the receiver misses by zero however coarsely it was sampled |
| `.truncate_at_receiver()` | clip each polyline at its closest approach |

`Rays`'s miss-distance helpers default their target to the receiver the run
was aimed at, so `top_n_by_miss(12)` needs no coordinates when the receiver is
a single point.

| `Arrivals` | |
|---|---|
| `.arrivals` | list of dicts: `delay`, `amplitude`, `phase`, bounce counts, `source_angle_deg`, `receiver_angle_deg`, `kind`, cell indices — built from the table on each call |
| `.by_receiver` | the nested `[source][depth][range]` cells `read_arr_file` builds, regrouped from the table on each call |
| `.delays`, `.delays_imag`, `.amplitudes`, `.phases`, `.n_top_bounces`, `.n_bot_bounces`, `.kinds` | bulk read-only views of the table — `phases` is converted to **radians** |
| `.receiver_depth`, `.receiver_range` | the receiver (m) each arrival reaches; `.n_arrivals` the row count |
| `.to_dataframe()` | the table, one row per arrival, its columns named for one arrival (`delay`, `amplitude`, `phase`, `kind`, …), with the complex `received_amplitude` (absorption applied) and `receiver_depth`/`receiver_range` (pandas, from the `uacpy[xarray]` extra); the bulk accessors (`.delays`, `.amplitudes`, …) and `to_dict` keep the plural names |
| `.received_amplitudes` | complex amplitude that actually **arrives**: `A·exp(ω·Im τ)·exp(i·phase)`. Use this to compare, sum or synthesise. `.amplitudes` is Bellhop's *geometric* column and carries no volume absorption — Bellhop keeps that in the imaginary travel time, so on that column a long absorbed path stands at its lossless height |
| `.absorption` | the water-column absorption the arrivals' `Im τ` was traced with, as the environment held it (a law, or a measured `AbsorptionCoefficient`; recorded by Bellhop), or `None`. With `.f0` it scales the absorption to another frequency in `.transfer_function` and `.channel_taps` |
| `.filter_by_bounces(…)`, `.window(delay=(t_min, t_max))`, `.filter(predicate)` | subsets |
| `.sorted_by_amplitude()`, `.top_n_by_amplitude(n)` | rank by strength |
| `.at_receiver(receiver=None)` / `.plot(receiver=None)` | one receiver cell's arrivals, as `Arrivals`, and the stem plot of that channel; a multi-cell set needs `receiver=(depth, range)` and is refused without it, as every channel statistic below is. A cell nothing reaches is silent through every channel product — an empty `Arrivals`, zeros from `.transfer_function`, one zero tap from `.impulse_response` — while the statistics (spread, support, coherence bandwidth, regime, taps) refuse it: an empty profile has none |
| `.rms_delay_spread(receiver=None)` | energy-weighted width of the arrival pattern (s) — how much the multipath smears a pulse, and far less tail-driven than `ptp(delays)`. Like every channel statistic below it is one receiver's: a multi-cell set needs `receiver=(depth, range)`, as `.transfer_function` does, because pooling cells would read the travel-time difference between receivers as spread |
| `.energy_support(fraction=0.999, receiver=None)` | delay span holding that share of the energy (s) — the span a synthesis window has to cover, unmoved by a faint straggler the way `ptp(delays)` is |
| `.synthesis_band(bandwidth=…, output_duration=…, t_start=None, reduction_speed=None)` | frequency grid to synthesise these arrivals on — a record is `1/Δf` long, so the window, not the bandwidth, decides the spacing. State `output_duration` (seconds) or let it come from `energy_support`; anything left outside folds back onto the early trace, and it says so. `t_start='reduced', reduction_speed=c` budgets each range's own record on `t − |r|/c` (the `Field.impulse_response` default) instead of one shared record |
| `.impulse_response(*, sample_rate, t_start='reduced', output_duration=None, band=None, receiver=None)` | every receiver's `h(t)` at exactly `sample_rate` as a `Field` of `kind='impulse_response'`: the real passband taps of `.transfer_function` on the record's own `rfft` grid — each path's received amplitude, phase and absorption at every frequency, never the geometric column — each range on its own record in reduced time `t − \|r\|/c`, `c` the fastest first arrival's `r/τ`, opening a margin before its first arrival; `.apply(source_waveform=…, sample_rate=…)` plays a signal of any length through it |
| `.synthesize_time_series(source_waveform=…, sample_rate=…, output_duration=None, t_start=None, receiver=None)` | every receiver's received waveform on ONE clock, as a time-domain `Field` on `(depth, range, time)` (a paired grid's receivers on `range`; one cell with `receiver=(depth, range)`, as `impulse_response` takes it), silent where nothing arrived: each arrival's absorbed, phase-rotated copy of the waveform at its delay — every cell's own reception (`simulate_arrival_reception`: the waveform and its Hilbert transform through the cell's in-phase and quadrature taps), placed on the shared window, which on a range grid holds the travel time across the section — each range on its own reduced-time record is `arr.impulse_response(sample_rate=fs).apply(source_waveform=w, sample_rate=fs)` |
| `.transfer_function(frequencies, *, receiver=None)` | `H(f) = Σ aᵢ(f)·e^{iφᵢ}·e^{−i2πfτᵢ}` as a single-cell broadband `Field`, with `aᵢ(f)` the received amplitude at each `f`: the absorption in `Im τ`, exact at `f0`, is scaled to each `f` by `.absorption` (the traced environment's absorption, stamped by Bellhop) — as `α(f)/α(f0)` for Thorp and Francois-Garrison, exact; linearly in `f` for a constant dB/λ law (exact), a Biological layer, a measured table or a hand-built list — the same expression `RunMode.BROADBAND` evaluates, reproduced to floating point. It exists separately because these arrivals can be **filtered first**: `arr.window(delay=(t0, t0 + T)).transfer_function(grid)` is the channel a `T`-long pulse sees, and which paths belong in the sum is a question about the signal, not about the channel |
| `.channel_taps(symbol_rate, fc=…, sps=1, pulse=None)` | the arrivals as a modem's baseband channel: `ChannelTaps` whose `.taps[k]` is `Σ aᵢ·e^{iφᵢ}·e^{−i2πf_cτᵢ}·g(kT − τᵢ)` with `aᵢ` the received amplitude at the carrier and `g` the pulse — by default the raised cosine at `sps=1` (transmit pulse times matched filter: the channel at the decision instants) and the root-raised-cosine transmit half above it; `pulse='nearest'` bins to the nearest sample, exactly `comms.multipath_channel`. `comms.simulate_link(..., channel=taps)` takes the `sps=1` set; a multi-cell result needs `receiver=(depth, range)` |
| `.coherence_bandwidth(convention=None, factor=None, receiver=None)`, `.channel_regime(symbol_rate, convention=…, factor=…, receiver=None)` | `1/(k·τ_rms)` with `k = 1` when unset — the convention APL-UW and Abraham state (APL-UW TR 9407 §II.7.b: the inverse of the delay spread measures the coherence bandwidth; Abraham §8.8.1: `W < 1/σ_t`). Rappaport's 0.5- and 0.9-correlation rules are the named options `'rappaport_0.5'` (`k = 5`) and `'rappaport_0.9'` (`k = 50`), and `factor=k` sets any other (refused together with a `convention`). The regime is the verdict for one symbol rate: signal bandwidth, coherence bandwidth, ISI in symbols, the convention used and `frequency_selective` — true when the symbol band is wider than the coherence bandwidth |
| `len(arr)`, `for a in arr:` | count and iterate |
| `.to_dict()` / `Arrivals.from_dict(d)` | one plain column per record key, named as the bulk views are (`delays`, `phases`, `amplitudes`, `delays_imag`, bounce counts, `source_angles_deg`, `receiver_angles_deg`, `kinds`, cell indices), plus the receiver grid and identity — a table or CSV away; `np.savez(f, **arr.to_dict())` reads back with `Arrivals.from_dict(np.load(f, allow_pickle=True))`, nested `by_receiver` view included |

`Arrivals` is the channel impulse response that
[`uacpy.comms`](comms.md) simulates a modem link over. It holds one table,
one row per arrival; the record list, the nested cells and every bulk view
are read from it, so they cannot disagree.

`Rays` has the per-ray views `.launch_angles_deg` (deg), `.n_top_bounces`,
`.n_bot_bounces`, `.kinds` (the multipath class `'direct'` / `'surface'` /
`'bottom'` / `'both'`, by the rule `Arrivals.kinds`, `filter_by_bounces(kind=)`
and the ray-fan plot's colours use; on hand-built `Rays` or `Arrivals` that
carry no `n_top_bounces` / `n_bot_bounces`, `.n_top_bounces`,
`.n_bot_bounces`, `.kinds` and `filter_by_bounces` are refused, as the class
has no answer, and `.to_dataframe()` has no count columns), `.lengths` (path
length, m) and
`.miss_distances` (m, NaN until a miss filter measures them), `.n_rays` and
`len(rays)`; its
`.to_dataframe()` is one row per ray, and `.to_xarray()` holds the polylines
on a ragged `vertex` dimension.

### One export protocol

Every result type answers the same calls, derived from the arrays it holds:

```python
path = result.save('tl_200Hz.npz')    # any result; a '.nc' suffix writes NetCDF
result = uacpy.load(path)             # the same class, components included
```

| Call | |
|---|---|
| `.save(path)` / `uacpy.load(path)` | one file per result, read back as a result of the class that was saved, with its identity, metadata, run settings and components. The suffix names the format: `.npz` is a NumPy archive (each array a member, the rest one JSON record) that needs no optional package and holds no pickle; `.nc` is the NetCDF of `to_netcdf`; another suffix is refused. An `.npz` gives back what was saved as the same type, dtype and value (a numpy scalar, a tuple, a date, a carrier kept in `metadata`), and `save` refuses, naming the entry, what it could not give back so (a dict key that is not text, a masked array, an object of your own) — where `to_netcdf` leaves a `metadata` entry no attribute holds out with a warning. The file names the class to rebuild, and only a uacpy result class is accepted, so `save` refuses a subclass of your own |
| `.values(name=None)` | a payload array (the primary one by default) as a read-only view |
| `.to_dict()` / `Type.from_dict(d)` | plain arrays and the identity; `np.savez(path, **x.to_dict())` saves it and `Type.from_dict(dict(np.load(path, allow_pickle=True)))` reads it back |
| `.to_xarray()` / `Type.from_xarray(obj)` | labelled: every array on its named dimensions, every coordinate on its axis, each with its CF `units` (a `depth` axis also `positive='down'`, `axis='Z'` and a `long_name`; `range` and `frequency` a `long_name`) |
| `.to_netcdf(path, *, global_attrs=None)` | NetCDF of `to_xarray()`, your `global_attrs` at the file's root (§8), no `_FillValue` on a coordinate variable, complex data as real and imaginary parts on a trailing `_pfnc_complex` dimension (index 0 real, 1 imaginary): `xr.open_dataset(path, engine='netcdf4', auto_complex=True)` or `netCDF4.Dataset(path, auto_complex=True)` (netCDF4 >= 1.7) reads it back as complex |
| `Type.from_netcdf(path)` / `uacpy.Result.from_netcdf(path)` | the result `.to_netcdf` wrote, identity and components included, the file's own global attributes in `metadata['global_attrs']` (§8); `Result.from_netcdf` reads any type, the class the file names |
| `.to_dataframe()` | one row per record, for the tabular types: `Arrivals`, `Rays`, `Modes` (`mode`, `k_real`, `k_imag`, `phase_speed`, `group_speed`, `attenuation_dB_per_km`) and `ReflectionCoefficient` (long form); `df.attrs['units']` maps every column to its unit (`''` for a count, a label or a ratio), and `df.attrs` also holds the result's `location`, `transect`, `date` and `data_sources` that are set (§8); a gridded type refuses it and names `to_xarray()` — a TL table is `field.to_dB().to_xarray().to_dataframe(name='TL_dB')`, whose column xarray otherwise names after the array (`transmission_loss`), with no unit; xarray's `to_dataframe` drops the array's `attrs`, so `df.attrs.update(da.attrs)` (`da` the DataArray) carries its unit, `long_name`, site and date |

The units are SI unsuffixed; a degree angle carries `_deg` in a record key, a
column or a coordinate as in an attribute (`launch_angle_deg`, `angle_deg`), and
each axis's unit is the one `uacpy.core.results.quantities.COORDINATE_UNITS`
states.

### Modes and reflection coefficients

![Modes and reflection coefficient](figures/results_modes_reflection.png)

```python
modes = Kraken().run(env, source, receiver, run_mode=RunMode.MODES)
refl = Bounce().run(env_el, source_el, receiver_el, run_mode=RunMode.REFLECTION)

modes.plot(n_modes=6)
refl.plot(show_phase=True)
```

**Beyond the tabulated depths.** A mode set read from a Kraken `.mod`
(`Kraken().run(..., run_mode=RunMode.MODES)` or `uacpy.io.read_modes`) carries
`modes.halfspace_tails`: for each acoustic half-space, `'top'` / `'bottom'`,
the half-space wavenumber squared `k2`, the per-mode decay `gamma` and the
mode at the interface `phi`, with which a mode continues as
`phi * exp(-gamma * |z - z_interface|)` past the span (OALIB `read_modes.m`).

**The modal physics takes plain arrays.** `Modes.with_attenuation` and
`Modes.modal_pressure_field` are wrappers over
`uacpy.acoustics.modal_attenuation` (JKPS Eq. 5.176 over the normalisation of Eq. 5.169, the first-order
perturbation) and `uacpy.acoustics.modal_field` (the asymptotic modal
sum; `form='hankel'` sums the exact Hankel functions instead, as the
`uacpy.analytic` reference fields do, and holds near the source —
`modes.modal_pressure_field(..., form='hankel')` passes it on), so a mode set from another solver, a
file or an analytic waveguide reaches the same code. A source array's
free-field pattern is on plain arrays too: `uacpy.acoustics.array_factor`
(the point-source geometry) and `uacpy.acoustics.element_directivity` (a
tabulated element pattern as amplitude), behind `Source.array_factor` and
`Source.element_directivity`:

```python
from uacpy.acoustics import modal_attenuation, modal_field

alpha_m = modal_attenuation(k, phi, depths, 0.01, frequency=100.0,
                            sound_speed_z=env.ssp.sound_speed_at(depths))  # Np/m per mode
p = modal_field(k, phi[z_s_index], phi_at_receivers, ranges)        # complex Pa
```

The modal tables are on plain arrays as well:
`modal_phase_speeds(k, frequency)` (`ω/Re k`, behind
`Modes.phase_speeds`), `modal_grazing_angles_deg(k, frequency,
sound_speed)` (`arccos(c/v)`, NaN for a mode evanescent at `c`, behind
`Modes.grazing_angles_deg`) and `modal_excitation(phi_at_sources, weights,
directivity=None)` (`Σ wₙ φₘ(zₙ)`, times the element response, behind
`Modes.excitation`). `uacpy.acoustics.medium_density_at(depth, tops,
densities, bottom_depth, halfspace_density)` is the `ρ(z)` of a stack of
media that `MediaTable.density_at` and a Kraken run both divide the modal sum
by, and `polyline_miss_distance(ranges, depths, target_range, target_depth)`
the closest approach of a ray polyline to a receiver, behind the `Rays`
miss-distance filters.

`modal_field` takes the shapes **already evaluated** at the source and
receiver depths. `mode_shapes_at(phi, depths, at_depths, outside='raise'|'nan')`
gets them there from a tabulation — linear in depth, never extrapolated: a depth
outside the tabulation is refused or returned as NaN. `Modes.shapes_at`,
`Modes.excitation` and `Modes.modal_pressure_field` all read their shapes
through it (the propagation loss masks a receiver outside the tabulation and
refuses a source there).

`uacpy.acoustics.transmission_loss_dB` is the conversion behind every
TL view in the package — `-20·log10(max(|p|, floor))`, note the **minus**,
so a quiet cell is a large number. It takes the pressure, not its square,
which is what separates it from `power_to_dB`.

Similarly `uacpy.acoustics.hankel_transform` turns a wavenumber-domain
`G(k)` into a range-domain field (the direct trapezoidal DFT of
`fieldsco.m`, not an FFT), and `wavenumber_taper` builds the `c_low`/`c_high`
phase-speed window that decides which physics a spectral run keeps. Both
work on any `G(k)`, not only on a `.grn` file's. On a `.grn` file, the
`contour_attenuation=` to undo at frequency `f_i` is `gf.contour_attenuation(f_i)`,
the value the `GreensFunction` transforms use: on a SCOOTER file that
frequency's `Δk_i = k[1] − k[0]` of `gf.wavenumbers(f_i)` (0 when the header's
`stabilizing_attenuation` is 0), since the header records the first
frequency's only (`scooter.f90:123-137`).
`alias_period(Δk)` gives the range at which such a transform wraps
(`2π/Δk`), and `ranges_fit_alias_period(Δk, rmax)` answers whether the
ranges you want sit inside it — necessary, not sufficient, and the one
question nothing downstream of `G(k)` can answer for you, because folded
energy is indistinguishable from real energy once it has landed and makes
the field too **loud**. `acoustics.wavenumber_sampling(f, c_low=…, c_high=…,
delta_k=…, rmax=…)` gathers the window, the period and that verdict in one
`WavenumberSampling` record, whose `.plot()` draws the sampled axis.

`Modes` carries `k` (complex horizontal wavenumbers, shape `(n_modes,)`),
`phi` (mode shapes, `(n_depths, n_modes)`) and `depths`. `n_modes` is derived
from `len(k)`, so it can never desync. `k` is in the Acoustics Toolbox's
`e^(+iωt)` convention, where a mode decays as `Im k < 0`, so a modal sum
written by hand over `modes.k` uses `e^(−i k_m r)`: the [Kraken
page](../models/kraken.md#1-what-it-solves) writes the whole sum (× 4π for
uacpy's 1 Pa at 1 m source, `ρ(z_s) = modes.media.density_at(z_s)`), and
`Modes.modal_pressure_field` / `uacpy.acoustics.modal_field` compute it. Beyond plotting it does real work:
`first_n(n)` trims `k` and `phi` together, `phase_speeds` gives
`ω/Re(k)`, `group_speeds_between(other)` differences two nearby frequencies,
`with_attenuation(alpha_dB_per_m, sound_speed_z=…)` applies a first-order
perturbation, written as `Im k < 0` as Kraken writes its own losses (the
water's `c(z)` on `modes.depths` is required: every `α_m` scales as `1/c`,
and a `Modes` records no water speed, so none is guessed) — the mode
normalisation and
the seabed-loss term run into the half-space given as `bottom=`, or,
without it, into the fluid half-space `media` records (a Kraken `.mod`,
tabulated down to the seabed); with neither, the returned attenuation is
the water-column term alone, an upper bound on that term (the tail is
missing from the denominator) with no seabed loss at all, far below the
total over a lossy seabed, and it warns — and
`modal_pressure_field(...)` sums the modes into a complex `Field` — a
`Modes` result that becomes a `Field`. See [Kraken](../models/kraken.md).
The sum divides by the density at the source, which `Modes.media` (a
`MediaTable`) gives: the water density, and from a `.mod` the top depth and
density of every medium below it, so `media.density_at(z)` answers for a
source in the water or in a sediment layer. Over a fluid half-space it also
holds the seabed's speed and attenuation, `media.halfspace_sound_speed`
(m/s) and `media.halfspace_attenuation` (dB/λ). `modes.trapped` is then the
mask of the modes slower than that speed, trapped in the duct; a mode at or
above it radiates into the seabed (Jensen et al., *Computational Ocean
Acoustics*, sect. 2.4.5.1). It is `None` without a recorded seabed speed, and
the repr counts the split: `8 modes (7 trapped, 1 above the 1800 m/s
seabed)`, with `, solved there as rigid by kraken.exe` after it for a
kraken.exe set ([Kraken §6.5](../models/kraken.md#65-leaky-modes)). The count is of the roots the binary returned: near a mode's cut-off
kraken.exe and krakenc can keep different roots, one trapped where the other
has none ([Kraken §7](../models/kraken.md#7-gotchas), *Compare the
binaries*). A root whose inverse iteration failed keeps its root and gets a
zero shape from the binary ("zero out the errant eigenvector",
`krakenc.f90:708-711`); the repr counts those too, `3 modes (3 trapped; 2 with
zero shapes: inverse iteration failed)`, and `trapped` stays the roots'.

`ReflectionCoefficient` holds `angles_deg` (grazing), `magnitude` and
`phase` (radians), either 1-D or frequency-resolved (`is_broadband`). Its
`.at` / `.isel` / `.eval` deliberately differ from `Field`'s: selecting one
**frequency** collapses to a narrowband `R(θ)`, but selecting one **angle**
keeps `angles_deg` as a length-1 axis, because the angle is this type's permanent
abscissa. Two derived views save the hand
arithmetic: `.coefficient` is the complex `R·exp(iφ)` (the package's
travelling-wave phase, in the Acoustics Toolbox's `e^{+iωt}` time convention —
[Bounce](../models/bounce.md) states it — comparable with `reflection_coeff`),
and `.dB` is the
bottom loss `-20·log10 R` (negative for a transmission table with `R > 1`),
which `rc.plot(value='loss')` draws.
See [Bounce](../models/bounce.md).

### Covariance and Replicas

[OASN](../models/oases.md) produces the two array-processing types.
`Covariance` holds `C(f, i, j)` across the hydrophones; `Replicas` holds
Green's-function samples at every element for every candidate source position,
the element axis last, on the named `candidates` grid — `{'depth', 'x', 'y'}`
for OASN. They meet in the ambiguity surface:

```python
surface = cov.bartlett(replicas)   # Field on (frequency, depth, x, y)
sharper = cov.mvdr(replicas, diagonal_loading=1e-6)
best = surface.max()               # the estimate, with its coordinates
```

Both return an ambiguity `Field` in dB re its peak, whose `reference` is that
peak power in the covariance's unit (Pa²/Hz for OASN), so
`surface.reference * 10**(surface.data / 10)` is the linear surface. `mvdr`
loads the diagonal by the package's one MVDR default, `1e-2` of `tr(C)/N`
(uacpy guidance, as `uacpy.sonar.mvdr`); a smaller loading sharpens the
peaks and a larger one flattens the surface toward Bartlett's. Each
frequency's slice is `sonar.mvdr` of that frequency up to a constant: this
surface keeps the power across frequencies, `sonar.mvdr` scales each to its
own peak.
`uacpy.sonar.ambiguity_field` builds the same Field from any
array-level surface. [`sonar.md`](sonar.md) covers matched-field processing
properly, including building a replica bank out of ordinary `Field` results.

### GreensFunction — the wavenumber kernel before the transform

Scooter, and SPARC in snapshot mode, solve for the depth-separated Green's
function `G(k, z)` and write it to a `.grn`; the models transform it to range
and hand back a `Field`. `uacpy.io.read_grn_file` reads the file itself into a
`GreensFunction`: `data` `(slot, source depth, receiver depth, k)`,
`phase_speeds` (the grid the solver sampled, m/s), `receiver_depths`,
`source_depths`, `frequencies`, and `times` for a SPARC snapshot, whose first
axis holds output times rather than frequencies.

```python
gf = uacpy.io.read_grn_file(field.metadata['grn_file'])   # work_dir pinned
k = gf.wavenumbers(200.0)                  # k = 2πf/c on the stored grid
tl = gf.to_field(ranges, frequency=200.0)  # range-domain field; a point source's is the model's in the water
gf.plot()                                  # |G(k_r, z)|: the modes are its ridges
```

A file of several source depths transforms to one `Field` with a leading
`source_depth` axis, every source at once (`source_depth_idx=` picks one).
`to_transfer_function` transforms every frequency at once; a SPARC snapshot
takes `snapshot_to_field` (the steady state at one frequency, calibrated with
`source_waveform=`) and `snapshot_to_time_field` (`p(z, r, t)`) instead. The
methods run the array functions of `uacpy.acoustics` —
`hankel_transform`, `wavenumber_taper`, `wavenumbers_from_phase_speeds`,
`snapshot_frequency_component` — which take any `G(k)`.

---

## 8. Identity and provenance

Every result, gridded or sparse, carries the same identity surface:

| Attribute | Type | What it records |
|---|---|---|
| `model` | `str` | wrapper class that produced it — `'Bellhop'`, `'Kraken'`, `'RAM'` |
| `backend` | `str` | the concrete binary that ran — `'cuda'` (bellhopcuda, Bellhop's CUDA port), `'krakenc'`, `'mpirams'` |
| `model_source` | `ModelProvenance`, a tuple of them, or `None` | engine provenance: authors, licence, citation, URL — a tuple of records for a result derived from several models (`tl_difference` of two runs). Drawn as the credit line on plots. |
| `model_source_id` | `str`, a tuple of `str`, or `None` | read-only: the engine id(s) — the record's `id` when attached, else the id(s) a file recorded (`to_netcdf` writes it, `from_netcdf` reads it back; the record itself does not travel through a file). A reloaded result's figure credits its engine by it. |
| `source_depths` | ndarray | source depths of the run, metres |
| `frequencies` | ndarray or `None` | plural-only: 1-D, length ≥ 1. `f0` gives the scalar; `n_frequencies` the count (on a `Field` both read its `frequency` axis, then a pinned frequency, before this list). |
| `phase_reference` | `str` or `None` | phase convention of a complex payload — below |
| `run_mode` | `RunMode` or `None` | the mode of the model run the result came from, carried onto every result derived from it; an OAST `COHERENT_TL` field stores real dB and is still coherent. `None` for a result built by hand |
| `source_level_dB` | `float` or `None` | the `Source`'s drive level, dB re 1 µPa² m², which `Field.at_source_level()` applies when given no argument |
| `source_weights` | ndarray or `None` | the `Source` weights of a multi-depth run, one per source depth, which `Field.superpose()` applies by default; a selection keeps the weights of the depths it keeps, and one plane carries none |
| `metadata` | `dict` | model-specific extras; it never holds an identity field, and a `metadata=` carrying `source_level_dB`, `source_weights`, `location`, `transect`, `date` or `data_sources` is refused |
| `run_settings` | `RunSettings` or `None` | everything the run resolved: the knobs as given, every derived value, the frequency grid, the notices. `Model.from_run_settings(result.run_settings)` rebuilds the engine that repeats the run. It survives `to_dict` / `from_dict`, and `to_xarray` / `to_netcdf` write it as the JSON attribute `run_settings` that `from_xarray` / `from_netcdf` read back. `None` for a result built by hand |
| `location` | `(lat, lon)` or `None` | read-only: the site of the environment the run read, WGS84 decimal degrees (`env.location`; the transect's great-circle midpoint when only a transect is set) |
| `transect` | `((lat, lon), (lat, lon))` or `None` | read-only: the great-circle path of a range-dependent environment fetched along a track (`env.transect`) |
| `date` | `datetime.date` or `None` | read-only: the UTC calendar date the environment represents (`env.date`) |
| `data_sources` | tuple of `DataProvenance` | read-only: the records of the data the environment holds (`env.data_sources`), `()` when it holds none; a figure of the result credits them |

`PropagationModel.run` stamps `location`, `transect`, `date` and
`data_sources` from the environment it is given, under the names, types and
checks of `Environment`'s own, on every result it returns — each slab of a
`ResultStack` and each component included — so a saved result says where,
when and from which data it was computed without its environment:

```python
>>> env = uacpy.data.fetch_environment((46.2, -4.5), transect_to=(46.3, -4.4), date='2026-06-14')
>>> tl = uacpy.RAM().run(env, source, receiver)
>>> tl.location, tl.transect, tl.date        # (46.25…, -4.45…), ((46.2, -4.5), (46.3, -4.4)), datetime.date(2026, 6, 14)
>>> tl.to_netcdf('tl.nc')                    # the four in the result's attrs, plus ACDD 1.3 global attributes
```

A result derived from one result (`at`, `isel`, `to_dB`, a synthesis, a
transform, `superpose`, a filtered `Rays` / `Arrivals`, a replica bank) keeps
them. One built from several — `stack_fields`, `tl_difference`, a
`ResultStack` — holds each of `location`, `transect` and `date` when all of
them hold the same and `None` otherwise (a sweep over sites; the location then
the great-circle midpoint of a transect they share, as an `Environment`
derives an unset one), and every one of their `data_sources` records, each
once; so do the records computed from results — the `ModeDispersion` of
`Modes.dispersion`, the `ExcitationPattern` of `Modes.excitation_pattern` and
the `FieldStatistics` of `field_statistics` hold their results' `data_sources`,
each once, and their figures credit them. A result built by hand, read by an engine-output reader (`uacpy.io`) or
computed by a closed-form reference of `uacpy.analytic` (no engine run) holds
`None` / `()` unless given them (`Field(..., location=(46.2, -4.5),
date='2026-06-14')`, `field.replace(location=…)`); `field.replace(transect=…)`
moves a location derived from the transect with it, as on an `Environment`. Every writer carries them: `to_dict` keeps them
as they are, `to_xarray` writes `location` as `[lat, lon]`, `transect` as
`[lat0, lon0, lat1, lon1]`, `date` as ISO text and `data_sources` as JSON in
`attrs`, and `to_dataframe` puts the ones that are set in `df.attrs` beside
`units`. A NetCDF file of a result also states the site and date as ACDD 1.3
global attributes for any NetCDF reader — `geospatial_lat_min` / `_max`
(`degrees_north`) and `geospatial_lon_min` / `_max` (`degrees_east`, in
[-180, 180), west end first, so `lon_min > lon_max` across the antimeridian)
from the location and the transect's end points (a `ResultStack`'s box holds
every slab's site), and `time_coverage_start`
(the ISO date) — each only when its value is set, with
`Conventions='ACDD-1.3'` beside them; uacpy reads its own
attributes back, not these.

The file's other global attributes are yours: `to_netcdf(global_attrs=…)`
writes them at the root beside the ACDD ones, and `from_netcdf` gives back, in
`metadata['global_attrs']`, every global attribute but the ones uacpy writes
itself (the ACDD site and date, the `'ACDD-1.3'` of `Conventions`), which the
next `to_netcdf` writes again:

```python
tl.to_netcdf('tl.nc', global_attrs={'title': 'Site A TL, 200 Hz',
                                    'institution': 'My lab'})
xr.open_dataset('tl.nc').attrs             # title, institution, Conventions, geospatial_* …
tl2 = uacpy.Field.from_netcdf('tl.nc')
tl2.metadata['global_attrs']               # {'title': …, 'institution': …}
tl2.to_netcdf('again.nc')                  # the root attributes written back
```

They are text, numbers, or lists of numbers or of text (a catalogue's
string-array attribute, read back as a list); an ACDD attribute uacpy writes
from `location`, `transect` and `date`, a `uacpy_` name, or a name the root
already holds from the result's own record is refused. A `Conventions` among
them is the file's list, `'ACDD-1.3'` appended by the list's own separator —
`', '` after a value with a comma or a single name, `' '` after a
blank-separated list of two names or more (CF 1.11 §2.6.1) — never twice; a
read takes out only that name. A `Field`'s metadata are attributes of its
variable, so a `Conventions` or `title` in them describes the variable, not
the file; on a Field's file, a global attribute a catalogue adds after
writing (with `netCDF4.Dataset(path, 'a')`) reads back in
`metadata['global_attrs']` too. A result exported as an xarray Dataset
(`Arrivals`, `Rays`, `Modes` …) has its metadata as the root's attributes, so
there an attribute added after writing reads back as a metadata entry. One
array carrying neither a `kind` nor a `units` attribute (a file uacpy did not
write) is refused by `from_netcdf`, which names the way in:
`Field.from_xarray(da)` once `da.attrs` says what it holds, or
`Field(data=…, coords=…, kind=…, unit=…)`; `Field.from_xarray` of such an
array reads it with the constructor's defaults and says so once. Latitudes and longitudes are WGS84 decimal
degrees; `date` is a UTC calendar date (DOCUMENTATION.md §15).

Plus `copy()` (deep), `id_kwargs()` (the identity as a kwargs dict, for
spawning a derived result with the provenance intact) and `list_metadata()`.

**`backend` is worth reading after a run.** `Bellhop()` picks the fastest
installed binary; `result.backend` is what actually executed.

### `phase_reference` — the contract for complex payloads

A complex `H(f)` is meaningless to a consumer that does not know which phase
convention it is in, and every model's native convention differs. uacpy
normalises at the wrapper boundary and records the answer:

| Value | Meaning | Who tags it |
|---|---|---|
| `'travelling_wave'` | `H(f)` carries the engineering propagator `exp(-i k₀ r)`, so `2·Re[ifft(H)]` lands the causal arrival at `t = r/c₀` | every frequency-domain producer: Bellhop, Kraken, Scooter, RAM, OASES |
| `'time_domain_native'` | the payload is already in time — `p(t)`, or `h(t)` from `impulse_response` | [SPARC](../models/sparc.md), and everything `impulse_response` / `to_time_trace` / `synthesize_time_series` returns |

This is what lets one IFFT path serve every model. It also lets that path
refuse work it cannot do: the transform of a `'time_domain_native'` trace is
refused by the synthesis when it still carries what the synthesis would apply
a second time — the spectrum of a band-windowed trace (`synthesis_window`
set), and a received spectrum (kind `received_spectrum`, the source spectrum
on it) whatever its phase reference (`field.not_a_transfer_function`) — while
the transform of a bare impulse response (`'Pa'`, no window) is `H` and
synthesises as a model's does. `PhaseReference` subclasses `str`, so `result.phase_reference ==
'travelling_wave'` just works.

### `components` — the results a result was built from

`result.components` is a read-only mapping of the results this one was made
from that are results in their own right, under a fixed set of names
(`Result.COMPONENT_NAMES`): `'arrivals'` (the `Arrivals` a Bellhop broadband
or time-series field was synthesised from), `'bounce'` (the Bounce
`ReflectionCoefficient` a routed seabed used), `'depth_average'` (the
depth-averaged TL an OAST run computes under option `'A'`,
`OAST(compute_depth_average=True)`: a real dB Field on `range`),
`'mean_field'` (the OASES
mean field a reverberation run scattered) and `'native'` (the field on the
engine's own grid when the result was resampled onto the receiver's: OAST's
TL on its FFT range grid). It is empty when there are none.
The values are the objects themselves, not copies. A derivation of the same
quantity — `replace`, `window`, `at`, `isel`, `to_dB` and the rest built on
`replace` — keeps them; one to another quantity, or a new result built from
`id_kwargs()`, starts without them.

### `metadata` and `list_metadata()`

`metadata` holds what no setting states — output-file paths under a pinned
`work_dir`, and what a reader or a run reports beside its numbers; the settings
the run resolved are in `run_settings`, once (above).
`list_metadata()` describes what is actually in it, so you do not have to grep
the source:

```python
>>> p = SPARC(work_dir='sparc_run').run(rigid_floor_env, source, point, output_duration=0.8)   # SPARC takes vacuum / rigid floors only
>>> p.list_metadata()['rts_file']
{'value_type': 'str',
 'documented_type': 'str',
 'description': "SPARC received-time-series output (.rts, output_mode='R'/'D')."}
```

Undocumented keys still appear, with `documented_type=None` and
`description=None`, so nothing a wrapper attached is hidden from you. The
results a result was built from are not metadata but its `components`: a
Bellhop broadband run keeps the `Arrivals` it was synthesised from as
`components['arrivals']`, so you can re-synthesise with a different waveform
without re-running the model.

### Why a result carries no `Environment`

A `Field` knows it came from Bellhop at 200 Hz with the source at 25 m. It does
**not** hold the `Environment`, `Source` or `Receiver` it ran against, and that
is a design decision rather than an omission.

The inputs live in the carriers, and carriers are mutable. If a result kept a
reference to the environment, then editing that environment after the run —
deepening the bathymetry, swapping the seabed — would leave a result whose
attached environment no longer describes the water it was computed in. Every
plot drawn from it afterwards would assert something false, and nothing in the
code could detect the disagreement. Copying the environment into the result
instead just moves the problem: now you have two environments that look
authoritative and quietly differ.

So results carry provenance, not inputs. The cost is one keyword at the plot
call:

```python
tl.plot(env=env, source=source, receiver=receiver)
```

`env=` draws the seabed and spans the full water column; `source=` and
`receiver=` overlay the geometry. Without them the plot spans exactly the
receiver grid, which is **correct** — it is drawing the only depth axis the
result has. If your TL image stops at 99 m over a 100 m seabed, you did not hit
a bug; you did not pass `env=`. [`plotting.md`](plotting.md) has the full
overlay story.

The environment you pass is the one you described. Where the engine could
not read part of it and ran on a collapsed copy, `model.projected_environment`
called with the run's arguments returns that copy, the one to draw under the
map and the one `Field.particle_velocity` needs (§6c).

---

## 9. Gotchas

**`.at()` never interpolates.** It returns the nearest stored sample and tells
you which one in `pinned`. Ask for 3000 m on a grid that samples 2992 m and you
get 2992 m. Use `.eval()` when you genuinely want an interpolated value — and
prefer to interpolate complex pressure, not dB: interpolating in dB smooths
sharp interference nulls into something that never existed.

**A fully-collapsed `Field` is a number, not a plot.** `tl.max()` has empty
`coords` and 0-D `data`; read `.data` and `.pinned`, do not try to plot it.

**An incoherent field has no phase.** Every engine's `INCOHERENT_TL` (and
Bellhop's `SEMICOHERENT_TL`), like OAST's `COHERENT_TL`, returns real dB with
`unit='dB'`: no phase and no path to time-series synthesis. Bellhop reads its
incoherent sum from the complex `.shd` container and stores its level, so a
zero phase that the sum never had does not reach the result.

**No-data cells are `NaN`, not zero.** A cell the engine never evaluated is
`NaN` — Bellhop's `r = 0` column, a receiver below the seafloor — and so is a
sample the solver wrote no number for: a PE march that wrote NaN/inf, a mode
whose attenuation has no answer, a trace synthesised from a spectrum with
unsolved bins. (A band's `no_mode_bins` — where a normal-mode model's binary
found no mode — are NaN in H(f) too, and every synthesis takes them as zero,
the empty modal sum, saying so once.) uacpy never writes a level over a sample the model did not
produce, so `NaN` means *no data* and is never a quiet result you could mistake
for one; a cell the model computed with **no energy** — a Bellhop cell no beam
reached, an empty beam or modal sum, a pressure-release boundary node — is a
different thing and reports a loss of `+inf` (a level of `-inf`), which
metrics leave out and a field map draws in a flat grey. The solver cases are announced by a warning naming the cause: a
`NumericsWarning` for non-finite PE samples or unsolved bins, a
`ValidityWarning` for a mode whose attenuation has no answer. `.max()` skips
`NaN`; your own reductions should take the finite cells,
`np.median(tl[np.isfinite(tl)])`.

**Slicing narrows identity.** After `H.at(frequency=300)` the result's
`frequencies` is `[299.2]`, not the original 192-element grid. That is the point
— the slice reports what it is — but do not expect the full sweep back from a
slice. Keep the parent if you need it.

**A synthesised record is `1/Δf` long.** A higher sample rate does not buy more
time; a finer frequency grid does, at the cost of more model runs.

**`.p` — and `.dB` on a field already in dB — hand back read-only views.**
They look at the result's own buffer, so numpy refuses in-place edits rather
than let you corrupt it. Copy first. (`.dB` on complex data computes a fresh
array, which is writable; do not rely on the difference.)

---

## 10. Where this connects

- **Rendering** — [`plotting.md`](plotting.md). You shape `coords` here; that
  page turns them into a picture.
- **Inputs** — [environment](environment.md),
  [source and receiver](source-receiver.md), and
  [external data](data.md) if you want an environment built from GPS.
- **Downstream analysis** — [signal processing](signal.md),
  [array processing](arrays.md), [communications](comms.md),
  [noise](noise.md), [sonar and matched-field](sonar.md).
- **Theory** — the [broadband products](../theory/broadband_products.md) and
  [particle velocity and intensity](../theory/particle_velocity_and_intensity.md)
  pages: why the methods of §6 to §6c are defined as they are, and the
  sources behind them.
- **Persistence** — [file I/O](io.md) for the native formats behind
  `metadata`'s file paths; [utilities](utilities.md) for TL metrics and
  parallel sweeps.
- **Per-model detail** — [Bellhop](../models/bellhop.md) ·
  [Kraken](../models/kraken.md) · [Scooter](../models/scooter.md) ·
  [SPARC](../models/sparc.md) · [RAM](../models/ram.md) ·
  [Bounce](../models/bounce.md) · [OASES](../models/oases.md) ·
  [model index](../models/README.md)

Every figure on this page is generated by
[`docs/figure_scripts/results.py`](../figure_scripts/results.py); the snippets
above are condensed from it, so the script is the authoritative figure code.

---

**See also:** [guide index](../README.md) · [plotting](plotting.md) ·
[reference](../../DOCUMENTATION.md)
