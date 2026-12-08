# Scooter — wavenumber integration (FFP)

> `uacpy.models.Scooter` · wraps Michael B. Porter's SCOOTER (Acoustics Toolbox)
> · finite-element fast field program

Scooter is the model you check the others against. It makes no ray
approximation, no modal truncation and no one-way approximation: it solves the
depth-separated wave equation exactly at each horizontal wavenumber and then
transforms back to range. The price is that it only exists in a **stratified**
ocean — range dependence is not an option it lacks, it is a thing the method
structurally cannot represent.

---

## 1. What it solves

Write the Helmholtz equation for a point source at depth `z_s` in a medium
whose properties depend on depth alone, and Hankel-transform it in range. The
transform separates the variables: the 2-D PDE becomes a **1-D two-point
boundary-value problem in depth**, one per horizontal wavenumber `k`.

```
d²G/dz² + [ ω²/c²(z) − k² ] G(k, z) = −δ(z − z_s) / 2π      (depth-separated)

p(r, z) = ∫₀^∞ G(k, z) J₀(k r) k dk                          (back to range)
```

`G(k, z)` is the **depth-separated Green's function**. Scooter discretises the
depth axis with linear finite elements — the water column and every sediment
layer become media of their own — and solves that ODE at each `k`. uacpy then
evaluates the integral in-tree, as a direct sum over the wavenumber grid at
each requested receiver range ([`GreensFunction`](../guide/io.md), which
`uacpy.io.read_grn_file` returns).

That chain contains exactly one physical approximation, and it is in the last
step. What is summed is not the Bessel integral above but its **fast-field**
form (COA Eq. 4.96): the incoming-wave Hankel term is dropped and the outgoing
one is replaced by its large-argument asymptote, so the kernel `J₀(k r)·k`
becomes `√(k / 2πr) · e^{i(k r − π/4)}`. That is the standard FFP step — every
wavenumber-integration code in ocean acoustics takes it — and it is accurate
everywhere except within a few wavelengths of the source and at very steep
propagation angles. Every other error is a **discretisation** error, and each
one has a knob that converges it:

| Error | Knob |
|---|---|
| Depth mesh too coarse | `n_mesh` |
| Wavenumber axis truncated | `c_low`, `c_high` (width), `taper` (edge shape) |
| Wavenumber axis undersampled | `rmax_factor` |
| Far-field (fast-field) kernel | none — structural; stay a few `λ` off the source |

That is what "reference-grade" means here. It is not that Scooter is
magically right; it is that outside the near field its errors are ones you can
drive to zero by refining a grid, rather than structural assumptions about how
sound propagates.

**Why it is range-independent.** The Hankel transform separates `r` from `z`
only because the coefficients of the PDE depend on `z` alone. Let `c = c(r, z)`
and there is no single `k` per depth profile to integrate over — the horizontal
wavenumbers couple, and the whole construction collapses. Scooter's range
independence is therefore not a limitation of the implementation. Range
dependence needs [RAM](ram.md) (marching), [Bellhop](bellhop.md) (rays that
follow the bathymetry) or [Kraken](kraken.md) (segmented, adiabatic or
coupled).

---

## 2. When to use it — and when not to

**Use Scooter when:**

- you want a **reference answer** — to validate a faster model, to sanity-check
  a surprising result, or to publish a benchmark;
- the frequency is too low for rays and you do not trust a truncated mode sum:
  Scooter integrates the **continuous spectrum** as well as the poles;
- the seabed is a **layered stack**, with or without shear — each layer is
  meshed, not collapsed;
- you want the **wavenumber-domain field itself**: `G(k, z)` at a frequency,
  the CW Green's function whose poles are the modes. [SPARC](sparc.md) writes a
  `.grn` through the same reader, but it holds the marched field per output
  time rather than a Green's function at a frequency.

**Reach for something else when:**

| Situation | Why Scooter struggles | Use instead |
|---|---|---|
| Sloping bathymetry, fronts, eddies | Range dependence is collapsed | [RAM](ram.md), [Bellhop](bellhop.md) |
| You need rays, eigenrays, arrivals | No geometry, only a field | [Bellhop](bellhop.md) |
| You need the modes themselves | Poles are never extracted | [Kraken](kraken.md) |
| A transient pulse, watched in time | Frequency-domain solver | [SPARC](sparc.md) |
| Sensor arrays, MFP, seismic detail | Not in scope | [OASES](oases.md) |
| High frequency over long ranges | Cost grows as `f × range` | [Bellhop](bellhop.md) |

[OASES](oases.md) is the other exact wavenumber-integration code in uacpy, with
a fuller seismo-acoustic treatment and array/noise modes. [SPARC](sparc.md) is
Scooter's time-domain sibling: the same finite-element spectral machinery,
marched in time instead of solved per frequency. Choose Scooter for CW and
band-limited transfer functions, SPARC to watch a pulse propagate.

---

## 3. Environment support

| Feature | Native? | Note |
|---|---|---|
| Layered bottom | ✅ | each layer is its own finite-element medium |
| Elastic media (shear) | ✅ | `c_s`, shear attenuation carried through; a fluid sediment layer below an elastic one is refused (see [Layered and elastic seabeds](#layered-and-elastic-seabeds)) |
| Rough surface / bottom (`sigma`) | ✅ | sea surface only, and only under a pressure-release (vacuum) surface — `SSP%sigma(1)` enters the solve through that branch alone. A rough rigid/elastic surface, and any seabed interfacial roughness, is dropped with a warning. A roughness past `((25 f/1500) σ)² > 1` (σ > 60/f m) is run as given, and `misc/ReadEnvironmentMod.f90:93-94` writes "The roughness parameter exceeds the region of validity for the scatter approximation" to the `.prt` |
| Source type (`point`/`line`/`scaled`) | ✅ | `Source(source_type=…)` |
| Range-dependent bathymetry | ❌ | collapsed — default `'max'` |
| Range-dependent SSP | ❌ | collapsed — default `'mean'` |
| Range-dependent bottom | ❌ | collapsed — default `'median'` |
| Sea-surface altimetry | ❌ | dropped |
| Multiple source depths | ✅ (`COHERENT_TL`) | the deck takes the depth vector and one wavenumber sweep writes every depth into the `.grn` (its `NSz` axis), transformed one depth at a time onto the Field's `source_depth` axis; `BROADBAND` / `TIME_SERIES` loop through `run()` (one deck per depth) |
| Source beam pattern | ❌ | |

Scooter takes the package's collapse defaults (uacpy guidance, one rule for
every engine that solves one profile): the SSP's track **mean**, the
**median** bottom column and the deepest bathymetry (`'max'`). Override any
of them per run:

```python
Scooter(collapse={'bathymetry': 'mean', 'ssp': 'r0'})
```

Full mechanism and the list of methods: [collapse
policy](../guide/environment.md).

Because Scooter consumes layered and elastic seabeds natively, the
`bottom_layers` and `elastic` collapse keys never fire — the layer stack
reaches the solver intact.

---

## 4. Run modes

```python
from uacpy.models import Scooter, RunMode
```

| `RunMode` | Returns | What you get |
|---|---|---|
| `COHERENT_TL` | `Field` | complex pressure `p(z, r)` at one frequency |
| `BROADBAND` | `Field` | `H(z, r, f)` — one full wavenumber solve per bin |
| `TIME_SERIES` | `Field` | `p(z, r, t)`, from `source_waveform=` + `sample_rate=` |

There is no `INCOHERENT_TL`: incoherent summation needs a decomposition into
paths or modes, and Scooter has neither — it produces the complex field
directly.

The default is `COHERENT_TL`, or `BROADBAND` when the `Source` lists more than
one frequency — the rule of every engine with a `BROADBAND` mode. Like every
model, Scooter's `COHERENT_TL` rejects a multi-frequency `Source` with a
`ConfigurationError`.

**A band is taken in any order and returned ascending.** Every engine marches
a `Source`'s band in ascending order, whatever order the `Source` lists it in,
and the result's frequency axis ascends: a descending band gives the ascending
one's result, on `BROADBAND` and on `TIME_SERIES`. Ascending is the order the
Scooter binary needs: it sizes its wavenumber grid once, from the deck's last
frequency (`Scooter/scooter.f90:67-69`), and solves every frequency on that
grid, so the last frequency must be the band's highest. The deck's frequency
line is the band's lowest.

**A line source is normalised per frequency.** With
`Source(source_type='line')` each bin of `H(f)` is scaled to unit amplitude at
1 m in free space by its own `√k0`, `k0 = 2πf/c(z_s)` (JKPS §5.2.2's
`p/p0(r = 1)`; the `'X'` branch, `fields.f90:278`, is a Fourier transform), so
a `TIME_SERIES` pulse is the one whose 1 m free-field spectrum is the
`source_waveform`'s — the convention Kraken and Bellhop follow too. JKPS warns
that this "scale factor is frequency dependent and if it is not removed during
the frequency synthesis, the pulse will be distorted": compared with a pulse
synthesised from the un-normalised line field, it is tilted by `√k0`, 3.01 dB
per octave on pressure.

---

## 5. Constructor knobs

Everything is configured on the constructor; `run()` has a fixed signature.

**The wavenumber integral**

<!-- generated: defaults Scooter -->

| Name | Default | Meaning |
|---|---|---|
| `c_low` | `None` | Lower phase-speed bound. Sets `k_max = ω/c_low`. `None` ⇒ 0.90 × the slowest wave of the problem: the water, each sediment layer's `cP`, every shear speed, the half-spaces, and every Scholte wave, solved from Brekhovskikh & Lysanov eq. 3.4.29 for each liquid–solid interface — "phase speed must be some 10% below slowest acoustic speed" (`scooter.f90:258`; the `cMin` of `scooter.f90:193-259`, which the binary computes and does not apply, writes 0.85 × the slowest speed over an elastic half-space instead, "a bit less than Scholte/Stoneley wave speed", :256, an estimate of the wave uacpy solves). Stoneley waves, between two solids, are not solved. Jensen et al. (*Computational Ocean Acoustics*, ch. 4 App. 1) tie `k_max ≈ 1.1 ω/c_min` to "the lowest wave speed in the problem". Over an elastic seabed it costs wavenumbers (*Layered and elastic seabeds* below). A field run whose `c_low` is above `c_ref`, the larger of the slowest sound speed at the source depths and the slowest at the receivers (each the compressional speed of the medium holding the depth), cuts wavenumbers that propagate at a source and a receiver and gives a `ValidityWarning` naming the pair ([DOCUMENTATION §7](../../DOCUMENTATION.md#7-propagation-models)). |
| `c_high` | `None` | Upper phase-speed bound. Sets `k_min = ω/c_high`. `None` ⇒ the toolbox's unbounded value `1e9` (`doc/bounce.htm`: "CMax to 1.0E9") over every bottom, so the integral runs from `k_min ≈ 0`: Jensen et al. (*Computational Ocean Acoustics*, ch. 4 App. 1 step 1), "it is recommended to initially include these components by choosing k min = 0. If k min is chosen larger, as will often be done by experienced modelers to reduce computation time, one must be careful to avoid numerical artifacts". It costs wavenumbers: `Nk ∝ 1/c_low − 1/c_high`, 4.4× a window capped at `1.05 ×` the fastest speed in the channel of §6 ("The phase-speed window"), and the run time 5-6.6× (measured: 5× on a near-field Lloyd case, 6.6× — 0.24 to 1.58 s — on a 50 Hz Munk run to 50 km), with the Green's-function memory growing as `Nk` too. A set value is written as given; one that drops a direct or surface-reflected path the receivers see warns. |
| `rmax_factor` | `None` | Spectral `RMax = receiver.ranges.max() × this`, positive and finite. `None` ⇒ `2.0` in every run mode, the ratio of the toolbox's own Scooter decks, narrowband and broadband (`tests/Munk/MunkS.env`, `tests/BroadBand/MunkS.env`: RMax 200 km for receivers to 100 km); `doc/scooter.htm` asks only that RMax reach the farthest receiver — "You can get increased accuracy by making Rmax larger than the largest receiver range; however, run time will increase in direct proportion". |
| `wavenumber_spectrum` | `'positive'` | Which wavenumber branch the transform integrates: `'positive'`, `'negative'`, `'both'`. `'positive'` is the manual's recommendation (`doc/fields.htm`: "'P' Positive (recommended)"). |
| `stabilizing_attenuation_off` | `False` | Zero Scooter's contour offset. Leave it alone unless you know why. `False` keeps SCOOTER's own default, `Atten = Deltak` unless TOPOPT(7:7) is `'0'` (`scooter.f90:129-130`; `doc/EnvironmentalFile.htm`). |
| `taper` | `None` | Hanning roll-off of the wavenumber kernel over this fraction of the spectral span at **each** edge, applied before the transform. `None` is `0`, off, matching `fieldsco.m`, which disables it and calls it *"user play (at your own risk)"*. A rectangular edge's sidelobes fall at 6 dB/octave, a Hann edge's at 18 (Abraham, *Underwater Acoustic Signal Processing*, Sect. 4.10). A Green's function of fewer than four phase speeds has no room for a roll-off at each edge, and a run that returns one refuses a positive taper (`ConfigurationError`: `taper=0` or more wavenumbers). See the gotcha below before raising it. |

<!-- /generated -->

**The depth mesh**

<!-- generated: defaults Scooter -->

| Name | Default | Meaning |
|---|---|---|
| `n_mesh` | `None` | Finite-element points **per medium** (a total count, not a density): one count for every medium, or one per medium, water first (`n_mesh=[400, 1200]` refines the sediment alone), each a whole number ≥ 0 written as given (a fraction, a negative count, or a list whose length is not the deck's number of media is refused). `None` ⇒ `0`, Scooter picks from frequency: the manual's automatic mesh (`doc/EnvironmentalFile.htm`: "If you type 0 for the number of mesh points, the code will calculate NMESH automatically"), which `scooter.f90:106-110` scales with frequency and floors at 100 points. |
| `interp_ssp` | `None` | SSP connection scheme, written as given (an isovelocity profile included). Unset → `'linear'` (AT `'C'`), the manual's choice when unsure (`doc/EnvironmentalFile.htm`: "If your not sure which option to take, I'd suggest you use 'C'."). `run_settings(...).engine.interp_ssp` records the scheme the deck carries. |

<!-- /generated -->

**Execution**

<!-- generated: defaults Scooter -->

| Name | Default | Meaning |
|---|---|---|
| `executable` | `None` | Path to `scooter.exe`; auto-detected. |
| `work_dir` | `None` | Pin the scratch dir to keep `.env` / `.grn` / `.prt`. |
| `cleanup` | `None` | Defaults to *keep* when `work_dir` is pinned. |
| `use_tmpfs` | `False` | Run in RAM. |
| `timeout` | `600.0` | Subprocess timeout (s), positive and finite, or `None` for no limit (anything else is refused at construction). uacpy guidance: a wall-clock guard on the host; no engine reads a time limit. |
| `collapse` | `None` | Per-feature collapse overrides. |
| `verbose` | `False` | `True` / `'info'` / `'debug'`; `'info'` logs the resolved `c_low`/`c_high`. |

<!-- /generated -->

---

## 6. Worked example

Every figure on this page comes from
[`docs/figure_scripts/scooter.py`](../figure_scripts/scooter.py) — the code
below is that code, so it cannot drift from what you see.

```python
import numpy as np
import uacpy
from uacpy.models import Scooter, RunMode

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
receiver = uacpy.Receiver(
    depths=np.linspace(1.0, 99.0, 100),
    ranges=np.linspace(50.0, 5000.0, 250),
)

tl = Scooter().run(env, source, receiver, run_mode=RunMode.COHERENT_TL)
fig, ax = tl.plot(env=env, source=source, figsize=WIDE,
                  title='Scooter — coherent transmission loss, 200 Hz')
```

![Scooter coherent TL](figures/scooter_tl.png)

This is the same 100 m channel that [Bellhop](bellhop.md) and
[Kraken](kraken.md) draw on their pages, so the three images are directly
comparable.

### The Green's function, before the transform

Pinning `work_dir` switches cleanup off, so the `.grn` survives the run and its
path lands in `field.metadata['grn_file']`:

```python
import tempfile
from pathlib import Path
from uacpy.io import read_grn_file
from uacpy.models import Kraken
from uacpy.plot import plot_greens_function

def run_with_greens_function(env, source, receiver, **knobs):
    with tempfile.TemporaryDirectory() as tmp:
        field = Scooter(work_dir=Path(tmp), **knobs).run(env, source, receiver)
        return field, read_grn_file(field.metadata['grn_file'])

_, grn = run_with_greens_function(env, source, receiver)
k = grn.wavenumbers()                            # k = 2πf / c
modes = Kraken().compute_modes(env, source)
...  # plot_greens_function(grn): |G(k, z)| on top, the cut at the source depth (modes=modes) below
```

![Scooter Green's function](figures/scooter_greens_function.png)

This is the figure only Scooter can give you, and it is worth reading slowly.

The top panel is `|G(k, z)|` — 5965 wavenumbers × 100 depths for this run. Each
bright vertical stripe **marks** a pole of the Green's function, and its
structure down the depth axis is a mode shape: one lobe, two lobes, three. No
pole actually sits on the contour Scooter samples — the seabed is lossy, and
the contour is offset off the real axis besides — so what you see is a sharp
peak whose **width** measures how far off the axis the pole lies, which is how
fast that mode decays with range. Between `c = 1650 m/s` (the seabed) and
`c = 1490 m/s` (the slowest water) the field is trapped in the duct. To the
right of the water line it is evanescent in the water — confined to a bright
smear around the source depth, contributing only to the near field. To the left
of the bottom line it radiates into the seabed: the poles broaden into leaky
resonances and the branch-cut continuum takes over.

The bottom panel overlays [Kraken](kraken.md)'s eigenvalues `k_m`, found by an
entirely different algorithm — a root search for the poles. They land on the
peaks. Normal modes and wavenumber integration are the same physics: Kraken
plucks out the poles and sums their residues, Scooter integrates straight
through them and picks up the branch-cut continuum on the way. That continuum
is the **left-hand** tail, below the seabed line, where energy radiates away
into the bottom and no lossless mode can live; the right-hand tail is the
evanescent spectrum, which is a different thing. And the division is not clean:
three of Kraken's eigenvalues here sit left of the shaded band — leaky modes,
with visibly broader peaks — so the two methods overlap in precisely the region
where they are supposed to part company.

### The phase-speed window

```python
line = uacpy.Receiver(depths=50.0, ranges=np.linspace(50.0, 5000.0, 400))
cases = [('default — 1341 m/s to unbounded', {}, 'C0'),
         ('c_high=1600', {'c_high': 1600.0}, 'C1'),
         ('c_low=1520', {'c_low': 1520.0}, 'C2')]
for label, knobs, colour in cases:
    tl, grn = run_with_greens_function(env, source, line, **knobs)
```

![Scooter phase-speed window](figures/scooter_phase_speed_window.png)

`c_low` and `c_high` are the **integration interval**, expressed as phase
speeds: `k` runs from `ω/c_high` up to `ω/c_low`, and everything outside is
never computed. The two shaded bands are what each truncation throws away.

Cutting at `c_high = 1600 m/s` removes the near-cutoff poles and the leaky
continuum — energy that is heavily attenuated anyway, so the TL barely moves
past 1 km. Cutting at `c_low = 1520 m/s` removes the best-trapped, lowest-order
poles, which are the ones that survive to long range: that curve is visibly
wrong everywhere, and the run says so with a `ValidityWarning`: 1520 m/s is
above `c_ref` = 1495.8 m/s, the larger of the slowest sound speed at the
source (25 m) and at the receivers (1493.6 m/s at 50 m), so it cuts
wavenumbers that propagate at both. At or below `c_ref` a slower phase speed
is evanescent at the source or the receiver of every pair (Jensen et al.,
§2.5.2, §2.4.4.3), which is what makes a raised floor useful in deep water,
skipping the axis-trapped spectrum under near-surface sources and receivers;
near `c_ref` the evanescent spectrum still counts for a source and a
receiver at nearly the same depth (§4.5.2), so keep a margin under it, as the
derived floor's 10 % does. The default runs from 0.9 × the slowest speed (this fluid
channel's water) to an unbounded
`c_high` — `k_min ≈ 0`, which COA Ch. 4 Appendix 1 (step 1) recommends: include
the steep-angle continuum, and leave raising `k_min` to save time to
experienced modellers, who must then watch for the artifacts of COA §4.5.2. A
finite `c_high` costs accuracy close in. Pinned at `1.05 ×` the fastest speed
(1732.5 m/s here), it starts the integration at `k_min = ω/c_high` and drops
that continuum: on the 50 m line above, 0.19 dB median beyond 2 km — and
**36.7 dB at 99.6 m**, one water depth out — for 4.4× fewer wavenumbers. That is a second near-source limit, separate from the
fast-field one in [§1](#1-what-it-solves) and scaled by the water depth rather
than the wavelength: 100 m here is already 13 λ, well clear of "a few
wavelengths", and still wrong. The criterion is an ANGLE, not a range: a path
at grazing `θ` in water of speed `c` is integrated only while
`θ <= arccos(c / c_high)` (30.0° for that pinned value here, 17.8° for
`c_high = 1575` over a transparent 1500 m/s bottom), and a run with a pinned
`c_high` whose receivers see a steeper direct or surface-reflected path warns.
A finite cut also leaves a hard `k_min` edge that rings even for paths inside
it: in a Lloyd geometry over a transparent bottom (source 25 m, receiver
200 m, 150 Hz), `c_high = 1575` reads 63.64 dB at 1.2 km against the exact
61.18, though every path there sits below the cut. The unbounded default has
no such edge — the `√k` kernel vanishes at `k → 0` on its own — and reads
61.16 dB; over 21 depths × 40 ranges to 2 km it matches the exact image sum to
0.01 dB median (0.06 dB p90). Narrow the window only to
isolate a mechanism, never to save time.

[Kraken's version of this figure](kraken.md) shows the same window bounding a
*mode set* rather than an integration interval — the two views of the same
window are worth seeing side by side.

### Layered and elastic seabeds

`layered_elastic()` is the shared 8 m-sand-over-granite scenario from
[`_common.py`](../figure_scripts/_common.py):

```python
env, source, receiver = layered_elastic()
tl = Scooter().run(env, source, receiver)

# the same column, this time keeping the presets' shear parameters
elastic = uacpy.Environment(
    name='Layered seabed, shear on',
    bathymetry=env.bathymetry, ssp=env.ssp,
    bottom=uacpy.SeabedColumn.from_presets(
        layers=[('sand', 8.0)], halfspace='granite', elastic=True),
)
```

![Scooter layered elastic seabed](figures/scooter_elastic.png)

The 8 m sand layer is meshed as a second medium, so the layer resonance is
solved rather than approximated by a reflection coefficient. `from_presets`
keeps the presets' shear by default (`elastic=True`, written out above;
`elastic=False` drops it) — `c_s = 3000 m/s` in
the granite, 110 m/s in the sand — and Scooter carries those into the
finite-element system natively. No auto-BOUNCE, no fluid approximation.

A fluid sediment layer below an elastic one is refused
(`UnsupportedFeatureError`, naming OAST and `RAM(backend='rams')`).
`scooter.f90:206-207` takes `FirstAcoustic … LastAcoustic` over every acoustic
medium, so the acoustic block (`:139`) assembles the elastic layer between
them with its elastic-form coefficients (`:213-224`), and `BCImpedance` shoots
up only through the media below `LastAcoustic` (`:374-379`). The binary
returns a field without an error, and it is wrong — as a measured
illustration, 52.44 dB median TL against OAST's 60.07 dB on example 16's
seabed with a fluid middle layer, whatever the shear speed. Elastic layers
below the last fluid one, down to a fluid or an elastic half-space, run
(within 0.07 dB of OAST there), as do all-fluid stacks.

Shear here shifts the interference pattern by a few dB rather than
transforming it: a granite basement under 8 m of sand is far enough from the
water for its shear branch to matter mostly at the steep angles. In a thin
sediment over rock, or with a shear speed close to the water speed, the gap is
much larger — which is the point of being able to model it exactly.

What the elastic default costs. The derived `c_low` sits 10 % under the
slowest wave of the problem (`scooter.f90:258`, "some 10% below"), and over an
elastic seabed that is a seabed Scholte wave, the root of
Brekhovskikh & Lysanov's eq. 3.4.29 (§3.4.2: a wave slower than both the
shear wave and the water, whose amplitude decays away from the interface on
both sides) solved for each liquid–solid interface
(`uacpy.acoustics.scholte_wave_speed` computes it on your own media): over this seabed the
water–sand wave travels at 98.6 m/s, 0.90 of the sand's 110 m/s shear speed,
so `c_low` is 88.7 m/s. A water-only window (`c_low=1341`, 0.90 × the slowest water
speed) integrates 15× fewer wavenumbers here (5 965 against 90 179; 0.2 s
against 3.1 s) and moves TL by a median 0.004 dB (0.1 dB at the 99th
percentile), because a source 75 m above the seabed does not excite a
Scholte wave; move the source down to 1 m above the seabed and the
water-only window is off by up to **2.4 dB** at a receiver near the
interface. Pin `c_low` above the shear speed when the geometry stays far from
the bed and run time matters.

Solving the wave matters most when the shear speed is close to the water's.
On the `limestone` preset (cp 3000, cs 1500 m/s) under 30 m of 1500 m/s water
the wave travels at 1240.4 m/s, 0.83 × the shear speed, below the 0.85 ×
1500 = 1275 m/s that `scooter.f90:255-256`'s factor gives. At 30 Hz with
source and receiver at 15 m, `Scooter(c_low=1275)` reads 99.7 / 93.4 dB at
1 / 2 km, 33 / 21 dB above OAST's 66.6 / 72.8 dB; the derived `c_low`,
0.90 × 1240.4 = 1116.4 m/s, reads 66.5 / 71.5 dB. Over a seabed whose shear
speed is above the water's (granite, basalt) the wave sits just under the
water speed (1489 m/s on `basalt`), so the derived `c_low` is 0.90 × that
wave, about 1340 m/s. A pinned `c_low` above a wave
says so (a `NumericsWarning`) when the source or a receiver lies within one
Scholte wavelength, `v/f`, of that interface: "interface waves can only be
excited … by sources close in terms of wavelength to the interface" (Jensen
et al., §9.2.6.2); the one-wavelength reach is uacpy guidance.

For a seabed whose shear physics is the whole question, [OASES](oases.md) goes further; [Bounce](bounce.md) gives
you the reflection coefficient alone.

### Benchmarking another model against it

```python
from uacpy.models import Bellhop, Kraken

env, source, _ = shallow_water()
line = uacpy.Receiver(depths=50.0, ranges=np.linspace(50.0, 5000.0, 400))
reference = Scooter().run(env, source, line)
others = [('Kraken (normal modes)', Kraken(), 'C1'),
          ('Bellhop (hat beams)', Bellhop(n_beams=3000), 'C2')]
for label, model, colour in others:
    tl = model.run(env, source, line)
    ...  # tl.plot(), and uacpy.metrics.tl_difference(tl, reference).plot()
```

![Scooter benchmark](figures/scooter_benchmark.png)

This is what Scooter is for. Kraken sits within about a dB of it beyond
0.4 km (0.13 dB median, 2.4 dB at worst, where a deep null moves by a few
metres) — its truncated mode sum is an excellent approximation in this duct.
Closer in it departs by up to 36 dB at 100 m: its default window keeps paths
up to 30° grazing, the receivers there see steeper direct and
surface-reflected paths, and Kraken's steep-path notice says so (from 130 m
on none of those is steeper; out to 476 m the notice names the weaker paths
reflected once off the seabed), while Scooter's unbounded default window
integrates them. Bellhop is
consistently several dB out and misplaces nulls outright: 100 m at 200 Hz is
`D/λ ≈ 13`, the low end of where rays are trustworthy, and the plot shows what
that costs.

Run the comparison as images rather than lines with
[`uacpy.plot.compare_models`](../guide/plotting.md).

### Broadband: exact, one solve at a time

```python
source = uacpy.Source(depths=25.0,
                      frequencies=np.linspace(150.0, 450.0, 128))
point = uacpy.Receiver(depths=60.0, ranges=3000.0)
H_exact = Scooter().run(env, source, point, run_mode=RunMode.BROADBAND)
```

![Scooter broadband transfer function](figures/scooter_broadband.png)

`BROADBAND` re-solves the full wavenumber integral at every bin — 128 solves
for 128 frequencies. [Bellhop](bellhop.md) synthesises the same band from a
*single* arrivals run by phasing ray delays, which is why it is so much cheaper
for broadband work. Here the two agree closely, which is itself the useful
result: at 150–450 Hz in this channel, the cheap answer is the right one, and
now you know rather than hope.

### What range dependence costs

```python
env = uacpy.Environment(                     # 100 m shelf → 400 m over 20 km
    bathymetry=[(0.0, 100.0), (8000.0, 120.0), (12000.0, 220.0),
                (20000.0, 400.0)],
    ssp=[(0.0, 1520.0), (50.0, 1505.0), (200.0, 1490.0), (400.0, 1485.0)],
    bottom=uacpy.BoundaryProperties(
        acoustic_type='half-space',
        sound_speed=1700.0, density=1.9, attenuation=0.5,
    ),
)
source = uacpy.Source(depths=50.0, frequencies=100.0)

flat = Scooter().run(env, source, receiver)  # FallbackWarning: bathymetry collapsed
```

![Scooter range collapse](figures/scooter_range_collapse.png)

uacpy does not refuse the run. It collapses the bathymetry to a single depth,
warns, and solves that:

```
FallbackWarning: Scooter does not support range-dependent bathymetry;
collapsed to 400.0 m (method='max', range 100.0–400.0 m). Override via
`collapse={'bathymetry': 'max'|'median'|'mean'|'min'|'r0'|'rmax'}`.
```

The top panel answers a different question than the one asked: a flat 400 m
guide, with energy filling the whole box — including everything under the
seafloor line (`plot_field(env=env, seabed='line')`), which is seabed on the
real track. The bottom panel is
[Bellhop](bellhop.md) on the same shelf with the slope kept, and there the
field stays in the water and follows the bottom down. Neither panel is a bug.
The top one is what a stratified solver can say about a non-stratified ocean,
and the warning is uacpy saying so.

---

## 7. Gotchas

**`RMax` comes from the receiver grid.** The spectral `RMax` is
`receiver.ranges.max() × rmax_factor`, and it sets the wavenumber spacing:
`Δk ≈ π / (2·RMax)` (`scooter.f90:69,77`). Replacing the integral by a discrete
sum over `k` makes the range output **periodic** with period `R = 2π/Δk`, which
works out at **4·RMax** — so the default multiplier of 2 (every run mode, as
the toolbox's own narrowband and broadband decks) puts the first source image
eight times further out than your furthest receiver. Too small a multiplier and that image folds back
as a wave travelling in from the far range edge. (The periodicity comes from
sampling the integral, not from how the sum is evaluated: uacpy's transform is
a direct summation, not an FFT.) Asking for receivers out to 20 km when you
care about 5 km quadruples the wavenumber count for nothing.

**Check convergence over a seabed slower in shear than the water.** On the
`chalk` preset (`cs` 1000 m/s under 1500 m/s water; 30 m deep, 30 Hz, source
and receiver at 15 m, `c_low` 434 m/s), TL at 2 km moves with the multiplier
until about 16: 87.5, 95.1, 98.4, 99.9 and 100.6 dB for `rmax_factor` 1, 2 (the
default), 4, 8 and 16, where OAST with 65 536 wavenumbers gives 101.5 dB. The
default is 5 dB short there. Raise `rmax_factor` until the ranges you care
about stop moving; each doubling doubles the wavenumber count.

**Cost scales as `frequency × max range`.** The number of wavenumbers is set by
the k-window width (`∝ f`) divided by `Δk` (`∝ 1/RMax`), so doubling either
doubles the work: with the default window, 200 Hz out to 5 km gives 5965
wavenumbers in the channel of §6, 400 Hz or 10 km give 11931. Scooter is cheap in shallow water at low frequency and expensive in
the deep ocean at high frequency — the opposite of Bellhop. A broadband or
`TIME_SERIES` run solves that integral once per frequency and writes the whole
Green's function into a `.grn` of one `8 B × Nk` record per frequency, source
depth and receiver depth (plus ten header records), so `run_settings(...)` states the cost before any run:
`engine.n_wavenumbers`, `engine.peak_memory_bytes` and the `frequencies` it
solves; at `verbose='info'` each launch logs the same count and the `.grn`
size, naming its work directory. Past 10⁸ wavenumber samples (frequencies ×
`Nk`, uacpy guidance) the run states its cost in a `NumericsWarning` whatever
the host's free memory — a 1 kHz pulse over a 0.5 s record to 5 km in 100 m of
water is 1353 frequencies × 81 896 wavenumbers.

**Receivers below the deepest interface come back `NaN`.** The finite-element
mesh stops at the bottom of the last modelled medium, and `scooter.exe` would
otherwise silently clamp deeper receivers onto it. uacpy masks them instead and
warns. A receiver *inside* a sediment layer is fine and returns a real field —
the mesh reaches it.

**`n_mesh` is a count per medium, not a density.** It is the Acoustics Toolbox
`NG` column, a total number of finite-element points in each medium. Leaving it
at `0` lets Scooter size the mesh from the frequency, which is usually what you
want; raise it if the result changes when you do. A list gives each medium its
own count, water first, so a convergence study can refine one medium at a time.

**Near an elastic seabed, vary `n_mesh`.** The automatic mesh takes 20 points
per wavelength of the medium's last sound speed read (its shear speed when the
medium is elastic) at the deck frequency, at least 10
(`misc/ReadEnvironmentMod.f90:100-105`), then scales the count with frequency
and floors it at 100 points per medium (`scooter.f90:106-110`). Measured on the
Jensen et al. §4.10.1 guide (100 m of 1500 m/s water, 1.0 g/cm³, over a
half-space of cp 1800 / cs 600 m/s, 1.8 g/cm³, 0.1 dB/λ on both; 20 Hz;
3–4 km every 10 m), against a 4000-point water mesh: with the source at 95 m
and the receiver at 99 m, 1 m above the seabed, the default 100 points read a
median 0.86 dB off, 400 points 0.05 dB and 1000 points 0.008 dB; with the
source at 50 m and the receiver at 60 m the default read 0.0007 dB off. The
default stays the toolbox's; refine it until the near-bed field stops moving.

**`n_mesh` below 100 does nothing.** Scooter floors the count at 100
points per medium (`scooter.f90:110`), and the `.prt` still echoes back the
value you asked for, so the binary gives no signal that it was overridden;
uacpy warns (`FallbackWarning` "… has no effect …") wherever the frequency-scaled
count falls under the floor. A convergence study over `n_mesh` = 20, 40, 60, 80, 100 returns five *identical*
answers and reads as converged: at 50 Hz in the 100 m channel above, `n_mesh` of
34, 40, 70 and 100 all give bit-identical TL, and only 150 moves it. Step by
factors above 100. Going the other way, setting `n_mesh` below half what Scooter
would have chosen is caught before anything launches — `n_mesh=50` at 200 Hz
here raises `ConfigurationError` naming the count the deck reader requires
(the run would otherwise stop with *"Mesh is too coarse"*). And in a
multi-frequency run the mesh scales as `f/f₀`, so
`n_mesh` is a count at `f₀`, not at every frequency: `f₀`, the
deck's frequency line, is the lowest bin of the band, the one the Source lists
or the one the run derives, and the binary re-sizes the mesh from it at every
swept frequency (`scooter.f90:106`), so the count is the least any bin gets.
A water absorption law the SSP rows carry (Francois-Garrison as a profile, a
measured table) is written there in dB/λ at the band's minimax anchor, the
frequency the OASES decks evaluate their water `AC` at, since the solver
re-applies each row at every bin (`misc/AttenMod.f90:73`), linear in
frequency.

**A multi-frequency source runs `BROADBAND` unless told otherwise.**
`Scooter().run(env, source_with_a_band, receiver)` returns `H(f)`; pass
`RunMode.TIME_SERIES` for a pulse, and expect `COHERENT_TL` to refuse the
band.

**A finite `c_high` is a trapped-mode bound, and that is wrong near a
boundary.** A `c_high` pinned just above the seabed speed captures every mode
the seabed totally reflects — right for far-field propagation, where nothing
above `c_bottom` survives. But the integral is cut **square** there, and a
square cut rings:
the near-bed field then oscillates with a period
`2π/√(k² − (ω/c_high)²)` — set by the cut, not the physics. Measured on a
40 kHz, 1500 m case with source and receiver 0.15 m off the seabed, `c_high`
of 1520 / 1600 / 1650 / 1700 / 6000 m/s gave vertical periods of 14.31 / 10.02
/ 8.35 / 7.16 / 3.85 cm against 14.42 / 9.30 / 8.09 / 7.31 / 3.79 predicted,
while the level wandered 4 dB with no trend. Raising `c_high` to `1e6` puts
`k_min ≈ 0`, where the `√k` kernel vanishes on its own so there is no edge
left, and the period becomes the physical one (1.93 cm, matching Bellhop).
It costs only 1.30× here, because `k_min` was already small against `k_max`.
COA Sect. 4.5 warns the truncation point "is not easily automated"; a source
within a few wavelengths of a boundary is exactly where a pinned cut fails,
and why the default leaves `c_high` unbounded.

**Memory is checked against the host, not a constant.** `read_grn_file`
allocates the whole `(nfreq, nsd, nrd, nk)` complex64 cube at once, and the
transform then builds `outer(k, r)` in double, exponentiates it and casts the
result — so the real peak is roughly `2 × cube + nk × nr × 24` bytes (16 for
the complex128 phase, 8 for the complex64 kernel it is cast to). Against the
cube alone that is `2 + 3·nr / (nfreq·nsd·nrd)`, which is **3.7×** on a
single-frequency deck of 900 receiver depths and 499 ranges: counting the cube
by itself under-reads the peak by whatever the range count makes it. uacpy
estimates the peak before writing the deck and compares it with
`MemAvailable`: over half of it warns (`NumericsWarning`),
over all of it raises, and if the host's free memory cannot be read a peak over
2 GiB warns and is never refused. A 3 GiB cube is nothing on a 64 GiB
workstation and fatal on a 4 GiB laptop; a fixed limit is wrong at both ends.

**The transform carries the `.grn`'s own precision.** `Green` is declared
`COMPLEX` in `scooter.f90`, so the file is complex64 and promoting it to
complex128 adds no information — measured on stress cases spanning the
deepest cancellation, the two paths agree to within 0.03 dB, and complex128
doubles the largest array in the transform. The *phase* is a separate
question: `k·r` reaches ~10⁵ rad, so `outer(k, r)` and the exponential are
evaluated in double and only the result is cast down. That result is not
unit-modulus — it carries `exp(atten·r)`, about 2.2 at the far receiver here —
but it is bounded, so the cast costs relative precision only.

**`taper` smooths an edge; it cannot recover spectrum.** COA's criterion is
that the roll-off span "several periods" of `exp(ikr)`, i.e.
`taper × (kMax−kMin) × r_max ≫ 2π`. One period is `2π / ((kMax−kMin)·r_max)` of
the band, and with the default window (`kMax−kMin ≈ ω/c_low`) that is
`c_low / (f·r_max)`: 0.67 % at 200 Hz and 1 km over a `c_low` of 1341 m/s, scaling
as `1/(f·r_max)`. Values far above that attenuate real spectrum. That is
occasionally what you want, since the far evanescent tail is the worst-
conditioned part of the solve, but it is never free and should be measured
against something independent. Leave `c_high` unset (unbounded) first.

**The stabilising attenuation is load-bearing.** Scooter offsets the
integration contour off the real `k` axis by `Δk` (`scooter.f90:129`). That is
not primarily about poles — it is the wrap-around cure of COA §4.5.5: the
offset smooths the kernel, a smoother kernel transforms to a faster-decaying
field, and the periodic images then die away before they reach your window. COA
Eq. (4.115) puts the offset that buys 60 dB of wrap-around suppression at
`ε ≈ 1.1·Δk`, so Scooter's `Δk` is the textbook value, not a guess. It also
means a pole on the real axis — a lossless waveguide, where the images never
decay — cannot blow up. `read_grn_file` reports the offset as `GreensFunction.stabilizing_attenuation`,
and the transform integrates along that same shifted contour and re-multiplies
by `e^{εr}` to restore the true range decay. Setting
`stabilizing_attenuation_off=True` zeroes it, which is occasionally what a
convergence study wants and otherwise a way to let wrap-around back into a
result that will still look plausible. As a measured illustration, on a 100 m
Pekeris guide (1500 m/s water over 1700 m/s, 1.8 g/cm³, 0.5 dB/λ; 100 Hz;
source and receiver at 50 m) the run without it read a median 1.4 dB from
Kraken over 4.5–5.5 km, against 0.06 dB with it; over the same seabed without
loss, 7.7 dB against 0.03 dB.

**Particle velocity: the finite-element mesh limits `∂/∂z`, and `n_mesh` sets
it.** The Hankel transform is evaluated at any range, so the radial
derivative is the receiver grid's own. The Green's function is not computed
at the receiver depths: Scooter interpolates it linearly to them between the
nodes of its mesh (`Scooter/scooter.f90:667`), so inside one mesh cell every
stencil reads the cell's chord slope. On the automatic mesh (20 points per
wavelength, at least 100 per medium, `Scooter/scooter.f90:106-111`), a
stencil of λ/50 at the bin's own frequency (`Receiver.with_gradient_stencil`)
is within the derivation's 0.5 dB target, an error against the local velocity
scale about `|p|/(ρc)`, and silent for a sensor clear of the boundaries (in a
band, a stencil sized at the top bin is finer than λ/50 at the bins below
about 0.8·f_max, where the default mesh warns and the warning names the
`n_mesh` to pass, scaled to the deck's frequency line); against the analytic
Pekeris velocity at 5 km `v_z` was within 0.2 dB even of its own size. Within two
stencil steps of the sea surface, the seafloor or a layer interface the
difference is one-sided, its bound inside a cell about twice the centred
one's, so a sensor there, a seabed vector sensor among them, needs about
twice the mesh (some 112 points per wavelength rather than 56); the warning
names the `n_mesh` that meets the target for the formula that warned. A
stencil much finer than the mesh reads the mesh: at 1 cm (λ/375) at 400 Hz
the derivation warns 1.31 dB and names `n_mesh=1498`, a count that meets
the target for any centred stencil, and the run at that count is silent. A
one-profile solver, Scooter runs a sloping or range-dependent environment
collapsed; derive on `model.projected_environment(env, source, receiver,
...)`, the environment it ran on, so the seafloor and the seabed density are
where its field has them.
[Results §6c](../guide/results.md#6c-particle-velocity-vector-sensor-output-and-intensity)
has the measured margins.

Scooter's measured agreement with closed forms and the published benchmarks, and its known limits there, are on the [validation page](validation.md).

---

## 8. References

- Jensen, Kuperman, Porter & Schmidt, *Computational Ocean Acoustics*, 2nd ed.,
  Springer, 2011 — chapter 4 is the wavenumber-integration chapter, and is the
  reference for everything on this page.
- DiNapoli, F. R. & Deavenport, R. L., "Theoretical and numerical Green's
  function field solution in a plane multilayered medium", *JASA* 67(1), 1980 —
  the original fast field program.
- Porter, M. B., *The Acoustics Toolbox*, HLS Research —
  [oalib.hlsresearch.com](http://oalib.hlsresearch.com/AcousticsToolbox/).
- Local modifications to the vendored source:
  [`uacpy/third_party/MODIFICATIONS.md`](../../uacpy/third_party/MODIFICATIONS.md).

---

**See also:** [SPARC](sparc.md) · [OASES](oases.md) · [Kraken](kraken.md) ·
[Bellhop](bellhop.md) · [RAM](ram.md) · [Bounce](bounce.md) ·
[model index](README.md)
